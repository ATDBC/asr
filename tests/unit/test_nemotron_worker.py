from pathlib import Path

import pytest

from funasr_transcriber.errors import TranscriptionError
from funasr_transcriber.schemas import SpeakerSegment
from funasr_transcriber.nemotron_worker import (
    normalize_nemotron_segments,
    validate_job_wav_path,
)


@pytest.mark.parametrize(
    "raw",
    [
        {"Speaker": 0, "Start": float("nan"), "End": 1.0},
        {"Speaker": 0, "Start": -0.1, "End": 1.0},
        {"Speaker": 0, "Start": 1.0, "End": 0.5},
        {"Speaker": 0, "Start": 0.0, "End": 99.0},
        {"Speaker": 8, "Start": 0.0, "End": 1.0},
        {"Speaker": True, "Start": 0.0, "End": 1.0},
    ],
)
def test_invalid_segment_fails_before_crop(raw):
    with pytest.raises(TranscriptionError):
        normalize_nemotron_segments([raw], duration_ms=8000)


def test_overlap_is_preserved_and_unsorted_segments_are_sorted():
    segments = normalize_nemotron_segments(
        [
            {"Speaker": 1, "Start": 5.0, "End": 8.0},
            {"Speaker": 0, "Start": 0.0, "End": 6.0},
        ],
        duration_ms=8000,
    )
    assert segments == (
        SpeakerSegment(1, 0, 6000),
        SpeakerSegment(2, 5000, 8000),
    )


def test_duplicate_segment_is_rejected():
    raw = {"Speaker": 0, "Start": 0.0, "End": 1.0}
    with pytest.raises(TranscriptionError, match="duplicate"):
        normalize_nemotron_segments([raw, raw], duration_ms=8000)


def test_worker_accepts_only_existing_job_wav_under_own_root(tmp_path: Path):
    job = tmp_path / "job-abc"
    job.mkdir()
    path = job / "normalized.wav"
    path.write_bytes(b"wav")
    assert validate_job_wav_path(path, tmp_path) == path
    outside = tmp_path.parent / "outside.wav"
    with pytest.raises(TranscriptionError):
        validate_job_wav_path(outside, tmp_path)


def test_worker_stdout_contains_only_json_when_runtime_prints(
    tmp_path: Path, monkeypatch
):
    import io
    import json
    import sys

    import funasr_transcriber.nemotron_worker as worker

    class NoisyRuntime:
        def __init__(self, model_dir):
            print("[ERROR] library import diagnostic")
            self.identity = {"device": "cuda:0"}

        def diarize(self, path, allowed_root):
            print("library inference diagnostic")
            return (SpeakerSegment(1, 0, 1000),), {"inference_seconds": 0.1}

    output = io.StringIO()
    errors = io.StringIO()
    monkeypatch.setattr(worker, "NemotronRuntime", NoisyRuntime)
    monkeypatch.setattr(
        sys, "stdin",
        io.StringIO(
            '{"id":"one","action":"status"}\n'
            '{"id":"two","action":"diarize","audio_path":"/tmp/input.wav"}\n'
            '{"id":"three","action":"close"}\n'
        ),
    )
    monkeypatch.setattr(sys, "stdout", output)
    monkeypatch.setattr(sys, "stderr", errors)

    assert worker.serve(tmp_path, tmp_path) == 0
    messages = [json.loads(line) for line in output.getvalue().splitlines()]
    assert [message["id"] for message in messages] == ["one", "two", "three"]
    assert "[ERROR] library import diagnostic" in errors.getvalue()
    assert "library inference diagnostic" in errors.getvalue()



def _logits_from_probs(probs):
    import numpy as np

    clipped = np.clip(np.asarray(probs, dtype=np.float32), 1e-5, 1.0 - 1e-5)
    return np.log(clipped / (1.0 - clipped))


def test_extract_noisiness_aware_segments_recovers_pure_weak_and_filters_noisy():
    import numpy as np
    import torch
    from funasr_transcriber.nemotron_worker import extract_noisiness_aware_segments

    # 300 frames = 3000ms, 4 channels
    probs = np.full((300, 4), 0.01, dtype=np.float32)
    # [0, 500ms): primary spk 1 (ch 0 > 0.5)
    probs[0:50, 0] = 0.85
    # [600ms, 950ms): weak pure spk 2 (ch 1 = 0.42, others = 0.05 -> margin 0.37, conc ~0.74)
    # with a 20ms dip at [750ms, 770ms) <= 50ms gap
    probs[60:75, 1] = 0.42
    probs[60:75, 0] = 0.05
    probs[77:95, 1] = 0.42
    probs[77:95, 0] = 0.05
    # [1100ms, 1500ms): noisy low-margin weak frames (ch 0 = 0.42, ch 1 = 0.36 -> margin 0.06 < 0.15)
    probs[110:150, 0] = 0.42
    probs[110:150, 1] = 0.36
    # [1600ms, 2000ms): low-concentration frames (ch 0 = 0.42, ch1=0.25, ch2=0.25, ch3=0.25 -> conc < 0.45)
    probs[160:200, 0] = 0.42
    probs[160:200, 1] = 0.25
    probs[160:200, 2] = 0.25
    probs[160:200, 3] = 0.25
    # [2100ms, 2250ms): pure weak spk 2 but only 150ms (< 250ms) -> rejected
    probs[210:225, 1] = 0.44
    # [2400ms, 2800ms): pure weak spk 1, but masked out by attention_mask=0
    probs[240:280, 0] = 0.44

    logits = torch.from_numpy(_logits_from_probs(probs))[None, :, :]
    mask = torch.ones((1, 300), dtype=torch.long)
    mask[0, 240:] = 0

    segments = extract_noisiness_aware_segments(logits, mask, duration_ms=3000)
    assert segments == (
        SpeakerSegment(1, 0, 500),
        SpeakerSegment(2, 600, 950),
    )


def test_extract_noisiness_aware_segments_skips_weak_overlapping_primary():
    import numpy as np
    import torch
    from funasr_transcriber.nemotron_worker import extract_noisiness_aware_segments

    probs = np.full((150, 2), 0.01, dtype=np.float32)
    probs[20:60, 0] = 0.43  # [200, 600) weak spk 1
    logits = torch.from_numpy(_logits_from_probs(probs))[None, :, :]
    mask = torch.ones((1, 150), dtype=torch.long)

    primary = (SpeakerSegment(1, 300, 500),)
    segments = extract_noisiness_aware_segments(
        logits, mask, duration_ms=1500, primary_segments=primary
    )
    assert segments == primary


def test_compute_nemotron_acoustic_signals_detects_noisy_and_flips():
    import numpy as np
    import torch
    from funasr_transcriber.nemotron_worker import compute_nemotron_acoustic_signals

    # 300 frames = 3000ms, 2 channels
    probs = np.full((300, 2), 0.02, dtype=np.float32)
    # Noisy interval [200ms, 600ms) with 50ms clean dip [380ms, 430ms) <= 100ms gap
    probs[20:38, 0] = 0.45
    probs[20:38, 1] = 0.40
    probs[43:60, 0] = 0.48
    probs[43:60, 1] = 0.39
    # Short noisy blip [800ms, 900ms) < 200ms -> excluded
    probs[80:90, 0] = 0.45
    probs[80:90, 1] = 0.40
    # Channel flip at 1500ms: [1200ms, 1500ms) ch 0 = 0.85, [1500ms, 1800ms) ch 1 = 0.85
    probs[120:150, 0] = 0.85
    probs[120:150, 1] = 0.02
    probs[150:180, 0] = 0.02
    probs[150:180, 1] = 0.85
    # Low-activity flip at 2300ms (< 0.35) -> excluded
    probs[200:230, 0] = 0.25
    probs[230:260, 1] = 0.25

    logits = torch.from_numpy(_logits_from_probs(probs))[None, :, :]
    mask = torch.ones((1, 300), dtype=torch.long)

    signals = compute_nemotron_acoustic_signals(logits, mask, duration_ms=3000)
    assert signals["noisy_intervals_ms"] == [[200, 600]]
    assert signals["channel_flip_timestamps_ms"] == [1500]


def test_nemotron_client_preserves_acoustic_signals_in_metrics(tmp_path: Path):
    import subprocess
    import sys
    from funasr_transcriber.nemotron_client import NemotronWorkerClient

    code = (
        "import json,sys; "
        "line=sys.stdin.readline(); "
        "req=json.loads(line); "
        "print(json.dumps({'id':req['id'],'ok':True,"
        "'segments':[{'speaker_id':1,'start_ms':0,'end_ms':1000}],"
        "'metrics':{'segment_count':1,'noisy_intervals_ms':[[200,600]],'channel_flip_timestamps_ms':[1500]}}), flush=True)"
    )
    child = subprocess.Popen(
        [sys.executable, "-u", "-c", code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    client = NemotronWorkerClient(
        worker_python=tmp_path / "python",
        model_dir=tmp_path / "models",
        timeout_seconds=2,
        stderr_log_path=tmp_path / "worker.log",
    )
    client._process = child
    try:
        segs, metrics = client.diarize_with_resource_metrics(tmp_path / "norm.wav")
        assert segs == (SpeakerSegment(1, 0, 1000),)
        assert metrics["noisy_intervals_ms"] == [[200, 600]]
        assert metrics["channel_flip_timestamps_ms"] == [1500]
    finally:
        client.close()
