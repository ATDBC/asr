"""Offline, persistent Nemotron 3 speaker-activity worker."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from .errors import TranscriptionError
from .nemotron_assets import (
    NEMOTRON_MODEL_SHA256,
    NEMOTRON_REVISION,
    verify_nemotron_snapshot,
)
from .schemas import SpeakerSegment


def normalize_nemotron_segments(
    raw: list[dict[str, object]],
    duration_ms: int,
) -> tuple[SpeakerSegment, ...]:
    if not isinstance(duration_ms, int) or duration_ms <= 0:
        raise TranscriptionError("invalid normalized audio duration")
    if not isinstance(raw, list):
        raise TranscriptionError("invalid Nemotron segment response")
    segments: list[SpeakerSegment] = []
    seen: set[tuple[int, int, int]] = set()
    for item in raw:
        if not isinstance(item, dict):
            raise TranscriptionError("invalid Nemotron segment object")
        try:
            speaker = item["Speaker"]
            start = item["Start"]
            end = item["End"]
            if isinstance(speaker, bool) or not isinstance(speaker, int):
                raise TypeError("speaker must be an integer")
            if isinstance(start, bool) or isinstance(end, bool):
                raise TypeError("timestamp must be numeric")
            start_float = float(start)
            end_float = float(end)
        except (KeyError, TypeError, ValueError) as exc:
            raise TranscriptionError(
                "invalid Nemotron segment fields"
            ) from exc
        if not (math.isfinite(start_float) and math.isfinite(end_float)):
            raise TranscriptionError("non-finite Nemotron timestamp")
        start_ms = round(start_float * 1000)
        end_ms = round(end_float * 1000)
        if (
            speaker not in range(8)
            or start_ms < 0
            or end_ms <= start_ms
            or end_ms > duration_ms
        ):
            raise TranscriptionError("invalid Nemotron speaker segment")
        key = (speaker, start_ms, end_ms)
        if key in seen:
            raise TranscriptionError("duplicate Nemotron speaker segment")
        seen.add(key)
        segments.append(
            SpeakerSegment(
                speaker_id=speaker + 1,
                start_ms=start_ms,
                end_ms=end_ms,
            )
        )
    return tuple(
        sorted(
            segments,
            key=lambda segment: (
                segment.start_ms,
                segment.speaker_id,
                segment.end_ms,
            ),
        )
    )




def _logits_to_probs_and_mask(
    logits: Any,
    attention_mask: Any,
) -> tuple[np.ndarray, np.ndarray]:
    if hasattr(logits, "detach"):
        probs = logits.detach().float().sigmoid().cpu().numpy()
    else:
        arr = np.asarray(logits, dtype=np.float32)
        probs = 1.0 / (1.0 + np.exp(-np.clip(arr, -60.0, 60.0)))
    if probs.ndim == 3:
        probs = probs[0]
    if probs.ndim != 2:
        raise TranscriptionError("invalid Nemotron logits shape")

    num_frames = probs.shape[0]
    if attention_mask is None:
        valid_mask = np.ones((num_frames,), dtype=bool)
    else:
        if hasattr(attention_mask, "detach"):
            mask_arr = attention_mask.detach().cpu().numpy()
        else:
            mask_arr = np.asarray(attention_mask)
        if mask_arr.ndim == 2:
            mask_arr = mask_arr[0]
        if mask_arr.ndim != 1:
            raise TranscriptionError("invalid Nemotron attention_mask shape")
        valid_mask = mask_arr.astype(bool)[:num_frames]
        if valid_mask.shape[0] < num_frames:
            padded = np.zeros((num_frames,), dtype=bool)
            padded[: valid_mask.shape[0]] = valid_mask
            valid_mask = padded
    return probs, valid_mask


def _extract_primary_segments_from_probs(
    probs: np.ndarray,
    valid_mask: np.ndarray,
    duration_ms: int,
    *,
    high_threshold: float,
    frame_ms: int,
) -> tuple[SpeakerSegment, ...]:
    num_frames, num_speakers = probs.shape
    max_speakers = min(num_speakers, 8)
    segments: list[SpeakerSegment] = []
    for spk in range(max_speakers):
        active = (probs[:, spk] > high_threshold) & valid_mask
        start_idx: int | None = None
        for t in range(num_frames):
            if active[t]:
                if start_idx is None:
                    start_idx = t
            elif start_idx is not None:
                start_ms = start_idx * frame_ms
                end_ms = min(duration_ms, t * frame_ms)
                if 0 <= start_ms < end_ms <= duration_ms:
                    segments.append(
                        SpeakerSegment(
                            speaker_id=spk + 1,
                            start_ms=start_ms,
                            end_ms=end_ms,
                        )
                    )
                start_idx = None
        if start_idx is not None:
            start_ms = start_idx * frame_ms
            end_ms = min(duration_ms, num_frames * frame_ms)
            if 0 <= start_ms < end_ms <= duration_ms:
                segments.append(
                    SpeakerSegment(
                        speaker_id=spk + 1,
                        start_ms=start_ms,
                        end_ms=end_ms,
                    )
                )
    return tuple(
        sorted(
            segments,
            key=lambda segment: (
                segment.start_ms,
                segment.speaker_id,
                segment.end_ms,
            ),
        )
    )


def extract_noisiness_aware_segments(
    logits: Any,
    attention_mask: Any,
    duration_ms: int,
    *,
    high_threshold: float = 0.5,
    weak_threshold: float = 0.38,
    min_purity_margin: float = 0.15,
    min_concentration: float = 0.45,
    min_weak_duration_ms: int = 250,
    max_gap_ms: int = 50,
    frame_ms: int = 10,
    primary_segments: Sequence[SpeakerSegment] | None = None,
) -> tuple[SpeakerSegment, ...]:
    """Extract primary >=0.5 segments plus high-purity weak single-speaker segments."""
    if not isinstance(duration_ms, int) or duration_ms <= 0:
        raise TranscriptionError("invalid normalized audio duration")
    probs, valid_mask = _logits_to_probs_and_mask(logits, attention_mask)
    if primary_segments is None:
        base_primary = _extract_primary_segments_from_probs(
            probs,
            valid_mask,
            duration_ms,
            high_threshold=high_threshold,
            frame_ms=frame_ms,
        )
    else:
        base_primary = tuple(primary_segments)

    num_frames, num_speakers = probs.shape
    if num_frames == 0 or num_speakers == 0:
        return base_primary

    weak_frames_by_channel: dict[int, list[tuple[int, int]]] = {}
    for t in range(num_frames):
        if not valid_mask[t]:
            continue
        start_ms = t * frame_ms
        end_ms = min(duration_ms, (t + 1) * frame_ms)
        if end_ms <= start_ms:
            continue
        p_t = probs[t]
        top_idx = int(np.argmax(p_t))
        if top_idx >= 8:
            continue
        p1 = float(p_t[top_idx])
        if p1 >= high_threshold or p1 < weak_threshold:
            continue
        if num_speakers >= 2:
            sorted_p = np.sort(p_t)
            p2 = float(sorted_p[-2])
        else:
            p2 = 0.0
        margin = p1 - p2
        if margin < min_purity_margin:
            continue
        concentration = p1 / (float(np.sum(p_t)) + 1e-8)
        if concentration < min_concentration:
            continue
        weak_frames_by_channel.setdefault(top_idx, []).append((start_ms, end_ms))

    supplemental: list[SpeakerSegment] = []
    for ch_idx, spans in weak_frames_by_channel.items():
        merged_spans: list[tuple[int, int]] = []
        for s_ms, e_ms in spans:
            if not merged_spans:
                merged_spans.append((s_ms, e_ms))
            else:
                prev_s, prev_e = merged_spans[-1]
                if s_ms - prev_e <= max_gap_ms:
                    merged_spans[-1] = (prev_s, max(prev_e, e_ms))
                else:
                    merged_spans.append((s_ms, e_ms))
        speaker_id = ch_idx + 1
        for s_ms, e_ms in merged_spans:
            if e_ms - s_ms < min_weak_duration_ms:
                continue
            overlaps_primary = any(
                seg.speaker_id == speaker_id
                and max(s_ms, seg.start_ms) < min(e_ms, seg.end_ms)
                for seg in base_primary
            )
            if not overlaps_primary:
                supplemental.append(
                    SpeakerSegment(
                        speaker_id=speaker_id,
                        start_ms=s_ms,
                        end_ms=e_ms,
                    )
                )

    combined = list(base_primary) + supplemental
    return tuple(
        sorted(
            combined,
            key=lambda segment: (
                segment.start_ms,
                segment.speaker_id,
                segment.end_ms,
            ),
        )
    )


def compute_nemotron_acoustic_signals(
    logits: Any,
    attention_mask: Any,
    duration_ms: int,
    *,
    frame_ms: int = 10,
    noisy_min_activity: float = 0.35,
    noisy_max_margin: float = 0.15,
    noisy_max_gap_ms: int = 100,
    noisy_min_duration_ms: int = 200,
    flip_window_ms: int = 250,
    flip_step_ms: int = 50,
    flip_min_activity: float = 0.35,
    flip_min_cosine_distance: float = 0.35,
    flip_min_separation_ms: int = 300,
) -> dict[str, object]:
    """Compute noisy ambiguity intervals and sliding-window channel flip timestamps."""
    if not isinstance(duration_ms, int) or duration_ms <= 0:
        raise TranscriptionError("invalid normalized audio duration")
    probs, valid_mask = _logits_to_probs_and_mask(logits, attention_mask)
    num_frames, num_speakers = probs.shape
    if num_frames == 0 or num_speakers == 0:
        return {"noisy_intervals_ms": [], "channel_flip_timestamps_ms": []}

    raw_noisy: list[tuple[int, int]] = []
    if num_speakers >= 2:
        for t in range(num_frames):
            if not valid_mask[t]:
                continue
            start_ms = t * frame_ms
            end_ms = min(duration_ms, (t + 1) * frame_ms)
            if end_ms <= start_ms:
                continue
            sorted_p = np.sort(probs[t])
            p1 = float(sorted_p[-1])
            p2 = float(sorted_p[-2])
            if p1 >= noisy_min_activity and (p1 - p2) < noisy_max_margin:
                raw_noisy.append((start_ms, end_ms))

    coalesced_noisy: list[list[int]] = []
    for s_ms, e_ms in raw_noisy:
        if not coalesced_noisy:
            coalesced_noisy.append([s_ms, e_ms])
        elif s_ms - coalesced_noisy[-1][1] <= noisy_max_gap_ms:
            coalesced_noisy[-1][1] = max(coalesced_noisy[-1][1], e_ms)
        else:
            coalesced_noisy.append([s_ms, e_ms])
    noisy_intervals_ms = [
        [int(s_ms), int(e_ms)]
        for s_ms, e_ms in coalesced_noisy
        if e_ms - s_ms >= noisy_min_duration_ms
    ]

    window_frames = max(1, flip_window_ms // frame_ms)
    step_frames = max(1, flip_step_ms // frame_ms)
    flip_candidates: list[tuple[float, int]] = []
    if num_frames >= 2 * window_frames:
        for k in range(window_frames, num_frames - window_frames + 1, step_frames):
            t_ms = k * frame_ms
            if t_ms > duration_ms:
                break
            if not bool(np.all(valid_mask[k - window_frames : k + window_frames])):
                continue
            win_left = probs[k - window_frames : k]
            win_right = probs[k : k + window_frames]
            left_peak = float(np.mean(np.max(win_left, axis=1)))
            right_peak = float(np.mean(np.max(win_right, axis=1)))
            if left_peak < flip_min_activity or right_peak < flip_min_activity:
                continue
            p_left = np.mean(win_left, axis=0)
            p_right = np.mean(win_right, axis=0)
            if int(np.argmax(p_left)) == int(np.argmax(p_right)):
                continue
            norm_l = float(np.linalg.norm(p_left))
            norm_r = float(np.linalg.norm(p_right))
            if norm_l <= 1e-8 or norm_r <= 1e-8:
                continue
            cos_sim = float(np.dot(p_left, p_right) / (norm_l * norm_r))
            cos_dist = 1.0 - cos_sim
            if cos_dist >= flip_min_cosine_distance:
                flip_candidates.append((cos_dist, int(t_ms)))

    flip_candidates.sort(key=lambda item: (-item[0], item[1]))
    kept_flips: list[int] = []
    for _dist, t_ms in flip_candidates:
        if all(abs(t_ms - kept) >= flip_min_separation_ms for kept in kept_flips):
            kept_flips.append(t_ms)
    kept_flips.sort()

    return {
        "noisy_intervals_ms": noisy_intervals_ms,
        "channel_flip_timestamps_ms": kept_flips,
    }


def validate_job_wav_path(path: Path, allowed_root: Path) -> Path:
    path = Path(path)
    if not path.is_absolute() or path.suffix.lower() != ".wav":
        raise TranscriptionError("Nemotron audio path must be absolute WAV")
    try:
        resolved = path.resolve(strict=True)
        root = Path(allowed_root).resolve(strict=True)
        relative = resolved.relative_to(root)
    except (OSError, ValueError) as exc:
        raise TranscriptionError(
            "Nemotron audio path is outside this project's work root"
        ) from exc
    if (
        len(relative.parts) != 2
        or not relative.parts[0].startswith("job-")
        or relative.parts[1] != "normalized.wav"
        or not resolved.is_file()
    ):
        raise TranscriptionError(
            "Nemotron audio path must be a normalized project-job WAV"
        )
    return resolved


class NemotronRuntime:
    def __init__(self, model_dir: Path):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        visible = os.getenv("CUDA_VISIBLE_DEVICES")
        if visible not in {None, "0", "0,1"}:
            raise TranscriptionError(
                "Nemotron requires physical GPU0 as cuda:0"
            )
        import torch
        from transformers import (
            AutoModelForAudioFrameClassification,
            AutoProcessor,
        )

        started = perf_counter()
        snapshot = verify_nemotron_snapshot(model_dir)
        if not torch.cuda.is_available():
            raise TranscriptionError("Nemotron cuda:0 is unavailable")
        torch.cuda.set_device(0)
        self.processor = AutoProcessor.from_pretrained(
            str(snapshot), local_files_only=True
        )
        self.model = AutoModelForAudioFrameClassification.from_pretrained(
            str(snapshot), local_files_only=True
        ).to("cuda:0")
        self.model.eval()
        self.torch = torch
        self.identity = {
            "device": "cuda:0",
            "dtype": str(self.model.dtype),
            "model_revision": NEMOTRON_REVISION,
            "checkpoint_sha256": NEMOTRON_MODEL_SHA256,
            "threshold": 0.5,
            "mode": "offline",
            "pid": os.getpid(),
            "load_seconds": perf_counter() - started,
        }

    def diarize(
        self,
        audio_path: Path,
        allowed_root: Path,
    ) -> tuple[tuple[SpeakerSegment, ...], dict[str, object]]:
        import soundfile as sf

        path = validate_job_wav_path(audio_path, allowed_root)
        audio, sample_rate = sf.read(
            str(path), dtype="float32", always_2d=True
        )
        if sample_rate != 16000 or audio.shape[1] != 1:
            raise TranscriptionError(
                "Nemotron requires 16 kHz mono normalized WAV"
            )
        duration_ms = round(audio.shape[0] * 1000 / sample_rate)
        if duration_ms <= 0:
            raise TranscriptionError("empty normalized WAV")
        started = perf_counter()
        torch = self.torch
        torch.cuda.reset_peak_memory_stats(0)
        inputs = self.processor(
            audio[:, 0], sampling_rate=sample_rate
        ).to(self.model.device, dtype=self.model.dtype)
        with torch.inference_mode():
            logits = self.model(**inputs).logits
        raw = self.processor.extract_speaker_dict(
            logits, inputs.attention_mask, threshold=0.5
        )[0]
        primary_segments = normalize_nemotron_segments(raw, duration_ms)
        segments = extract_noisiness_aware_segments(
            logits,
            inputs.attention_mask,
            duration_ms,
            primary_segments=primary_segments,
        )
        acoustic_signals = compute_nemotron_acoustic_signals(
            logits,
            inputs.attention_mask,
            duration_ms,
        )
        metrics: dict[str, object] = {
            "inference_seconds": perf_counter() - started,
            "gpu_peak_allocated_mib": (
                torch.cuda.max_memory_allocated(0) / 1024**2
            ),
            "segment_count": len(segments),
            "speaker_count": len({s.speaker_id for s in segments}),
            "primary_segment_count": len(primary_segments),
            "weak_recovered_segment_count": len(segments) - len(primary_segments),
            **acoustic_signals,
        }
        return segments, metrics


def serve(model_dir: Path, allowed_root: Path) -> int:
    with redirect_stdout(sys.stderr):
        runtime = NemotronRuntime(model_dir)
    for line in sys.stdin:
        request: Any = None
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ValueError("request must be an object")
            request_id = request.get("id")
            action = request.get("action")
            if not isinstance(request_id, str) or not request_id:
                raise ValueError("missing request id")
            if action == "status":
                result = {
                    "id": request_id,
                    "ok": True,
                    "runtime": runtime.identity,
                }
            elif action == "diarize":
                path = Path(str(request.get("audio_path", "")))
                with redirect_stdout(sys.stderr):
                    segments, metrics = runtime.diarize(path, allowed_root)
                result = {
                    "id": request_id,
                    "ok": True,
                    "runtime": runtime.identity,
                    "metrics": metrics,
                    "segments": [
                        {
                            "speaker_id": s.speaker_id,
                            "start_ms": s.start_ms,
                            "end_ms": s.end_ms,
                        }
                        for s in segments
                    ],
                }
            elif action == "close":
                result = {"id": request_id, "ok": True}
            else:
                raise ValueError(f"unsupported Nemotron action: {action}")
        except Exception as exc:
            result = {
                "id": request.get("id") if isinstance(request, dict) else None,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        sys.stdout.write(json.dumps(result, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        if isinstance(request, dict) and request.get("action") == "close":
            return 0
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--allowed-root", type=Path, required=True)
    args = parser.parse_args()
    return serve(args.model_dir, args.allowed_root)


if __name__ == "__main__":
    raise SystemExit(main())
