from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import threading
from concurrent.futures import Future, ThreadPoolExecutor

import pytest

from funasr_transcriber.audio import AudioInfo
from funasr_transcriber.config import load_config
from funasr_transcriber.errors import TranscriptionError
from funasr_transcriber.schemas import (
    AsrResult,
    RecognizedSentence,
    SpeakerSegment,
    TimedToken,
)
from funasr_transcriber.service import (
    _start_vad_prefetch,
    _shutdown_background_executor,
    build_hot_model_host,
    DaemonService,
    HotModelHost,
    ServiceJobRunner,
    ServiceSocketServer,
    run_normal_branches,
)
import funasr_transcriber.service as service_module
from funasr_transcriber.service_protocol import (
    ServiceBusyError,
    ServiceClient,
    ServicePaths,
    ServiceProtocolError,
    ServiceRequest,
)
from funasr_transcriber.overlap import (
    OverlapPreparation,
    PreparedTrack,
    PreparedWindow,
    SeparatedOverlap,
)


def _result() -> AsrResult:
    return AsrResult(
        text="原始。",
        tokens=(TimedToken("原始。", 0, 500, 0.9),),
        sentences=(
            RecognizedSentence("原始。", 0, 500, 0.9),
        ),
        vad_segments_ms=((0, 500),),
        duration_ms=600,
    )


def test_shutdown_background_executor_waits_for_running_task():
    started = threading.Event()
    release = threading.Event()

    def operation():
        started.set()
        release.wait(timeout=1)

    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(operation)
    assert started.wait(timeout=1)
    threading.Timer(0.05, release.set).start()

    _shutdown_background_executor(executor)

    assert future.done()


def test_start_vad_prefetch_submits_only_for_audio_over_ten_seconds(
    tmp_path: Path,
):
    calls = []

    class Worker:
        def refine_vad(self, path, ranges):
            calls.append((path, ranges))
            return [[100, 900], [1200, 1800]]

    owner = type("Owner", (), {"worker0": Worker()})()
    audio = (tmp_path / "normalized.wav").resolve()
    executor = ThreadPoolExecutor(max_workers=1)
    try:
        assert _start_vad_prefetch(owner, audio, 10_000, executor) is None
        future = _start_vad_prefetch(owner, audio, 20_000, executor)
        assert future is not None
        segments, worker_seconds = future.result(timeout=1)
    finally:
        executor.shutdown(wait=True, cancel_futures=True)

    assert segments == [[100, 900], [1200, 1800]]
    assert worker_seconds >= 0
    assert calls == [(audio, [[0, 20_000]])]


def test_deepseek_provider_override_uses_deepseek_endpoint(tmp_path: Path):
    config = load_config(
        cli_overrides={
            "paths.work_dir": str(tmp_path / "work"),
            "llm.provider": "mimo",
            "llm.base_url": "https://token-plan-cn.xiaomimimo.com/v1",
        }
    )
    runner = ServiceJobRunner.__new__(ServiceJobRunner)
    runner.config = config
    runner._llm_corrector_factory = lambda: None

    corrector = runner._create_llm_corrector(
        ServiceRequest(
            identifier="provider-override",
            action="submit",
            llm_enabled=True,
            llm_provider="deepseek",
        )
    )

    assert corrector.config.provider == "deepseek"
    assert corrector.config.base_url == "https://api.deepseek.com"
    assert corrector.config.api_key_env == "DEEPSEEK_API_KEY"


def test_openai_compatible_provider_requires_explicit_endpoint(tmp_path: Path):
    config = load_config(
        cli_overrides={"paths.work_dir": str(tmp_path / "work")}
    )
    runner = ServiceJobRunner.__new__(ServiceJobRunner)
    runner.config = config
    runner._llm_corrector_factory = lambda: None

    with pytest.raises(TranscriptionError, match="llm_base_url"):
        runner._create_llm_corrector(
            ServiceRequest(
                identifier="openai-compatible-without-endpoint",
                action="submit",
                llm_enabled=True,
                llm_provider="openai_compatible",
            )
        )


def test_owned_pid_getters_name_all_resident_owners():
    runner = ServiceJobRunner.__new__(ServiceJobRunner)
    runner.hot_host = type(
        "Host",
        (),
        {
            "asr_owner": type(
                "Asr",
                (),
                {
                    "pid": 101,
                    "pids": (101, 102),
                    "punc_owner": type("Punc", (), {"pid": 103})(),
                },
            )(),
        },
    )()
    runner._active_overlap_pid = 104

    getters = runner._owned_pid_getters()

    assert set(getters) == {
        "service",
        "speaker",
        "aed_worker_0",
        "aed_worker_1",
        "punc_worker",
        "overlap_worker",
        "nemotron_worker",
    }
    assert getters["aed_worker_0"]() == 101
    assert getters["aed_worker_1"]() == 102
    assert getters["punc_worker"]() == 103
    assert getters["overlap_worker"]() == 104


class FakeAsr:
    def __init__(self, events: list[str]):
        self.events = events

    def start(self):
        self.events.append("asr:start")
        return self

    def status(self):
        return {"modules": {}}

    def warmup(self):
        self.events.append("asr:warmup")
        return {
            "seconds": 0.25,
            "excluded": True,
            "workers": [],
        }

    def cleanup_cuda_cache(self):
        self.events.append("asr:cleanup")
        return {
            "seconds": 0.125,
            "workers": [
                {
                    "worker_index": 0,
                    "reserved_before_mib": 7_104,
                    "reserved_after_mib": 2_468,
                },
                {
                    "worker_index": 1,
                    "reserved_before_mib": 7_104,
                    "reserved_after_mib": 2_468,
                },
            ],
        }

    def close(self):
        self.events.append("asr:close")

    def transcribe(self, path: Path, vad_segments_ms=None):
        self.events.append("asr:transcribe")
        return _result()


class FakeDiarizer:
    def __init__(self, events: list[str]):
        self.events = events

    def start(self):
        self.events.append("speaker:start")
        return self

    def close(self):
        self.events.append("speaker:close")

    def diarize(self, path: Path):
        self.events.append("speaker:diarize")
        return (SpeakerSegment(1, 0, 600),)

    def resource_inventory(self):
        return {"embedding": {}}


def test_hot_model_host_loads_once_and_closes_only_owned_models():
    events: list[str] = []
    host = HotModelHost(
        asr_factory=lambda: FakeAsr(events),
        diarizer_factory=lambda: FakeDiarizer(events),
        gpu_check=lambda: events.append("gpu-check"),
    )

    host.start()
    host.start()
    assert "asr:warmup" not in events
    first_warmup = host.warmup()
    second_warmup = host.warmup()
    host.close()

    assert events[0] == "gpu-check"
    assert events.count("asr:start") == 1
    assert events.count("speaker:start") == 1
    assert events.count("asr:close") == 1
    assert events.count("speaker:close") == 1
    assert events.count("asr:warmup") == 1
    assert first_warmup["performed"] is True
    assert first_warmup["excluded_from_job_timing"] is False
    assert second_warmup == {
        "performed": False,
        "excluded_from_job_timing": False,
        "reason": "already_performed",
    }


@pytest.mark.parametrize(
    ("scheduler", "worker_count", "expected_free_mib"),
    (
        ("weighted_duration", 1, 0),
        ("weighted_duration", 2, 0),
        ("memory_first", 2, 13 * 1024),
    ),
)
def test_gpu_admission_depends_on_scheduler(
    tmp_path: Path,
    monkeypatch,
    scheduler: str,
    worker_count: int,
    expected_free_mib: int,
):
    calls = []
    monkeypatch.setattr(
        service_module,
        "require_gpu_capacity",
        lambda device, **kwargs: calls.append((device, kwargs)),
        raising=False,
    )

    config_path = tmp_path / "config.toml"
    config_path.write_text(
        (
            "[asr]\n"
            f'aed_scheduler = "{scheduler}"\n'
            f"aed_worker_count = {worker_count}\n"
        ),
        encoding="utf-8",
    )
    host = build_hot_model_host(
        load_config(config_path),
        ServicePaths.from_work_dir(tmp_path),
    )
    host._gpu_check()

    assert calls == [
        (
            "cuda:0",
            {
                "minimum_total_mib": 23 * 1024,
                "minimum_free_mib": expected_free_mib,
            },
        )
    ]


@pytest.mark.parametrize(("worker_count", "expected_clients"), ((1, 2), (2, 3)))
def test_weighted_service_builds_selected_aed_lanes_and_one_punc(
    tmp_path: Path,
    monkeypatch,
    worker_count: int,
    expected_clients: int,
):
    import funasr_transcriber.firered_client as client_module
    from funasr_transcriber.firered_parallel import WeightedAedPuncWorkerClient

    clients = []

    class FakeClient:
        def __init__(self, **options):
            self.options = options
            clients.append(self)

    monkeypatch.setattr(client_module, "FireRedWorkerClient", FakeClient)

    config_path = tmp_path / "config.toml"
    config_path.write_text(
        (
            "[asr]\n"
            'aed_scheduler = "weighted_duration"\n'
            f"aed_worker_count = {worker_count}\n"
        ),
        encoding="utf-8",
    )
    owner = build_hot_model_host(
        load_config(config_path),
        ServicePaths.from_work_dir(tmp_path),
    )._asr_factory()

    assert isinstance(owner, WeightedAedPuncWorkerClient)
    assert len(owner.aed_workers) == worker_count
    assert len(clients) == expected_clients
    assert owner.worker0 is clients[0]
    assert owner.punc_owner is clients[-1]
    assert clients[0].options["enable_vad"] is True
    assert clients[0].options["enable_punc"] is False
    assert clients[0].options["punc_only"] is False
    if worker_count == 2:
        assert clients[1].options["enable_vad"] is False
        assert clients[1].options["enable_punc"] is False
        assert clients[1].options["punc_only"] is False
    assert clients[-1].options["enable_vad"] is False
    assert clients[-1].options["enable_punc"] is True
    assert clients[-1].options["punc_only"] is True


@pytest.mark.parametrize("source", ("artifact", "builtin_fallback"))
def test_weighted_service_uses_configured_weight_selection(
    tmp_path: Path,
    monkeypatch,
    source: str,
):
    import funasr_transcriber.firered_client as client_module
    from funasr_transcriber.weighted_aed_calibration import (
        WeightedAedWeights,
        WeightSelection,
    )

    class FakeClient:
        def __init__(self, **options):
            self.options = options

    artifact = tmp_path / "weights.json"
    artifact.write_text("{}", encoding="utf-8")
    selection = WeightSelection(
        weights=WeightedAedWeights(0.3, 0.02),
        source=source,
        artifact_checksum="a" * 64 if source == "artifact" else None,
        warnings=("runtime warning",),
    )
    loaded = []
    monkeypatch.setattr(client_module, "FireRedWorkerClient", FakeClient)
    monkeypatch.setattr(
        service_module,
        "query_gpu",
        lambda device: type(
            "Gpu",
            (),
            {"name": "NVIDIA Test", "driver_version": "580.1"},
        )(),
    )
    monkeypatch.setattr(
        service_module,
        "build_expected_runtime_identity",
        lambda *args, **kwargs: {"device": "cuda:0"},
        raising=False,
    )
    monkeypatch.setattr(
        service_module,
        "load_weight_artifact",
        lambda path, runtime: loaded.append((path, runtime)) or selection,
        raising=False,
    )
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        f'[asr]\naed_weight_artifact = "{artifact}"\n',
        encoding="utf-8",
    )

    owner = build_hot_model_host(
        load_config(config_path),
        ServicePaths.from_work_dir(tmp_path),
    )._asr_factory()

    assert loaded == [(artifact, {"device": "cuda:0"})]
    assert owner.weights == selection.weights
    assert owner.weight_source == source
    assert owner.weight_artifact_checksum == selection.artifact_checksum
    assert owner.weight_warnings == selection.warnings


def test_memory_first_service_retains_parallel_owner(tmp_path: Path, monkeypatch):
    import funasr_transcriber.firered_client as client_module
    from funasr_transcriber.firered_parallel import ParallelFireRedWorkerClient

    class FakeClient:
        def __init__(self, **options):
            self.options = options

    monkeypatch.setattr(client_module, "FireRedWorkerClient", FakeClient)
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        (
            "[asr]\n"
            'aed_scheduler = "memory_first"\n'
            "aed_worker_count = 2\n"
        ),
        encoding="utf-8",
    )

    owner = build_hot_model_host(
        load_config(config_path),
        ServicePaths.from_work_dir(tmp_path),
    )._asr_factory()

    assert type(owner) is ParallelFireRedWorkerClient


class RecordingAsr:
    def __init__(self):
        self.received_segments = None
        self.events: list[str] = []

    def transcribe(self, path: Path, vad_segments_ms=None):
        self.events.append("asr:transcribe")
        self.received_segments = vad_segments_ms
        return _result()


class RecordingDiarizer:
    def __init__(self, events: list[str]):
        self.events = events

    def diarize(self, path: Path):
        self.events.append("speaker:diarize")
        return (SpeakerSegment(1, 0, 600), SpeakerSegment(2, 700, 1200))


def test_normal_job_runs_diarization_before_asr_with_segments(tmp_path: Path):
    asr = RecordingAsr()
    diarizer = RecordingDiarizer(asr.events)

    result = run_normal_branches(
        tmp_path / "normalized.wav",
        asr,
        diarizer,
    )

    assert asr.events == ["speaker:diarize", "asr:transcribe"]
    assert asr.received_segments == [[0, 600], [700, 1200]]
    assert result.asr_result.text == "原始。"
    assert result.speaker_segments == (
        SpeakerSegment(1, 0, 600),
        SpeakerSegment(2, 700, 1200),
    )


def test_normal_job_joins_vad_prefetch_before_asr(tmp_path: Path):
    future: Future = Future()

    class LongDiarizer:
        def diarize(self, path):
            threading.Timer(
                0.05,
                lambda: future.set_result(([[0, 9000], [9100, 12000]], 2.5)),
            ).start()
            return (SpeakerSegment(1, 0, 12000),)

    class PrefetchAwareAsr(RecordingAsr):
        def transcribe(self, path, vad_segments_ms=None):
            assert future.done()
            return super().transcribe(path, vad_segments_ms)

    asr = PrefetchAwareAsr()
    result = run_normal_branches(
        tmp_path / "normalized.wav",
        asr,
        LongDiarizer(),
        vad_prefetch_future=future,
    )

    metrics = result.branch_metrics["vad_prefetch"]
    assert metrics["worker_seconds"] == 2.5
    assert metrics["join_wait_seconds"] > 0
    assert metrics["global_segment_count"] == 2
    assert metrics["used_for_long_segments"] is True


class FailingDiarizer:
    def diarize(self, path: Path):
        raise TranscriptionError("diarization failed")


def test_diarization_failure_skips_asr(tmp_path: Path):
    asr = RecordingAsr()

    with pytest.raises(TranscriptionError, match="diarization failed"):
        run_normal_branches(tmp_path / "normalized.wav", asr, FailingDiarizer())

    assert asr.events == []


def _request(identifier: str) -> ServiceRequest:
    return ServiceRequest(identifier=identifier, action="submit")


def _socket_request(tmp_path: Path, identifier: str) -> ServiceRequest:
    return ServiceRequest(
        identifier=identifier,
        action="submit",
        input_audio=(tmp_path / f"{identifier}.wav").resolve(),
        output_dir=(tmp_path / identifier).resolve(),
        config_fingerprint="test-fingerprint",
    )


def test_daemon_processes_submissions_in_fifo_order():
    completed: list[str] = []
    daemon = DaemonService(
        queue_limit=2,
        run_job=lambda request: completed.append(request.identifier)
        or {"output_dir": request.identifier},
    )
    daemon.start()
    try:
        first = daemon.submit(_request("first"))
        second = daemon.submit(_request("second"))

        assert first.result(timeout=1) == {"output_dir": "first"}
        assert second.result(timeout=1) == {"output_dir": "second"}
        assert completed == ["first", "second"]
    finally:
        daemon.request_stop()
        assert daemon.wait_stopped(timeout=1)


def test_stop_drains_accepted_jobs_and_rejects_new_submissions():
    release = threading.Event()
    started = threading.Event()

    def run_job(request):
        started.set()
        release.wait(timeout=1)
        return {"output_dir": request.identifier}

    daemon = DaemonService(queue_limit=2, run_job=run_job)
    daemon.start()
    accepted = daemon.submit(_request("accepted"))
    assert started.wait(timeout=1)
    daemon.request_stop()

    with pytest.raises(ServiceBusyError, match="draining"):
        daemon.submit(_request("new"))

    release.set()
    assert accepted.result(timeout=1) == {"output_dir": "accepted"}
    assert daemon.wait_stopped(timeout=1)


def test_socket_server_serves_health_submission_and_graceful_stop(
    tmp_path: Path,
):
    paths = ServicePaths.from_work_dir(tmp_path)
    daemon = DaemonService(
        queue_limit=1,
        run_job=lambda request: {"output_dir": request.identifier},
    )
    server = ServiceSocketServer(
        paths,
        daemon,
        config_fingerprint="test-fingerprint",
    )
    server.start()
    client = ServiceClient(paths, timeout_seconds=1)
    try:
        assert client.health("health")["status"] == "ready"
        result = client.submit_and_wait(
            ServiceRequest(
                identifier="job",
                action="submit",
                input_audio=tmp_path / "input.wav",
                output_dir=tmp_path / "output",
                config_fingerprint="test-fingerprint",
            )
        )
        assert result["result"] == {"output_dir": "job"}
        assert client.stop_and_wait("stop")["status"] == "draining"
        assert daemon.wait_stopped(timeout=1)
    finally:
        server.close()


def test_socket_submit_acknowledges_before_blocking_job(tmp_path: Path):
    started = threading.Event()
    release = threading.Event()

    def run_job(request):
        started.set()
        assert release.wait(timeout=1)
        return {"output_dir": request.identifier}

    paths = ServicePaths.from_work_dir(tmp_path)
    daemon = DaemonService(queue_limit=2, run_job=run_job)
    server = ServiceSocketServer(
        paths,
        daemon,
        config_fingerprint="test-fingerprint",
    )
    server.start()
    client = ServiceClient(paths, timeout_seconds=1)
    try:
        accepted = client.submit(_socket_request(tmp_path, "job"))

        assert accepted == {
            "id": "job",
            "ok": True,
            "terminal": False,
            "status": "accepted",
            "job_id": "job",
            "queue_depth": 1,
        }
        assert started.wait(timeout=1)
        assert not release.is_set()

        release.set()
        assert client.wait("job", "wait-job")["result"] == {
            "output_dir": "job"
        }
    finally:
        release.set()
        server.close()


def test_socket_wait_is_not_limited_by_startup_timeout(tmp_path: Path):
    started = threading.Event()
    release = threading.Event()
    timer = None

    def run_job(request):
        started.set()
        assert release.wait(timeout=1)
        return {"output_dir": request.identifier}

    paths = ServicePaths.from_work_dir(tmp_path)
    daemon = DaemonService(queue_limit=1, run_job=run_job)
    server = ServiceSocketServer(
        paths,
        daemon,
        config_fingerprint="test-fingerprint",
    )
    server.start()
    client = ServiceClient(paths, timeout_seconds=0.05)
    try:
        accepted = client.submit(_socket_request(tmp_path, "long-job"))
        assert accepted["job_id"] == "long-job"
        assert started.wait(timeout=1)
        timer = threading.Timer(0.15, release.set)
        timer.start()

        response = client.wait("long-job", "wait-long-job")

        assert response["result"] == {"output_dir": "long-job"}
    finally:
        release.set()
        if timer is not None:
            timer.cancel()
            timer.join(timeout=1)
        server.close()


def test_socket_accepts_full_fifo_batch_before_waiting(tmp_path: Path):
    started = threading.Event()
    release = threading.Event()
    completed: list[str] = []

    def run_job(request):
        completed.append(request.identifier)
        if request.identifier == "first":
            started.set()
            assert release.wait(timeout=1)
        return {"output_dir": request.identifier}

    paths = ServicePaths.from_work_dir(tmp_path)
    daemon = DaemonService(queue_limit=3, run_job=run_job)
    server = ServiceSocketServer(
        paths,
        daemon,
        config_fingerprint="test-fingerprint",
    )
    server.start()
    client = ServiceClient(paths, timeout_seconds=1)
    try:
        first = _socket_request(tmp_path, "first")
        assert client.submit(first)["job_id"] == "first"
        assert started.wait(timeout=1)
        assert client.submit(_socket_request(tmp_path, "second"))["job_id"] == "second"
        assert client.submit(_socket_request(tmp_path, "third"))["job_id"] == "third"
        assert client.submit(first)["job_id"] == "first"
        assert completed == ["first"]

        release.set()

        assert client.wait("first", "wait-first")["result"] == {
            "output_dir": "first"
        }
        assert client.wait("second", "wait-second")["result"] == {
            "output_dir": "second"
        }
        assert client.wait("third", "wait-third")["result"] == {
            "output_dir": "third"
        }
        assert completed == ["first", "second", "third"]
        with pytest.raises(ServiceProtocolError, match="unknown service job"):
            client.wait("missing", "wait-missing")
    finally:
        release.set()
        server.close()


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="abstract Unix sockets are a Linux transport fallback",
)
def test_socket_server_serves_health_from_a_long_work_directory(tmp_path: Path):
    paths = ServicePaths.from_work_dir(tmp_path / ("x" * 100))
    assert len(os.fsencode(str(paths.socket))) > 108
    daemon = DaemonService(queue_limit=1, run_job=lambda request: {})
    server = ServiceSocketServer(
        paths,
        daemon,
        config_fingerprint="test-fingerprint",
    )
    try:
        server.start()
        assert ServiceClient(paths, timeout_seconds=1).health("health")[
            "status"
        ] == "ready"
    finally:
        server.close()


def test_service_job_runner_exports_normal_job_from_hot_owners(
    tmp_path: Path,
):
    source = tmp_path / "input.wav"
    source.write_bytes(b"audio")
    config = load_config(
        cli_overrides={"paths.work_dir": str(tmp_path / "work")},
    )

    class HotHost:
        started = True
        asr_owner = FakeAsr([])
        speaker_owner = FakeDiarizer([])

    def normalize(source_path, destination, max_seconds):
        destination.write_bytes(b"normalized")
        return AudioInfo(
            path=Path(destination),
            duration_ms=600,
            sample_rate=16000,
            channels=1,
            codec="pcm_s16le",
        )

    runner = ServiceJobRunner(
        config,
        hot_host=HotHost(),
        probe=lambda path, max_seconds: AudioInfo(
            path=Path(path),
            duration_ms=600,
            sample_rate=16000,
            channels=1,
            codec="wav",
        ),
        normalize=normalize,
    )
    request = ServiceRequest(
        identifier="normal",
        action="submit",
        input_audio=source,
        output_dir=tmp_path / "output",
        config_fingerprint="test-fingerprint",
    )

    result = runner.run(request)

    output_dir = Path(result["output_dir"])
    assert output_dir == tmp_path / "output"
    assert (output_dir / "transcript.txt").read_text(encoding="utf-8")
    assert (output_dir / "diagnostics.json").is_file()
    assert not (tmp_path / "work" / "job-normal").exists()


def test_service_first_job_times_warmup_and_every_job_times_cleanup(
    tmp_path: Path,
):
    source = tmp_path / "input.wav"
    source.write_bytes(b"audio")
    config = load_config(
        cli_overrides={"paths.work_dir": str(tmp_path / "work")},
    )
    events: list[str] = []
    host = HotModelHost(
        asr_factory=lambda: FakeAsr(events),
        diarizer_factory=lambda: FakeDiarizer(events),
        gpu_check=lambda: events.append("gpu-check"),
    )

    def normalize(source_path, destination, max_seconds):
        destination.write_bytes(b"normalized")

    runner = ServiceJobRunner(
        config,
        hot_host=host,
        probe=lambda path, max_seconds: AudioInfo(
            Path(path), 600, 16000, 1, "wav"
        ),
        normalize=normalize,
        gpu_sampler=None,
    )

    try:
        for identifier in ("first", "second"):
            runner.run(
                ServiceRequest(
                    identifier=identifier,
                    action="submit",
                    input_audio=source,
                    output_dir=tmp_path / identifier,
                    config_fingerprint="test-fingerprint",
                )
            )
    finally:
        host.close()

    first = json.loads(
        (tmp_path / "first" / "diagnostics.json").read_text(encoding="utf-8")
    )
    second = json.loads(
        (tmp_path / "second" / "diagnostics.json").read_text(encoding="utf-8")
    )
    assert events.count("asr:warmup") == 1
    assert events.count("asr:cleanup") == 2
    assert events.index("asr:warmup") < events.index("speaker:diarize")
    assert first["runtime"]["warmup"]["performed"] is True
    assert first["runtime"]["warmup"]["excluded_from_job_timing"] is False
    assert second["runtime"]["warmup"] == {
        "performed": False,
        "excluded_from_job_timing": False,
        "reason": "already_performed",
    }
    for payload in (first, second):
        cleanup = payload["runtime"]["cache_cleanup"]
        assert cleanup["workers"][0]["reserved_after_mib"] == 2_468
        assert payload["stage_seconds"]["cache_cleanup"] >= 0
        assert payload["stage_seconds"]["output"] >= 0
        assert payload["stage_seconds"]["end_to_end_after_load"] >= payload[
            "stage_seconds"
        ]["cache_cleanup"] + payload["stage_seconds"]["output"]
        assert payload["stage_seconds"]["end_to_end_after_warmup"] == payload[
            "stage_seconds"
        ]["end_to_end_after_load"]
    assert first["stage_seconds"]["warmup"] >= 0
    assert "warmup" not in second["stage_seconds"]


def test_service_attempts_aed_cache_cleanup_when_job_fails(tmp_path: Path):
    source = tmp_path / "input.wav"
    source.write_bytes(b"audio")
    events: list[str] = []
    asr = FakeAsr(events)

    class Host:
        started = True
        asr_owner = asr
        speaker_owner = FailingDiarizer()

        def warmup(self):
            return {
                "performed": False,
                "excluded_from_job_timing": False,
                "reason": "already_performed",
            }

    runner = ServiceJobRunner(
        load_config(
            cli_overrides={"paths.work_dir": str(tmp_path / "work")},
        ),
        hot_host=Host(),
        probe=lambda path, max_seconds: AudioInfo(
            Path(path), 600, 16000, 1, "wav"
        ),
        normalize=lambda source_path, destination, max_seconds: (
            destination.write_bytes(b"normalized")
        ),
        gpu_sampler=None,
    )

    with pytest.raises(TranscriptionError, match="diarization failed"):
        runner.run(
            ServiceRequest(
                identifier="failed",
                action="submit",
                input_audio=source,
                output_dir=tmp_path / "failed",
                config_fingerprint="test-fingerprint",
            )
        )

    assert events.count("asr:cleanup") == 1


def test_service_fails_successful_job_when_aed_cache_cleanup_fails(
    tmp_path: Path,
):
    source = tmp_path / "input.wav"
    source.write_bytes(b"audio")
    events: list[str] = []

    class CleanupFailAsr(FakeAsr):
        def cleanup_cuda_cache(self):
            events.append("asr:cleanup")
            raise RuntimeError("cleanup failed")

    host = HotModelHost(
        asr_factory=lambda: CleanupFailAsr(events),
        diarizer_factory=lambda: FakeDiarizer(events),
        gpu_check=lambda: None,
    )
    runner = ServiceJobRunner(
        load_config(
            cli_overrides={"paths.work_dir": str(tmp_path / "work")},
        ),
        hot_host=host,
        probe=lambda path, max_seconds: AudioInfo(
            Path(path), 600, 16000, 1, "wav"
        ),
        normalize=lambda source_path, destination, max_seconds: (
            destination.write_bytes(b"normalized")
        ),
        gpu_sampler=None,
    )

    try:
        with pytest.raises(RuntimeError, match="cleanup failed"):
            runner.run(
                ServiceRequest(
                    identifier="cleanup-failed",
                    action="submit",
                    input_audio=source,
                    output_dir=tmp_path / "output",
                    config_fingerprint="test-fingerprint",
                )
            )
    finally:
        host.close()

    assert events.count("asr:cleanup") == 1
    assert not (tmp_path / "output").exists()


def test_daemon_module_loads_config_and_delegates_to_runner(
    monkeypatch,
    tmp_path: Path,
):
    config = load_config(
        cli_overrides={"paths.work_dir": str(tmp_path / "work")},
    )
    received = []
    monkeypatch.setattr(service_module, "load_config", lambda path: config)
    monkeypatch.setattr(
        service_module,
        "run_daemon",
        lambda received_config: received.append(received_config),
    )

    assert service_module.main(["--config", str(tmp_path / "config.toml")]) == 0
    assert received == [config]


def test_overlap_job_evicts_hot_owners_before_temporary_models(
    tmp_path: Path,
):
    source = tmp_path / "input.wav"
    source.write_bytes(b"audio")
    track_one = tmp_path / "track-one.wav"
    track_two = tmp_path / "track-two.wav"
    track_one.write_bytes(b"one")
    track_two.write_bytes(b"two")
    config = load_config(
        cli_overrides={"paths.work_dir": str(tmp_path / "work")},
    )
    events: list[str] = []

    class ResidentAsr:
        def transcribe(self, path, vad_segments_ms=None):
            return _result()

        def cleanup_cuda_cache(self):
            events.append("hot:cleanup")
            return {"seconds": 0.0, "workers": []}

    class ResidentSpeaker:
        def diarize(self, path):
            return (SpeakerSegment(1, 0, 600),)

        def speaker_centroids(self, path, segments):
            events.append("hot:centroids")
            return {1: object(), 2: object()}

    class HotHost:
        def __init__(self):
            self.started = True
            self.asr_owner = ResidentAsr()
            self.speaker_owner = ResidentSpeaker()

        def close(self):
            events.append("hot:close")
            self.started = False
            self.asr_owner = None
            self.speaker_owner = None

        def start(self):
            events.append("hot:start")
            self.started = True
            self.asr_owner = ResidentAsr()
            self.speaker_owner = ResidentSpeaker()
            return self

    class Preparer:
        def detect_and_separate(self, path):
            events.append("overlap:detect")
            return SeparatedOverlap(({},), ())

        def match_tracks(self, separated, centroids, diarizer):
            events.append("overlap:match")
            return OverlapPreparation(
                (
                    PreparedWindow(
                        "w1",
                        0,
                        600,
                        (
                            PreparedTrack(track_one, 1, 0.9, 0.2, 0.1),
                            PreparedTrack(track_two, 2, 0.9, 0.2, 0.1),
                        ),
                    ),
                ),
                (),
            )

    class TemporarySpeaker:
        def __init__(self):
            events.append("temporary:speaker")

        def close(self):
            events.append("temporary:speaker-close")

    class TemporaryAsr:
        def __init__(self):
            events.append("temporary:asr")

        def transcribe(self, path, vad_segments_ms=None):
            text = "甲。" if Path(path) == track_one else "乙。"
            return AsrResult(
                text,
                (TimedToken(text, 0, 500, 0.9),),
                sentences=(
                    RecognizedSentence(text, 0, 500, 0.9),
                ),
                vad_segments_ms=((0, 500),),
                duration_ms=600,
            )

        def close(self):
            events.append("temporary:asr-close")

    def normalize(source_path, destination, max_seconds):
        destination.write_bytes(b"normalized")

    runner = ServiceJobRunner(
        config,
        hot_host=HotHost(),
        probe=lambda path, max_seconds: AudioInfo(
            Path(path), 600, 16000, 1, "wav"
        ),
        normalize=normalize,
        overlap_factory=lambda job_dir: Preparer(),
        temporary_diarizer_factory=TemporarySpeaker,
        temporary_asr_factory=lambda job_dir: TemporaryAsr(),
        gpu_sampler=None,
    )

    runner.run(
        ServiceRequest(
            identifier="overlap",
            action="submit",
            input_audio=source,
            output_dir=tmp_path / "output",
            config_fingerprint="test-fingerprint",
            overlap_enabled=True,
        )
    )

    assert events.index("hot:close") < events.index("overlap:detect")
    assert events.index("overlap:detect") < events.index("temporary:speaker")
    assert events.index("temporary:speaker-close") < events.index("temporary:asr")
    assert events.index("hot:start") < events.index("hot:cleanup")
    assert events[-1] == "hot:cleanup"


def _profiled_runner(tmp_path: Path, sampler_factory):
    source = tmp_path / "input.wav"
    source.write_bytes(b"audio")
    config = load_config(
        cli_overrides={"paths.work_dir": str(tmp_path / "work")},
    )

    class HotHost:
        started = True
        asr_owner = FakeAsr([])
        speaker_owner = FakeDiarizer([])
        inventories = {"firered": {"modules": {}}, "speaker": {"embedding": {}}}

    def normalize(source_path, destination, max_seconds):
        destination.write_bytes(b"normalized")

    return (
        ServiceJobRunner(
            config,
            hot_host=HotHost(),
            probe=lambda path, max_seconds: AudioInfo(
                Path(path), 600, 16000, 1, "wav"
            ),
            normalize=normalize,
            sampler_factory=sampler_factory,
        ),
        source,
    )


def test_disabled_profile_does_not_create_sampler(tmp_path: Path):
    created = []
    runner, source = _profiled_runner(
        tmp_path,
        sampler_factory=lambda *args, **kwargs: created.append((args, kwargs)),
    )

    runner.run(
        ServiceRequest(
            identifier="normal",
            action="submit",
            input_audio=source,
            output_dir=tmp_path / "output",
            config_fingerprint="test-fingerprint",
            profile_resources=False,
        )
    )

    payload = __import__("json").loads(
        (tmp_path / "output" / "diagnostics.json").read_text(encoding="utf-8")
    )
    assert created == []
    assert payload["resource_profile"] == {"enabled": False}


def test_enabled_profile_records_owned_pids_and_branch_metrics(tmp_path: Path):
    class FakeSampler:
        def start(self):
            return None

        def stop(self):
            return {
                "sampling_interval_ms": 200,
                "sample_count": 2,
                "process_peak_mib": {
                    "service": 514,
                    "aed_worker_0": 9256,
                    "punc_worker": 500,
                },
                "cpu_rss_peak_kib": {"service": 1000},
                "pid_observed": {
                    "service": True,
                    "aed_worker_0": True,
                    "punc_worker": True,
                },
            }

    runner, source = _profiled_runner(
        tmp_path,
        sampler_factory=lambda *args, **kwargs: FakeSampler(),
    )

    runner.run(
        ServiceRequest(
            identifier="profiled",
            action="submit",
            input_audio=source,
            output_dir=tmp_path / "output",
            config_fingerprint="test-fingerprint",
            profile_resources=True,
        )
    )

    payload = __import__("json").loads(
        (tmp_path / "output" / "diagnostics.json").read_text(encoding="utf-8")
    )
    profile = payload["resource_profile"]
    assert profile["enabled"] is True
    assert profile["process_peak_mib"] == {
        "service": 514,
        "aed_worker_0": 9256,
        "punc_worker": 500,
    }
    assert profile["branches"]["asr"]["seconds"] >= 0
    assert profile["branches"]["diarization"]["seconds"] >= 0
    assert "other_processes" not in profile


def test_deep_profile_includes_aed_memory_trace(tmp_path: Path):
    created: dict[str, object] = {}

    class DeepAsr(FakeAsr):
        def __init__(self):
            super().__init__([])
            self.last_response = {
                "metrics": {
                    "parallel": {
                        "aed_started_at_monotonic": 10.0,
                        "aed_ended_at_monotonic": 20.0,
                    }
                }
            }

    class TraceSampler:
        def start(self):
            return None

        def stop(self):
            return {"sample_count": 1, "pid_observed": {}}

        def trace_stage(self, started, ended, **kwargs):
            assert (started, ended) == (10.0, 20.0)
            assert kwargs["effective_budget_mib"] is None
            return {"sample_count": 1, "samples": [], "summary": {}}

    runner, source = _profiled_runner(
        tmp_path,
        sampler_factory=lambda *args, **kwargs: (
            created.update(kwargs) or TraceSampler()
        ),
    )
    runner.hot_host.asr_owner = DeepAsr()

    runner.run(
        ServiceRequest(
            identifier="deep-profiled",
            action="submit",
            input_audio=source,
            output_dir=tmp_path / "output",
            config_fingerprint="test-fingerprint",
            diagnostics_level="deep",
        )
    )

    payload = __import__("json").loads(
        (tmp_path / "output" / "diagnostics.json").read_text(encoding="utf-8")
    )
    assert created["trace_enabled"] is True
    assert payload["resource_profile"]["aed_memory_trace"]["sample_count"] == 1


def test_service_job_with_nemotron_reassembly_and_llm(tmp_path: Path):
    from funasr_transcriber.schemas import SpeakerSegment, AlignmentConfidence, Turn, Transcript
    from funasr_transcriber.llm_corrector import LLMCorrectionResult, CorrectionAudit

    source = tmp_path / "input.wav"
    source.write_bytes(b"audio")
    config = load_config(
        cli_overrides={"paths.work_dir": str(tmp_path / "work")},
    )

    class HotHost:
        started = True
        asr_owner = FakeAsr([])
        speaker_owner = FakeDiarizer([])

    class FakeNemotronClient:
        pid = 205
        def __enter__(self):
            return self
        def __exit__(self, exc_type, exc_val, exc_tb):
            pass
        def diarize(self, normalized_path):
            return (
                SpeakerSegment(speaker_id=1, start_ms=0, end_ms=300),
                SpeakerSegment(speaker_id=2, start_ms=300, end_ms=600),
            )

    class FakeCorrector:
        def correct(self, transcript, diagnostics=None):
            # simulate correcting turn text
            new_turns = []
            for t in transcript.turns:
                new_turns.append(
                    Turn(
                        index=t.index,
                        speaker_id=t.speaker_id,
                        start_ms=t.start_ms,
                        end_ms=t.end_ms,
                        text=t.text.replace("你好", "您好"),
                        source="llm_corrected",
                        confidence=t.confidence,
                        overlap=t.overlap,
                    )
                )
            new_transcript = Transcript(
                language=transcript.language,
                speaker_count=transcript.speaker_count,
                turns=tuple(new_turns),
                warnings=transcript.warnings,
            )
            audit = CorrectionAudit(
                turn_index=1,
                original="你好",
                corrected="您好",
                reason="polite form",
                similarity=0.8,
                passed=True,
                original_pinyin="ni hao",
                candidate_pinyin="nin hao",
                rejection_reason=None,
            )
            res = LLMCorrectionResult(
                transcript=new_transcript,
                patches_applied=(audit,),
                patches_rejected=(),
                entities_discovered=("您好",),
                model="fake-deepseek",
                duration_seconds=0.05,
                warnings=(),
            )
            if diagnostics is not None:
                diagnostics.runtime["llm_correction"] = res.to_dict()
            return res

    def normalize(source_path, destination, max_seconds):
        destination.write_bytes(b"normalized")
        return AudioInfo(
            path=Path(destination),
            duration_ms=600,
            sample_rate=16000,
            channels=1,
            codec="pcm_s16le",
        )

    runner = ServiceJobRunner(
        config,
        hot_host=HotHost(),
        probe=lambda path, max_seconds: AudioInfo(
            path=Path(path),
            duration_ms=600,
            sample_rate=16000,
            channels=1,
            codec="wav",
        ),
        normalize=normalize,
        nemotron_factory=lambda: FakeNemotronClient(),
        llm_corrector_factory=lambda: FakeCorrector(),
    )

    request = ServiceRequest(
        identifier="post-proc-job",
        action="submit",
        input_audio=source,
        output_dir=tmp_path / "output",
        config_fingerprint="test-fingerprint",
        nemotron_reassembly=True,
        llm_enabled=True,
    )

    result = runner.run(request)
    output_dir = Path(result["output_dir"])
    assert output_dir == tmp_path / "output"

    diag_path = output_dir / "diagnostics.json"
    assert diag_path.is_file()
    payload = __import__("json").loads(diag_path.read_text(encoding="utf-8"))

    # Verify nemotron reassembly diagnostics
    assert "nemotron_reassembly" in payload["stage_seconds"]
    assert payload["runtime"]["nemotron_reassembly"]["enabled"] is True

    # Verify llm correction diagnostics
    assert "llm_correction" in payload["stage_seconds"]
    assert payload["runtime"]["llm_correction"]["model"] == "fake-deepseek"
    assert payload["runtime"]["llm_correction"]["patches_applied_count"] == 1


def test_run_normal_branches_passes_channel_scorer_and_extracts_nemotron_signals(
    tmp_path: Path,
):
    events: list[str] = []
    vad_future: Future = Future()
    vad_future.set_result(([[0, 1200]], 0.1))
    nem_future: Future = Future()
    nem_future.set_result((
        (SpeakerSegment(1, 0, 550), SpeakerSegment(2, 600, 1150)),
        0.25,
        {
            "noisy_intervals_ms": [[500, 650]],
            "channel_flip_timestamps_ms": [580],
        },
    ))

    class ScorerSpeaker:
        def diarize(self, path, speaker_count=None):
            events.append("speaker:diarize")
            return (SpeakerSegment(1, 0, 1200),)

        def make_channel_embedding_scorer(self, path, base_segments):
            events.append("speaker:make_channel_scorer")
            return lambda ch, intervals: {1: 0.9}

    class OrderingAsr(RecordingAsr):
        def transcribe(self, path, vad_segments_ms=None):
            events.append("asr:transcribe")
            return super().transcribe(path, vad_segments_ms)

    result = run_normal_branches(
        tmp_path / "normalized.wav",
        OrderingAsr(),
        ScorerSpeaker(),
        nemotron_future=nem_future,
        vad_prefetch_future=vad_future,
        tracklet_reassembly=True,
    )

    assert events == [
        "speaker:diarize",
        "speaker:make_channel_scorer",
        "asr:transcribe",
    ]
    assert result.noisy_intervals_ms == ((500, 650),)
    assert result.channel_flip_timestamps_ms == (580,)
    assert result.nemotron_worker_seconds == 0.25
    assert len(result.nemotron_segments) == 2
    assert result.refine_stats is not None
    assert "vad_prefetch" in result.branch_metrics


def test_job_runner_runs_v6_tracklet_pipeline_shares_embedder_and_exports_scd_and_deep(
    tmp_path: Path,
):
    from funasr_transcriber.config import LLMConfig
    from funasr_transcriber.llm_corrector import LLMCorrectionResult

    source = tmp_path / "input.wav"
    source.write_bytes(b"audio")
    config = load_config(
        cli_overrides={"paths.work_dir": str(tmp_path / "work")},
    )
    events: list[str] = []
    shared_embedder_sentinel = lambda s, e: None
    received_embedders: list[object] = []

    class TrackletSpeaker:
        def _load_audio(self, path):
            events.append("speaker:load_audio")
            return [0.0] * 16000

        def diarize(self, path, speaker_count=None):
            events.append("speaker:diarize")
            return (SpeakerSegment(1, 0, 4000), SpeakerSegment(2, 4000, 5000))

        def make_channel_embedding_scorer(self, path, base_segments):
            events.append("speaker:make_channel_scorer")
            return lambda ch, intervals: {1: 0.1, 2: 0.9}

        def make_span_embedding_extractor(self, path, wav=None):
            events.append("speaker:make_span_embed")
            assert wav is not None
            return shared_embedder_sentinel

        def make_clause_speaker_scorer(
            self, path, segments, wav=None, span_embedding_extractor=None
        ):
            events.append("speaker:make_clause_scorer")
            assert wav is not None
            received_embedders.append(("clause", span_embedding_extractor))
            return lambda s, e: (1 if e <= 1600 else 2, 0.8)

        def make_pair_change_scorer(
            self, path, wav=None, span_embedding_extractor=None
        ):
            events.append("speaker:make_pair_scorer")
            assert wav is not None
            received_embedders.append(("pair", span_embedding_extractor))
            return lambda s1, e1, s2, e2: 0.7

        def make_span_pitch_extractor(self, path, wav=None):
            events.append("speaker:make_span_pitch")
            assert wav is not None
            return lambda s, e: 180.0 if e <= 1600 else 120.0

    class TrackletAsr(FakeAsr):
        def __init__(self):
            super().__init__(events)
            self.last_response = {
                "metrics": {
                    "scheduler": {"algorithm": "weighted_duration", "batches": []},
                    "parallel": {
                        "aed_started_at_monotonic": 1.0,
                        "aed_ended_at_monotonic": 2.0,
                    },
                }
            }

        def transcribe(self, path, vad_segments_ms=None):
            events.append("asr:transcribe")
            return AsrResult(
                text="你好再见。",
                tokens=(
                    TimedToken("你好", 0, 1500, 0.9),
                    TimedToken("再见。", 2000, 4500, 0.9),
                ),
                sentences=(RecognizedSentence("你好再见。", 0, 4500, 0.9),),
                vad_segments_ms=((0, 4500),),
                duration_ms=5000,
            )

    class HotHost:
        started = True
        asr_owner = TrackletAsr()
        speaker_owner = TrackletSpeaker()
        inventories = {"firered": {"modules": {}}, "speaker": {"embedding": {}}}

    class FakeNemotron:
        pid = 321

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def diarize_with_resource_metrics(self, path):
            return (
                (SpeakerSegment(1, 0, 1800), SpeakerSegment(2, 2000, 4900)),
                {
                    "device": "cuda:0",
                    "noisy_intervals_ms": [[1500, 2100]],
                    "channel_flip_timestamps_ms": [1750],
                },
            )

    class FakeCorrector:
        def correct(self, transcript, diagnostics=None):
            events.append("llm:correct")
            return LLMCorrectionResult(
                transcript=transcript,
                patches_applied=(),
                patches_rejected=(),
                entities_discovered=(),
                model="deepseek-v4.1-flash",
                duration_seconds=0.01,
                warnings=(),
                provider="deepseek",
            )

    class DeepSampler:
        def start(self):
            events.append("sampler:start")

        def stop(self):
            events.append("sampler:stop")
            return {"sample_count": 2, "pid_observed": {"service": True}}

        def trace_stage(self, started, ended, **kwargs):
            assert (started, ended) == (1.0, 2.0)
            return {"sample_count": 2, "samples": [], "summary": {}}

    def normalize(src, dst, max_seconds):
        dst.write_bytes(b"normalized")
        return AudioInfo(Path(dst), 5000, 16_000, 1, "pcm_s16le")

    output = tmp_path / "output"
    runner = ServiceJobRunner(
        config,
        hot_host=HotHost(),
        probe=lambda path, max_seconds: AudioInfo(
            Path(path), 5000, 16_000, 1, "pcm_s16le"
        ),
        normalize=normalize,
        nemotron_factory=lambda: FakeNemotron(),
        llm_corrector_factory=lambda: FakeCorrector(),
        sampler_factory=lambda *args, **kwargs: DeepSampler(),
    )

    runner.run(
        ServiceRequest(
            identifier="job-v6-tracklet",
            action="submit",
            input_audio=source.resolve(),
            output_dir=output.resolve(),
            config_fingerprint="fingerprint",
            nemotron_reassembly=True,
            llm_enabled=True,
            diagnostics_level="deep",
        )
    )

    assert events.index("speaker:make_channel_scorer") < events.index("asr:transcribe")
    assert events.index("asr:transcribe") < events.index("speaker:make_clause_scorer")
    assert events.index("speaker:make_span_pitch") < events.index("asr:cleanup")
    assert events.index("asr:cleanup") < events.index("sampler:stop")
    assert events.index("sampler:stop") < events.index("llm:correct")
    assert received_embedders == [
        ("clause", shared_embedder_sentinel),
        ("pair", shared_embedder_sentinel),
    ]

    assert (output / "diagnostics" / "scd_only.txt").is_file()
    assert (output / "diagnostics" / "scd_only.json").is_file()
    assert (output / "diagnostics" / "scheduler.json").is_file()
    assert (output / "diagnostics" / "batch-events.jsonl").is_file()
    scd_json = json.loads(
        (output / "diagnostics" / "scd_only.json").read_text(encoding="utf-8")
    )
    assert "formatted_txt" not in scd_json
    assert scd_json["clause_count"] >= 1
    assert not (output / "scd_only.txt").exists()

    diag = json.loads((output / "diagnostics.json").read_text(encoding="utf-8"))
    assert "tracklet_alignment" in diag["stage_seconds"]
    assert diag["resource_profile"]["aed_memory_trace"]["sample_count"] == 2
    nem_meta = diag["runtime"]["nemotron_reassembly"]
    assert nem_meta["tracklet_reassembly"] is True
    assert nem_meta["scd_clauses"] >= 1
    assert nem_meta["scd_turns"] >= 1


def test_job_runner_supports_tracklet_reassembly_false_legacy_fallback(
    tmp_path: Path,
):
    source = tmp_path / "input.wav"
    source.write_bytes(b"audio")
    config = load_config(
        cli_overrides={"paths.work_dir": str(tmp_path / "work")},
    )
    events: list[str] = []

    class LegacySpeaker(FakeDiarizer):
        def diarize(self, path, speaker_count=None):
            events.append("speaker:diarize")
            return (SpeakerSegment(1, 0, 4000), SpeakerSegment(2, 4000, 5000))

        def make_channel_embedding_scorer(self, *args, **kwargs):
            raise AssertionError("channel scorer must not run when disabled")

        def make_clause_speaker_scorer(self, *args, **kwargs):
            raise AssertionError("tracklet scorers must not run when disabled")

    class LegacyAsr(FakeAsr):
        def transcribe(self, path, vad_segments_ms=None):
            events.append("asr:transcribe")
            return AsrResult(
                text="你好再见。",
                tokens=(
                    TimedToken("你好", 0, 1500, 0.9),
                    TimedToken("再见。", 2000, 4500, 0.9),
                ),
                sentences=(RecognizedSentence("你好再见。", 0, 4500, 0.9),),
                vad_segments_ms=((0, 4500),),
                duration_ms=5000,
            )

    class HotHost:
        started = True
        asr_owner = LegacyAsr(events)
        speaker_owner = LegacySpeaker(events)

    class FakeNemotron:
        pid = None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def diarize_with_resource_metrics(self, path):
            return (
                (SpeakerSegment(1, 0, 1800), SpeakerSegment(2, 2000, 4900)),
                {"device": "cuda:0"},
            )

    def normalize(src, dst, max_seconds):
        dst.write_bytes(b"normalized")
        return AudioInfo(Path(dst), 5000, 16_000, 1, "pcm_s16le")

    output = tmp_path / "output"
    runner = ServiceJobRunner(
        config,
        hot_host=HotHost(),
        probe=lambda path, max_seconds: AudioInfo(
            Path(path), 5000, 16_000, 1, "pcm_s16le"
        ),
        normalize=normalize,
        nemotron_factory=lambda: FakeNemotron(),
    )

    runner.run(
        ServiceRequest(
            identifier="job-legacy-fallback",
            action="submit",
            input_audio=source.resolve(),
            output_dir=output.resolve(),
            config_fingerprint="fingerprint",
            nemotron_reassembly=True,
            tracklet_reassembly=False,
            diagnostics_level="basic",
        )
    )

    assert not (output / "diagnostics" / "scd_only.txt").exists()
    diag = json.loads((output / "diagnostics.json").read_text(encoding="utf-8"))
    assert "tracklet_alignment" not in diag["stage_seconds"]
    assert diag["runtime"]["nemotron_reassembly"]["tracklet_reassembly"] is False


def test_job_runner_omits_scd_diagnostics_when_diagnostics_level_off(
    tmp_path: Path,
):
    source = tmp_path / "input.wav"
    source.write_bytes(b"audio")
    config = load_config(
        cli_overrides={"paths.work_dir": str(tmp_path / "work")},
    )
    events: list[str] = []

    class HotHost:
        started = True
        asr_owner = FakeAsr(events)
        speaker_owner = FakeDiarizer(events)

    class FakeNemotron:
        pid = None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def diarize_with_resource_metrics(self, path):
            return ((SpeakerSegment(1, 0, 600),), {"device": "cuda:0"})

    def normalize(src, dst, max_seconds):
        dst.write_bytes(b"normalized")
        return AudioInfo(Path(dst), 600, 16_000, 1, "pcm_s16le")

    output = tmp_path / "output"
    runner = ServiceJobRunner(
        config,
        hot_host=HotHost(),
        probe=lambda path, max_seconds: AudioInfo(
            Path(path), 600, 16_000, 1, "pcm_s16le"
        ),
        normalize=normalize,
        nemotron_factory=lambda: FakeNemotron(),
    )

    runner.run(
        ServiceRequest(
            identifier="job-diag-off",
            action="submit",
            input_audio=source.resolve(),
            output_dir=output.resolve(),
            config_fingerprint="fingerprint",
            nemotron_reassembly=True,
            diagnostics_level="off",
        )
    )

    assert (output / "transcript.txt").is_file()
    assert (output / "transcript.json").is_file()
    assert (output / "diagnostics.json").is_file()
    assert not (output / "diagnostics" / "scd_only.txt").exists()
    assert not (output / "diagnostics" / "scd_only.json").exists()


def test_job_progress_tracker_and_daemon_snapshot_track_stages_and_queue():
    tracker = service_module.JobProgressTracker()
    tracker.start_job("job-1", "sample.wav", ("normalize", "diarization", "asr", "output"))
    tracker.set_audio_duration_ms(45_000)
    tracker.enter_stage("asr")
    tracker.update_asr_progress({
        "subphase": "aed",
        "batch_done": 1,
        "batch_total": 3,
        "speech_ms_done": 12_000,
        "speech_ms_total": 36_000,
    })
    snap = tracker.snapshot()
    assert snap is not None
    assert snap["job_id"] == "job-1"
    assert snap["audio_duration_ms"] == 45_000
    assert snap["stage"] == "asr"
    assert snap["stage_index"] == 3
    assert snap["stage_total"] == 4
    assert snap["aed_batch_done"] == 1
    assert snap["aed_batch_total"] == 3
    assert snap["aed_speech_ms_done"] == 12_000
    tracker.clear_job("job-1")
    assert tracker.snapshot() is None

    started = threading.Event()
    release = threading.Event()

    def run_job(request):
        if request.identifier == "first":
            started.set()
            assert release.wait(timeout=2)
        return {"output_dir": request.identifier}

    daemon = DaemonService(queue_limit=4, run_job=run_job)
    daemon.start()
    try:
        daemon.accept(ServiceRequest(identifier="first", action="submit", config_fingerprint="fp"))
        assert started.wait(timeout=2)
        daemon.accept(ServiceRequest(identifier="second", action="submit", config_fingerprint="fp"))
        board = daemon.snapshot()
        assert board["active_job_id"] == "first"
        assert board["queued_job_ids"] == ["second"]
        assert board["queue_depth"] == 2
        release.set()
        daemon.result_for("second").result(timeout=2)
        idle = daemon.snapshot()
        assert idle["active_job_id"] is None
        assert idle["queued_job_ids"] == []
        assert idle["queue_depth"] == 0
    finally:
        daemon.request_stop()
        assert daemon.wait_stopped(timeout=2)


def test_socket_server_progress_action_returns_active_job_snapshot(tmp_path):
    tracker = service_module.JobProgressTracker()
    tracker.start_job("job-live", "story.wav", ("normalize", "asr", "output"))
    tracker.enter_stage("asr")
    tracker.update_asr_progress({
        "subphase": "aed",
        "batch_done": 2,
        "batch_total": 4,
        "speech_ms_done": 8000,
        "speech_ms_total": 16000,
    })

    paths = ServicePaths.from_work_dir(tmp_path)
    daemon = DaemonService(
        queue_limit=1,
        run_job=lambda request: {"output_dir": request.identifier},
    )
    server = ServiceSocketServer(
        paths,
        daemon,
        config_fingerprint="fp",
        progress_getter=tracker.snapshot,
    )
    server.start()
    client = ServiceClient(paths, timeout_seconds=1)
    try:
        progress = client.progress("prog-check")
        assert progress["ok"] is True
        assert progress["active_job"]["job_id"] == "job-live"
        assert progress["active_job"]["aed_batch_done"] == 2
        assert progress["active_job"]["aed_batch_total"] == 4
    finally:
        server.close()
