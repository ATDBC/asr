from pathlib import Path
from types import SimpleNamespace

import pytest

from funasr_transcriber import cli
from funasr_transcriber.config import load_config
from funasr_transcriber.cli import (
    default_output_dir,
    main,
    require_physical_gpu_zero,
    staging_output_dir,
)
from funasr_transcriber.errors import (
    EnvironmentError,
    InputAudioError,
    ModelError,
    OutputError,
    TranscriptionError,
)
from funasr_transcriber.service_protocol import ServiceProtocolError


def test_default_output_is_next_to_input():
    assert default_output_dir(Path("/data/录音.mp3")) == Path(
        "/data/录音_transcript"
    )


def test_staging_output_is_hidden_sibling_of_final_directory():
    target = Path("/data/results/call")

    assert staging_output_dir(target, "abc") == Path(
        "/data/results/.call.staging-abc"
    )


def test_cli_has_no_single_invocation_model_orchestrator():
    source = Path(cli.__file__).read_text(encoding="utf-8")

    assert "def execute_model_phases" not in source


@pytest.mark.parametrize("visible", [None, "0", "0,1"])
def test_physical_gpu_zero_accepts_compatible_visibility(monkeypatch, visible):
    if visible is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)

    require_physical_gpu_zero("cuda:0")


@pytest.mark.parametrize("visible", ["", "1", "1,0", "GPU-abcd"])
def test_physical_gpu_zero_rejects_cuda_remapping(monkeypatch, visible):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)

    with pytest.raises(EnvironmentError, match="physical GPU 0"):
        require_physical_gpu_zero("cuda:0")


def test_physical_gpu_zero_rejects_other_logical_device(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    with pytest.raises(EnvironmentError, match="physical GPU 0"):
        require_physical_gpu_zero("cuda:1")


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (InputAudioError("bad input"), 3),
        (EnvironmentError("bad environment"), 4),
        (ModelError("bad model"), 4),
        (TranscriptionError("bad transcript"), 5),
        (OutputError("bad output"), 6),
    ],
)
def test_main_maps_domain_errors(error, expected, capsys):
    def runner(args):
        raise error

    code = main(["sample.wav"], transcribe_runner=runner)

    assert code == expected
    assert str(error) in capsys.readouterr().err


def test_main_returns_two_for_missing_input(capsys):
    assert main([], transcribe_runner=lambda args: 0) == 2
    assert "usage:" in capsys.readouterr().err.lower()


def test_main_maps_configuration_value_error_to_two(capsys):
    code = main(
        ["sample.wav"],
        transcribe_runner=lambda args: (_ for _ in ()).throw(
            ValueError("bad configuration")
        ),
    )

    assert code == 2
    assert "bad configuration" in capsys.readouterr().err


def test_main_passes_transcribe_arguments():
    received = {}

    def runner(args):
        received["args"] = args
        return 0

    code = main(
        [
            "sample.wav",
            "--output-dir",
            "result",
            "--device",
            "cuda:1",
            "--keep-intermediate",
        ],
        transcribe_runner=runner,
    )

    assert code == 0
    assert received["args"].input_audio == Path("sample.wav")
    assert received["args"].output_dir == Path("result")
    assert received["args"].device == "cuda:1"
    assert received["args"].keep_intermediate is True


def test_main_passes_diagnostics_level():
    received = {}

    def runner(args):
        received["args"] = args
        return 0

    assert main(["sample.wav", "--diagnostics", "deep"], transcribe_runner=runner) == 0
    assert received["args"].diagnostics == "deep"


def test_profile_resources_is_retained_as_compatibility_flag():
    received = {}

    def runner(args):
        received["args"] = args
        return 0

    assert main(["sample.wav", "--profile-resources"], transcribe_runner=runner) == 0
    assert received["args"].profile_resources is True


def test_models_verify_dispatches_to_model_runner():
    received = {}

    def runner(action, args):
        received["action"] = action
        return 0

    assert main(["models", "verify"], model_runner=runner) == 0
    assert received["action"] == "verify"


def test_doctor_dispatches_to_doctor_runner():
    assert main(["doctor"], doctor_runner=lambda args: 0) == 0


def test_doctor_route_delegates_complete_model_sequence_once(
    monkeypatch,
    capsys,
):
    config = SimpleNamespace(
        general=SimpleNamespace(device="cuda:0"),
        overlap=SimpleNamespace(enabled=True),
    )
    monkeypatch.setattr(cli, "load_config", lambda path: config)

    def fake_run_doctor(received, check_cuda, smoke_test):
        assert received is config
        assert check_cuda is False
        assert smoke_test is None
        return ("doctor: ok",)

    monkeypatch.setattr(cli, "run_doctor", fake_run_doctor)
    monkeypatch.setattr(
        cli,
        "JsonOverlapWorkerClient",
        lambda *args, **kwargs: pytest.fail(
            "CLI must not repeat overlap verification"
        ),
    )

    assert cli._run_doctor(SimpleNamespace(config=None, skip_cuda=True)) == 0
    assert capsys.readouterr().out == "doctor: ok\n"


def test_doctor_enforces_physical_gpu_zero_before_full_smoke(monkeypatch):
    config = SimpleNamespace(
        general=SimpleNamespace(device="cuda:0"),
        overlap=SimpleNamespace(enabled=False),
    )
    events = []
    monkeypatch.setattr(cli, "load_config", lambda path: config)
    monkeypatch.setattr(
        cli,
        "require_physical_gpu_zero",
        lambda device: events.append(f"physical:{device}"),
    )
    monkeypatch.setattr(
        cli,
        "run_doctor",
        lambda received, check_cuda, smoke_test: events.append("doctor") or (),
    )

    assert cli._run_doctor(SimpleNamespace(config=None, skip_cuda=False)) == 0
    assert events == ["physical:cuda:0", "doctor"]


def test_transcribe_client_starts_service_only_when_health_is_unavailable(
    monkeypatch,
    tmp_path: Path,
):
    audio = tmp_path / "input.wav"
    audio.write_bytes(b"audio")
    config = load_config(
        cli_overrides={"paths.work_dir": str(tmp_path / "work")},
    )
    calls: list[str] = []
    launched = False

    class FakeClient:
        health_calls = 0

        def __init__(self, paths, timeout_seconds):
            self.paths = paths

        def health(self, identifier):
            type(self).health_calls += 1
            calls.append(f"health:{identifier}")
            if not launched:
                raise ServiceProtocolError("not running")
            return {"status": "ready"}

        def submit(self, request):
            calls.append(f"submit:{request.identifier}")
            return {"ok": True, "job_id": request.identifier}

        def wait(self, job_id, identifier):
            calls.append(f"wait:{job_id}:{identifier}")
            return {"ok": True, "result": {"output_dir": str(tmp_path / "output")}}

    class FakeStartupLock:
        def __init__(self, directory):
            assert directory == tmp_path / "work" / "service"

        def __enter__(self):
            calls.append("lock")
            return self

        def __exit__(self, *args):
            calls.append("unlock")

    monkeypatch.setattr(cli, "ServiceClient", FakeClient)
    monkeypatch.setattr(cli, "ServiceStartupLock", FakeStartupLock)

    def fake_launch(received_config, paths, config_path):
        nonlocal launched
        launched = True
        calls.append(f"launch:{paths.socket}")

    monkeypatch.setattr(cli, "launch_service", fake_launch)
    args = SimpleNamespace(
        input_audio=audio,
        output_dir=tmp_path / "output",
        overwrite=False,
        keep_intermediate=False,
        enable_overlap=False,
        disable_overlap=False,
        profile_resources=False,
        config=None,
    )

    result = cli.submit_to_service(args, config)

    assert result["result"]["output_dir"] == str(tmp_path / "output")
    assert calls[0].startswith("health:")
    assert calls.count("lock") == 1
    assert calls.count("unlock") == 1
    assert any(item.startswith("launch:") for item in calls)
    assert any(item.startswith("submit:") for item in calls)
    assert any(item.startswith("wait:") for item in calls)


def test_transcribe_route_submits_to_persistent_service(monkeypatch, tmp_path: Path):
    audio = tmp_path / "input.wav"
    audio.write_bytes(b"audio")
    config = load_config(
        cli_overrides={"paths.work_dir": str(tmp_path / "work")},
    )
    received = []
    monkeypatch.setattr(cli, "load_config", lambda *args, **kwargs: config)
    monkeypatch.setattr(
        cli,
        "submit_to_service",
        lambda args, received_config: received.append((args, received_config))
        or {"ok": True, "result": {"output_dir": str(tmp_path / "output")}},
    )
    args = SimpleNamespace(
        input_audio=audio,
        output_dir=tmp_path / "output",
        device=None,
        overwrite=False,
        keep_intermediate=False,
        disable_overlap=False,
        enable_overlap=False,
        profile_resources=False,
        config=None,
    )

    assert cli._run_transcribe(args) == 0
    assert received == [(args, config)]


def test_service_status_uses_local_client(monkeypatch, tmp_path: Path, capsys):
    config = load_config(
        cli_overrides={"paths.work_dir": str(tmp_path / "work")},
    )

    class FakeClient:
        def __init__(self, paths, timeout_seconds):
            assert paths == cli.ServicePaths.from_work_dir(config.paths.work_dir)

        def health(self, identifier):
            return {"ok": True, "status": "ready", "terminal": True}

    monkeypatch.setattr(cli, "load_config", lambda path: config)
    monkeypatch.setattr(cli, "ServiceClient", FakeClient)

    assert cli.main(["service", "status"]) == 0
    assert '"status": "ready"' in capsys.readouterr().out

def test_nemotron_cli_supports_effective_overlap_request(tmp_path: Path):
    config = load_config(cli_overrides={"diarization.backend": "nemotron3"})
    args = SimpleNamespace(
        input_audio=tmp_path / "input.wav",
        output_dir=tmp_path / "out",
        overwrite=False,
        keep_intermediate=False,
        enable_overlap=True,
        disable_overlap=False,
        profile_resources=False,
        diagnostics=None,
    )
    request = cli._service_request(args, config)
    assert request.overlap_enabled is True

@pytest.mark.parametrize("backend", ["3d_speaker", "nemotron3"])
def test_models_command_uses_only_selected_speaker_backend(
    monkeypatch, tmp_path, backend
):
    from argparse import Namespace

    selected = []
    config = SimpleNamespace(
        paths=SimpleNamespace(model_dir=tmp_path),
        diarization=SimpleNamespace(backend=backend),
        overlap=SimpleNamespace(enabled=False),
    )
    monkeypatch.setattr(cli, "load_config", lambda path: config)
    monkeypatch.setattr(
        cli,
        "download_models",
        lambda model_dir, speaker_backend: selected.append(speaker_backend),
    )

    assert cli._run_models("download", Namespace(config=None)) == 0
    assert selected == [backend]

def test_cli_flags_llm_and_nemotron_interruption(tmp_path: Path):
    config = load_config()

    # Test defaults
    args_default = cli._parser().parse_args([str(tmp_path / "input.wav")])
    req_default = cli._service_request(args_default, config)
    assert req_default.llm_enabled is False
    assert req_default.nemotron_reassembly is False

    # Test enable flags
    args_enabled = cli._parser().parse_args([
        str(tmp_path / "input.wav"),
        "--enable-llm",
        "--enable-nemotron-interruption",
    ])
    req_enabled = cli._service_request(args_enabled, config)
    assert req_enabled.llm_enabled is True
    assert req_enabled.nemotron_reassembly is True

    # Test disable flags
    args_disabled = cli._parser().parse_args([
        str(tmp_path / "input.wav"),
        "--disable-llm",
        "--disable-nemotron-interruption",
    ])
    req_disabled = cli._service_request(args_disabled, config)
    assert req_disabled.llm_enabled is False
    assert req_disabled.nemotron_reassembly is False

    # Test mimo options
    args_mimo = cli._parser().parse_args([
        str(tmp_path / "input.wav"),
        "--llm-model",
        "mimo-v2.6-flash",
        "--llm-api-key",
        "test-mimo-key-xyz",
    ])
    req_mimo = cli._service_request(args_mimo, config)
    assert req_mimo.llm_enabled is True
    assert req_mimo.llm_model == "mimo-v2.6-flash"
    assert req_mimo.llm_provider == "mimo"
    assert req_mimo.llm_base_url == "https://token-plan-cn.xiaomimimo.com/v1"
    assert req_mimo.llm_api_key == "test-mimo-key-xyz"

    # Test qwen/dashscope options
    args_qwen = cli._parser().parse_args([
        str(tmp_path / "input.wav"),
        "--llm-model",
        "qwen3.7-flash",
        "--llm-api-key",
        "test-dashscope-key-abc",
    ])
    req_qwen = cli._service_request(args_qwen, config)
    assert req_qwen.llm_enabled is True
    assert req_qwen.llm_model == "qwen3.7-flash"
    assert req_qwen.llm_provider == "dashscope"
    assert req_qwen.llm_base_url == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    assert req_qwen.llm_api_key == "test-dashscope-key-abc"


def test_cli_parses_speaker_count_integer(tmp_path):
    config = load_config()
    args = cli._parser().parse_args([
        str(tmp_path / "input.wav"),
        "--speaker-count",
        "4",
    ])
    assert args.speaker_count == 4
    req = cli._service_request(args, config)
    assert req.speaker_count == 4


def test_cli_parses_speaker_count_auto(tmp_path):
    config = load_config()
    args = cli._parser().parse_args([
        str(tmp_path / "input.wav"),
        "--speaker-count",
        "auto",
    ])
    assert args.speaker_count == "auto"
    req = cli._service_request(args, config)
    assert req.speaker_count is None


def test_cli_parses_speaker_count_default(tmp_path):
    config = load_config()
    args = cli._parser().parse_args([str(tmp_path / "input.wav")])
    assert args.speaker_count is None
    req = cli._service_request(args, config)
    assert req.speaker_count is None


@pytest.mark.parametrize("invalid_val", ["0", "11", "-1", "abc"])
def test_cli_rejects_invalid_speaker_count(tmp_path, invalid_val):
    with pytest.raises(SystemExit):
        cli._parser().parse_args([
            str(tmp_path / "input.wav"),
            "--speaker-count",
            invalid_val,
        ])


def test_service_request_validates_speaker_count_bounds(tmp_path):
    config = load_config()
    args_low = SimpleNamespace(
        input_audio=tmp_path / "input.wav",
        output_dir=tmp_path / "out",
        overwrite=False,
        keep_intermediate=False,
        speaker_count=0,
    )
    with pytest.raises(ValueError, match="1..10"):
        cli._service_request(args_low, config)

    args_high = SimpleNamespace(
        input_audio=tmp_path / "input.wav",
        output_dir=tmp_path / "out",
        overwrite=False,
        keep_intermediate=False,
        speaker_count=11,
    )
    with pytest.raises(ValueError, match="1..10"):
        cli._service_request(args_high, config)


def test_cli_flags_tracklet_reassembly(tmp_path: Path):
    config = load_config()

    args_default = cli._parser().parse_args([str(tmp_path / "input.wav")])
    req_default = cli._service_request(args_default, config)
    assert req_default.tracklet_reassembly is None

    args_enabled = cli._parser().parse_args([
        str(tmp_path / "input.wav"),
        "--enable-nemotron-interruption",
        "--enable-tracklet-reassembly",
    ])
    req_enabled = cli._service_request(args_enabled, config)
    assert req_enabled.nemotron_reassembly is True
    assert req_enabled.tracklet_reassembly is True

    args_disabled = cli._parser().parse_args([
        str(tmp_path / "input.wav"),
        "--enable-nemotron-interruption",
        "--disable-tracklet-reassembly",
    ])
    req_disabled = cli._service_request(args_disabled, config)
    assert req_disabled.nemotron_reassembly is True
    assert req_disabled.tracklet_reassembly is False

    with pytest.raises(SystemExit):
        cli._parser().parse_args([
            str(tmp_path / "input.wav"),
            "--enable-tracklet-reassembly",
            "--disable-tracklet-reassembly",
        ])


def test_format_job_progress_covers_stages_aed_batch_and_queue():
    vad = cli.format_job_progress(
        {
            "active_job": {
                "job_id": "j1",
                "stage": "asr",
                "stage_index": 3,
                "stage_total": 7,
                "elapsed_seconds": 4.2,
                "stage_elapsed_seconds": 1.1,
                "subphase": "vad",
            }
        },
        "j1",
    )
    assert vad is not None
    assert "[3/7] 语音识别: 语音活动检测 (VAD)..." in vad[2]
    assert vad[3] is True

    aed = cli.format_job_progress(
        {
            "active_job": {
                "job_id": "j1",
                "stage": "asr",
                "stage_index": 3,
                "stage_total": 7,
                "elapsed_seconds": 7.5,
                "stage_elapsed_seconds": 4.0,
                "subphase": "aed",
                "aed_batch_done": 2,
                "aed_batch_total": 4,
                "aed_speech_ms_done": 15_000,
                "aed_speech_ms_total": 30_000,
            }
        },
        "j1",
    )
    assert aed is not None
    assert "2/4 批 (50.0% · 音频 15s/30s)" in aed[2]

    queued = cli.format_job_progress(
        {
            "active_job_id": "j0",
            "queued_job_ids": ["j1", "j2"],
            "active_job": {"job_id": "j0", "stage": "asr"},
        },
        "j2",
        wait_elapsed_seconds=3.2,
    )
    assert queued is not None
    assert "[排队中] 前方还有 2 个任务" in queued[2]


def test_wait_with_progress_streams_major_events_and_tty_updates(monkeypatch):
    import io

    snapshots = iter([
        {
            "active_job": {
                "job_id": "job-1",
                "stage": "normalize",
                "stage_index": 1,
                "stage_total": 4,
                "elapsed_seconds": 0.2,
                "stage_elapsed_seconds": 0.2,
            }
        },
        {
            "active_job": {
                "job_id": "job-1",
                "stage": "asr",
                "stage_index": 2,
                "stage_total": 4,
                "elapsed_seconds": 1.0,
                "stage_elapsed_seconds": 0.5,
                "subphase": "aed",
                "aed_batch_done": 1,
                "aed_batch_total": 2,
                "aed_speech_ms_done": 5_000,
                "aed_speech_ms_total": 10_000,
            }
        },
        {
            "active_job": {
                "job_id": "job-1",
                "stage": "asr",
                "stage_index": 2,
                "stage_total": 4,
                "elapsed_seconds": 1.4,
                "stage_elapsed_seconds": 0.9,
                "subphase": "aed",
                "aed_batch_done": 2,
                "aed_batch_total": 2,
                "aed_speech_ms_done": 10_000,
                "aed_speech_ms_total": 10_000,
            }
        },
    ])

    class FakeProgressClient:
        def progress(self, identifier=None):
            return next(snapshots, None)

        def wait(self, job_id, identifier):
            import time
            time.sleep(0.08)
            return {
                "ok": True,
                "job_id": job_id,
                "result": {"output_dir": "/tmp/out", "elapsed_seconds": 2.345},
            }

    buf = io.StringIO()
    completed = cli._wait_with_progress(
        FakeProgressClient(),
        "job-1",
        stream=buf,
        poll_interval=0.015,
        initial_delay=0.0,
    )
    assert completed["result"]["output_dir"] == "/tmp/out"
    output = buf.getvalue()
    assert "[1/4] 音频标准化" in output
    assert "1/2 批 (50.0% · 音频 5s/10s)" in output
    assert "完成，总耗时 2.3s" in output

    class TtyBuffer(io.StringIO):
        def isatty(self):
            return True

    tty_snapshots = iter([
        {
            "active_job": {
                "job_id": "job-2",
                "stage": "asr",
                "stage_index": 1,
                "stage_total": 2,
                "elapsed_seconds": 0.5,
                "stage_elapsed_seconds": 0.5,
                "subphase": "aed",
                "aed_batch_done": 1,
                "aed_batch_total": 2,
                "aed_speech_ms_done": 5_000,
                "aed_speech_ms_total": 10_000,
            }
        },
        {
            "active_job": {
                "job_id": "job-2",
                "stage": "asr",
                "stage_index": 1,
                "stage_total": 2,
                "elapsed_seconds": 0.9,
                "stage_elapsed_seconds": 0.9,
                "subphase": "aed",
                "aed_batch_done": 2,
                "aed_batch_total": 2,
                "aed_speech_ms_done": 10_000,
                "aed_speech_ms_total": 10_000,
            }
        },
    ])

    class FakeTtyClient:
        def progress(self, identifier=None):
            return next(tty_snapshots, None)

        def wait(self, job_id, identifier):
            import time
            time.sleep(0.06)
            return {
                "ok": True,
                "job_id": job_id,
                "result": {"output_dir": "/tmp/out", "elapsed_seconds": 1.2},
            }

    monkeypatch.setenv("TERM", "xterm-256color")
    tty_buf = TtyBuffer()
    cli._wait_with_progress(
        FakeTtyClient(),
        "job-2",
        stream=tty_buf,
        poll_interval=0.015,
        initial_delay=0.0,
    )
    tty_out = tty_buf.getvalue()
    assert "\r\x1b[K" in tty_out
    assert "完成，总耗时 1.2s" in tty_out
