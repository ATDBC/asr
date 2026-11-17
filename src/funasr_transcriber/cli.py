"""Command-line entry point for standalone transcription."""

from __future__ import annotations

import argparse
from pathlib import Path
import json
import os
import subprocess
import sys
import threading
import time
from time import monotonic
from typing import Any, Callable, Mapping, Sequence
import uuid

from .config import load_config
from .doctor import run_doctor
from .errors import EnvironmentError, OutputError, TranscriberError
from .locking import ServiceStartupLock
from .model_registry import (
    acquire_overlap_assets,
    download_models,
    verify_models,
)
from .overlap import (
    JsonOverlapWorkerClient,
)
from .service_protocol import (
    ServiceClient,
    ServicePaths,
    ServiceProtocolError,
    ServiceRequest,
    config_fingerprint,
)


def default_output_dir(input_path: Path) -> Path:
    source = Path(input_path)
    return source.with_name(f"{source.stem}_transcript")


def staging_output_dir(output_dir: Path, request_id: str) -> Path:
    target = Path(output_dir)
    return target.with_name(f".{target.name}.staging-{request_id}")


def launch_service(config, paths: ServicePaths, config_path: Path | None) -> None:
    """Start only this project's daemon, pinned to physical GPU 0."""

    command = [sys.executable, "-m", "funasr_transcriber.service"]
    if config_path is not None:
        command.extend(["--config", str(Path(config_path).expanduser().resolve())])
    paths.directory.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = "0"
    with paths.log.open("a", encoding="utf-8", buffering=1) as log:
        subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=environment,
            close_fds=True,
        )


def _service_client(config, paths: ServicePaths) -> ServiceClient:
    return ServiceClient(
        paths,
        timeout_seconds=config.service.startup_timeout_seconds,
    )


def _wait_for_service_ready(config, paths: ServicePaths) -> ServiceClient:
    deadline = time.monotonic() + config.service.startup_timeout_seconds
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        client = _service_client(config, paths)
        try:
            client.health(uuid.uuid4().hex)
            return client
        except ServiceProtocolError as exc:
            last_error = exc
            time.sleep(0.1)
    raise ServiceProtocolError(
        "local service did not become ready before startup timeout"
        + (f": {last_error}" if last_error is not None else "")
    )


def _connected_service(args: argparse.Namespace, config) -> ServiceClient:
    """Return an auto-started compatible client for one local daemon."""

    paths = ServicePaths.from_work_dir(config.paths.work_dir)
    client = _service_client(config, paths)
    try:
        client.health(uuid.uuid4().hex)
    except ServiceProtocolError:
        with ServiceStartupLock(paths.directory):
            try:
                client = _service_client(config, paths)
                client.health(uuid.uuid4().hex)
            except ServiceProtocolError:
                launch_service(config, paths, getattr(args, "config", None))
                client = _wait_for_service_ready(config, paths)
    return client


def _service_request(args: argparse.Namespace, config) -> ServiceRequest:
    input_audio = Path(args.input_audio).expanduser().resolve()
    output_dir = Path(
        args.output_dir or default_output_dir(input_audio)
    ).expanduser().resolve()
    if not args.overwrite and output_dir.exists():
        raise OutputError(f"output already exists: {output_dir}")
    overlap_enabled = (
        True
        if getattr(args, "enable_overlap", False)
        else False
        if getattr(args, "disable_overlap", False)
        else config.overlap.enabled
    )

    diagnostics_level = getattr(args, "diagnostics", None)
    if diagnostics_level is None:
        diagnostics_level = (
            "resources"
            if getattr(args, "profile_resources", False)
            else config.diagnostics.level
        )
    llm_model = getattr(args, "llm_model", None)
    llm_provider = getattr(args, "llm_provider", None)
    llm_base_url = getattr(args, "llm_base_url", None)
    llm_api_key = getattr(args, "llm_api_key", None)
    if llm_model and not llm_provider:
        m_lower = str(llm_model).lower()
        if "mimo" in m_lower:
            llm_provider = "mimo"
        elif "qwen" in m_lower or "dashscope" in m_lower:
            llm_provider = "dashscope"

    if llm_provider == "mimo" and not llm_base_url:
        llm_base_url = "https://token-plan-cn.xiaomimimo.com/v1"
    elif llm_provider in {"dashscope", "qwen"} and not llm_base_url:
        llm_base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"

    llm_enabled = (
        True
        if getattr(args, "enable_llm", False)
        or bool(llm_model or llm_provider)
        else False
        if getattr(args, "disable_llm", False)
        else config.llm.enabled
    )
    nemotron_reassembly = (
        True
        if getattr(args, "enable_nemotron_interruption", False)
        else False
        if getattr(args, "disable_nemotron_interruption", False)
        else config.nemotron.clause_reassembly
    )
    if getattr(args, "enable_tracklet_reassembly", False):
        tracklet_reassembly: bool | None = True
    elif getattr(args, "disable_tracklet_reassembly", False):
        tracklet_reassembly = False
    else:
        tracklet_reassembly = None
    raw_spk = getattr(args, "speaker_count", None)
    speaker_count: int | None = None
    if raw_spk is not None:
        if isinstance(raw_spk, str) and raw_spk.strip().lower() in {"auto", "none", "null", ""}:
            speaker_count = None
        else:
            try:
                speaker_count = int(raw_spk)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"speaker count must be an integer or 'auto', got {raw_spk!r}"
                ) from exc
            if not 1 <= speaker_count <= 10:
                raise ValueError(
                    f"speaker_count must stay within 1..10, got {speaker_count}"
                )
    return ServiceRequest(
        identifier=uuid.uuid4().hex,
        action="submit",
        input_audio=input_audio,
        output_dir=output_dir,
        config_fingerprint=config_fingerprint(config),
        overwrite=bool(args.overwrite),
        keep_intermediate=bool(args.keep_intermediate),
        overlap_enabled=overlap_enabled,
        profile_resources=diagnostics_level in {"resources", "deep"},
        diagnostics_level=diagnostics_level,
        speaker_count=speaker_count,
        llm_enabled=llm_enabled,
        nemotron_reassembly=nemotron_reassembly,
        tracklet_reassembly=tracklet_reassembly,
        llm_model=llm_model,
        llm_provider=llm_provider,
        llm_base_url=llm_base_url,
        llm_api_key=llm_api_key,
    )


def submit_service_job(
    args: argparse.Namespace,
    config,
) -> tuple[ServiceClient, ServiceRequest, dict[str, object]]:
    """Submit one job without waiting so callers can fill the FIFO queue."""

    client = _connected_service(args, config)
    request = _service_request(args, config)
    return client, request, client.submit(request)


_STAGE_LABELS: dict[str, str] = {
    "normalize": "音频标准化",
    "diarization": "说话人分离",
    "nemotron_refinement": "分段细化",
    "asr": "语音识别",
    "alignment": "说话人对齐与分段",
    "tracklet_alignment": "说话人对齐与分段",
    "nemotron_reassembly": "子句重排",
    "overlap": "重叠说话分离",
    "cache_cleanup": "清理显存缓存",
    "llm_correction": "LLM 文本纠错",
    "output": "导出结果",
}


def _format_duration_ms(duration_ms: int) -> str:
    total_s = max(0, int(round(duration_ms / 1000)))
    hours, rem = divmod(total_s, 3600)
    minutes, seconds = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h{minutes:02d}m{seconds:02d}s"
    if minutes > 0:
        return f"{minutes}m{seconds:02d}s"
    return f"{seconds}s"


def _format_elapsed(seconds: float) -> str:
    value = max(0.0, float(seconds))
    if value < 60:
        return f"{value:.1f}s"
    total_s = int(value)
    hours, rem = divmod(total_s, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    return f"{minutes}m{secs:02d}s"


def _progress_bar(ratio: float, width: int = 20) -> str:
    clamped = max(0.0, min(1.0, ratio))
    filled = int(round(width * clamped))
    return "█" * filled + "░" * (width - filled)


def format_job_progress(
    health: Mapping[str, Any],
    job_id: str,
    *,
    wait_elapsed_seconds: float = 0.0,
) -> tuple[str, str, str, bool] | None:
    """Format active or queued job progress from a service progress snapshot.

    Returns ``(stage_group, event_key, line, is_major_change)`` or ``None``.
    """

    active_job = health.get("active_job")
    if (
        isinstance(active_job, Mapping)
        and str(active_job.get("job_id") or "") == job_id
    ):
        stage = str(active_job.get("stage") or "")
        stage_index = int(active_job.get("stage_index") or 1)
        stage_total = int(active_job.get("stage_total") or 1)
        label = _STAGE_LABELS.get(stage, stage)
        stage_elapsed = float(active_job.get("stage_elapsed_seconds") or 0.0)
        elapsed = float(active_job.get("elapsed_seconds") or wait_elapsed_seconds)
        prefix = f"[{stage_index}/{stage_total}] {label}"
        if stage == "asr":
            crop_done = active_job.get("crop_done")
            crop_total = active_job.get("crop_total")
            crop_suffix = (
                f" (片段 {int(crop_done)}/{int(crop_total)})"
                if crop_done is not None and crop_total
                else ""
            )
            subphase = str(active_job.get("subphase") or "")
            batch_done = active_job.get("aed_batch_done")
            batch_total = active_job.get("aed_batch_total")
            speech_done = active_job.get("aed_speech_ms_done")
            speech_total = active_job.get("aed_speech_ms_total")
            if subphase == "vad":
                text = (
                    f"{prefix}{crop_suffix}: 语音活动检测 (VAD)... | "
                    f"已耗时 {_format_elapsed(elapsed)}"
                )
                return (
                    f"stage:{stage_index}:{stage}:vad",
                    f"{stage}:{crop_done}:vad",
                    text,
                    True,
                )
            if (
                subphase == "aed"
                and batch_total is not None
                and int(batch_total) > 0
            ):
                done_i = int(batch_done or 0)
                total_i = int(batch_total)
                s_done = int(speech_done or 0)
                s_total = int(speech_total or 0)
                ratio = (
                    (s_done / s_total) if s_total > 0 else (done_i / total_i)
                )
                pct = min(100.0, max(0.0, ratio * 100.0))
                bar = _progress_bar(ratio)
                audio_part = (
                    f" · 音频 {_format_duration_ms(s_done)}/{_format_duration_ms(s_total)}"
                    if s_total > 0
                    else ""
                )
                text = (
                    f"{prefix}{crop_suffix} (AED): [{bar}] "
                    f"{done_i}/{total_i} 批 ({pct:.1f}%{audio_part}) | "
                    f"已耗时 {_format_elapsed(elapsed)}"
                )
                step = max(1, total_i // 10) if total_i > 20 else 1
                is_major = (
                    done_i in {0, 1, total_i} or done_i % step == 0
                )
                return (
                    f"stage:{stage_index}:{stage}:aed",
                    f"{stage}:{crop_done}:aed:{done_i}/{total_i}",
                    text,
                    is_major,
                )
            if subphase == "align_punc_tail":
                total_i = int(batch_total or 0)
                detail = (
                    f"AED {total_i}/{total_i} 批完成，对齐与标点收尾中..."
                    if total_i > 0
                    else "对齐与标点收尾中..."
                )
                text = (
                    f"{prefix}{crop_suffix}: {detail} | "
                    f"已耗时 {_format_elapsed(elapsed)}"
                )
                return (
                    f"stage:{stage_index}:{stage}:tail",
                    f"{stage}:{crop_done}:tail",
                    text,
                    True,
                )
        text = (
            f"{prefix}... ({_format_elapsed(stage_elapsed)}) | "
            f"总耗时 {_format_elapsed(elapsed)}"
        )
        return (
            f"stage:{stage_index}:{stage}",
            f"{stage}",
            text,
            True,
        )

    queued_ids = health.get("queued_job_ids")
    if isinstance(queued_ids, list) and job_id in queued_ids:
        pos = queued_ids.index(job_id)
        active_id = health.get("active_job_id")
        ahead = pos + (1 if active_id or isinstance(active_job, Mapping) else 0)
        text = (
            f"[排队中] 前方还有 {ahead} 个任务 "
            f"(已等待 {_format_elapsed(wait_elapsed_seconds)})"
        )
        return ("queued", f"queued:{ahead}", text, True)
    return None


def _wait_with_progress(
    client: Any,
    job_id: str,
    *,
    stream: Any = None,
    poll_interval: float = 0.25,
    initial_delay: float = 0.15,
) -> dict[str, Any]:
    target_stream = sys.stderr if stream is None else stream
    is_tty = (
        bool(hasattr(target_stream, "isatty") and target_stream.isatty())
        and os.environ.get("TERM", "").lower() not in {"", "dumb"}
    )
    fetch_progress = getattr(client, "progress", None)
    poller = fetch_progress if callable(fetch_progress) else client.health
    stop_event = threading.Event()
    wait_started = monotonic()
    state: dict[str, object] = {
        "stage_group": None,
        "event_key": None,
        "last_tty_draw": 0.0,
        "printed": False,
    }

    def _poll() -> None:
        if stop_event.wait(initial_delay):
            return
        while not stop_event.is_set():
            try:
                snapshot = poller(uuid.uuid4().hex)
            except Exception:
                snapshot = None
            if isinstance(snapshot, Mapping):
                formatted = format_job_progress(
                    snapshot,
                    job_id,
                    wait_elapsed_seconds=monotonic() - wait_started,
                )
                if formatted is not None:
                    stage_group, event_key, text, is_major = formatted
                    now = monotonic()
                    if is_tty:
                        changed = event_key != state["event_key"]
                        last_draw = float(state["last_tty_draw"])  # type: ignore[arg-type]
                        if changed or (now - last_draw >= 1.0):
                            if state["printed"]:
                                if stage_group != state["stage_group"]:
                                    target_stream.write("\n")
                                else:
                                    target_stream.write("\r\x1b[K")
                            target_stream.write(text)
                            target_stream.flush()
                            state["stage_group"] = stage_group
                            state["event_key"] = event_key
                            state["last_tty_draw"] = now
                            state["printed"] = True
                    elif event_key != state["event_key"] and is_major:
                        target_stream.write(text + "\n")
                        target_stream.flush()
                        state["stage_group"] = stage_group
                        state["event_key"] = event_key
                        state["printed"] = True
            if stop_event.wait(poll_interval):
                return

    poll_thread = threading.Thread(
        target=_poll,
        name=f"cli-progress-{job_id}",
        daemon=True,
    )
    poll_thread.start()
    succeeded = False
    try:
        completed = client.wait(job_id, uuid.uuid4().hex)
        succeeded = True
        return completed
    finally:
        stop_event.set()
        poll_thread.join(timeout=1.0)
        if state["printed"]:
            if succeeded:
                raw_elapsed = (
                    completed.get("elapsed_seconds")
                    if "completed" in locals()
                    and isinstance(completed, Mapping)
                    else None
                )
                if (
                    raw_elapsed is None
                    and "completed" in locals()
                    and isinstance(completed, Mapping)
                ):
                    nested = completed.get("result")
                    if isinstance(nested, Mapping):
                        raw_elapsed = nested.get("elapsed_seconds")
                total_s = (
                    float(raw_elapsed)
                    if isinstance(raw_elapsed, (int, float))
                    else monotonic() - wait_started
                )
                prefix = "\n" if is_tty else ""
                target_stream.write(
                    f"{prefix}完成，总耗时 {_format_elapsed(total_s)}\n"
                )
                target_stream.flush()
            elif is_tty:
                target_stream.write("\n")
                target_stream.flush()


def submit_to_service(args: argparse.Namespace, config) -> dict[str, object]:
    """Submit one CLI request, auto-starting a daemon, then wait for it."""

    client, request, accepted = submit_service_job(args, config)
    job_id = accepted.get("job_id")
    if not isinstance(job_id, str) or not job_id:
        raise ServiceProtocolError("service did not return an accepted job id")
    return _wait_with_progress(client, job_id)


def require_physical_gpu_zero(device: str) -> None:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    first_visible = (
        visible.split(",", 1)[0].strip()
        if visible is not None
        else "0"
    )
    if device != "cuda:0" or first_visible != "0":
        raise EnvironmentError(
            "this deployment is restricted to physical GPU 0; "
            f"device={device}, CUDA_VISIBLE_DEVICES={visible!r}"
        )


def _parse_speaker_count_arg(val: str) -> int | str:
    cleaned = str(val).strip().lower()
    if cleaned in {"auto", "none", "null", ""}:
        return "auto"
    try:
        count = int(cleaned)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"speaker count must be an integer or 'auto', got {val!r}"
        ) from exc
    if not 1 <= count <= 10:
        raise argparse.ArgumentTypeError(
            f"speaker count must stay within 1..10, got {count}"
        )
    return count


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="funasr-transcribe",
        description="Offline Mandarin transcription with speaker diarization",
    )
    parser.add_argument("input_audio", nargs="?", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device")
    parser.add_argument(
        "--speaker-count",
        type=_parse_speaker_count_arg,
        help="number of speakers (integer 1-10, or 'auto' for automatic estimation)",
    )
    parser.add_argument("--keep-intermediate", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    overlap_group = parser.add_mutually_exclusive_group()
    overlap_group.add_argument("--enable-overlap", action="store_true")
    overlap_group.add_argument("--disable-overlap", action="store_true")
    llm_group = parser.add_mutually_exclusive_group()
    llm_group.add_argument(
        "--enable-llm",
        action="store_true",
        help="enable LLM post-correction for domain terminology and homophones",
    )
    llm_group.add_argument(
        "--disable-llm",
        action="store_true",
        help="disable LLM post-correction",
    )
    parser.add_argument(
        "--llm-provider",
        choices=("deepseek", "mimo", "dashscope", "qwen", "openai_compatible"),
        help="LLM provider (default: deepseek, mimo, or dashscope depending on model)",
    )
    parser.add_argument(
        "--llm-model",
        help="LLM model name (e.g. mimo-v2.6-flash, deepseek-v4.1-flash)",
    )
    parser.add_argument(
        "--llm-base-url",
        help="LLM base API URL (e.g. https://token-plan-cn.xiaomimimo.com/v1)",
    )
    parser.add_argument(
        "--llm-api-key",
        help="LLM API key (overrides environment variable)",
    )
    nemotron_group = parser.add_mutually_exclusive_group()
    nemotron_group.add_argument(
        "--enable-nemotron-interruption",
        action="store_true",
        help="enable Nemotron-3 pre-ASR hybrid segment refinement",
    )
    nemotron_group.add_argument(
        "--disable-nemotron-interruption",
        action="store_true",
        help="disable Nemotron-3 pre-ASR hybrid segment refinement",
    )
    tracklet_group = parser.add_mutually_exclusive_group()
    tracklet_group.add_argument(
        "--enable-tracklet-reassembly",
        action="store_true",
        help="enable v6 Tracklet+F0 hybrid alignment when Nemotron interruption is active",
    )
    tracklet_group.add_argument(
        "--disable-tracklet-reassembly",
        action="store_true",
        help="fall back to legacy pre-ASR/clause_reassembler alignment",
    )
    parser.add_argument("--profile-resources", action="store_true")
    parser.add_argument(
        "--diagnostics",
        choices=("off", "basic", "resources", "deep"),
        help="diagnostics detail level; overrides config and --profile-resources",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    return parser


def _models_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="funasr-transcribe models")
    parser.add_argument("action", choices=("download", "verify"))
    parser.add_argument("--config", type=Path)
    return parser


def _doctor_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="funasr-transcribe doctor")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--skip-cuda", action="store_true")
    return parser


def _service_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="funasr-transcribe service")
    parser.add_argument("action", choices=("status", "stop"))
    parser.add_argument("--config", type=Path)
    return parser


def _run_transcribe(args: argparse.Namespace) -> int:
    overrides = {}
    if args.device:
        overrides["general.device"] = args.device
    config = load_config(args.config, cli_overrides=overrides)
    response = submit_to_service(args, config)
    result = response.get("result")
    if isinstance(result, dict) and isinstance(result.get("output_dir"), str):
        print(result["output_dir"])
    return 0


def _run_service(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    paths = ServicePaths.from_work_dir(config.paths.work_dir)
    client = _service_client(config, paths)
    identifier = uuid.uuid4().hex
    response = (
        client.health(identifier)
        if args.action == "status"
        else client.stop_and_wait(identifier)
    )
    print(json.dumps(response, ensure_ascii=False, sort_keys=True))
    return 0


def _run_models(action: str, args: argparse.Namespace) -> int:
    config = load_config(args.config)
    if action == "download":
        download_models(
            config.paths.model_dir, speaker_backend=config.diarization.backend
        )
        if config.overlap.enabled:
            acquire_overlap_assets(config.paths.model_dir)
    else:
        result = verify_models(
            config.paths.model_dir, speaker_backend=config.diarization.backend
        )
        if not result.ok:
            from .errors import ModelError

            raise ModelError("missing models: " + ", ".join(result.missing))
    if config.overlap.enabled:
        worker = JsonOverlapWorkerClient(
            worker_python=config.overlap.worker_python,
            worker_script=Path(__file__).with_name("overlap_worker.py"),
            work_dir=config.paths.work_dir / "model-worker",
            timeout_seconds=config.overlap.timeout_seconds,
        )
        try:
            worker.call(
                action,
                {
                    "model_id": config.overlap.detector_model,
                    "hf_token_env": config.overlap.hf_token_env,
                    "device": config.general.device,
                    "model": "MossFormer2_SS_16K",
                    "cache_dir": str(
                        (config.paths.model_dir / "huggingface").resolve()
                    ),
                },
            )
        except Exception as exc:
            from .errors import ModelError

            raise ModelError(f"overlap models {action} failed: {exc}") from exc
    return 0


def _run_doctor(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    if not args.skip_cuda:
        require_physical_gpu_zero(config.general.device)
    checks = list(
        run_doctor(
            config,
            check_cuda=not args.skip_cuda,
            smoke_test=None,
        )
    )
    for check in checks:
        print(check)
    return 0


def main(
    argv: Sequence[str] | None = None,
    transcribe_runner: Callable[[argparse.Namespace], int] | None = None,
    model_runner: Callable[[str, argparse.Namespace], int] | None = None,
    doctor_runner: Callable[[argparse.Namespace], int] | None = None,
) -> int:
    arguments = list(argv) if argv is not None else sys.argv[1:]
    if arguments and arguments[0] == "models":
        parser = _models_parser()
        try:
            args = parser.parse_args(arguments[1:])
        except SystemExit as exc:
            return int(exc.code)
        runner = model_runner or _run_models
        try:
            return runner(args.action, args)
        except TranscriberError as exc:
            print(str(exc), file=sys.stderr)
            return exc.exit_code
        except (ValueError, FileNotFoundError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
    if arguments and arguments[0] == "doctor":
        parser = _doctor_parser()
        try:
            args = parser.parse_args(arguments[1:])
        except SystemExit as exc:
            return int(exc.code)
        runner = doctor_runner or _run_doctor
        try:
            return runner(args)
        except TranscriberError as exc:
            print(str(exc), file=sys.stderr)
            return exc.exit_code
        except (ValueError, FileNotFoundError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
    if arguments and arguments[0] == "service":
        parser = _service_parser()
        try:
            args = parser.parse_args(arguments[1:])
        except SystemExit as exc:
            return int(exc.code)
        try:
            return _run_service(args)
        except TranscriberError as exc:
            print(str(exc), file=sys.stderr)
            return exc.exit_code
        except (ValueError, FileNotFoundError) as exc:
            print(str(exc), file=sys.stderr)
            return 2

    parser = _parser()
    try:
        args = parser.parse_args(arguments)
    except SystemExit as exc:
        return int(exc.code)
    if args.input_audio is None:
        parser.print_usage(sys.stderr)
        return 2
    runner = transcribe_runner or _run_transcribe
    try:
        return runner(args)
    except TranscriberError as exc:
        print(str(exc), file=sys.stderr)
        return exc.exit_code
    except (ValueError, FileNotFoundError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
