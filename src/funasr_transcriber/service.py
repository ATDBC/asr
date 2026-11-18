"""Persistent local owners and diarization-first normal-model execution."""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import inspect
import json
import logging
import os
from pathlib import Path
import queue
import shutil
import socketserver
import sys
import threading
from time import monotonic, perf_counter
from typing import Any, Callable

from .alignment import attribute_by_segment
from .audio import normalize_audio, probe_audio
from .config import AppConfig, load_config
from .crop_attribution import attribute_crop_results
from .speaker_crops import CropPlan, build_crop_plan
from .diagnostics import export_diagnostics
from .diagnostic_traces import compact_scheduler_summary, write_deep_traces
from .errors import (
    EnvironmentError as TranscriberEnvironmentError,
    OutputError,
    TranscriberError,
    TranscriptionError,
)
from .exporters import export_transcript, publish_output_directory
from .hybrid_aligner import align_asr_with_hybrid_diarization
from .gpu import (
    build_gpu_stage_record,
    query_gpu,
    require_gpu_capacity,
)
from .overlap import (
    JsonOverlapWorkerClient,
    OverlapEnhancement,
    OverlapPreparation,
    SubprocessOverlapPreparer,
    apply_prepared_overlap,
    extract_overlap_windows_from_segments,
)
from .pipeline import TranscriptionPipeline
from .resource_profile import ResourceSampler
from .service_protocol import (
    ServiceBusyError,
    ServicePaths,
    ServiceProtocolError,
    ServiceRequest,
    ServiceState,
    ServiceStateStore,
    config_fingerprint,
    encode_message,
    parse_request,
    read_message,
)
from .schemas import AsrResult, SpeakerSegment
from .weighted_aed_calibration import (
    build_expected_runtime_identity,
    load_weight_artifact,
)


LOGGER = logging.getLogger(__name__)


def _open_owner(owner: Any) -> Any:
    start = getattr(owner, "start", None)
    if callable(start):
        return start()
    return owner


def _create_and_open(factory: Callable[[], Any]) -> Any:
    return _open_owner(factory())


def _close_owner(owner: Any) -> None:
    close = getattr(owner, "close", None)
    if callable(close):
        close()


def _shutdown_background_executor(executor: ThreadPoolExecutor) -> None:
    """Wait until a running project-owned background task has exited."""

    executor.shutdown(wait=True, cancel_futures=True)


def _start_vad_prefetch(
    asr_owner: Any,
    normalized: Path,
    duration_ms: int,
    executor: ThreadPoolExecutor,
) -> Future[tuple[list[list[int]], float]] | None:
    """Submit one whole-recording FireRedVAD pass for long hybrid jobs."""

    if duration_ms <= 10_000:
        return None
    worker0 = getattr(asr_owner, "worker0", None)
    refine_vad = getattr(worker0, "refine_vad", None)
    if not callable(refine_vad):
        raise TranscriptionError(
            "resident FireRed owner cannot prefetch global VAD"
        )

    def operation() -> tuple[list[list[int]], float]:
        started = perf_counter()
        segments = refine_vad(normalized, [[0, int(duration_ms)]])
        if not isinstance(segments, list):
            raise TranscriptionError(
                "FireRedVAD prefetch returned invalid segments"
            )
        return segments, perf_counter() - started

    return executor.submit(operation)


class HotModelHost:
    """Own the hot FireRed AED owner and one 3D-Speaker diarizer."""

    def __init__(
        self,
        asr_factory: Callable[[], Any],
        diarizer_factory: Callable[[], Any],
        gpu_check: Callable[[], Any],
    ):
        self._asr_factory = asr_factory
        self._diarizer_factory = diarizer_factory
        self._gpu_check = gpu_check
        self.asr_owner: Any | None = None
        self.speaker_owner: Any | None = None
        self.inventories: dict[str, object] = {}
        self._warmed = False
        self.warmup_metrics: dict[str, object] = {
            "performed": False,
            "excluded_from_job_timing": False,
            "reason": "not_performed",
        }

    @property
    def started(self) -> bool:
        return self.asr_owner is not None and self.speaker_owner is not None

    def start(self) -> "HotModelHost":
        if self.started:
            return self
        if self.asr_owner is not None or self.speaker_owner is not None:
            self.close()
        self._gpu_check()
        asr_owner: Any | None = None
        speaker_owner: Any | None = None
        try:
            with ThreadPoolExecutor(max_workers=2) as executor:
                asr_future = executor.submit(
                    _create_and_open,
                    self._asr_factory,
                )
                speaker_future = executor.submit(
                    _create_and_open,
                    self._diarizer_factory,
                )
                asr_owner = asr_future.result()
                speaker_owner = speaker_future.result()
            status = getattr(asr_owner, "status", None)
            if callable(status):
                self.inventories["firered"] = status()
            inventory = getattr(speaker_owner, "resource_inventory", None)
            if callable(inventory):
                self.inventories["speaker"] = inventory()
        except Exception:
            _close_owner(asr_owner)
            _close_owner(speaker_owner)
            raise
        self.asr_owner = asr_owner
        self.speaker_owner = speaker_owner
        return self

    def warmup(self) -> dict[str, object]:
        if not self.started or self.asr_owner is None:
            raise TranscriptionError("resident model owners are unavailable")
        if self._warmed:
            return {
                "performed": False,
                "excluded_from_job_timing": False,
                "reason": "already_performed",
            }
        warmup = getattr(self.asr_owner, "warmup", None)
        if not callable(warmup):
            raise TranscriptionError("resident FireRed owner cannot warm up")
        warmup_result = warmup()
        if not isinstance(warmup_result, dict):
            raise TranscriptionError(
                "resident FireRed owner returned invalid warmup metrics"
            )
        self._warmed = True
        self.warmup_metrics = {
            **warmup_result,
            "performed": True,
            "excluded_from_job_timing": False,
        }
        return dict(self.warmup_metrics)

    def close(self) -> None:
        asr_owner, speaker_owner = self.asr_owner, self.speaker_owner
        self.asr_owner = None
        self.speaker_owner = None
        self.inventories = {}
        self._warmed = False
        self.warmup_metrics = {
            "performed": False,
            "excluded_from_job_timing": False,
            "reason": "not_performed",
        }
        try:
            _close_owner(asr_owner)
        finally:
            _close_owner(speaker_owner)


@dataclass(frozen=True, slots=True)
class NormalBranchResult:
    asr_result: AsrResult
    speaker_segments: tuple[SpeakerSegment, ...]
    speaker_metrics: dict[str, object]
    branch_metrics: dict[str, dict[str, object]]
    nemotron_segments: tuple[SpeakerSegment, ...] = ()
    noisy_intervals_ms: tuple[tuple[int, int], ...] = ()
    channel_flip_timestamps_ms: tuple[int, ...] = ()
    nemotron_worker_seconds: float = 0.0
    refine_stats: dict[str, int] | None = None


def _diarize_with_nemotron_metrics(
    client: object,
    audio_path: Path,
) -> tuple[tuple[SpeakerSegment, ...], dict[str, Any]]:
    with_metrics = getattr(client, "diarize_with_resource_metrics", None)
    if callable(with_metrics):
        segments, metrics = with_metrics(audio_path)
        return tuple(segments), dict(metrics)
    return tuple(getattr(client, "diarize")(audio_path)), {}


def _extract_nemotron_acoustic_signals(
    metrics: dict[str, Any] | None,
) -> tuple[tuple[tuple[int, int], ...], tuple[int, ...]]:
    if not isinstance(metrics, dict):
        return (), ()
    raw_noisy = metrics.get("noisy_intervals_ms")
    noisy_intervals: list[tuple[int, int]] = []
    if isinstance(raw_noisy, (list, tuple)):
        for item in raw_noisy:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                start_ms, end_ms = int(item[0]), int(item[1])
                if end_ms > start_ms:
                    noisy_intervals.append((start_ms, end_ms))
    raw_flips = metrics.get("channel_flip_timestamps_ms")
    flips: list[int] = []
    if isinstance(raw_flips, (list, tuple)):
        flips = [int(ts) for ts in raw_flips]
    return tuple(noisy_intervals), tuple(flips)


def _call_with_optional_kwargs(
    fn: Callable[..., Any],
    *args: Any,
    **optional_kwargs: Any,
) -> Any:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        params = {}
    accepts_var_kw = any(
        param.kind == inspect.Parameter.VAR_KEYWORD
        for param in params.values()
    )
    filtered = {
        key: value
        for key, value in optional_kwargs.items()
        if value is not None and (accepts_var_kw or key in params)
    }
    return fn(*args, **filtered)


def _build_speaker_tracklet_callables(
    speaker: object | None,
    wav_path: Path,
    speaker_segments: tuple[SpeakerSegment, ...],
) -> dict[str, Any]:
    if speaker is None:
        return {}
    load_audio = getattr(speaker, "_load_audio", None)
    wav = load_audio(wav_path) if callable(load_audio) else None
    callables: dict[str, Any] = {}
    shared_embedder: Any = None
    embed_maker = getattr(speaker, "make_span_embedding_extractor", None)
    if callable(embed_maker):
        shared_embedder = _call_with_optional_kwargs(
            embed_maker, wav_path, wav=wav
        )
        callables["span_embedding_extractor"] = shared_embedder
    clause_maker = getattr(speaker, "make_clause_speaker_scorer", None)
    if callable(clause_maker):
        callables["clause_speaker_scorer"] = _call_with_optional_kwargs(
            clause_maker,
            wav_path,
            speaker_segments,
            wav=wav,
            span_embedding_extractor=shared_embedder,
        )
    pair_maker = getattr(speaker, "make_pair_change_scorer", None)
    if callable(pair_maker):
        callables["pair_change_scorer"] = _call_with_optional_kwargs(
            pair_maker,
            wav_path,
            wav=wav,
            span_embedding_extractor=shared_embedder,
        )
    pitch_maker = getattr(speaker, "make_span_pitch_extractor", None)
    if callable(pitch_maker):
        callables["span_pitch_extractor"] = _call_with_optional_kwargs(
            pitch_maker, wav_path, wav=wav
        )
    return callables


def _write_scd_diagnostics(
    diagnostics_dir: Path,
    scd_report: dict[str, object],
) -> None:
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    (diagnostics_dir / "scd_only.txt").write_text(
        str(scd_report.get("formatted_txt", "")),
        encoding="utf-8",
    )
    json_payload = {
        key: value for key, value in scd_report.items() if key != "formatted_txt"
    }
    (diagnostics_dir / "scd_only.json").write_text(
        json.dumps(
            json_payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def _run_speaker(
    speaker_owner: Any,
    normalized: Path,
    profile_enabled: bool,
    speaker_count: int | None = None,
) -> tuple[tuple[SpeakerSegment, ...], dict[str, object]]:
    profiled = getattr(speaker_owner, "diarize_with_resource_metrics", None)
    if profile_enabled and callable(profiled):
        try:
            segments, metrics = profiled(normalized, speaker_count=speaker_count)
        except TypeError:
            segments, metrics = profiled(normalized)
        return tuple(segments), dict(metrics)
    try:
        return tuple(speaker_owner.diarize(normalized, speaker_count=speaker_count)), {}
    except TypeError:
        return tuple(speaker_owner.diarize(normalized)), {}


def run_normal_branches(
    normalized: Path,
    asr_owner: Any,
    speaker_owner: Any,
    profile_enabled: bool = False,
    nemotron_future: Any = None,
    vad_prefetch_future: Any = None,
    speaker_count: int | None = None,
    *,
    enable_coverage_guard: bool = True,
    guard_min_interval_ms: int = 1000,
    min_base_retention_ratio: float = 0.50,
    enable_dynamic_spawning: bool = True,
    spawn_min_total_ms: int = 15000,
    spawn_min_solo_ratio: float = 0.70,
    spawn_max_concurrent_ratio: float = 0.25,
    tracklet_reassembly: bool = True,
    stage_callback: Callable[[str], None] | None = None,
    asr_progress_callback: Callable[[dict[str, object]], None] | None = None,
) -> NormalBranchResult:
    """Run diarization first, then transcribe each speaker segment as a VAD segment."""

    branch_metrics: dict[str, dict[str, object]] = {}

    def measure(name: str, operation: Callable[..., Any], *args: Any) -> Any:
        started_at = perf_counter()
        try:
            return operation(*args)
        finally:
            ended_at = perf_counter()
            branch_metrics[name] = {
                "started_at_monotonic": started_at,
                "ended_at_monotonic": ended_at,
                "seconds": ended_at - started_at,
            }

    if stage_callback is not None:
        stage_callback("diarization")
    speaker_segments, speaker_metrics = measure(
        "diarization",
        _run_speaker,
        speaker_owner,
        Path(normalized),
        profile_enabled,
        speaker_count,
    )
    if speaker_metrics:
        branch_metrics["diarization"]["memory"] = speaker_metrics

    nemotron_segments: tuple[SpeakerSegment, ...] = ()
    noisy_intervals_ms: tuple[tuple[int, int], ...] = ()
    channel_flip_timestamps_ms: tuple[int, ...] = ()
    nem_seconds = 0.0
    refine_stats: dict[str, int] | None = None
    if nemotron_future is not None:
        if stage_callback is not None:
            stage_callback("nemotron_refinement")
        from .segment_refiner import refine_segments_with_nemotron

        refine_start = perf_counter()
        nem_res = nemotron_future.result()
        if len(nem_res) == 3:
            nemotron_segments, nem_seconds, nemotron_metrics = nem_res
        else:
            nemotron_segments, nem_seconds = nem_res
            nemotron_metrics = {}
        noisy_intervals_ms, channel_flip_timestamps_ms = (
            _extract_nemotron_acoustic_signals(nemotron_metrics)
        )
        channel_embedding_scorer = None
        if tracklet_reassembly:
            channel_maker = getattr(
                speaker_owner, "make_channel_embedding_scorer", None
            )
            if callable(channel_maker):
                channel_embedding_scorer = channel_maker(
                    Path(normalized), speaker_segments
                )
        try:
            refined_segments, refiner_stats = refine_segments_with_nemotron(
                speaker_segments,
                nemotron_segments,
                enable_dynamic_spawning=enable_dynamic_spawning,
                spawn_min_total_ms=spawn_min_total_ms,
                spawn_min_solo_ratio=spawn_min_solo_ratio,
                spawn_max_concurrent_ratio=spawn_max_concurrent_ratio,
                enable_coverage_guard=enable_coverage_guard,
                guard_min_interval_ms=guard_min_interval_ms,
                min_base_retention_ratio=min_base_retention_ratio,
                channel_embedding_scorer=channel_embedding_scorer,
            )
        finally:
            channel_embedding_scorer = None
        speaker_segments = refined_segments
        refine_stats = dict(refiner_stats)
        branch_metrics["nemotron_refinement"] = {
            "refine_seconds": perf_counter() - refine_start,
            "nemotron_worker_seconds": nem_seconds,
            "tracklet_reassembly": tracklet_reassembly,
            "splits": refiner_stats.get("splits", 0),
            "inserted_count": refiner_stats.get("inserted_count", 0),
        }

    if stage_callback is not None:
        stage_callback("asr")
    if vad_prefetch_future is not None:
        if asr_progress_callback is not None:
            asr_progress_callback({"subphase": "vad"})
        wait_started = perf_counter()
        global_vad_segments, worker_seconds = vad_prefetch_future.result()
        branch_metrics["vad_prefetch"] = {
            "worker_seconds": float(worker_seconds),
            "join_wait_seconds": perf_counter() - wait_started,
            "global_segment_count": len(global_vad_segments),
            "used_for_long_segments": any(
                segment.end_ms - segment.start_ms > 10_000
                for segment in speaker_segments
            ),
        }

    asr_kwargs: dict[str, Any] = {}
    if asr_progress_callback is not None:
        try:
            asr_params = inspect.signature(asr_owner.transcribe).parameters
        except (TypeError, ValueError):
            asr_params = {}
        if "progress_callback" in asr_params:
            asr_kwargs["progress_callback"] = asr_progress_callback
    asr_result: AsrResult = measure(
        "asr",
        lambda: asr_owner.transcribe(
            Path(normalized),
            [[segment.start_ms, segment.end_ms] for segment in speaker_segments],
            **asr_kwargs,
        ),
    )
    asr_response = getattr(asr_owner, "last_response", {})
    if isinstance(asr_response, dict):
        metrics = asr_response.get("metrics")
        if isinstance(metrics, dict):
            if isinstance(metrics.get("scheduler"), dict):
                branch_metrics["asr"]["scheduler"] = metrics["scheduler"]
            if isinstance(metrics.get("parallel"), dict):
                branch_metrics["asr"]["parallel"] = metrics["parallel"]
    return NormalBranchResult(
        asr_result=asr_result,
        speaker_segments=speaker_segments,
        speaker_metrics=speaker_metrics,
        branch_metrics=branch_metrics,
        nemotron_segments=nemotron_segments,
        noisy_intervals_ms=noisy_intervals_ms,
        channel_flip_timestamps_ms=channel_flip_timestamps_ms,
        nemotron_worker_seconds=nem_seconds,
        refine_stats=refine_stats,
    )


def run_nemotron_branches(
    normalized: Path,
    asr_owner: Any,
    speaker_owner: Any,
    crop_dir: Path | None = None,
    profile_enabled: bool = False,
    overlap_preparation: OverlapPreparation | None = None,
    min_score: float = 0.5,
    min_margin: float = 0.05,
    min_rms: float = 0.005,
) -> tuple[NormalBranchResult, tuple[Any, ...], CropPlan]:
    """Keep Nemotron speaker intervals and AED crop paths independent."""
    branch_metrics: dict[str, dict[str, object]] = {}
    speaker_started = perf_counter()
    segments, speaker_metrics = _run_speaker(
        speaker_owner, Path(normalized), profile_enabled
    )
    branch_metrics["diarization"] = {
        "seconds": perf_counter() - speaker_started,
    }
    if speaker_metrics:
        branch_metrics["diarization"]["memory"] = speaker_metrics
    if not segments:
        raise TranscriptionError(
            "Nemotron speaker diarization returned no segments"
        )
    crop_started = perf_counter()
    worker0 = getattr(asr_owner, "worker0", None)
    refine_vad = getattr(worker0, "refine_vad", None)
    crop_plan = build_crop_plan(
        Path(normalized),
        segments,
        crop_dir,
        refine_vad if callable(refine_vad) else None,
        overlap_preparation=overlap_preparation,
        min_score=min_score,
        min_margin=min_margin,
        min_rms=min_rms,
    )
    branch_metrics["crops"] = {
        "seconds": perf_counter() - crop_started,
        "count": len(crop_plan.crops),
    }
    transcribe_crops = getattr(asr_owner, "transcribe_crops", None)
    if not callable(transcribe_crops):
        raise TranscriptionError(
            "resident FireRed owner does not support independent AED crops"
        )
    asr_started = perf_counter()
    crop_results = transcribe_crops(crop_plan)
    asr_result, attributed = attribute_crop_results(
        tuple(crop_results), segments, crop_plan.duration_ms
    )
    branch_metrics["asr"] = {
        "seconds": perf_counter() - asr_started,
    }
    response = getattr(asr_owner, "last_response", {})
    if isinstance(response, dict):
        metrics = response.get("metrics")
        if isinstance(metrics, dict):
            for key in ("scheduler", "parallel"):
                if isinstance(metrics.get(key), dict):
                    branch_metrics["asr"][key] = metrics[key]
    return (
        NormalBranchResult(
            asr_result,
            segments,
            speaker_metrics,
            branch_metrics,
        ),
        attributed,
        crop_plan,
    )


@dataclass(slots=True)
class _QueuedJob:
    request: ServiceRequest
    future: Future[dict[str, object]]


class DaemonService:
    """Serialize accepted service jobs and drain them on shutdown.

    Network handlers only submit work to this object.  The single consumer is
    deliberately the only caller of ``run_job`` so model ownership remains
    confined to one daemon thread.
    """

    def __init__(
        self,
        queue_limit: int,
        run_job: Callable[[ServiceRequest], dict[str, object]],
    ):
        if queue_limit <= 0:
            raise ValueError("service queue_limit must be positive")
        self._queue: queue.Queue[_QueuedJob] = queue.Queue(maxsize=queue_limit)
        self._run_job = run_job
        self._futures: dict[str, Future[dict[str, object]]] = {}
        self._pending_order: deque[str] = deque()
        self._active_job_id: str | None = None
        self._pending_count = 0
        self._lock = threading.Lock()
        self._draining = False
        self._started = False
        self._stopped = threading.Event()
        self._consumer: threading.Thread | None = None
        self.completed_ids: list[str] = []

    @property
    def stopped(self) -> bool:
        return self._stopped.is_set()

    def snapshot(self) -> dict[str, object]:
        """Return queue depth, active job id, and waiting job ids in FIFO order."""
        with self._lock:
            return {
                "queue_depth": self._pending_count,
                "active_job_id": self._active_job_id,
                "queued_job_ids": list(self._pending_order),
            }

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            if self._draining:
                self._stopped.set()
                return
            self._started = True
            self._consumer = threading.Thread(
                target=self._consume,
                name="funasr-transcriber-service",
                daemon=True,
            )
            self._consumer.start()

    def submit(self, request: ServiceRequest) -> Future[dict[str, object]]:
        future, _ = self.accept(request)
        return future

    def accept(self, request: ServiceRequest) -> tuple[Future[dict[str, object]], int]:
        """Accept one FIFO job and return its future plus current work depth."""

        with self._lock:
            existing = self._futures.get(request.identifier)
            if existing is not None:
                return existing, self._pending_count
            if self._draining:
                raise ServiceBusyError("service is draining and accepts no new jobs")
            if not self._started:
                raise RuntimeError("service has not started")
            future: Future[dict[str, object]] = Future()
            try:
                self._queue.put_nowait(_QueuedJob(request, future))
            except queue.Full as exc:
                raise ServiceBusyError("service queue is full") from exc
            self._futures[request.identifier] = future
            self._pending_order.append(request.identifier)
            self._pending_count += 1
            return future, self._pending_count

    def result_for(self, job_id: str) -> Future[dict[str, object]]:
        with self._lock:
            future = self._futures.get(job_id)
        if future is None:
            raise ServiceProtocolError(f"unknown service job: {job_id}")
        return future

    def request_stop(self) -> None:
        """Reject new jobs, then let the sole consumer finish accepted work."""

        with self._lock:
            self._draining = True
            if not self._started:
                self._stopped.set()

    def wait_stopped(self, timeout: float | None = None) -> bool:
        return self._stopped.wait(timeout)

    def _consume(self) -> None:
        try:
            while True:
                try:
                    queued = self._queue.get(timeout=0.05)
                except queue.Empty:
                    with self._lock:
                        if self._draining:
                            return
                    continue
                with self._lock:
                    try:
                        self._pending_order.remove(queued.request.identifier)
                    except ValueError:
                        pass
                    self._active_job_id = queued.request.identifier
                try:
                    result = self._run_job(queued.request)
                except BaseException as exc:
                    queued.future.set_exception(exc)
                else:
                    self.completed_ids.append(queued.request.identifier)
                    queued.future.set_result(result)
                finally:
                    with self._lock:
                        self._active_job_id = None
                        self._pending_count -= 1
                    self._queue.task_done()
        finally:
            self._stopped.set()


class JobProgressTracker:
    """Thread-safe stage and AED-batch progress tracker for the active job."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: dict[str, object] | None = None

    def start_job(
        self,
        job_id: str,
        input_audio: str,
        stages: tuple[str, ...],
    ) -> None:
        now = monotonic()
        first_stage = stages[0] if stages else "normalize"
        with self._lock:
            self._state = {
                "job_id": job_id,
                "input_audio": input_audio,
                "stages": stages,
                "stage": first_stage,
                "stage_index": 1,
                "stage_total": len(stages),
                "started_at": now,
                "stage_started_at": now,
                "audio_duration_ms": None,
                "subphase": None,
                "aed_batch_done": None,
                "aed_batch_total": None,
                "aed_speech_ms_done": None,
                "aed_speech_ms_total": None,
                "crop_done": None,
                "crop_total": None,
            }

    def set_audio_duration_ms(self, duration_ms: int) -> None:
        with self._lock:
            if self._state is not None:
                self._state["audio_duration_ms"] = int(duration_ms)

    def enter_stage(self, stage: str) -> None:
        now = monotonic()
        with self._lock:
            if self._state is None:
                return
            stages: tuple[str, ...] = self._state["stages"]  # type: ignore[assignment]
            try:
                stage_index = stages.index(stage) + 1
            except ValueError:
                stage_index = int(self._state["stage_index"])  # type: ignore[arg-type]
            self._state["stage"] = stage
            self._state["stage_index"] = stage_index
            self._state["stage_started_at"] = now
            self._state["subphase"] = None
            self._state["aed_batch_done"] = None
            self._state["aed_batch_total"] = None
            self._state["aed_speech_ms_done"] = None
            self._state["aed_speech_ms_total"] = None
            self._state["crop_done"] = None
            self._state["crop_total"] = None

    def update_asr_progress(
        self,
        payload: dict[str, object],
        *,
        crop_done: int | None = None,
        crop_total: int | None = None,
    ) -> None:
        with self._lock:
            if self._state is None:
                return
            if "subphase" in payload:
                self._state["subphase"] = payload["subphase"]
            for src_key, dst_key in (
                ("batch_done", "aed_batch_done"),
                ("batch_total", "aed_batch_total"),
                ("speech_ms_done", "aed_speech_ms_done"),
                ("speech_ms_total", "aed_speech_ms_total"),
            ):
                if src_key in payload and payload[src_key] is not None:
                    self._state[dst_key] = int(payload[src_key])  # type: ignore[arg-type]
            if crop_done is not None:
                self._state["crop_done"] = int(crop_done)
            if crop_total is not None:
                self._state["crop_total"] = int(crop_total)

    def clear_job(self, job_id: str) -> None:
        with self._lock:
            if self._state is not None and self._state.get("job_id") == job_id:
                self._state = None

    def snapshot(self) -> dict[str, object] | None:
        now = monotonic()
        with self._lock:
            if self._state is None:
                return None
            started_at = float(self._state["started_at"])  # type: ignore[arg-type]
            stage_started_at = float(self._state["stage_started_at"])  # type: ignore[arg-type]
            return {
                "job_id": self._state["job_id"],
                "input_audio": self._state["input_audio"],
                "audio_duration_ms": self._state["audio_duration_ms"],
                "stage": self._state["stage"],
                "stage_index": self._state["stage_index"],
                "stage_total": self._state["stage_total"],
                "elapsed_seconds": round(max(0.0, now - started_at), 3),
                "stage_elapsed_seconds": round(
                    max(0.0, now - stage_started_at), 3
                ),
                "subphase": self._state["subphase"],
                "aed_batch_done": self._state["aed_batch_done"],
                "aed_batch_total": self._state["aed_batch_total"],
                "aed_speech_ms_done": self._state["aed_speech_ms_done"],
                "aed_speech_ms_total": self._state["aed_speech_ms_total"],
                "crop_done": self._state["crop_done"],
                "crop_total": self._state["crop_total"],
            }


class _ThreadingUnixStreamServer(
    socketserver.ThreadingMixIn,
    socketserver.UnixStreamServer,
):
    daemon_threads = True


class _ServiceRequestHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        host: ServiceSocketServer = self.server.service_host  # type: ignore[attr-defined]
        identifier = ""
        try:
            request = parse_request(read_message(self.rfile))
            identifier = request.identifier
            if request.action == "health":
                extra_health = (
                    host.health_getter()
                    if host.health_getter is not None
                    else {}
                )
                payload: dict[str, object] = {
                    "id": identifier,
                    "ok": True,
                    "terminal": True,
                    "status": "ready",
                    **host.daemon.snapshot(),
                    **extra_health,
                }
            elif request.action == "progress":
                active_job = (
                    host.progress_getter()
                    if host.progress_getter is not None
                    else None
                )
                payload = {
                    "id": identifier,
                    "ok": True,
                    "terminal": True,
                    **host.daemon.snapshot(),
                    "active_job": active_job,
                }
            elif request.action == "submit":
                if request.config_fingerprint != host.config_fingerprint:
                    raise ServiceProtocolError(
                        "service configuration is incompatible; stop it first"
                    )
                _, queue_depth = host.daemon.accept(request)
                payload = {
                    "id": identifier,
                    "ok": True,
                    "terminal": False,
                    "status": "accepted",
                    "job_id": request.identifier,
                    "queue_depth": queue_depth,
                }
            elif request.action == "wait":
                if request.job_id is None:
                    raise ServiceProtocolError("wait job_id must not be empty")
                result = host.daemon.result_for(request.job_id).result()
                payload = {
                    "id": identifier,
                    "ok": True,
                    "terminal": True,
                    "status": "completed",
                    "job_id": request.job_id,
                    "result": result,
                }
            elif request.action == "stop":
                host.daemon.request_stop()
                payload = {
                    "id": identifier,
                    "ok": True,
                    "terminal": True,
                    "status": "draining",
                }
                host.watch_for_stop()
            else:
                raise ServiceProtocolError(
                    f"unsupported service action: {request.action}"
                )
        except Exception as exc:
            payload = {
                "id": identifier,
                "ok": False,
                "terminal": True,
                "error": str(exc),
            }
        self.wfile.write(encode_message(payload))
        self.wfile.flush()


class ServiceSocketServer:
    """Threaded Unix-socket front end for a single ``DaemonService`` owner."""

    def __init__(
        self,
        paths: ServicePaths,
        daemon: DaemonService,
        config_fingerprint: str,
        remove_socket_on_close: bool = True,
        health_getter: Callable[[], dict[str, object]] | None = None,
        progress_getter: Callable[[], dict[str, object] | None] | None = None,
    ):
        self.paths = paths
        self.daemon = daemon
        self.config_fingerprint = str(config_fingerprint)
        self._remove_socket_on_close = remove_socket_on_close
        self.health_getter = health_getter
        self.progress_getter = progress_getter
        self._server: _ThreadingUnixStreamServer | None = None
        self._thread: threading.Thread | None = None
        self._watcher: threading.Thread | None = None
        self._lock = threading.Lock()
        self._closed = False

    def start(self) -> None:
        with self._lock:
            if self._server is not None:
                return
            if self._closed:
                raise RuntimeError("service socket server is closed")
            self.paths.directory.mkdir(parents=True, exist_ok=True)
            if not self.paths.uses_abstract_socket and self.paths.socket.exists():
                raise ServiceProtocolError(
                    f"service socket already exists: {self.paths.socket}"
                )
            self.daemon.start()
            server = _ThreadingUnixStreamServer(
                self.paths.socket_address,
                _ServiceRequestHandler,
            )
            server.service_host = self  # type: ignore[attr-defined]
            self._server = server
            self._thread = threading.Thread(
                target=server.serve_forever,
                name="funasr-transcriber-socket",
                daemon=True,
            )
            self._thread.start()

    def watch_for_stop(self) -> None:
        with self._lock:
            if self._watcher is not None:
                return
            self._watcher = threading.Thread(
                target=self._close_after_drain,
                name="funasr-transcriber-stop",
                daemon=True,
            )
            self._watcher.start()

    def _close_after_drain(self) -> None:
        self.daemon.wait_stopped()
        self.close()

    def close(self) -> None:
        self.daemon.request_stop()
        self.daemon.wait_stopped()
        with self._lock:
            if self._closed:
                return
            self._closed = True
            server = self._server
            thread = self._thread
        if server is not None:
            server.shutdown()
            server.server_close()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1)
        if self._remove_socket_on_close and not self.paths.uses_abstract_socket:
            self.paths.socket.unlink(missing_ok=True)


class ServiceJobRunner:
    """Run one queued request against the daemon's resident normal owners."""

    def __init__(
        self,
        config: Any,
        hot_host: HotModelHost,
        probe: Callable[..., Any] = probe_audio,
        normalize: Callable[..., Any] = normalize_audio,
        overlap_factory: Callable[[Path], Any] | None = None,
        temporary_diarizer_factory: Callable[[], Any] | None = None,
        temporary_asr_factory: Callable[[Path], Any] | None = None,
        gpu_sampler: Callable[[str], Any] | None = query_gpu,
        sampler_factory: Callable[..., Any] = ResourceSampler,
        nemotron_factory: Callable[[], Any] | None = None,
        llm_corrector_factory: Callable[[], Any] | None = None,
    ):
        self.config = config
        self.hot_host = hot_host
        self._probe = probe
        self._normalize = normalize
        self._overlap_factory = overlap_factory or self._default_overlap_factory
        self._temporary_diarizer_factory = (
            temporary_diarizer_factory or self._default_temporary_diarizer
        )
        self._temporary_asr_factory = (
            temporary_asr_factory or self._default_temporary_asr
        )
        self._gpu_sampler = gpu_sampler
        self._sampler_factory = sampler_factory
        self._nemotron_factory = (
            nemotron_factory or self._default_nemotron_factory
        )
        self._llm_corrector_factory = (
            llm_corrector_factory or self._default_llm_corrector_factory
        )
        self._active_overlap_pid: int | None = None
        self._active_nemotron_pid: int | None = None
        self._capture_overlap_pid = False
        self._progress = JobProgressTracker()

    def active_job_progress(self) -> dict[str, object] | None:
        return self._progress.snapshot()

    @staticmethod
    def _staging_output_dir(output_dir: Path, request_id: str) -> Path:
        return output_dir.with_name(f".{output_dir.name}.staging-{request_id}")

    def _default_overlap_factory(self, job_dir: Path) -> SubprocessOverlapPreparer:
        worker = JsonOverlapWorkerClient(
            worker_python=self.config.overlap.worker_python,
            worker_script=Path(__file__).with_name("overlap_worker.py"),
            work_dir=job_dir / "overlap-requests",
            timeout_seconds=self.config.overlap.timeout_seconds,
        )
        return SubprocessOverlapPreparer(
            worker=worker,
            diarizer=None,
            min_score=self.config.overlap.speaker_match_min_score,
            min_margin=self.config.overlap.speaker_match_min_margin,
            min_rms=self.config.overlap.track_min_rms,
            detector_model=self.config.overlap.detector_model,
            hf_token_env=self.config.overlap.hf_token_env,
            device="cuda:0",
            output_dir=job_dir / "overlap-output",
            cache_dir=Path(self.config.paths.model_dir) / "huggingface",
            on_worker_started=(
                self._record_overlap_started
                if self._capture_overlap_pid
                else None
            ),
            on_worker_finished=(
                self._record_overlap_finished
                if self._capture_overlap_pid
                else None
            ),
        )

    def _record_overlap_started(self, pid: int) -> None:
        self._active_overlap_pid = int(pid)

    def _record_overlap_finished(self, pid: int) -> None:
        if self._active_overlap_pid == int(pid):
            self._active_overlap_pid = None

    def _default_temporary_diarizer(self) -> Any:
        from .speaker_diarization import SpeakerDiarizer

        return SpeakerDiarizer.from_config(self.config)

    def _default_nemotron_factory(self) -> Any:
        from .nemotron_client import NemotronWorkerClient

        return NemotronWorkerClient(
            worker_python=self.config.nemotron.worker_python,
            model_dir=self.config.paths.model_dir,
            timeout_seconds=self.config.nemotron.timeout_seconds,
            stderr_log_path=(
                self.config.paths.work_dir / "service" / "nemotron-worker.log"
            ),
        )

    def _default_llm_corrector_factory(self) -> Any:
        from .llm_corrector import DeepSeekCorrector

        return DeepSeekCorrector(self.config.llm)

    def _create_llm_corrector(self, request: ServiceRequest) -> Any:
        overrides: dict[str, Any] = {}
        if request.llm_model:
            overrides["model"] = request.llm_model
        if request.llm_provider:
            overrides["provider"] = request.llm_provider
        elif request.llm_model:
            m_lower = str(request.llm_model).lower()
            if "deepseek" in m_lower:
                overrides["provider"] = "deepseek"
            elif "mimo" in m_lower:
                overrides["provider"] = "mimo"
            elif "qwen" in m_lower or "dashscope" in m_lower:
                overrides["provider"] = "dashscope"

        provider = overrides.get("provider", self.config.llm.provider)
        if provider == "openai_compatible" and not request.llm_base_url:
            raise TranscriptionError(
                "llm_base_url is required for openai_compatible"
            )
        if request.llm_base_url:
            overrides["base_url"] = request.llm_base_url
        elif provider == "deepseek" and "deepseek" not in self.config.llm.base_url:
            overrides["base_url"] = "https://api.deepseek.com"
        elif provider == "mimo" and "mimo" not in self.config.llm.base_url:
            overrides["base_url"] = "https://token-plan-cn.xiaomimimo.com/v1"
        elif provider in {"dashscope", "qwen"} and "dashscope" not in self.config.llm.base_url:
            overrides["base_url"] = "https://dashscope.aliyuncs.com/compatible-mode/v1"

        if request.llm_api_key:
            overrides["api_key"] = request.llm_api_key
        elif "provider" in overrides:
            if provider == "deepseek":
                overrides["api_key_env"] = "DEEPSEEK_API_KEY"
            elif provider == "mimo":
                overrides["api_key_env"] = "MIMO_API_KEY"
            elif provider in {"dashscope", "qwen"}:
                overrides["api_key_env"] = "DASHSCOPE_API_KEY"

        if overrides:
            from dataclasses import replace
            from .llm_corrector import DeepSeekCorrector

            custom_llm_config = replace(self.config.llm, **overrides)
            return DeepSeekCorrector(custom_llm_config)

        return self._llm_corrector_factory()

    def _default_temporary_asr(self, job_dir: Path) -> Any:
        from .firered_client import FireRedWorkerClient

        return FireRedWorkerClient(
            worker_python=self.config.asr.worker_python,
            model_root=self.config.paths.model_dir,
            device="cuda:0",
            timeout_seconds=self.config.asr.timeout_seconds,
            stderr_log_path=job_dir / "overlap-firered-worker.log",
            use_half=self.config.asr.use_half,
            warmup_audio=(
                Path(self.config.paths.model_dir)
                / "fireredasr2s"
                / "source"
                / "assets"
                / "hello_zh.wav"
            ),
        )

    def _owned_pid_getters(self) -> dict[str, Callable[[], int | None]]:
        def service_pid() -> int:
            return os.getpid()

        def speaker_pid() -> int:
            owner = self.hot_host.speaker_owner
            pid = getattr(owner, "pid", None)
            return pid if isinstance(pid, int) and pid > 0 else os.getpid()

        def aed_pid(index: int) -> int | None:
            owner = self.hot_host.asr_owner
            pids = getattr(owner, "pids", ())
            if index < len(pids):
                pid = pids[index]
            else:
                pid = getattr(owner, "pid", None) if index == 0 else None
            return pid if isinstance(pid, int) and pid > 0 else None

        def punc_pid() -> int | None:
            owner = self.hot_host.asr_owner
            punc_owner = getattr(owner, "punc_owner", None)
            pid = getattr(punc_owner, "pid", None)
            if pid is None and punc_owner is None:
                pid = getattr(owner, "pid", None)
            return pid if isinstance(pid, int) and pid > 0 else None

        return {
            "service": service_pid,
            "speaker": speaker_pid,
            "aed_worker_0": lambda: aed_pid(0),
            "aed_worker_1": lambda: aed_pid(1),
            "punc_worker": punc_pid,
            "overlap_worker": lambda: self._active_overlap_pid,
            "nemotron_worker": lambda: self._active_nemotron_pid,
        }

    @staticmethod
    def _diagnostics_level(request: ServiceRequest) -> str:
        level = str(getattr(request, "diagnostics_level", "basic")).lower()
        if request.profile_resources and level == "basic":
            return "resources"
        return level

    def _start_resource_sampler(
        self,
        request: ServiceRequest,
        diagnostics_level: str,
    ) -> Any | None:
        if diagnostics_level not in {"resources", "deep"}:
            return None
        sampler = self._sampler_factory(
            "cuda:0",
            self.config.diagnostics.sampling_interval_ms,
            self._owned_pid_getters(),
            trace_enabled=diagnostics_level == "deep",
        )
        sampler.start()
        return sampler

    def _finish_resource_profile(
        self,
        sampler: Any,
        branches: NormalBranchResult,
        diagnostics: Any,
        *,
        include_model_inventory: bool,
        include_memory_trace: bool = False,
    ) -> None:
        snapshot = dict(sampler.stop())
        diagnostics.resource_profile = {
            "enabled": True,
            **snapshot,
            "branches": compact_scheduler_summary(branches.branch_metrics),
            "uncertainty": {
                "driver_memory_unit": "MiB",
                "pid_observed": dict(snapshot.get("pid_observed") or {}),
            },
        }
        if include_memory_trace:
            parallel = branches.branch_metrics.get("asr", {}).get("parallel")
            trace_stage = getattr(sampler, "trace_stage", None)
            if callable(trace_stage) and isinstance(parallel, dict):
                started = parallel.get("aed_started_at_monotonic")
                ended = parallel.get("aed_ended_at_monotonic")
                memory = parallel.get("memory")
                budget = (
                    memory.get("dispatch_transient_budget_mib")
                    if isinstance(memory, dict)
                    else None
                )
                if isinstance(started, (int, float)) and isinstance(
                    ended, (int, float)
                ):
                    diagnostics.resource_profile["aed_memory_trace"] = (
                        trace_stage(
                            float(started),
                            float(ended),
                            effective_budget_mib=(
                                int(budget)
                                if isinstance(budget, (int, float))
                                else None
                            ),
                            safety_margin_mib=(
                                int(self.config.asr.gpu_safety_margin_mib)
                            ),
                        )
                    )
        if include_model_inventory:
            diagnostics.resource_profile["inventories"] = dict(
                getattr(self.hot_host, "inventories", {})
            )

    def _run_nemotron_pipeline(
        self,
        normalized: Path,
        job_dir: Path,
        diagnostics: Any,
        overlap_enabled: bool,
        profile_enabled: bool,
        aed_budget_fraction: float = 1.0,
        speaker_count: int | None = None,
    ) -> tuple[NormalBranchResult, tuple[Any, ...], CropPlan]:
        speaker_owner = self.hot_host.speaker_owner
        asr_owner = self.hot_host.asr_owner
        branch_metrics: dict[str, dict[str, object]] = {}

        self._progress.enter_stage("diarization")
        speaker_started = perf_counter()
        segments, speaker_metrics = _run_speaker(
            speaker_owner,
            Path(normalized),
            profile_enabled,
            speaker_count=speaker_count,
        )
        branch_metrics["diarization"] = {
            "seconds": perf_counter() - speaker_started,
        }
        if speaker_metrics:
            branch_metrics["diarization"]["memory"] = speaker_metrics
        if not segments:
            raise TranscriptionError(
                "Nemotron speaker diarization returned no segments"
            )

        overlap_preparation: OverlapPreparation | None = None
        if overlap_enabled:
            overlap_windows = extract_overlap_windows_from_segments(segments)
            if overlap_windows:
                self._progress.enter_stage("overlap")
                overlap_started = perf_counter()
                before_release = (
                    self._gpu_sampler("cuda:0")
                    if self._gpu_sampler is not None
                    else None
                )
                self.hot_host.close()
                try:
                    if before_release is not None and self._gpu_sampler is not None:
                        after_release = self._gpu_sampler("cuda:0")
                        release_record = build_gpu_stage_record(
                            before_release,
                            after_release,
                            peak_gpu_bytes=None,
                            load_seconds=None,
                            inference_seconds=None,
                        )
                        diagnostics.gpu_stages["hot_release_for_overlap"] = release_record
                        if release_record["released"] is not True:
                            raise TranscriberEnvironmentError(
                                "resident models did not release GPU memory for overlap"
                            )
                    preparer = self._overlap_factory(job_dir)
                    separated = preparer.separate_windows(
                        normalized, overlap_windows
                    )
                    temporary_diarizer = _create_and_open(
                        self._temporary_diarizer_factory
                    )
                    try:
                        centroids = temporary_diarizer.speaker_centroids(
                            normalized, segments
                        )
                        overlap_preparation = preparer.match_tracks(
                            separated,
                            centroids,
                            temporary_diarizer,
                        )
                    finally:
                        _close_owner(temporary_diarizer)
                finally:
                    self.hot_host.start()
                    asr_owner = self.hot_host.asr_owner
                    if hasattr(asr_owner, "aed_budget_fraction"):
                        asr_owner.aed_budget_fraction = float(aed_budget_fraction)
                branch_metrics["overlap"] = {
                    "seconds": perf_counter() - overlap_started,
                    "windows": len(overlap_windows),
                }

        crop_started = perf_counter()
        worker0 = getattr(asr_owner, "worker0", None)
        refine_vad = getattr(worker0, "refine_vad", None)
        crop_plan = build_crop_plan(
            Path(normalized),
            segments,
            None,
            refine_vad if callable(refine_vad) else None,
            overlap_preparation=overlap_preparation,
            min_score=self.config.overlap.speaker_match_min_score,
            min_margin=self.config.overlap.speaker_match_min_margin,
            min_rms=self.config.overlap.track_min_rms,
        )
        branch_metrics["crops"] = {
            "seconds": perf_counter() - crop_started,
            "count": len(crop_plan.crops),
        }

        transcribe_crops = getattr(asr_owner, "transcribe_crops", None)
        if not callable(transcribe_crops):
            raise TranscriptionError(
                "resident FireRed owner does not support independent AED crops"
            )
        self._progress.enter_stage("asr")
        asr_started = perf_counter()
        crop_kwargs: dict[str, Any] = {}
        try:
            crop_params = inspect.signature(transcribe_crops).parameters
        except (TypeError, ValueError):
            crop_params = {}
        if "progress_callback" in crop_params:
            crop_kwargs["progress_callback"] = self._progress.update_asr_progress
        crop_results = transcribe_crops(crop_plan, **crop_kwargs)
        asr_result, attributed = attribute_crop_results(
            tuple(crop_results), segments, crop_plan.duration_ms
        )
        branch_metrics["asr"] = {
            "seconds": perf_counter() - asr_started,
        }
        response = getattr(asr_owner, "last_response", {})
        if isinstance(response, dict):
            metrics = response.get("metrics")
            if isinstance(metrics, dict):
                for key in ("scheduler", "parallel"):
                    if isinstance(metrics.get(key), dict):
                        branch_metrics["asr"][key] = metrics[key]
        return (
            NormalBranchResult(
                asr_result,
                segments,
                speaker_metrics,
                branch_metrics,
            ),
            attributed,
            crop_plan,
        )

    def _run_overlap_enhancement(
        self,
        normalized: Path,
        attributed: tuple[Any, ...],
        speaker_segments: tuple[SpeakerSegment, ...],
        job_dir: Path,
        diagnostics: Any,
    ) -> OverlapEnhancement:
        is_nemotron = self.config.diarization.backend == "nemotron3"
        nemotron_windows: tuple[dict[str, Any], ...] | None = None
        if is_nemotron:
            nemotron_windows = extract_overlap_windows_from_segments(
                speaker_segments
            )
            if not nemotron_windows:
                return OverlapEnhancement(attributed, (), False)

        speaker_owner = self.hot_host.speaker_owner
        centroid_provider = (
            getattr(speaker_owner, "speaker_centroids", None)
            if speaker_owner is not None
            else None
        )
        centroids = (
            centroid_provider(normalized, speaker_segments)
            if callable(centroid_provider)
            else None
        )
        before_release = (
            self._gpu_sampler("cuda:0") if self._gpu_sampler is not None else None
        )
        self.hot_host.close()
        try:
            if before_release is not None and self._gpu_sampler is not None:
                after_release = self._gpu_sampler("cuda:0")
                release_record = build_gpu_stage_record(
                    before_release,
                    after_release,
                    peak_gpu_bytes=None,
                    load_seconds=None,
                    inference_seconds=None,
                )
                diagnostics.gpu_stages["hot_release_for_overlap"] = release_record
                if release_record["released"] is not True:
                    raise TranscriberEnvironmentError(
                        "resident models did not release GPU memory for overlap"
                    )
            preparer = self._overlap_factory(job_dir)
            if nemotron_windows is not None:
                separated = preparer.separate_windows(
                    normalized, nemotron_windows
                )
            else:
                separated = preparer.detect_and_separate(normalized)
            temporary_diarizer = _create_and_open(
                self._temporary_diarizer_factory
            )
            try:
                if centroids is None:
                    centroids = temporary_diarizer.speaker_centroids(
                        normalized, speaker_segments
                    )
                preparation: OverlapPreparation = preparer.match_tracks(
                    separated,
                    centroids,
                    temporary_diarizer,
                )
            finally:
                _close_owner(temporary_diarizer)
            if not any(window.tracks for window in preparation.windows):
                return apply_prepared_overlap(
                    preparation,
                    attributed,
                    _NoTrackAsr(),
                    self.config.overlap.speaker_match_min_score,
                    self.config.overlap.speaker_match_min_margin,
                )
            temporary_asr = _create_and_open(
                lambda: self._temporary_asr_factory(job_dir)
            )
            try:
                return apply_prepared_overlap(
                    preparation,
                    attributed,
                    temporary_asr,
                    self.config.overlap.speaker_match_min_score,
                    self.config.overlap.speaker_match_min_margin,
                )
            finally:
                _close_owner(temporary_asr)
        finally:
            self.hot_host.start()

    def run(self, request: ServiceRequest) -> dict[str, object]:
        if request.action != "submit":
            raise ValueError("service job runner requires a submit request")
        if request.input_audio is None or request.output_dir is None:
            raise ValueError("submit request is missing audio or output path")

        input_audio = Path(request.input_audio).expanduser().resolve()
        output_dir = Path(request.output_dir).expanduser().resolve()
        if output_dir.exists() and not request.overwrite:
            raise OutputError(f"output already exists: {output_dir}")
        work_dir = Path(self.config.paths.work_dir).expanduser().resolve()
        job_dir = work_dir / f"job-{request.identifier}"
        staging_dir = self._staging_output_dir(output_dir, request.identifier)
        if job_dir.exists():
            raise OutputError(f"service job directory already exists: {job_dir}")
        job_dir.mkdir(parents=True, exist_ok=False)
        sampler: Any | None = None
        profile_finished = False
        cleanup_attempted = False
        previous_budget_fraction = 1.0
        diagnostics_level = self._diagnostics_level(request)
        self._capture_overlap_pid = diagnostics_level in {"resources", "deep"}
        if not self.hot_host.started:
            self.hot_host.start()
        use_tracklet_reassembly = bool(
            request.tracklet_reassembly
            if request.tracklet_reassembly is not None
            else self.config.nemotron.tracklet_reassembly
        )
        run_tracklet_pipeline = bool(
            request.nemotron_reassembly
            and self.config.diarization.backend != "nemotron3"
            and use_tracklet_reassembly
            and not request.overlap_enabled
        )
        planned_stages: list[str] = ["normalize", "diarization"]
        if self.config.diarization.backend == "nemotron3":
            if request.overlap_enabled:
                planned_stages.append("overlap")
            planned_stages.extend(["asr", "alignment"])
        else:
            if request.nemotron_reassembly:
                planned_stages.append("nemotron_refinement")
            planned_stages.append("asr")
            planned_stages.append(
                "tracklet_alignment" if run_tracklet_pipeline else "alignment"
            )
            if not run_tracklet_pipeline and request.overlap_enabled:
                planned_stages.append("overlap")
            if request.nemotron_reassembly and not run_tracklet_pipeline:
                planned_stages.append("nemotron_reassembly")
        planned_stages.append("cache_cleanup")
        if request.llm_enabled:
            planned_stages.append("llm_correction")
        planned_stages.append("output")
        self._progress.start_job(
            request.identifier,
            input_audio.name,
            tuple(planned_stages),
        )
        measurement_started = perf_counter()
        sampler = self._start_resource_sampler(request, diagnostics_level)
        try:
            asr_owner = self.hot_host.asr_owner
            speaker_owner = self.hot_host.speaker_owner
            if asr_owner is None or speaker_owner is None:
                raise TranscriptionError("resident model owners are unavailable")
            pipeline = TranscriptionPipeline(self.config)
            diagnostics = pipeline.new_diagnostics()
            warmup = getattr(self.hot_host, "warmup", None)
            warmup_started = perf_counter()
            if callable(warmup):
                warmup_metrics = warmup()
            else:
                warmup_metrics = dict(
                    getattr(self.hot_host, "warmup_metrics", {})
                )
            if not isinstance(warmup_metrics, dict):
                raise TranscriptionError(
                    "resident model warmup returned invalid metrics"
                )
            if bool(warmup_metrics.get("performed")):
                diagnostics.stage_seconds["warmup"] = (
                    perf_counter() - warmup_started
                )
            diagnostics.runtime["warmup"] = dict(warmup_metrics)
            diagnostics.runtime["timing_contract"] = {
                "excluded": ["initial_model_load"],
                "first_job_warmup_included": True,
                "aed_cache_cleanup_included": True,
                "output_publish_included": True,
            }
            diagnostics.runtime["diagnostics_level"] = diagnostics_level
            diagnostics.runtime["speaker_backend"] = (
                self.config.diarization.backend
            )
            input_info = self._probe(
                input_audio,
                self.config.general.max_audio_seconds,
            )
            self._progress.set_audio_duration_ms(input_info.duration_ms)
            normalized = job_dir / "normalized.wav"
            self._progress.enter_stage("normalize")
            self._normalize(
                input_audio,
                normalized,
                self.config.general.max_audio_seconds,
            )
            previous_budget_fraction = getattr(
                asr_owner, "aed_budget_fraction", 1.0
            )
            if hasattr(asr_owner, "aed_budget_fraction"):
                asr_owner.aed_budget_fraction = float(
                    request.aed_budget_fraction
                )
            direct_attributed = None
            crop_plan = None
            nemotron_future = None
            nemotron_executor = None
            vad_prefetch_future = None
            vad_prefetch_executor = None
            if (
                request.nemotron_reassembly
                and self.config.diarization.backend != "nemotron3"
            ):
                from concurrent.futures import ThreadPoolExecutor

                def _run_async_nemotron() -> (
                    tuple[tuple[SpeakerSegment, ...], float, dict[str, Any]]
                ):
                    w_start = perf_counter()
                    with self._nemotron_factory() as client:
                        self._active_nemotron_pid = getattr(client, "pid", None)
                        try:
                            segs, metrics = _diarize_with_nemotron_metrics(
                                client, normalized
                            )
                            return segs, perf_counter() - w_start, metrics
                        finally:
                            self._active_nemotron_pid = None

                nemotron_executor = ThreadPoolExecutor(max_workers=1)
                nemotron_future = nemotron_executor.submit(_run_async_nemotron)
                if input_info.duration_ms > 10_000:
                    vad_prefetch_executor = ThreadPoolExecutor(max_workers=1)
                    vad_prefetch_future = _start_vad_prefetch(
                        asr_owner,
                        normalized,
                        input_info.duration_ms,
                        vad_prefetch_executor,
                    )

            effective_speaker_count = (
                request.speaker_count or self.config.diarization.speaker_count
            )
            effective_coverage_guard = (
                request.enable_coverage_guard
                if request.enable_coverage_guard is not None
                else self.config.nemotron.enable_coverage_guard
            )
            effective_guard_min_interval_ms = (
                request.guard_min_interval_ms
                if request.guard_min_interval_ms is not None
                else self.config.nemotron.guard_min_interval_ms
            )
            effective_dynamic_spawning = (
                request.enable_dynamic_spawning
                if request.enable_dynamic_spawning is not None
                else self.config.nemotron.enable_dynamic_spawning
            )
            use_tracklet_reassembly = bool(
                request.tracklet_reassembly
                if request.tracklet_reassembly is not None
                else self.config.nemotron.tracklet_reassembly
            )
            run_tracklet_pipeline = bool(
                request.nemotron_reassembly
                and self.config.diarization.backend != "nemotron3"
                and use_tracklet_reassembly
                and not request.overlap_enabled
            )
            with diagnostics.stage("normal_model_branches"):
                if self.config.diarization.backend == "nemotron3":
                    branches, direct_attributed, crop_plan = (
                        self._run_nemotron_pipeline(
                            normalized,
                            job_dir,
                            diagnostics,
                            request.overlap_enabled,
                            diagnostics_level in {"resources", "deep"},
                            aed_budget_fraction=float(request.aed_budget_fraction),
                            speaker_count=effective_speaker_count,
                        )
                    )
                else:
                    branches = run_normal_branches(
                        normalized,
                        asr_owner,
                        speaker_owner,
                        profile_enabled=diagnostics_level
                        in {"resources", "deep"},
                        nemotron_future=nemotron_future,
                        vad_prefetch_future=vad_prefetch_future,
                        speaker_count=effective_speaker_count,
                        enable_coverage_guard=effective_coverage_guard,
                        guard_min_interval_ms=effective_guard_min_interval_ms,
                        min_base_retention_ratio=self.config.nemotron.min_base_retention_ratio,
                        enable_dynamic_spawning=effective_dynamic_spawning,
                        spawn_min_total_ms=self.config.nemotron.spawn_min_total_ms,
                        spawn_min_solo_ratio=self.config.nemotron.spawn_min_solo_ratio,
                        spawn_max_concurrent_ratio=self.config.nemotron.spawn_max_concurrent_ratio,
                        tracklet_reassembly=use_tracklet_reassembly,
                        stage_callback=self._progress.enter_stage,
                        asr_progress_callback=self._progress.update_asr_progress,
                    )
            for branch_name, branch in branches.branch_metrics.items():
                seconds = branch.get("seconds")
                if isinstance(seconds, (int, float)):
                    diagnostics.stage_seconds[f"normal.{branch_name}"] = float(seconds)
                parallel = branch.get("parallel")
                if isinstance(parallel, dict):
                    for stage_name, stage_seconds in parallel.items():
                        if stage_name == "aed_worker_seconds" and isinstance(
                            stage_seconds, list
                        ):
                            for worker_index, worker_seconds in enumerate(
                                stage_seconds
                            ):
                                if isinstance(worker_seconds, (int, float)):
                                    diagnostics.stage_seconds[
                                        f"normal.asr.aed_worker_{worker_index}"
                                    ] = float(worker_seconds)
                            continue
                        if stage_name.endswith("_seconds") and isinstance(
                            stage_seconds, (int, float)
                        ):
                            diagnostics.stage_seconds[
                                f"normal.asr.{stage_name.removesuffix('_seconds')}"
                            ] = float(stage_seconds)
            scheduler = branches.branch_metrics.get("asr", {}).get("scheduler")
            if isinstance(scheduler, dict):
                diagnostics.scheduler = scheduler
            parallel_metrics = branches.branch_metrics.get("asr", {}).get("parallel")
            if isinstance(parallel_metrics, dict):
                diagnostics.scheduler["parallel"] = parallel_metrics
            vad_prefetch_metrics = branches.branch_metrics.get("vad_prefetch")
            if isinstance(vad_prefetch_metrics, dict):
                diagnostics.runtime["vad_prefetch"] = dict(
                    vad_prefetch_metrics
                )
                wait_seconds = vad_prefetch_metrics.get("join_wait_seconds")
                if isinstance(wait_seconds, (int, float)):
                    diagnostics.stage_seconds["normal.vad_prefetch_wait"] = float(
                        wait_seconds
                    )
            if crop_plan is not None:
                diagnostics.runtime["nemotron"] = dict(
                    self.hot_host.inventories.get("speaker") or {}
                )
                diagnostics.runtime["nemotron"]["speaker_metrics"] = dict(
                    branches.speaker_metrics
                )
                diagnostics.scheduler["speaker_crops"] = {
                    "count": len(crop_plan.crops),
                    "short_count": crop_plan.short_count,
                    "subpiece_count": crop_plan.subpiece_count,
                    "overlap_duration_ms": crop_plan.overlap_duration_ms,
                    "spliced_overlap_count": crop_plan.spliced_overlap_count,
                }
                for warning in crop_plan.warnings:
                    diagnostics.warn(warning)
            if diagnostics_level == "deep":
                write_deep_traces(
                    staging_dir / "diagnostics",
                    diagnostics.scheduler,
                )
            diagnostics.scheduler = compact_scheduler_summary(diagnostics.scheduler)
            if not branches.speaker_segments:
                raise TranscriptionError("speaker diarization returned no segments")
            scd_report: dict[str, object] | None = None
            hybrid_result = None
            if run_tracklet_pipeline:
                self._progress.enter_stage("tracklet_alignment")
                with diagnostics.stage("tracklet_alignment"):
                    tracklet_callables = _build_speaker_tracklet_callables(
                        speaker_owner,
                        normalized,
                        branches.speaker_segments,
                    )
                    try:
                        hybrid_result = align_asr_with_hybrid_diarization(
                            branches.asr_result,
                            branches.speaker_segments,
                            raw_nemotron_segments=branches.nemotron_segments,
                            noisy_intervals_ms=branches.noisy_intervals_ms,
                            channel_flip_timestamps_ms=(
                                branches.channel_flip_timestamps_ms
                            ),
                            turn_merge_gap_ms=(
                                int(
                                    round(
                                        self.config.turns.merge_gap_seconds
                                        * 1000
                                    )
                                )
                                if self.config.turns.clause_merge_enabled
                                else None
                            ),
                            language=self.config.general.language,
                            **tracklet_callables,
                        )
                    finally:
                        tracklet_callables.clear()
                scd_report = hybrid_result.scd_report
                result = pipeline.finish_with_transcript(
                    branches.asr_result,
                    hybrid_result.transcript,
                    diagnostics,
                )
                final_transcript = result.transcript
            else:
                self._progress.enter_stage("alignment")
                if direct_attributed is None:
                    with diagnostics.stage("alignment"):
                        attributed = attribute_by_segment(
                            branches.asr_result.tokens,
                            branches.speaker_segments,
                        )
                else:
                    attributed = direct_attributed

                if (
                    request.overlap_enabled
                    and self.config.diarization.backend != "nemotron3"
                ):
                    self._progress.enter_stage("overlap")
                enhancement = (
                    self._run_overlap_enhancement(
                        normalized,
                        attributed,
                        branches.speaker_segments,
                        job_dir,
                        diagnostics,
                    )
                    if request.overlap_enabled
                    and self.config.diarization.backend != "nemotron3"
                    else None
                )
                result = pipeline.finish(
                    branches.asr_result,
                    attributed,
                    branches.speaker_segments,
                    diagnostics,
                    overlap_enhancement=enhancement,
                )
                final_transcript = result.transcript

            if request.nemotron_reassembly:
                with diagnostics.stage("nemotron_reassembly"):
                    refine_info = branches.branch_metrics.get("nemotron_refinement")
                    if refine_info is not None:
                        nem_diag: dict[str, Any] = {
                            "enabled": True,
                            "refinement_enabled": True,
                            "tracklet_reassembly": bool(
                                refine_info.get(
                                    "tracklet_reassembly",
                                    use_tracklet_reassembly,
                                )
                            ),
                            "splits": refine_info.get("splits", 0),
                            "inserted_count": refine_info.get("inserted_count", 0),
                            "worker_duration_seconds": round(
                                refine_info.get("nemotron_worker_seconds", 0.0), 3
                            ),
                            "duration_seconds": round(
                                refine_info.get("refine_seconds", 0.0), 3
                            ),
                        }
                        if hybrid_result is not None:
                            nem_diag.update(
                                {
                                    "scd_clauses": hybrid_result.clause_count,
                                    "scd_switches": hybrid_result.switch_count,
                                    "scd_turns": len(
                                        hybrid_result.transcript.turns
                                    ),
                                    "tracklet_duration_seconds": round(
                                        hybrid_result.duration_seconds, 3
                                    ),
                                }
                            )
                        diagnostics.runtime["nemotron_reassembly"] = nem_diag
                    else:
                        self._progress.enter_stage("nemotron_reassembly")
                        # Fallback for offline tests or when refinement was not in normal branches
                        nemotron_worker_seconds = 0.0
                        if nemotron_future is not None:
                            nem_res = nemotron_future.result()
                            if len(nem_res) == 3:
                                nemotron_segments, nemotron_worker_seconds, _ = nem_res
                            else:
                                nemotron_segments, nemotron_worker_seconds = nem_res
                        else:
                            w_start = perf_counter()
                            with self._nemotron_factory() as client:
                                self._active_nemotron_pid = getattr(
                                    client, "pid", None
                                )
                                try:
                                    nemotron_segments, _ = _diarize_with_nemotron_metrics(
                                        client, normalized
                                    )
                                    nemotron_worker_seconds = (
                                        perf_counter() - w_start
                                    )
                                finally:
                                    self._active_nemotron_pid = None
                        from .clause_reassembler import reassemble_transcript_with_nemotron

                        reassembly_result = reassemble_transcript_with_nemotron(
                            final_transcript,
                            nemotron_segments,
                            min_interruption_ratio=self.config.nemotron.min_interruption_ratio,
                            min_clause_ms=self.config.nemotron.min_clause_ms,
                            tokens=branches.asr_result.tokens,
                            enable_dynamic_spawning=effective_dynamic_spawning,
                            spawn_min_total_ms=self.config.nemotron.spawn_min_total_ms,
                            spawn_min_solo_ratio=self.config.nemotron.spawn_min_solo_ratio,
                            spawn_max_concurrent_ratio=self.config.nemotron.spawn_max_concurrent_ratio,
                        )
                        final_transcript = reassembly_result.transcript
                        diagnostics.runtime["nemotron_reassembly"] = {
                            "enabled": True,
                            "tracklet_reassembly": False,
                            "worker_duration_seconds": round(
                                nemotron_worker_seconds, 3
                            ),
                            "duration_seconds": round(
                                reassembly_result.duration_seconds, 3
                            ),
                            "interruption_events_count": len(
                                reassembly_result.interruption_events
                            ),
                            "speaker_mapping": reassembly_result.speaker_mapping,
                            "events": [
                                e.to_dict()
                                for e in reassembly_result.interruption_events
                            ],
                        }

            cleanup_owner = self.hot_host.asr_owner
            cleanup = getattr(cleanup_owner, "cleanup_cuda_cache", None)
            if not callable(cleanup):
                raise TranscriptionError(
                    "resident FireRed owner cannot clean CUDA cache"
                )
            self._progress.enter_stage("cache_cleanup")
            cleanup_attempted = True
            cleanup_started = perf_counter()
            cleanup_metrics = cleanup()
            cleanup_seconds = perf_counter() - cleanup_started
            if not isinstance(cleanup_metrics, dict):
                raise TranscriptionError(
                    "resident FireRed owner returned invalid cache cleanup metrics"
                )
            diagnostics.stage_seconds["cache_cleanup"] = cleanup_seconds
            diagnostics.runtime["cache_cleanup"] = dict(cleanup_metrics)
            if sampler is not None:
                self._finish_resource_profile(
                    sampler,
                    branches,
                    diagnostics,
                    include_model_inventory=(
                        diagnostics_level == "deep"
                        or self.config.diagnostics.include_model_inventory
                    ),
                    include_memory_trace=diagnostics_level == "deep",
                )
                profile_finished = True

            if request.llm_enabled:
                self._progress.enter_stage("llm_correction")
                with diagnostics.stage("llm_correction"):
                    corrector = self._create_llm_corrector(request)
                    llm_result = corrector.correct(
                        final_transcript,
                        diagnostics=diagnostics,
                    )
                    final_transcript = llm_result.transcript

            if diagnostics_level == "off":
                diagnostics.stage_seconds.clear()
                diagnostics.scheduler.clear()
                diagnostics.asr.clear()
                diagnostics.gpu_stages.clear()
            if scd_report is not None and diagnostics_level != "off":
                _write_scd_diagnostics(staging_dir / "diagnostics", scd_report)
            self._progress.enter_stage("output")
            output_started = perf_counter()
            export_transcript(
                final_transcript,
                staging_dir,
                overwrite=False,
                input_info=input_info,
            )
            if diagnostics_level != "off":
                preliminary_seconds = perf_counter() - measurement_started
                diagnostics.stage_seconds["end_to_end_after_load"] = (
                    preliminary_seconds
                )
                diagnostics.stage_seconds["end_to_end_after_warmup"] = (
                    preliminary_seconds
                )
            export_diagnostics(result.diagnostics, staging_dir, overwrite=False)
            try:
                published = publish_output_directory(
                    staging_dir,
                    output_dir,
                    overwrite=request.overwrite,
                )
            except OSError as exc:
                raise OutputError(f"unable to publish output: {exc}") from exc
            if diagnostics_level != "off":
                output_ended = perf_counter()
                diagnostics.stage_seconds["output"] = (
                    output_ended - output_started
                )
                end_to_end_seconds = output_ended - measurement_started
                diagnostics.stage_seconds["end_to_end_after_load"] = (
                    end_to_end_seconds
                )
                diagnostics.stage_seconds["end_to_end_after_warmup"] = (
                    end_to_end_seconds
                )
                export_diagnostics(
                    result.diagnostics,
                    published,
                    overwrite=True,
                )
            return {
                "output_dir": str(published),
                "elapsed_seconds": round(perf_counter() - measurement_started, 3),
            }
        finally:
            if "asr_owner" in locals() and asr_owner is not None and hasattr(
                asr_owner, "aed_budget_fraction"
            ):
                asr_owner.aed_budget_fraction = previous_budget_fraction
            if not cleanup_attempted:
                cleanup_owner = getattr(self.hot_host, "asr_owner", None)
                cleanup = getattr(cleanup_owner, "cleanup_cuda_cache", None)
                if callable(cleanup):
                    try:
                        cleanup()
                    except Exception:
                        LOGGER.exception(
                            "AED CUDA cache cleanup failed while preserving job error"
                        )
            if "nemotron_executor" in locals() and nemotron_executor is not None:
                _shutdown_background_executor(nemotron_executor)
            if (
                "vad_prefetch_executor" in locals()
                and vad_prefetch_executor is not None
            ):
                _shutdown_background_executor(vad_prefetch_executor)
            if sampler is not None and not profile_finished:
                sampler.stop()
            self._active_overlap_pid = None
            self._active_nemotron_pid = None
            self._capture_overlap_pid = False
            self._progress.clear_job(request.identifier)
            shutil.rmtree(staging_dir, ignore_errors=True)
            if not request.keep_intermediate:
                shutil.rmtree(job_dir, ignore_errors=True)


class _NoTrackAsr:
    """The overlap applier never calls ASR when no matched track exists."""

    def transcribe(self, path: Path) -> AsrResult:
        raise AssertionError("overlap ASR must not run without matched tracks")


def _require_physical_gpu_zero(config: AppConfig) -> None:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    first_visible = visible.split(",", 1)[0].strip() if visible else "0"
    if config.general.device != "cuda:0" or first_visible != "0":
        raise ServiceProtocolError(
            "service is restricted to physical GPU 0; "
            f"device={config.general.device}, CUDA_VISIBLE_DEVICES={visible!r}"
        )


def build_hot_model_host(config: AppConfig, paths: ServicePaths) -> HotModelHost:
    """Construct the persistent AED owner and selected speaker owner."""

    from .firered_client import FireRedWorkerClient
    from .firered_parallel import (
        ParallelFireRedWorkerClient,
        WeightedAedPuncWorkerClient,
    )
    from .speaker_diarization import SpeakerDiarizer
    from .nemotron_client import NemotronWorkerClient
    warmup_audio = (
        Path(config.paths.model_dir)
        / "fireredasr2s"
        / "source"
        / "assets"
        / "hello_zh.wav"
    )

    def client(
        stderr_name: str,
        *,
        enable_vad: bool,
        enable_punc: bool,
        punc_only: bool = False,
    ) -> FireRedWorkerClient:
        return FireRedWorkerClient(
            worker_python=config.asr.worker_python,
            model_root=config.paths.model_dir,
            device="cuda:0",
            timeout_seconds=config.asr.timeout_seconds,
            stderr_log_path=paths.directory / stderr_name,
            use_half=config.asr.use_half,
            enable_vad=enable_vad,
            enable_punc=enable_punc,
            punc_only=punc_only,
            punc_token_budget=config.asr.punc_token_budget,
            punc_max_items=config.asr.punc_max_items,
            warmup_audio=warmup_audio,
        )

    def asr_factory() -> Any:
        worker_count = config.asr.aed_worker_count
        if config.asr.aed_scheduler == "weighted_duration":
            worker0 = client(
                "firered-worker-0.log",
                enable_vad=True,
                enable_punc=False,
            )
            worker1 = (
                client(
                    "firered-worker-1.log",
                    enable_vad=False,
                    enable_punc=False,
                )
                if worker_count == 2
                else None
            )
            punc_owner = client(
                "firered-punc.log",
                enable_vad=False,
                enable_punc=True,
                punc_only=True,
            )
            weight_options: dict[str, object] = {}
            if config.asr.aed_weight_artifact is not None:
                gpu = query_gpu("cuda:0")
                runtime = build_expected_runtime_identity(
                    config.paths.model_dir,
                    gpu_name=gpu.name,
                    driver_version=gpu.driver_version,
                    use_half=config.asr.use_half,
                )
                selection = load_weight_artifact(
                    config.asr.aed_weight_artifact,
                    runtime,
                )
                for warning in selection.warnings:
                    LOGGER.warning("%s", warning)
                weight_options = {
                    "weights": selection.weights,
                    "weight_source": selection.source,
                    "weight_artifact_checksum": selection.artifact_checksum,
                    "weight_warnings": selection.warnings,
                }
            return WeightedAedPuncWorkerClient(
                worker0,
                punc_owner,
                worker1=worker1,
                **weight_options,
                punc_token_budget=config.asr.punc_token_budget,
                punc_max_items=config.asr.punc_max_items,
            )
        return ParallelFireRedWorkerClient(
            client("firered-worker-0.log", enable_vad=True, enable_punc=False),
            client("firered-worker-1.log", enable_vad=False, enable_punc=False),
            punc_owner=client(
                "firered-punc.log",
                enable_vad=False,
                enable_punc=True,
                punc_only=True,
            ),
            punc_token_budget=config.asr.punc_token_budget,
            punc_max_items=config.asr.punc_max_items,
            gpu_safety_margin_mib=config.asr.gpu_safety_margin_mib,
        )

    def gpu_check() -> None:
        require_gpu_capacity(
            "cuda:0",
            minimum_total_mib=config.service.minimum_total_mib,
            minimum_free_mib=(
                config.service.minimum_free_mib
                if config.diarization.backend == "nemotron3"
                or config.asr.aed_scheduler != "weighted_duration"
                else 0
            ),
        )

    def speaker_factory() -> Any:
        if config.diarization.backend == "3d_speaker":
            return SpeakerDiarizer.from_config(config)
        return NemotronWorkerClient(
            worker_python=config.nemotron.worker_python,
            model_dir=config.paths.model_dir,
            timeout_seconds=config.nemotron.timeout_seconds,
            stderr_log_path=paths.directory / "nemotron-worker.log",
        )

    return HotModelHost(
        asr_factory=asr_factory,
        diarizer_factory=speaker_factory,
        gpu_check=gpu_check,
    )


def run_daemon(config: AppConfig) -> None:
    """Own resident models until the local service has drained and stopped."""

    _require_physical_gpu_zero(config)
    paths = ServicePaths.from_work_dir(config.paths.work_dir)
    fingerprint = config_fingerprint(config)
    state_store = ServiceStateStore(paths)
    existing = state_store.require_compatible(fingerprint)
    if existing is not None:
        raise ServiceProtocolError(
            f"a compatible local service is already running: pid={existing.pid}"
        )
    hot_host: HotModelHost | None = None
    server: ServiceSocketServer | None = None
    wrote_state = False
    try:
        hot_host = build_hot_model_host(config, paths)
        hot_host.start()
        runner = ServiceJobRunner(config, hot_host)
        daemon = DaemonService(config.service.queue_limit, runner.run)
        server = ServiceSocketServer(
            paths,
            daemon,
            fingerprint,
            remove_socket_on_close=False,
            health_getter=lambda: {"active_job": runner.active_job_progress()},
            progress_getter=runner.active_job_progress,
        )
        server.start()
        state_store.write(
            ServiceState(
                pid=os.getpid(),
                protocol_version=1,
                config_fingerprint=fingerprint,
            )
        )
        wrote_state = True
        daemon.wait_stopped()
    finally:
        if server is not None:
            server.close()
        if hot_host is not None:
            hot_host.close()
        if wrote_state:
            state = state_store.read()
            if state is not None and state.pid == os.getpid():
                if not paths.uses_abstract_socket:
                    paths.socket.unlink(missing_ok=True)
                paths.state.unlink(missing_ok=True)


def _daemon_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m funasr_transcriber.service")
    parser.add_argument("--config", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _daemon_parser()
    try:
        args = parser.parse_args(argv)
        run_daemon(load_config(args.config))
    except TranscriberError as exc:
        print(str(exc), file=sys.stderr)
        return exc.exit_code
    except (ValueError, FileNotFoundError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
