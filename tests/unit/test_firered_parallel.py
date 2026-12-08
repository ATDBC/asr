from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

import funasr_transcriber.firered_parallel as parallel_module
from funasr_transcriber.firered_scheduler import BatchCostModel

from funasr_transcriber.firered_parallel import (
    GpuMemorySnapshot,
    ParallelFireRedWorkerClient,
    build_global_plan,
    derive_transient_budget_mib,
    partition_batches,
    required_concurrent_increment_mib,
    serialize_batch_plan,
)
from funasr_transcriber.schemas import AsrResult, RecognizedSentence, TimedToken


def test_shared_transient_budget_subtracts_configured_margin():
    snapshot = GpuMemorySnapshot(
        total_mib=24_576,
        free_mib=13_444,
        process_mib={101: 3_126, 102: 2_704},
    )

    assert derive_transient_budget_mib(snapshot, safety_margin_mib=1_536) == 11_908


def test_required_concurrent_increment_uses_each_lanes_largest_batch():
    plan = build_global_plan(
        [(0.0, 10.0), (10.0, 20.0), (20.0, 25.0), (25.0, 30.0)],
        shared_budget_mib=1000,
        worker_resident_mib=(3000, 3000),
    )
    assignments = partition_batches(plan, worker_count=2)

    expected = sum(
        max((batch.estimate.predicted_incremental_mib for batch in lane), default=0)
        for lane in assignments
    )
    assert required_concurrent_increment_mib(assignments) == expected


def test_global_plan_shrinks_batch_size_until_two_lane_peak_fits():
    plan = build_global_plan(
        [(float(index), float(index + 20)) for index in range(8)],
        shared_budget_mib=1200,
        worker_resident_mib=(3000, 3000),
    )

    assert all(len(batch.items) < 8 for batch in plan)
    assert required_concurrent_increment_mib(
        partition_batches(plan, worker_count=2)
    ) <= 1200


def test_partition_assigns_complete_batches_to_the_least_loaded_worker():
    plan = build_global_plan(
        [(0.0, 10.0), (10.0, 9.0 + 10.0), (20.0, 25.0), (25.0, 27.0)],
        shared_budget_mib=1000,
        worker_resident_mib=(3000, 3000),
        cost_model=BatchCostModel(seconds_per_total_frame=0, seconds_per_max_frame=0),
    )

    workers = partition_batches(plan, worker_count=2)

    assert all(batch.items for batches in workers for batch in batches)
    assert sorted(
        item.index
        for batches in workers
        for batch in batches
        for item in batch.items
    ) == [0, 1, 2, 3]
    loads = [
        sum(batch.estimate.predicted_seconds for batch in batches)
        for batches in workers
    ]
    # With four indivisible batches, this is the best deterministic LPT split
    # for the deliberately uneven durations.
    assert max(loads) - min(loads) <= 0.81


def test_partition_does_not_split_a_batch_and_is_deterministic():
    plan = build_global_plan(
        [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0)],
        shared_budget_mib=800,
        worker_resident_mib=(3000, 3000),
    )

    first = partition_batches(plan, worker_count=2)
    second = partition_batches(plan, worker_count=2)

    def signature(result):
        return [
            [[item.index for item in batch.items] for batch in batches]
            for batches in result
        ]

    assert signature(first) == signature(second)
    assert signature(first) == signature(second)
    assert all(lane for lane in first)


def test_serialized_plan_contains_original_indices_and_milliseconds():
    plan = build_global_plan(
        [(1.25, 2.5), (0.0, 1.0)],
        shared_budget_mib=800,
        worker_resident_mib=(3000, 3000),
    )

    assert serialize_batch_plan(plan) == [
        [
            {"index": 1, "start_ms": 0, "end_ms": 1000},
            {"index": 0, "start_ms": 1250, "end_ms": 2500},
        ]
    ]


class _FakeWorker:
    def __init__(self, results=None, pid=None):
        self.results = results or []
        self._pid = pid
        self.started = 0
        self.closed = 0
        self.calls = []
        self.last_response = {}

    @property
    def pid(self):
        return self._pid

    def start(self):
        self.started += 1
        return self

    def close(self):
        self.closed += 1

    def status(self):
        return {"ok": True}

    def refine_vad(self, path, segments):
        self.calls.append(("vad", segments))
        return segments

    def run_aed_plan(self, path, plan, vad):
        self.calls.append(("aed", plan))
        records = []
        for batch in plan:
            for item in batch:
                records.append({
                    "index": item["index"],
                    "result": {
                        "uttid": f"job_s{item['start_ms']}_e{item['end_ms']}",
                        "text": str(item["index"]),
                        "confidence": 0.9,
                        "timestamp": [(str(item["index"]), 0.0, 0.5)],
                    },
                })
        return {
            "aed_results": records,
            "duration_ms": 80000,
            "resident_allocated_mib": 2000,
            "resident_reserved_mib": 2200,
            "batch_metrics": [
                {
                    "batch_index": index,
                    "actual_seconds": 0.5,
                    "peak_allocated_mib": 3000,
                    "peak_reserved_mib": 3200,
                    "resident_reserved_mib": 2200,
                }
                for index, _ in enumerate(plan)
            ],
        }

    def punctuate(self, path, records, duration_ms, vad):
        self.calls.append(("punc", [item["index"] for item in records]))
        return AsrResult(
            text="0123。",
            tokens=(TimedToken("0123。", 0, 2000, 0.9),),
            sentences=(RecognizedSentence("0123。", 0, 2000, 0.9),),
            vad_segments_ms=tuple(tuple(item) for item in vad),
            duration_ms=duration_ms,
        )

    def verify(self, path):
        raise AssertionError


class _StreamingWorker(_FakeWorker):
    def run_aed_plan_stream(self, path, plan, vad, on_event):
        response = self.run_aed_plan(path, plan, vad)
        for batch_index, batch in enumerate(plan):
            records = []
            for item in batch:
                records.append({
                    "index": item["index"],
                    "result": {
                        "uttid": f"job_s{item['start_ms']}_e{item['end_ms']}",
                        "text": str(item["index"]),
                        "confidence": 0.9,
                        "timestamp": [(str(item["index"]), 0.0, 0.5)],
                    },
                })
            on_event({"batch_index": batch_index, "aed_results": records})
        return response


class _FakePuncOwner(_FakeWorker):
    def punctuate_chunk(self, path, records):
        self.calls.append(("punc_chunk", [item["index"] for item in records]))
        return [
            {
                "index": item["index"],
                "uttid": item["result"]["uttid"],
                "confidence": item["result"]["confidence"],
                "timestamp": item["result"]["timestamp"],
                "punc_sentences": [
                    {"punc_text": f"{item['index']}。", "start_s": 0, "end_s": 0.5}
                ],
            }
            for item in records
        ]


def test_weighted_owner_uses_explicit_weights(tmp_path):
    owner = parallel_module.WeightedAedPuncWorkerClient(
        _StreamingWorker(),
        _FakePuncOwner(),
        weights=SimpleNamespace(longest_weight=0.25, padded_weight=0.015),
        weight_source="artifact",
        weight_artifact_checksum="a" * 64,
        weight_warnings=("version warning",),
    )

    assert owner.cost_model.seconds_per_max_frame == pytest.approx(0.0025)
    assert owner.cost_model.seconds_per_padded_frame == pytest.approx(0.00015)
    owner.transcribe(
        tmp_path / "audio.wav",
        [[index * 1_000, (index + 1) * 1_000] for index in range(33)],
    )
    scheduler = owner.last_response["metrics"]["scheduler"]
    assert scheduler["weight_source"] == "artifact"
    assert scheduler["weight_artifact_checksum"] == "a" * 64
    assert scheduler["weight_warnings"] == ["version warning"]
    for batch in scheduler["plan"]:
        expected = batch["max_duration_seconds"] * 100 * (
            owner.cost_model.seconds_per_max_frame
            + owner.cost_model.seconds_per_padded_frame * batch["item_count"]
        )
        assert batch["predicted_seconds"] == pytest.approx(expected)


def test_single_aed_owner_overlaps_weighted_batches_with_punc_and_records_peaks(
    tmp_path,
):
    punc_completed = threading.Event()

    class StreamingWorker(_FakeWorker):
        def run_aed_plan_stream(self, path, plan, vad, on_event):
            self.calls.append(("aed_stream", plan))
            all_records = []
            batch_metrics = []
            for batch_index, batch in enumerate(plan):
                records = [
                    {
                        "index": item["index"],
                        "result": {
                            "uttid": (
                                f"job_s{item['start_ms']}_e{item['end_ms']}"
                            ),
                            "text": str(item["index"]),
                            "confidence": 0.9,
                            "timestamp": [(str(item["index"]), 0.0, 0.5)],
                        },
                    }
                    for item in batch
                ]
                metric = {
                    "batch_index": batch_index,
                    "actual_seconds": 0.5,
                    "peak_allocated_mib": 3_000,
                    "peak_reserved_mib": 3_200,
                }
                all_records.extend(records)
                batch_metrics.append(metric)
                on_event({
                    "batch_index": batch_index,
                    "aed_results": records,
                    "batch_metrics": metric,
                })
                if batch_index == 0:
                    assert punc_completed.wait(timeout=1)
            return {
                "aed_results": all_records,
                "duration_ms": 65_000,
                "vad_segments_ms": vad,
                "batch_metrics": batch_metrics,
            }

    class PuncOwner(_FakePuncOwner):
        def punctuate_chunk(self, path, records):
            result = super().punctuate_chunk(path, records)
            self.last_response = {
                "punc_metrics": {
                    "actual_seconds": 0.1,
                    "peak_allocated_mib": 900,
                    "peak_reserved_mib": 1_000,
                }
            }
            punc_completed.set()
            return result

    aed = StreamingWorker(pid=101)
    punc = PuncOwner(pid=102)
    owner = parallel_module.WeightedAedPuncWorkerClient(
        aed,
        punc,
        punc_max_items=1,
    )

    owner.start()
    result = owner.transcribe(
        tmp_path / "audio.wav",
        [[index * 1_000, (index + 1) * 1_000] for index in range(65)],
    )
    owner.close()

    assert result.text == "".join(f"{index}。" for index in range(65))
    assert aed.started == punc.started == 1
    assert aed.closed == punc.closed == 1
    assert owner.pids == (101,)
    assert [call[0] for call in punc.calls] == ["punc_chunk", "punc_chunk"]
    metrics = owner.last_response["metrics"]["parallel"]
    assert metrics["worker_count"] == 1
    assert metrics["punc_batches"] == 2
    assert metrics["memory_peaks"] == {
        "aed": {"allocated_mib": 3_000, "reserved_mib": 3_200},
        "punc": {"allocated_mib": 900, "reserved_mib": 1_000},
    }
    scheduler = owner.last_response["metrics"]["scheduler"]
    assert scheduler["planner"] == "weighted_duration_single_worker"
    assert scheduler["planned_batches"] == 2
    assert "shared_budget_mib" not in scheduler


def test_weighted_dual_aed_partitions_fixed_batches_and_streams_one_punc(
    tmp_path,
):
    punc_completed = threading.Event()

    class DualStreamingWorker(_StreamingWorker):
        def run_aed_plan_stream(self, path, plan, vad, on_event):
            response = super().run_aed_plan_stream(
                path,
                plan,
                vad,
                on_event,
            )
            assert punc_completed.wait(timeout=1)
            return response

    class DualPuncOwner(_FakePuncOwner):
        def punctuate_chunk(self, path, records):
            result = super().punctuate_chunk(path, records)
            punc_completed.set()
            return result

    first = DualStreamingWorker(pid=101)
    second = DualStreamingWorker(pid=102)
    punc = DualPuncOwner(pid=103)
    owner = parallel_module.WeightedAedPuncWorkerClient(
        first,
        punc,
        worker1=second,
        punc_max_items=1,
    )
    owner.gpu_memory_provider = lambda *_: pytest.fail(
        "weighted mode must not query GPU memory"
    )

    result = owner.transcribe(
        tmp_path / "audio.wav",
        [[index * 1_000, (index + 1) * 1_000] for index in range(65)],
    )

    plans = [
        call[1]
        for worker in (first, second)
        for call in worker.calls
        if call[0] == "aed"
    ]
    planned_indices = sorted(
        item["index"]
        for lane in plans
        for batch in lane
        for item in batch
    )
    punc_indices = {
        index
        for action, indices in punc.calls
        if action == "punc_chunk"
        for index in indices
    }

    assert result.text
    assert owner.pids == (101, 102)
    assert owner.status()["worker_count"] == 2
    assert len(plans) == 2
    assert all(plans)
    assert planned_indices == list(range(65))
    assert punc_indices == set(range(65))
    parallel = owner.last_response["metrics"]["parallel"]
    assert parallel["dispatch_mode"] == "concurrent"
    assert "memory" not in parallel
    assert "shared_budget_mib" not in owner.last_response["metrics"]["scheduler"]


def test_weighted_dual_aed_lifecycle_covers_both_lanes(tmp_path):
    class LifecycleWorker(_FakeWorker):
        def warmup(self, path):
            self.calls.append(("warmup", path))
            return {
                "excluded": True,
                "seconds": 0.1,
                "resident_allocated_mib": 100,
            }

        def cleanup_cuda_cache(self):
            self.calls.append(("cleanup", None))
            return {"seconds": 0.1}

    class LifecyclePunc(_FakePuncOwner):
        def warmup(self, path):
            self.calls.append(("warmup", path))
            return {
                "excluded": True,
                "seconds": 0.1,
                "resident_allocated_mib": 50,
            }

    first = LifecycleWorker(pid=101)
    second = LifecycleWorker(pid=102)
    punc = LifecyclePunc(pid=103)
    owner = parallel_module.WeightedAedPuncWorkerClient(
        first,
        punc,
        worker1=second,
    )

    warmup = owner.warmup(tmp_path / "warmup.wav")
    cleanup = owner.cleanup_cuda_cache()

    assert len(warmup["workers"]) == 2
    assert warmup["punc"] is not None
    assert [record["pid"] for record in cleanup["workers"]] == [101, 102]
    assert not any(call[0] == "cleanup" for call in punc.calls)


def test_parallel_owner_cleanup_runs_two_aed_workers_concurrently_not_punc():
    barrier = threading.Barrier(2)

    class CleanupWorker(_FakeWorker):
        def cleanup_cuda_cache(self):
            self.calls.append(("cleanup", None))
            barrier.wait(timeout=1)
            return {
                "seconds": 0.25,
                "reserved_before_mib": 7_104,
                "reserved_after_mib": 2_468,
            }

    first = CleanupWorker(pid=101)
    second = CleanupWorker(pid=102)
    punc = _FakePuncOwner(pid=103)
    owner = ParallelFireRedWorkerClient(first, second, punc_owner=punc)

    result = owner.cleanup_cuda_cache()

    assert [call[0] for call in first.calls] == ["cleanup"]
    assert [call[0] for call in second.calls] == ["cleanup"]
    assert punc.calls == []
    assert result["seconds"] >= 0
    assert result["workers"] == [
        {
            "worker_index": 0,
            "pid": 101,
            "seconds": 0.25,
            "reserved_before_mib": 7_104,
            "reserved_after_mib": 2_468,
        },
        {
            "worker_index": 1,
            "pid": 102,
            "seconds": 0.25,
            "reserved_before_mib": 7_104,
            "reserved_after_mib": 2_468,
        },
    ]


def test_parallel_owner_uses_global_vad_two_fixed_plans_and_one_punc(tmp_path):
    first = _FakeWorker()
    second = _FakeWorker()
    owner = ParallelFireRedWorkerClient(first, second)
    model_before = owner.cost_model.summary()
    owner.start()
    result = owner.transcribe(
        tmp_path / "audio.wav",
        [[0, 1000], [1000, 2000], [2000, 3000], [3000, 4000]],
    )
    owner.close()

    assert result.text == "0123。"
    assert first.started == second.started == 1
    assert first.closed == second.closed == 1
    assert first.calls[0][0] == "vad"
    assert owner.last_response["metrics"]["parallel"]["warmup_excluded"] is True
    assert owner.last_response["metrics"]["parallel"]["aed_wall_seconds"] >= 0
    parallel_metrics = owner.last_response["metrics"]["parallel"]
    assert parallel_metrics["aed_started_at_monotonic"] < parallel_metrics[
        "aed_ended_at_monotonic"
    ]
    assert owner.last_response["metrics"]["parallel"]["punc_queue_wall_seconds"] >= 0
    assert owner.last_response["metrics"]["parallel"]["cost_model_observations"] == 0
    assert owner.cost_model.summary() == model_before
    assert [call[0] for call in first.calls].count("punc") == 1
    assert [call[0] for call in second.calls].count("punc") == 0
    assert sorted(
        item["index"]
        for worker in (first, second)
        for kind, payload in worker.calls
        if kind == "aed"
        for batch in payload
        for item in batch
    ) == [0, 1, 2, 3]


def test_parallel_owner_streams_completed_aed_batches_to_single_punc(tmp_path):
    first = _StreamingWorker(pid=101)
    second = _StreamingWorker(pid=102)
    punc = _FakePuncOwner(pid=103)
    snapshots = iter(
        (
            GpuMemorySnapshot(24_576, 20_000, {101: 3_000, 102: 3_000, 103: 500}),
            GpuMemorySnapshot(24_576, 20_000, {101: 3_000, 102: 3_000, 103: 500}),
        )
    )
    owner = ParallelFireRedWorkerClient(
        first,
        second,
        punc_owner=punc,
        gpu_memory_provider=lambda pids: next(snapshots),
    )
    model_before = owner.cost_model.summary()

    result = owner.transcribe(
        tmp_path / "audio.wav",
        [[0, 1000], [1000, 2000], [2000, 3000], [3000, 4000]],
    )

    assert result.text == "0。1。2。3。"
    assert [call[0] for call in punc.calls] == ["punc_chunk"]
    parallel = owner.last_response["metrics"]["parallel"]
    assert parallel["punc_batches"] >= 1
    assert parallel["punc_max_queue_depth"] >= 0
    records = parallel["prediction_accuracy"]["records"]
    assert records[0]["actual_reserved_incremental_mib"] == 1000
    assert parallel["cost_model_observations"] == 0
    assert owner.cost_model.summary() == model_before


def test_parallel_owner_uses_post_warmup_budget_and_serial_fallback(tmp_path):
    first = _FakeWorker(pid=101)
    second = _FakeWorker(pid=102)
    snapshots = iter(
        (
            GpuMemorySnapshot(24_576, 2_536, {101: 3_126, 102: 2_704}),
            GpuMemorySnapshot(24_576, 2_036, {101: 3_126, 102: 2_704}),
        )
    )
    owner = ParallelFireRedWorkerClient(
        first,
        second,
        gpu_safety_margin_mib=1_536,
        gpu_memory_provider=lambda pids: next(snapshots),
    )
    owner.aed_budget_fraction = 1.0

    owner.transcribe(
        tmp_path / "audio.wav",
        [[0, 20000], [20000, 40000], [40000, 60000], [60000, 80000]],
    )

    parallel = owner.last_response["metrics"]["parallel"]
    assert parallel["memory"]["planned_free_mib"] == 2_536
    assert parallel["memory"]["effective_transient_budget_mib"] == 1000
    assert parallel["dispatch_mode"] == "serial"
    assert parallel["prediction_accuracy"]["batches"] >= 2


def test_parallel_owner_fails_before_aed_when_one_batch_cannot_fit(tmp_path):
    first = _FakeWorker(pid=101)
    second = _FakeWorker(pid=102)
    snapshots = iter(
        (
            GpuMemorySnapshot(24_576, 2_536, {101: 3_126, 102: 2_704}),
            GpuMemorySnapshot(24_576, 1_540, {101: 3_126, 102: 2_704}),
        )
    )
    owner = ParallelFireRedWorkerClient(
        first,
        second,
        gpu_safety_margin_mib=1_536,
        gpu_memory_provider=lambda pids: next(snapshots),
    )

    with pytest.raises(RuntimeError, match="cannot fit even one planned batch"):
        owner.transcribe(
            tmp_path / "audio.wav",
            [[0, 1000], [1000, 2000]],
        )

    assert not any(call[0] == "aed" for call in first.calls + second.calls)


def test_parallel_streaming_emits_vad_aed_batch_and_tail_progress(tmp_path):
    first = _StreamingWorker(pid=101)
    second = _StreamingWorker(pid=102)
    punc = _FakePuncOwner(pid=103)
    snapshots = iter(
        (
            GpuMemorySnapshot(24_576, 13_444, {101: 3_126, 102: 2_704}),
            GpuMemorySnapshot(24_576, 13_444, {101: 3_126, 102: 2_704}),
        )
    )
    owner = ParallelFireRedWorkerClient(
        first,
        second,
        punc_owner=punc,
        gpu_safety_margin_mib=1_536,
        gpu_memory_provider=lambda pids: next(snapshots),
    )
    events: list[dict[str, object]] = []

    owner.transcribe(
        tmp_path / "audio.wav",
        [[0, 1000], [1000, 2000], [2000, 3500]],
        progress_callback=events.append,
    )

    assert events[0] == {"subphase": "vad"}
    aed_events = [item for item in events if item.get("subphase") == "aed"]
    assert aed_events[0]["batch_done"] == 0
    batch_total = aed_events[0]["batch_total"]
    assert batch_total >= 1
    assert aed_events[-1]["batch_done"] == batch_total
    assert aed_events[-1]["speech_ms_done"] == aed_events[-1]["speech_ms_total"] == 3500
    assert events[-1]["subphase"] == "align_punc_tail"
