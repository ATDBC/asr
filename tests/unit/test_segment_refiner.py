import pytest

from funasr_transcriber.config import load_config
from funasr_transcriber.schemas import SpeakerSegment
from funasr_transcriber.segment_refiner import (
    align_nemotron_to_base_speakers,
    refine_segments_with_nemotron,
)


def test_align_nemotron_to_base_speakers_matches_highest_overlap():
    base = (
        SpeakerSegment(1, 0, 5000),
        SpeakerSegment(2, 5000, 10000),
    )
    nem = (
        SpeakerSegment(1, 5000, 10000),
        SpeakerSegment(2, 0, 5000),
    )
    mapping, aligned = align_nemotron_to_base_speakers(base, nem)
    assert mapping == {1: 2, 2: 1}
    assert [s.speaker_id for s in aligned] == [1, 2]


def test_refine_segments_splits_when_other_speaker_has_independent_speech():
    # Base has Speaker 1 and Speaker 2
    base = (
        SpeakerSegment(1, 0, 10000),
        SpeakerSegment(2, 10000, 15000),
    )
    # Nemotron shows:
    # Spk 1: [0, 4500]
    # Spk 2: [4000, 6000] (overlaps with 1 between 4000-4500 (500ms), but independent 4500-6000 (1500ms))
    # Spk 1: [6200, 10000]
    # Spk 2: [10000, 15000]
    nem = (
        SpeakerSegment(1, 0, 4500),
        SpeakerSegment(2, 4000, 6000),
        SpeakerSegment(1, 6200, 10000),
        SpeakerSegment(2, 10000, 15000),
    )
    refined, stats = refine_segments_with_nemotron(base, nem)
    assert stats["splits"] == 1
    assert stats["inserted_count"] == 1
    # Check strictly monotonic non-overlapping cuts
    assert [s.speaker_id for s in refined] == [1, 2, 1, 2]
    assert refined[0].start_ms == 0
    assert refined[0].end_ms == 4000
    assert refined[1].speaker_id == 2
    assert refined[1].start_ms == 4000
    assert refined[1].end_ms == 6200
    assert refined[2].speaker_id == 1
    assert refined[2].start_ms == 6200
    assert refined[2].end_ms == 10000
    assert refined[3].speaker_id == 2
    assert refined[3].start_ms == 10000
    assert refined[3].end_ms == 15000

    # Ensure zero overlaps
    for i in range(len(refined) - 1):
        assert refined[i+1].start_ms >= refined[i].end_ms


def test_refine_segments_does_not_split_when_mostly_overlapping():
    base = (
        SpeakerSegment(1, 0, 10000),
        SpeakerSegment(2, 10000, 15000),
    )
    nem = (
        SpeakerSegment(1, 0, 10000),
        SpeakerSegment(2, 4000, 4500),
        SpeakerSegment(2, 10000, 15000),
    )
    refined, stats = refine_segments_with_nemotron(base, nem, max_overlap_ratio=0.60)
    assert stats["splits"] == 0
    assert len(refined) == 2
    assert refined[0] == base[0]


def test_refine_segments_does_not_split_brief_noise():
    base = (
        SpeakerSegment(1, 0, 10000),
        SpeakerSegment(2, 10000, 15000),
    )
    nem = (
        SpeakerSegment(1, 0, 10000),
        SpeakerSegment(2, 4000, 4150),
        SpeakerSegment(2, 10000, 15000),
    )
    refined, stats = refine_segments_with_nemotron(base, nem)
    assert stats["splits"] == 0
    assert len(refined) == 2


def test_refine_segments_preserves_base_tail_when_nemotron_misses_it():
    base = (
        SpeakerSegment(1, 0, 10000),
        SpeakerSegment(2, 10000, 15000),
    )
    nem = (
        SpeakerSegment(1, 0, 4500),
        SpeakerSegment(2, 4000, 6000),
        SpeakerSegment(2, 10000, 15000),
    )

    refined, stats = refine_segments_with_nemotron(base, nem)

    assert stats == {"splits": 1, "inserted_count": 1}
    assert [
        (segment.speaker_id, segment.start_ms, segment.end_ms)
        for segment in refined
    ] == [
        (1, 0, 4000),
        (2, 4000, 6000),
        (1, 6000, 10000),
        (2, 10000, 15000),
    ]


def test_refine_segments_keeps_forward_takeover_without_base_head_activity():
    base = (
        SpeakerSegment(1, 0, 10000),
        SpeakerSegment(2, 10000, 15000),
    )
    nem = (
        SpeakerSegment(2, 2000, 4000),
        SpeakerSegment(1, 4200, 10000),
        SpeakerSegment(2, 10000, 15000),
    )

    refined, _ = refine_segments_with_nemotron(base, nem)

    assert [
        (segment.speaker_id, segment.start_ms, segment.end_ms)
        for segment in refined
    ] == [
        (2, 0, 4200),
        (1, 4200, 10000),
        (2, 10000, 15000),
    ]


def test_align_nemotron_spawns_candidate_speaker_for_long_solo_channel():
    # 3D-Speaker base has only 1 speaker covering the entire recording [0, 40000]
    base = (
        SpeakerSegment(1, 0, 40000),
    )
    # Nemotron isolates:
    # Channel 1: Primary speaker, speaks [0, 10000] and [30000, 40000] (20s total)
    # Channel 2: Dialogue partner (like Li Yifeng), speaks [10000, 30000] (20s total, 100% solo, 0% concurrency with Ch 1)
    nem = (
        SpeakerSegment(1, 0, 10000),
        SpeakerSegment(2, 10000, 30000),
        SpeakerSegment(1, 30000, 40000),
    )

    mapping, aligned = align_nemotron_to_base_speakers(
        base,
        nem,
        enable_dynamic_spawning=True,
        spawn_min_total_ms=15000,
        spawn_min_solo_ratio=0.70,
        spawn_max_concurrent_ratio=0.25,
    )

    # Base speaker 1 is matched to Channel 1 (top overlap)
    assert mapping[1] == 1
    # Channel 2 qualifies for dynamic candidate speaker spawning: max(base_spks) + 1 = 2
    assert mapping[2] == 2
    # Check aligned segments reflect spawned candidate speaker
    ch2_segments = [s for s in aligned if s.speaker_id == 2]
    assert len(ch2_segments) == 1
    assert ch2_segments[0].start_ms == 10000
    assert ch2_segments[0].end_ms == 30000


def test_align_nemotron_projects_or_discards_short_noise_channel():
    base = (
        SpeakerSegment(1, 0, 30000),
    )
    # Nemotron:
    # Channel 1: [0, 30000] (primary)
    # Channel 2: [5000, 8000] (3.0s < 15.0s, short speech overlapping Base 1)
    # Channel 3: [10000, 10300] (300ms < 500ms min_overlap_ms, spurious chatter)
    nem = (
        SpeakerSegment(1, 0, 30000),
        SpeakerSegment(2, 5000, 8000),
        SpeakerSegment(3, 10000, 10300),
    )

    mapping, aligned = align_nemotron_to_base_speakers(
        base,
        nem,
        min_overlap_ms=500,
        min_purity=0.50,
        enable_dynamic_spawning=True,
        spawn_min_total_ms=15000,
    )

    assert mapping[1] == 1
    # Channel 2 fails duration threshold (3s < 15s) -> does NOT spawn, projects to Base 1
    assert mapping[2] == 1
    # Channel 3 fails min_overlap_ms (300ms < 500ms) -> discarded
    assert 3 not in mapping
    # Total unique mapped speakers remains strictly 1 (no inflation)
    assert set(mapping.values()) == {1}


def test_align_nemotron_dynamic_spawning_disabled_falls_back_to_projection():
    base = (
        SpeakerSegment(1, 0, 40000),
    )
    nem = (
        SpeakerSegment(1, 0, 10000),
        SpeakerSegment(2, 10000, 30000),  # 20s solo speech
        SpeakerSegment(1, 30000, 40000),
    )

    # When enable_dynamic_spawning is False, unassigned Channel 2 projects to dominant Base 1
    mapping, aligned = align_nemotron_to_base_speakers(
        base,
        nem,
        enable_dynamic_spawning=False,
    )

    assert mapping[1] == 1
    assert mapping[2] == 1
    assert set(mapping.values()) == {1}


def test_align_nemotron_rejects_spawning_when_concurrency_exceeds_threshold():
    base = (
        SpeakerSegment(1, 0, 30000),
    )
    # Channel 1: [0, 30000]
    # Channel 2: [0, 20000] (20s duration >= 15s, but 100% concurrent with Channel 1, solo ratio = 0.0)
    nem = (
        SpeakerSegment(1, 0, 30000),
        SpeakerSegment(2, 0, 20000),
    )

    mapping, _ = align_nemotron_to_base_speakers(
        base,
        nem,
        enable_dynamic_spawning=True,
        spawn_min_total_ms=15000,
        spawn_min_solo_ratio=0.70,
        spawn_max_concurrent_ratio=0.25,
    )

    assert mapping[1] == 1
    # High concurrency prevents spawning, Channel 2 projects to Base 1
    assert mapping[2] == 1
    assert set(mapping.values()) == {1}


def test_align_nemotron_spawns_multiple_candidate_speakers_incrementally():
    base = (
        SpeakerSegment(1, 0, 60000),
        SpeakerSegment(2, 60000, 80000),
    )
    # Nemotron:
    # Channel 1: [0, 20000] (matches Base 1)
    # Channel 2: [60000, 80000] (matches Base 2)
    # Channel 3: [20500, 39500] (19.0s solo -> qualifies, spawns max(1,2)+1 = 3)
    # Channel 4: [40500, 58500] (18.0s solo -> qualifies, spawns 4)
    nem = (
        SpeakerSegment(1, 0, 20000),
        SpeakerSegment(3, 20500, 39500),
        SpeakerSegment(4, 40500, 58500),
        SpeakerSegment(2, 60000, 80000),
    )

    mapping, aligned = align_nemotron_to_base_speakers(
        base,
        nem,
        enable_dynamic_spawning=True,
        spawn_min_total_ms=15000,
        spawn_min_solo_ratio=0.70,
        spawn_max_concurrent_ratio=0.25,
    )

    assert mapping[1] == 1
    assert mapping[2] == 2
    assert mapping[3] == 3
    assert mapping[4] == 4
    assert set(mapping.values()) == {1, 2, 3, 4}


def test_align_nemotron_hungarian_1to1_unchanged():
    base = (
        SpeakerSegment(1, 0, 5000),
        SpeakerSegment(2, 5000, 10000),
    )
    nem = (
        SpeakerSegment(1, 5000, 10000),
        SpeakerSegment(2, 0, 5000),
    )
    mapping, aligned = align_nemotron_to_base_speakers(
        base,
        nem,
        enable_dynamic_spawning=True,
    )
    assert mapping == {1: 2, 2: 1}
    assert [s.speaker_id for s in aligned] == [1, 2]


def test_nemotron_config_dynamic_spawning_defaults_and_validation():
    cfg = load_config()
    assert cfg.nemotron.enable_dynamic_spawning is True
    assert cfg.nemotron.spawn_min_total_ms == 15000
    assert cfg.nemotron.spawn_min_solo_ratio == 0.70
    assert cfg.nemotron.spawn_max_concurrent_ratio == 0.25
    assert cfg.nemotron.enable_coverage_guard is True
    assert cfg.nemotron.guard_min_interval_ms == 1000
    assert cfg.nemotron.min_base_retention_ratio == 0.50

    custom = load_config(cli_overrides={
        "nemotron.enable_dynamic_spawning": False,
        "nemotron.spawn_min_total_ms": 20000,
        "nemotron.spawn_min_solo_ratio": 0.80,
        "nemotron.spawn_max_concurrent_ratio": 0.15,
        "nemotron.enable_coverage_guard": False,
        "nemotron.guard_min_interval_ms": 1500,
        "nemotron.min_base_retention_ratio": 0.60,
    })
    assert custom.nemotron.enable_dynamic_spawning is False
    assert custom.nemotron.spawn_min_total_ms == 20000
    assert custom.nemotron.spawn_min_solo_ratio == 0.80
    assert custom.nemotron.spawn_max_concurrent_ratio == 0.15
    assert custom.nemotron.enable_coverage_guard is False
    assert custom.nemotron.guard_min_interval_ms == 1500
    assert custom.nemotron.min_base_retention_ratio == 0.60

    with pytest.raises(ValueError, match="spawn_min_total_ms must be positive"):
        load_config(cli_overrides={"nemotron.spawn_min_total_ms": 0})

    with pytest.raises(ValueError, match="spawn_min_solo_ratio must stay within 0..1"):
        load_config(cli_overrides={"nemotron.spawn_min_solo_ratio": 1.5})

    with pytest.raises(ValueError, match="spawn_max_concurrent_ratio must stay within 0..1"):
        load_config(cli_overrides={"nemotron.spawn_max_concurrent_ratio": -0.1})

    with pytest.raises(ValueError, match="guard_min_interval_ms must be positive"):
        load_config(cli_overrides={"nemotron.guard_min_interval_ms": 0})

    with pytest.raises(ValueError, match="min_base_retention_ratio must stay within 0..1"):
        load_config(cli_overrides={"nemotron.min_base_retention_ratio": 1.2})


def test_coverage_guard_protects_non_host_from_absorption_retention_floor():
    """Verify Rule 1a & 1d: non-host base interval (>= 1000ms) is protected from host absorption."""
    # Base segments: Spk 1 (host, 0-20000ms), Spk 2 (participant, 20000-24000ms, dur=4000ms >= 1000ms)
    base = (
        SpeakerSegment(1, 0, 20000),
        SpeakerSegment(2, 20000, 24000),
    )
    # Nemotron Channel 1 attempts a huge insertion of 3000ms into Spk 2: [20500, 23500] (75% > 50%)
    nem = (
        SpeakerSegment(1, 0, 20000),
        SpeakerSegment(1, 20500, 23500),
        SpeakerSegment(2, 20000, 24000),
    )
    # With coverage guard enabled (default):
    refined, stats = refine_segments_with_nemotron(
        base, nem, enable_coverage_guard=True, min_base_retention_ratio=0.50
    )
    # Host insertion exceeds 50% absorption budget -> rejected! Spk 2 preserved unbroken
    assert stats["splits"] == 0
    assert len(refined) == 2
    assert refined[1].speaker_id == 2
    assert refined[1].start_ms == 20000
    assert refined[1].end_ms == 24000


def test_coverage_guard_channel_lineage_prevents_projected_channel_from_overwriting_non_host():
    """Verify Rule 1b: projected/excess channels mapped to host cannot overwrite non-host base intervals."""
    # Base: Spk 1 (host, 0-20000ms), Spk 2 (20000-25000ms)
    base = (
        SpeakerSegment(1, 0, 20000),
        SpeakerSegment(2, 20000, 25000),
    )
    # Nemotron has:
    # Channel 1: 0-20000ms (primary Hungarian match to Spk 1)
    # Channel 2: 20000-25000ms (primary Hungarian match to Spk 2)
    # Channel 3: 2000ms total activity (3000-4000ms in host, 21000-22000ms in Spk 2).
    # Channel 3 fails spawning (2s < 15s) and projects to host Spk 1.
    nem = (
        SpeakerSegment(1, 0, 20000),
        SpeakerSegment(2, 20000, 25000),
        SpeakerSegment(3, 3000, 4000),
        SpeakerSegment(3, 21000, 22000),
    )
    mapping, aligned, lineage = align_nemotron_to_base_speakers(base, nem, return_lineage=True)
    assert 3 in lineage["projected_channels"]
    assert mapping[3] == 1

    refined, stats = refine_segments_with_nemotron(
        base, nem, enable_coverage_guard=True
    )
    # Projected Channel 3 mapped to host cannot overwrite Spk 2!
    assert stats["splits"] == 0
    assert len(refined) == 2
    assert refined[1].speaker_id == 2
    assert refined[1].start_ms == 20000
    assert refined[1].end_ms == 25000


def test_coverage_guard_suppresses_forward_takeover_for_non_host_segments():
    """Verify Rule 1c: forward takeover is suppressed for non-host base segments."""
    # Base: Spk 1 (host, 0-20000ms), Spk 2 (non-host, 20000-25000ms, dur=5000ms)
    base = (
        SpeakerSegment(1, 0, 20000),
        SpeakerSegment(2, 20000, 25000),
    )
    # Nemotron Channel 1 (host) has an independent insertion from 21000 to 22000ms (1000ms <= 2500ms budget)
    # There is NO Nemotron activity for Spk 2 before 21000ms (s_nem_before is empty)
    nem = (
        SpeakerSegment(1, 0, 20000),
        SpeakerSegment(1, 21000, 22000),
        SpeakerSegment(2, 22000, 25000),
    )
    # With coverage guard: forward takeover is suppressed. Spk 2 keeps onset [20000, 21000]!
    refined, stats = refine_segments_with_nemotron(
        base, nem, enable_coverage_guard=True, min_base_retention_ratio=0.50
    )
    assert stats["splits"] == 1
    # Check that onset 20000-21000 is preserved for Spk 2, followed by host 21000-22000, followed by Spk 2 22000-25000
    assert [s.speaker_id for s in refined] == [1, 2, 1, 2]
    assert refined[1].speaker_id == 2
    assert refined[1].start_ms == 20000
    assert refined[1].end_ms == 21000
    assert refined[2].speaker_id == 1
    assert refined[2].start_ms == 21000
    assert refined[2].end_ms == 22000
    assert refined[3].speaker_id == 2
    assert refined[3].start_ms == 22000
    assert refined[3].end_ms == 25000


def test_coverage_guard_disabled_allows_legacy_forward_takeover():
    """Verify that setting enable_coverage_guard=False reproduces legacy forward takeover."""
    base = (
        SpeakerSegment(1, 0, 20000),
        SpeakerSegment(2, 20000, 25000),
    )
    nem = (
        SpeakerSegment(1, 0, 20000),
        SpeakerSegment(1, 21000, 22000),
        SpeakerSegment(2, 22000, 25000),
    )
    # Without coverage guard: forward takeover snaps ins_start to current_start (20000)
    refined, stats = refine_segments_with_nemotron(
        base, nem, enable_coverage_guard=False
    )
    assert stats["splits"] == 1
    # Host took over the onset!
    assert refined[1].speaker_id == 1
    assert refined[1].start_ms == 20000
    assert refined[1].end_ms == 22000
