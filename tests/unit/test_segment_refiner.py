import numpy as np
import pytest
import torch

from funasr_transcriber.config import load_config
from funasr_transcriber.schemas import SpeakerSegment
from funasr_transcriber.segment_refiner import (
    align_nemotron_to_base_speakers,
    refine_segments_with_nemotron,
)
from funasr_transcriber.speaker_diarization import SpeakerDiarizer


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
    base = (
        SpeakerSegment(1, 0, 10000),
        SpeakerSegment(2, 10000, 15000),
    )
    nem = (
        SpeakerSegment(1, 0, 4500),
        SpeakerSegment(2, 4000, 6000),
        SpeakerSegment(1, 6200, 10000),
        SpeakerSegment(2, 10000, 15000),
    )
    refined, stats = refine_segments_with_nemotron(base, nem)
    assert stats["splits"] == 1
    assert stats["inserted_count"] == 1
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
    base = (
        SpeakerSegment(1, 0, 40000),
    )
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

    assert mapping[1] == 1
    assert mapping[2] == 2
    ch2_segments = [s for s in aligned if s.speaker_id == 2]
    assert len(ch2_segments) == 1
    assert ch2_segments[0].start_ms == 10000
    assert ch2_segments[0].end_ms == 30000


def test_align_nemotron_projects_or_discards_short_noise_channel():
    base = (
        SpeakerSegment(1, 0, 30000),
    )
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
    assert mapping[2] == 1
    assert 3 not in mapping
    assert set(mapping.values()) == {1}


def test_align_nemotron_dynamic_spawning_disabled_falls_back_to_projection():
    base = (
        SpeakerSegment(1, 0, 40000),
    )
    nem = (
        SpeakerSegment(1, 0, 10000),
        SpeakerSegment(2, 10000, 30000),
        SpeakerSegment(1, 30000, 40000),
    )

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
    assert mapping[2] == 1
    assert set(mapping.values()) == {1}


def test_align_nemotron_spawns_multiple_candidate_speakers_incrementally():
    base = (
        SpeakerSegment(1, 0, 60000),
        SpeakerSegment(2, 60000, 80000),
    )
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
    base = (
        SpeakerSegment(1, 0, 20000),
        SpeakerSegment(2, 20000, 24000),
    )
    nem = (
        SpeakerSegment(1, 0, 20000),
        SpeakerSegment(1, 20500, 23500),
        SpeakerSegment(2, 20000, 24000),
    )
    refined, stats = refine_segments_with_nemotron(
        base, nem, enable_coverage_guard=True, min_base_retention_ratio=0.50
    )
    assert stats["splits"] == 0
    assert len(refined) == 2
    assert refined[1].speaker_id == 2
    assert refined[1].start_ms == 20000
    assert refined[1].end_ms == 24000


def test_coverage_guard_channel_lineage_prevents_projected_channel_from_overwriting_non_host():
    """Verify Rule 1b: projected/excess channels mapped to host cannot overwrite non-host base intervals."""
    base = (
        SpeakerSegment(1, 0, 20000),
        SpeakerSegment(2, 20000, 25000),
    )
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
    assert stats["splits"] == 0
    assert len(refined) == 2
    assert refined[1].speaker_id == 2
    assert refined[1].start_ms == 20000
    assert refined[1].end_ms == 25000


def test_coverage_guard_suppresses_forward_takeover_for_non_host_segments():
    """Verify Rule 1c: forward takeover is suppressed for non-host base segments."""
    base = (
        SpeakerSegment(1, 0, 20000),
        SpeakerSegment(2, 20000, 25000),
    )
    nem = (
        SpeakerSegment(1, 0, 20000),
        SpeakerSegment(1, 21000, 22000),
        SpeakerSegment(2, 22000, 25000),
    )
    refined, stats = refine_segments_with_nemotron(
        base, nem, enable_coverage_guard=True, min_base_retention_ratio=0.50
    )
    assert stats["splits"] == 1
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
    refined, stats = refine_segments_with_nemotron(
        base, nem, enable_coverage_guard=False
    )
    assert stats["splits"] == 1
    assert refined[1].speaker_id == 1
    assert refined[1].start_ms == 20000
    assert refined[1].end_ms == 22000


def test_align_nemotron_excess_channel_uses_embedding_scorer_on_solo_intervals():
    """Excess Nemotron channel overlapping spk=2 should map to spk=1 when acoustically matching spk=1."""
    base = (
        SpeakerSegment(1, 0, 10000),
        SpeakerSegment(2, 10000, 30000),
    )
    nem = (
        SpeakerSegment(1, 0, 10000),
        SpeakerSegment(2, 10000, 20000),
        SpeakerSegment(3, 19000, 25000),  # 19-20s overlaps ch2; 20-25s is solo
        SpeakerSegment(2, 25000, 30000),
    )

    # Without scorer, overlap with base spk=2 maps channel 3 -> 2
    default_mapping, _, default_lineage = align_nemotron_to_base_speakers(
        base, nem, return_lineage=True
    )
    assert default_mapping[3] == 2
    assert 3 in default_lineage["projected_channels"]

    # With embedding scorer on solo intervals, channel 3 maps -> 1
    observed_calls: list[tuple[int, list[tuple[int, int]]]] = []

    def scorer(channel_id: int, solo_intervals):
        observed_calls.append((channel_id, list(solo_intervals)))
        return {1: 0.72, 2: 0.15}

    mapping, _, lineage = align_nemotron_to_base_speakers(
        base,
        nem,
        channel_embedding_scorer=scorer,
        return_lineage=True,
    )
    assert observed_calls == [(3, [(20000, 25000)])]
    assert mapping == {1: 1, 2: 2, 3: 1}
    assert 3 in lineage["embedding_matched_channels"]
    assert 3 not in lineage["projected_channels"]


def test_refine_segments_with_embedding_matched_excess_channel_splits_misattributed_base():
    base = (
        SpeakerSegment(1, 0, 10000),
        SpeakerSegment(2, 10000, 30000),
    )
    nem = (
        SpeakerSegment(1, 0, 10000),
        SpeakerSegment(2, 10000, 20000),
        SpeakerSegment(3, 20000, 25000),
        SpeakerSegment(2, 25000, 30000),
    )

    refined, stats = refine_segments_with_nemotron(
        base,
        nem,
        channel_embedding_scorer=lambda _ch, _ivs: {1: 0.68, 2: 0.12},
    )
    assert stats == {"splits": 1, "inserted_count": 1}
    assert [(s.speaker_id, s.start_ms, s.end_ms) for s in refined] == [
        (1, 0, 10000),
        (2, 10000, 20000),
        (1, 20000, 25000),
        (2, 25000, 30000),
    ]


def test_align_nemotron_embedding_scorer_falls_back_on_low_score_or_ambiguous_margin():
    base = (
        SpeakerSegment(1, 0, 10000),
        SpeakerSegment(2, 10000, 60000),
    )
    # Long solo channel (20s): low similarity to both base speakers -> falls back to spawning spk=3
    nem_long = (
        SpeakerSegment(1, 0, 10000),
        SpeakerSegment(2, 10000, 40000),
        SpeakerSegment(3, 40000, 60000),
    )
    mapping_spawn, _, lineage_spawn = align_nemotron_to_base_speakers(
        base,
        nem_long,
        channel_embedding_scorer=lambda _ch, _ivs: {1: 0.12, 2: 0.04},
        return_lineage=True,
    )
    assert mapping_spawn[3] == 3
    assert 3 in lineage_spawn["spawned_channels"]

    # Short channel (5s) with ambiguous margin -> falls back to overlap projection onto spk=2
    nem_short = (
        SpeakerSegment(1, 0, 10000),
        SpeakerSegment(2, 10000, 20000),
        SpeakerSegment(3, 20000, 25000),
    )
    mapping_ambig, _, lineage_ambig = align_nemotron_to_base_speakers(
        base,
        nem_short,
        channel_embedding_scorer=lambda _ch, _ivs: {1: 0.41, 2: 0.39},
        return_lineage=True,
    )
    assert mapping_ambig[3] == 2
    assert 3 in lineage_ambig["projected_channels"]

    # Scorer returning None -> falls back to overlap projection
    mapping_none, _, lineage_none = align_nemotron_to_base_speakers(
        base,
        nem_short,
        channel_embedding_scorer=lambda _ch, _ivs: None,
        return_lineage=True,
    )
    assert mapping_none[3] == 2
    assert 3 in lineage_none["projected_channels"]


def test_speaker_diarizer_centroid_scorers_with_stubbed_extractor(tmp_path):
    diarizer = object.__new__(SpeakerDiarizer)
    diarizer.sample_rate = 16000

    # Non-silent synthetic waveform (30s @ 16kHz), except [26s, 28s] is digital silence
    wav = torch.ones((1, 30 * 16000), dtype=torch.float32) * 0.05
    wav[0, 26 * 16000 : 28 * 16000] = 0.0
    diarizer._load_audio = lambda _p: wav

    # Deterministic embedding per time region:
    # [0, 10s] -> [1, 0, 0] (spk 1)
    # [10, 20s] -> [0, 1, 0] (spk 2)
    # [20, 25s] -> [0.95, 0.05, 0] (matches spk 1)
    def fake_extract(chunks, _wav):
        embs = []
        for s_sec, e_sec in chunks:
            mid = 0.5 * (s_sec + e_sec)
            if mid < 10.0:
                embs.append([1.0, 0.0, 0.0])
            elif mid < 20.0:
                embs.append([0.0, 1.0, 0.0])
            else:
                embs.append([0.95, 0.05, 0.0])
        return np.asarray(embs, dtype="float32")

    diarizer._extract_embeddings = fake_extract

    dummy_wav = tmp_path / "norm.wav"
    base_segments = (
        SpeakerSegment(1, 0, 10000),
        SpeakerSegment(2, 10000, 20000),
    )

    ch_scorer = diarizer.make_channel_embedding_scorer(dummy_wav, base_segments)
    sims = ch_scorer(3, [(20000, 25000)])
    assert sims is not None
    assert sims[1] > 0.99
    assert sims[2] < 0.10

    clause_scorer = diarizer.make_clause_speaker_scorer(dummy_wav, base_segments)
    scored = clause_scorer(20000, 25000)
    assert scored is not None
    assert scored[0] == 1
    assert scored[1] > 0.90

    # Too short (< 200ms) or silent interval returns None
    assert clause_scorer(20000, 20100) is None
    assert clause_scorer(26000, 28000) is None


def test_align_nemotron_single_base_speaker_skips_embedding_collapse_and_spawns():
    """When 3D-Speaker collapses all audio into 1 base speaker, embedding matching must not fold excess Nemotron channels into spk=1."""
    base = (SpeakerSegment(1, 0, 60000),)
    nem = (
        SpeakerSegment(3, 0, 22000),
        SpeakerSegment(2, 22000, 42000),
        SpeakerSegment(1, 42000, 60000),
    )

    scorer_called = []

    def blended_scorer(channel_id: int, solo_intervals):
        scorer_called.append(channel_id)
        return {1: 0.72}

    mapping, _, lineage = align_nemotron_to_base_speakers(
        base,
        nem,
        enable_dynamic_spawning=True,
        spawn_min_total_ms=15000,
        spawn_min_solo_ratio=0.70,
        spawn_max_concurrent_ratio=0.25,
        channel_embedding_scorer=blended_scorer,
        return_lineage=True,
    )

    assert scorer_called == []
    assert mapping == {3: 1, 2: 2, 1: 3}
    assert lineage["spawned_channels"] == {1, 2}
    assert lineage["embedding_matched_channels"] == set()


def test_refine_segments_preserves_uncovered_trailing_and_gap_intervals():
    # Base covers [0, 5000] (spk 1), [8000, 12000] (spk 2), [72770, 82570] (spk 1)
    # Nemotron has gap speech [5500, 7500] on primary ch 2->spk 2 and trailing [82610, 83610] on ch 1->spk 1
    base = (
        SpeakerSegment(1, 0, 5000),
        SpeakerSegment(2, 8000, 12000),
        SpeakerSegment(1, 72770, 82570),
    )
    nem = (
        SpeakerSegment(1, 0, 5000),
        SpeakerSegment(2, 5500, 7500),
        SpeakerSegment(2, 8000, 12000),
        SpeakerSegment(1, 72770, 82570),
        SpeakerSegment(1, 82610, 83610),
        SpeakerSegment(1, 84000, 84150),  # 150ms < 250ms -> ignored
    )
    refined, _stats = refine_segments_with_nemotron(base, nem)
    assert (2, 5500, 7500) in [(s.speaker_id, s.start_ms, s.end_ms) for s in refined]
    assert (1, 82610, 83610) in [(s.speaker_id, s.start_ms, s.end_ms) for s in refined]
    assert all(s.start_ms < 84000 for s in refined)


def test_refine_segments_preserves_partially_uncovered_tail_and_ignores_projected_uncovered():
    base = (
        SpeakerSegment(1, 0, 10000),
        SpeakerSegment(2, 10000, 20000),
    )
    nem = (
        SpeakerSegment(1, 0, 10000),
        SpeakerSegment(2, 10000, 21000),   # extends 1000ms past base end
        SpeakerSegment(3, 22000, 23000),   # projected excess channel -> excluded
    )
    refined, _stats = refine_segments_with_nemotron(base, nem)
    tuples = [(s.speaker_id, s.start_ms, s.end_ms) for s in refined]
    assert (2, 20000, 21000) in tuples
    assert all(s.end_ms <= 21000 for s in refined)


def test_speaker_diarizer_pair_change_and_short_clause_scorers(tmp_path):
    diarizer = object.__new__(SpeakerDiarizer)
    diarizer.sample_rate = 16000

    wav = torch.ones((1, 5 * 16000), dtype=torch.float32) * 0.05
    wav[0, 3 * 16000 : 4 * 16000] = 0.0
    diarizer._load_audio = lambda _p: wav

    # [0, 1s) -> [1, 0, 0] (spk 1)
    # [1s, 2s) -> [0, 1, 0] (spk 2)
    def fake_extract(chunks, _wav):
        embs = []
        for s_sec, e_sec in chunks:
            mid = 0.5 * (s_sec + e_sec)
            if mid < 1.0:
                embs.append([1.0, 0.0, 0.0])
            else:
                embs.append([0.0, 1.0, 0.0])
        return np.asarray(embs, dtype="float32")

    diarizer._extract_embeddings = fake_extract
    dummy_wav = tmp_path / "norm.wav"
    segments = (
        SpeakerSegment(1, 0, 1000),
        SpeakerSegment(2, 1000, 2000),
    )

    pair_scorer = diarizer.make_pair_change_scorer(dummy_wav)
    # Exact 250ms spans including float-rounding case (320..570)
    same_dist = pair_scorer(320, 570, 600, 900)
    assert same_dist is not None and same_dist < 1e-5
    diff_dist = pair_scorer(700, 1000, 1000, 1300)
    assert diff_dist is not None and diff_dist > 0.99
    # < 250ms or silent returns None
    assert pair_scorer(0, 200, 300, 600) is None
    assert pair_scorer(0, 300, 3000, 3500) is None

    # Clause scorer handles 300ms short clauses (min_interval_ms=200)
    clause_scorer = diarizer.make_clause_speaker_scorer(dummy_wav, segments)
    c1 = clause_scorer(100, 400)
    c2 = clause_scorer(1100, 1400)
    assert c1 is not None and c1[0] == 1 and c1[1] > 0.9
    assert c2 is not None and c2[0] == 2 and c2[1] > 0.9
