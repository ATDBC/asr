"""Unit tests for Nemotron-3 clause-level interruption reassembly."""

from __future__ import annotations

import numpy as np
import pytest

from funasr_transcriber.clause_reassembler import (
    compute_bipartite_speaker_mapping,
    reassemble_transcript_with_nemotron,
    split_text_into_clauses,
)
from funasr_transcriber.schemas import (
    AlignmentConfidence,
    SpeakerSegment,
    TimedToken,
    Transcript,
    Turn,
)


def test_split_text_into_clauses():
    text = "对这是周年庆，我是想跟你讲，因为你不是，如果你今年考虑今天做？"
    clauses = split_text_into_clauses(text)
    assert clauses == [
        "对这是周年庆，",
        "我是想跟你讲，",
        "因为你不是，",
        "如果你今年考虑今天做？",
    ]


def test_clause_reassembler_preserves_single_clause_turns():
    turn = Turn(
        index=1,
        speaker_id=1,
        start_ms=0,
        end_ms=2000,
        text="好的谢谢。",
        source="primary_asr",
        confidence=AlignmentConfidence.HIGH,
        overlap=False,
    )
    transcript = Transcript(
        language="zh",
        speaker_count=1,
        turns=(turn,),
        warnings=(),
    )
    nemotron_segs = (
        SpeakerSegment(speaker_id=1, start_ms=0, end_ms=2000),
    )

    result = reassemble_transcript_with_nemotron(transcript, nemotron_segs)
    assert result.transcript.full_text == transcript.full_text
    assert len(result.transcript.turns) == 1
    assert len(result.interruption_events) == 0


def test_clause_reassembler_splits_interruption():
    # Turn 1: Speaker 2 speaks a long sentence, but middle clause was spoken by Speaker 1 (interruption)
    # Total length: 60 chars.
    # Clause 1: "价格是很透明的这里，" (10 chars, 0-3000ms)
    # Clause 2: "呃如果你们周年庆不是搞活动吗？" (15 chars, 3000-7500ms) -> Interrupted by Speaker 1!
    # Clause 3: "对这是周年庆我跟你讲。" (11 chars, 7500-11000ms)
    text = "价格是很透明的这里，呃如果你们周年庆不是搞活动吗？对这是周年庆我跟你讲。"
    turn = Turn(
        index=1,
        speaker_id=2,
        start_ms=0,
        end_ms=11000,
        text=text,
        source="primary_asr",
        confidence=AlignmentConfidence.HIGH,
        overlap=False,
    )
    transcript = Transcript(
        language="zh",
        speaker_count=2,
        turns=(turn,),
        warnings=(),
    )

    # Nemotron segments:
    # Speaker 2 active at 0-3000ms and 7500-11000ms
    # Speaker 1 active at 3000-7500ms (interruption!)
    nemotron_segs = (
        SpeakerSegment(speaker_id=2, start_ms=0, end_ms=3000),
        SpeakerSegment(speaker_id=1, start_ms=3000, end_ms=7500),
        SpeakerSegment(speaker_id=2, start_ms=7500, end_ms=11000),
    )

    result = reassemble_transcript_with_nemotron(
        transcript,
        nemotron_segs,
        min_interruption_ratio=0.50,
        min_clause_ms=500,
    )

    # Text integrity must be 100% identical!
    assert result.transcript.full_text == transcript.full_text

    # Should be split into 3 turns: Spk 2 -> Spk 1 -> Spk 2
    assert len(result.transcript.turns) == 3
    t1, t2, t3 = result.transcript.turns

    assert t1.speaker_id == 2
    assert "价格是很透明的这里，" in t1.text

    assert t2.speaker_id == 1
    assert "呃如果你们周年庆不是搞活动吗？" in t2.text
    assert t2.overlap is True
    assert t2.source == "nemotron_interruption"

    assert t3.speaker_id == 2
    assert "对这是周年庆我跟你讲。" in t3.text

    assert len(result.interruption_events) == 1
    event = result.interruption_events[0]
    assert event.original_speaker == 2
    assert event.assigned_speaker == 1
    assert "搞活动吗" in event.clause_text


def test_clause_reassembler_handles_inverted_speaker_labels():
    # If Nemotron labels are inverted (Channel 1 = Spk 2, Channel 2 = Spk 1)
    text = "我是第一位发言人，中间这句由第二位发言人插话，最后由第一位发言人总结。"
    turn = Turn(
        index=1,
        speaker_id=1,
        start_ms=0,
        end_ms=12000,
        text=text,
        source="primary_asr",
        confidence=AlignmentConfidence.HIGH,
        overlap=False,
    )
    transcript = Transcript(
        language="zh",
        speaker_count=2,
        turns=(turn,),
        warnings=(),
    )

    # In Nemotron, channel 2 is Spk 1, channel 1 is Spk 2
    nemotron_segs = (
        SpeakerSegment(speaker_id=2, start_ms=0, end_ms=4000),
        SpeakerSegment(speaker_id=1, start_ms=4000, end_ms=8000),
        SpeakerSegment(speaker_id=2, start_ms=8000, end_ms=12000),
    )

    result = reassemble_transcript_with_nemotron(transcript, nemotron_segs)

    # Bipartite mapping should align Nemotron 2 -> Transcript 1 and Nemotron 1 -> Transcript 2
    assert result.speaker_mapping.get(2) == 1
    assert len(result.transcript.turns) == 3
    assert result.transcript.turns[1].speaker_id == 2
    assert result.transcript.turns[1].source == "nemotron_interruption"


def test_clause_reassembler_projects_excess_nemotron_channels_without_inflating_speakers():
    """Verify Method A: excess channels are projected onto 3D-Speaker authority space without introducing new speakers."""
    # Transcript has strictly 2 speakers: Spk 1 (Turn 1) and Spk 2 (Turn 2)
    turn1 = Turn(
        index=1,
        speaker_id=1,
        start_ms=0,
        end_ms=10000,
        text="我是主讲人，这里有一段说明，请问你有什么看法？",
        source="primary_asr",
        confidence=AlignmentConfidence.HIGH,
        overlap=False,
    )
    turn2 = Turn(
        index=2,
        speaker_id=2,
        start_ms=10000,
        end_ms=20000,
        text="我是第二位说话人，我完全同意你的看法，没有任何异议。",
        source="primary_asr",
        confidence=AlignmentConfidence.HIGH,
        overlap=False,
    )
    transcript = Transcript(
        language="zh",
        speaker_count=2,
        turns=(turn1, turn2),
        warnings=(),
    )

    # Nemotron activates 4 channels:
    # Channel 1: 0-5000ms (overlaps Spk 1)
    # Channel 2: 10000-15000ms (overlaps Spk 2)
    # Channel 3: 5000-10000ms (overlaps Spk 1 -> fragmented consultant channel!)
    # Channel 4: 15000-15300ms (overlaps Spk 2 for 300ms -> low-overlap noise < 1000ms)
    nemotron_segs = (
        SpeakerSegment(speaker_id=1, start_ms=0, end_ms=5000),
        SpeakerSegment(speaker_id=2, start_ms=10000, end_ms=15000),
        SpeakerSegment(speaker_id=3, start_ms=5000, end_ms=10000),
        SpeakerSegment(speaker_id=4, start_ms=15000, end_ms=15300),
    )

    result = reassemble_transcript_with_nemotron(
        transcript,
        nemotron_segs,
        min_overlap_ms=1000,
        min_purity=0.50,
    )

    # Channel 1 -> 1, Channel 2 -> 2, Channel 3 -> 1 (projected!), Channel 4 -> pruned
    assert result.speaker_mapping == {1: 1, 2: 2, 3: 1}

    # Authoritative speaker count must remain strictly 2 (no dummy Spk 3 or 4!)
    assert result.transcript.speaker_count == 2
    turn_speakers = {t.speaker_id for t in result.transcript.turns}
    assert turn_speakers.issubset({1, 2})
    assert 3 not in turn_speakers
    assert 4 not in turn_speakers


def test_compute_bipartite_speaker_mapping_spawns_candidate_speaker():
    """Verify that qualifying unassigned Nemotron channels dynamically spawn candidate speakers."""
    transcript_speakers = [1, 2]
    nemotron_speakers = [1, 2, 3]
    # Cost matrix: Spk 1 overlaps Ch 1 (30s), Spk 2 overlaps Ch 2 (15s)
    overlap_matrix = np.array([
        [30000.0, 0.0, 500.0],
        [0.0, 15000.0, 0.0],
    ])
    # Channel 3 has 20s solo speech (> 15s spawn_min_total_ms, solo_ratio = 1.0 >= 0.70)
    nem_segs = [
        SpeakerSegment(1, 0, 30000),
        SpeakerSegment(2, 30000, 45000),
        SpeakerSegment(3, 50000, 70000),
    ]

    # With dynamic spawning enabled:
    mapping = compute_bipartite_speaker_mapping(
        transcript_speakers,
        nemotron_speakers,
        overlap_matrix,
        nemotron_segments=nem_segs,
        enable_dynamic_spawning=True,
    )
    # Channel 3 spawns Speaker 3 (max(1, 2) + 1)
    assert mapping == {1: 1, 2: 2, 3: 3}

    # With dynamic spawning disabled:
    mapping_disabled = compute_bipartite_speaker_mapping(
        transcript_speakers,
        nemotron_speakers,
        overlap_matrix,
        nemotron_segments=nem_segs,
        enable_dynamic_spawning=False,
    )
    # Channel 3 does not spawn, projects to 1 if purity passes or not spawned
    assert 3 not in mapping_disabled.values() or mapping_disabled.get(3) != 3


def test_clause_reassembler_expands_valid_speakers_and_updates_transcript_speaker_count():
    """Verify reassemble_transcript_with_nemotron expands valid_speakers and updates speaker_count."""
    turn = Turn(
        index=1,
        speaker_id=1,
        start_ms=0,
        end_ms=15000,
        text="这是主讲人的开场白，中间被新参会人插话提问，最后主讲人进行解答。",
        source="primary_asr",
        confidence=AlignmentConfidence.HIGH,
        overlap=False,
    )
    transcript = Transcript(
        language="zh",
        speaker_count=1,
        turns=(turn,),
        warnings=(),
    )
    # Channel 1: 主讲人 (0-5000ms, 10000-15000ms)
    # Channel 2: 参会人 (5000-10000ms + extra 16000-32000ms, total 21s >= 15s solo speech -> spawns Speaker 2!)
    nem_segs = (
        SpeakerSegment(1, 0, 5000),
        SpeakerSegment(2, 5000, 10000),
        SpeakerSegment(1, 10000, 15000),
        SpeakerSegment(2, 16000, 32000),
    )

    result = reassemble_transcript_with_nemotron(
        transcript,
        nem_segs,
        min_interruption_ratio=0.50,
        min_clause_ms=400,
        enable_dynamic_spawning=True,
    )

    # Valid speakers should include spawned Speaker 2
    assert result.speaker_mapping.get(2) == 2
    assert result.transcript.speaker_count == 2
    assert len(result.transcript.turns) == 3
    t1, t2, t3 = result.transcript.turns
    assert t1.speaker_id == 1
    assert t2.speaker_id == 2
    assert t2.source == "nemotron_interruption"
    assert t3.speaker_id == 1
    assert "提问" in t2.text


def test_clause_reassembler_token_timestamp_anchoring_and_alternating_turns():
    """Verify token timestamp boundary anchoring avoids interpolation drift and preserves alternating turns."""
    turn = Turn(
        index=1,
        speaker_id=1,
        start_ms=0,
        end_ms=8000,
        text="前言说明，核心提问内容。",
        source="primary_asr",
        confidence=AlignmentConfidence.HIGH,
        overlap=False,
    )
    transcript = Transcript(
        language="zh",
        speaker_count=2,
        turns=(turn,),
        warnings=(),
    )
    # Non-linear tokens:
    # First clause (5 chars): spoken slowly in [0, 5000ms]
    # Second clause (7 chars): spoken quickly in [5000, 8000ms]
    tokens = (
        TimedToken("前", 0, 1000),
        TimedToken("言", 1000, 2000),
        TimedToken("说", 2000, 3000),
        TimedToken("明", 3000, 4000),
        TimedToken("，", 4000, 5000),
        TimedToken("核", 5000, 5400),
        TimedToken("心", 5400, 5800),
        TimedToken("提", 5800, 6200),
        TimedToken("问", 6200, 6600),
        TimedToken("内", 6600, 7000),
        TimedToken("容", 7000, 7500),
        TimedToken("。", 7500, 8000),
    )
    # Nemotron shows:
    # Channel 1 active during first clause [0, 5000] (5000ms > 3000ms, maps to Spk 1)
    # Channel 2 active during second clause [5000, 8000] (maps to Spk 2)
    nem_segs = (
        SpeakerSegment(1, 0, 5000),
        SpeakerSegment(2, 5000, 8000),
    )

    result = reassemble_transcript_with_nemotron(
        transcript,
        nem_segs,
        tokens=tokens,
        min_interruption_ratio=0.50,
        min_clause_ms=400,
    )

    # Hungarian alignment maps Ch 1 -> 1 and Ch 2 -> 2
    assert result.speaker_mapping == {1: 1, 2: 2}

    # Clause boundary anchored exactly at 5000ms
    assert len(result.transcript.turns) == 2
    t1, t2 = result.transcript.turns
    assert t1.speaker_id == 1
    assert t1.start_ms == 0
    assert t1.end_ms == 5000
    assert t1.text == "前言说明，"
    assert t2.speaker_id == 2
    assert t2.start_ms == 5000
    assert t2.end_ms == 8000
    assert t2.text == "核心提问内容。"
    assert t2.source == "nemotron_interruption"


def test_clause_reassembler_asymmetric_barrier_protects_non_host_turns():
    """Verify asymmetric barrier prevents minor host crosstalk from reassigning participant turns."""
    # Participant turn: Speaker 2 speaks [0, 6000ms]
    turn = Turn(
        index=1,
        speaker_id=2,
        start_ms=0,
        end_ms=6000,
        text="这是参会人的发言，包含详细说明。",
        source="primary_asr",
        confidence=AlignmentConfidence.HIGH,
        overlap=False,
    )
    transcript = Transcript(
        language="zh",
        speaker_count=2,
        turns=(turn,),
        warnings=(),
    )
    # Nemotron: Speaker 2 is active [0, 6000ms], but Host (1) has minor acoustic bleed [1000, 2500ms]
    # (bleed duration = 1500ms out of 3000ms clause = 50%, but curr_spk_ov for Spk 2 is 3000ms > 0)
    nem_segs = (
        SpeakerSegment(2, 0, 6000),
        SpeakerSegment(1, 1000, 2500),
    )

    result = reassemble_transcript_with_nemotron(
        transcript,
        nem_segs,
        min_interruption_ratio=0.50,
        min_clause_ms=400,
    )

    # Participant turn must NOT be reattributed to host!
    assert len(result.interruption_events) == 0
    assert len(result.transcript.turns) == 1
    assert result.transcript.turns[0].speaker_id == 2
