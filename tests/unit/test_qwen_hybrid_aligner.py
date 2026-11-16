"""Unit tests for Qwen hybrid aligner with 3D-Speaker + Nemotron diarization."""

from __future__ import annotations

import pytest

from funasr_transcriber.qwen_client import (
    QwenSentence,
    QwenTranscriptionResult,
    QwenWordToken,
)
from funasr_transcriber.qwen_hybrid_aligner import (
    Clause,
    align_clauses_with_diarization,
    align_qwen_with_diarization,
    find_closest_segment_speaker,
    split_clauses_at_speaker_transitions,
    split_sentences_into_clauses,
)
from funasr_transcriber.schemas import AlignmentConfidence, SpeakerSegment


def test_split_sentences_into_clauses() -> None:
    sentences = [
        QwenSentence(
            sentence_id=1,
            speaker_id=0,
            start_ms=1000,
            end_ms=4000,
            text="你好，今天天气不错。对吧？",
            words=(
                QwenWordToken("你好", 1000, 1500, punctuation="，"),
                QwenWordToken("今天", 1550, 2000),
                QwenWordToken("天气", 2000, 2500),
                QwenWordToken("不错", 2500, 3000, punctuation="。"),
                QwenWordToken("对吧", 3200, 4000, punctuation="？"),
            ),
        )
    ]

    clauses = split_sentences_into_clauses(sentences)
    assert len(clauses) == 3
    assert clauses[0].text == "你好，"
    assert clauses[0].start_ms == 1000
    assert clauses[0].end_ms == 1500
    assert clauses[0].sentence_id == 1

    assert clauses[1].text == "今天天气不错。"
    assert clauses[1].start_ms == 1550
    assert clauses[1].end_ms == 3000

    assert clauses[2].text == "对吧？"
    assert clauses[2].start_ms == 3200
    assert clauses[2].end_ms == 4000


def test_align_clauses_with_diarization_turn_switch() -> None:
    # Speaker 1 speaks 1000-3000, Speaker 2 speaks 3100-5000
    diarized = (
        SpeakerSegment(1, 1000, 3000),
        SpeakerSegment(2, 3100, 5000),
    )

    clauses = [
        Clause(
            index=1,
            sentence_id=1,
            text="第一句由说话人一说。",
            start_ms=1100,
            end_ms=2900,
            words=(),
        ),
        Clause(
            index=2,
            sentence_id=2,
            text="第二句由说话人二说。",
            start_ms=3200,
            end_ms=4800,
            words=(),
        ),
    ]

    turns = align_clauses_with_diarization(clauses, diarized)
    assert len(turns) == 2
    assert turns[0].speaker_id == 1
    assert turns[0].text == "第一句由说话人一说。"
    assert turns[1].speaker_id == 2
    assert turns[1].text == "第二句由说话人二说。"


def test_align_clauses_with_diarization_turn_merge() -> None:
    # Same speaker speaking consecutive clauses within 1.5s gap
    diarized = (SpeakerSegment(1, 1000, 5000),)

    clauses = [
        Clause(
            index=1,
            sentence_id=1,
            text="这是前半句，",
            start_ms=1000,
            end_ms=2000,
            words=(),
        ),
        Clause(
            index=2,
            sentence_id=1,
            text="这是后半句。",
            start_ms=2200,
            end_ms=3500,
            words=(),
        ),
    ]

    turns = align_clauses_with_diarization(clauses, diarized, turn_merge_gap_ms=1500)
    assert len(turns) == 1
    assert turns[0].speaker_id == 1
    assert turns[0].text == "这是前半句，这是后半句。"
    assert turns[0].start_ms == 1000
    assert turns[0].end_ms == 3500


def test_align_qwen_with_diarization_end_to_end() -> None:
    s = QwenSentence(
        sentence_id=1,
        speaker_id=0,
        start_ms=1000,
        end_ms=3000,
        text="欢迎光临。",
        words=(
            QwenWordToken("欢迎", 1000, 1800),
            QwenWordToken("光临", 1850, 3000, punctuation="。"),
        ),
    )
    result = QwenTranscriptionResult(
        sentences=(s,),
        words=s.words,
        raw_response={},
    )
    diarized = (SpeakerSegment(1, 1000, 3000),)

    transcript = align_qwen_with_diarization(result, diarized)
    assert transcript.language == "zh"
    assert transcript.speaker_count == 1
    assert len(transcript.turns) == 1
    assert transcript.turns[0].speaker_id == 1
    assert transcript.turns[0].text == "欢迎光临。"


def test_word_boundary_split_on_mid_clause_speaker_switch() -> None:
    # Fast turn-taking without punctuation and 0ms token gap ("还是什么不排斥我很累，")
    s = QwenSentence(
        sentence_id=103,
        speaker_id=0,
        start_ms=537760,
        end_ms=540640,
        text="还是什么不排斥我很累，你讲你的我听我的就行了。",
        words=(
            QwenWordToken("还是", 537760, 538000),
            QwenWordToken("什么", 538000, 538280),
            QwenWordToken("不", 538280, 538400),
            QwenWordToken("排斥", 538400, 538720),
            QwenWordToken("我很", 538720, 539000),
            QwenWordToken("累", 539000, 539200, punctuation="，"),
            QwenWordToken("你讲你的", 539240, 539760),
            QwenWordToken("我听我的就行了", 539760, 540640, punctuation="。"),
        ),
    )
    result = QwenTranscriptionResult(sentences=(s,), words=s.words, raw_response={})
    diarized = (
        SpeakerSegment(2, 534000, 538300),
        SpeakerSegment(1, 538300, 541000),
    )

    transcript = align_qwen_with_diarization(result, diarized)
    assert len(transcript.turns) == 2
    assert transcript.turns[0].speaker_id == 2
    assert transcript.turns[0].text == "还是什么"
    assert transcript.turns[0].end_ms == 538280
    assert transcript.turns[1].speaker_id == 1
    assert transcript.turns[1].text == "不排斥我很累，你讲你的我听我的就行了。"
    assert transcript.turns[1].start_ms == 538280


def test_word_boundary_split_with_short_gap_and_three_way_switch() -> None:
    # Unpunctuated clause spanning spk 1 -> spk 2 (<300ms gap) -> spk 1
    words = (
        QwenWordToken("我们", 1000, 1400),
        QwenWordToken("确定", 1400, 1800),
        QwenWordToken("真的吗", 1950, 2500),  # 150ms gap (<300ms), spk 2
        QwenWordToken("没错", 2650, 3200),    # 150ms gap (<300ms), spk 1
        QwenWordToken("就是这样", 3200, 3800, punctuation="。"),
    )
    clause = Clause(
        index=1,
        sentence_id=1,
        text="我们确定真的吗没错就是这样。",
        start_ms=1000,
        end_ms=3800,
        words=words,
    )
    diarized = (
        SpeakerSegment(1, 900, 1850),
        SpeakerSegment(2, 1900, 2550),
        SpeakerSegment(1, 2600, 3900),
    )

    split_clauses = split_clauses_at_speaker_transitions([clause], diarized)
    assert [c.text for c in split_clauses] == ["我们确定", "真的吗", "没错就是这样。"]

    turns = align_clauses_with_diarization([clause], diarized)
    assert [(t.speaker_id, t.text) for t in turns] == [
        (1, "我们确定"),
        (2, "真的吗"),
        (1, "没错就是这样。"),
    ]


def test_word_boundary_split_ignores_brief_nested_overlap_or_edge_bleed() -> None:
    words = (
        QwenWordToken("这个", 1000, 1400),
        QwenWordToken("方案", 1400, 2000),
        QwenWordToken("完全", 2000, 2600),
        QwenWordToken("可行", 2600, 3200, punctuation="。"),
    )
    clause = Clause(
        index=1,
        sentence_id=1,
        text="这个方案完全可行。",
        start_ms=1000,
        end_ms=3200,
        words=words,
    )
    # Brief nested backchannel inside spk 1 + tiny 80ms edge bleed at tail
    diarized = (
        SpeakerSegment(1, 900, 3150),
        SpeakerSegment(2, 1800, 2100),
        SpeakerSegment(2, 3120, 3400),
    )

    split_clauses = split_clauses_at_speaker_transitions([clause], diarized)
    assert len(split_clauses) == 1
    assert split_clauses[0].text == "这个方案完全可行。"


def test_zero_overlap_fallback_avoids_multi_speaker_sentence_vote_leak() -> None:
    # Long 17.5s Qwen sentence: first 10s by speaker 2, last part by speaker 1.
    # A short 0-overlap clause near speaker 1's segment must NOT inherit speaker 2.
    diarized = (
        SpeakerSegment(2, 1000, 11000),
        SpeakerSegment(1, 14000, 16000),
        SpeakerSegment(1, 16600, 18500),
    )
    clauses = [
        Clause(index=1, sentence_id=1, text="前面说了很长一段话，", start_ms=1000, end_ms=11000, words=()),
        Clause(index=2, sentence_id=1, text="我同意这个看法，", start_ms=14000, end_ms=16000, words=()),
        Clause(index=3, sentence_id=1, text="嗯，", start_ms=16200, end_ms=16500, words=()),
        Clause(index=4, sentence_id=1, text="可以这么做。", start_ms=16600, end_ms=18500, words=()),
    ]

    turns = align_clauses_with_diarization(clauses, diarized)
    assert len(turns) == 2
    assert turns[0].speaker_id == 2
    assert turns[0].text == "前面说了很长一段话，"
    assert turns[1].speaker_id == 1
    assert turns[1].text == "我同意这个看法，嗯，可以这么做。"


def test_zero_overlap_fallback_uses_neighbor_beyond_proximity_window() -> None:
    # Clause 2 (6500-6800) is > max_proximity_ms (2000ms) from both segments:
    # closer to seg 1 (4500ms) than seg 2 (5200ms), yet adjacent to acoustically
    # attributed clause 1 (4000-6000, spk 2, 500ms gap). Neighbor context wins.
    diarized = (
        SpeakerSegment(1, 1000, 2000),
        SpeakerSegment(2, 12000, 14000),
    )
    clauses = [
        Clause(index=1, sentence_id=1, text="声学重打分句，", start_ms=4000, end_ms=6000, words=()),
        Clause(index=2, sentence_id=1, text="短漏检词。", start_ms=6500, end_ms=6800, words=()),
    ]

    def scorer(start_ms: int, end_ms: int) -> tuple[int, float] | None:
        if start_ms == 4000:
            return (2, 0.25)
        return None

    turns = align_clauses_with_diarization(
        clauses,
        diarized,
        clause_speaker_scorer=scorer,
        max_proximity_ms=2000,
    )
    assert len(turns) == 1
    assert turns[0].speaker_id == 2
    assert turns[0].text == "声学重打分句，短漏检词。"


def test_find_closest_segment_speaker_respects_max_distance() -> None:
    diarized = (SpeakerSegment(2, 5000, 6000),)
    clause = Clause(index=1, sentence_id=1, text="测试。", start_ms=1000, end_ms=1500, words=())

    assert find_closest_segment_speaker(clause, diarized, fallback_speaker=1) == 2
    assert find_closest_segment_speaker(clause, diarized, fallback_speaker=1, max_distance_ms=2000) == 1
    assert find_closest_segment_speaker(clause, diarized, fallback_speaker=1, max_distance_ms=3500) == 2


def test_clause_speaker_scorer_overrides_monolithic_stretch_and_low_conf() -> None:
    # Monolithic diarization segment labeled spk 1 covering 0-20000ms,
    # while clause 2 (3500-5200ms) is actually spk 2 acoustically.
    diarized = (
        SpeakerSegment(1, 0, 20000),
        SpeakerSegment(2, 22000, 24000),
    )
    clauses = [
        Clause(index=1, sentence_id=1, text="这是第一段，", start_ms=1000, end_ms=3000, words=()),
        Clause(index=2, sentence_id=1, text="这是第二段插话，", start_ms=3500, end_ms=5200, words=()),
        Clause(index=3, sentence_id=1, text="这是短词，", start_ms=5300, end_ms=5700, words=()),  # <600ms
        Clause(index=4, sentence_id=1, text="继续说话。", start_ms=6000, end_ms=8000, words=()),
        # 0-overlap clause scored acoustically as spk 2
        Clause(index=5, sentence_id=2, text="漏检补充。", start_ms=20500, end_ms=21500, words=()),
    ]

    calls: list[tuple[int, int]] = []

    def scorer(start_ms: int, end_ms: int) -> tuple[int, float] | None:
        calls.append((start_ms, end_ms))
        if start_ms == 3500:
            return (2, 0.22)  # strong margin -> overrides monolithic HIGH-conf segment
        if start_ms == 5300:
            return (2, 0.30)  # <600ms HIGH-conf -> not called
        if start_ms == 6000:
            return (2, 0.05)  # weak margin -> does NOT override HIGH-conf segment
        if start_ms == 20500:
            return (2, 0.10)  # >=0.08 -> resolves 0-overlap clause
        return (1, 0.25)

    turns = align_clauses_with_diarization(clauses, diarized, clause_speaker_scorer=scorer)

    assert (5300, 5700) not in calls
    assert [(t.speaker_id, t.text) for t in turns] == [
        (1, "这是第一段，"),
        (2, "这是第二段插话，"),
        (1, "这是短词，继续说话。"),
        (2, "漏检补充。"),
    ]
    assert turns[1].confidence == AlignmentConfidence.MEDIUM
    assert turns[3].confidence == AlignmentConfidence.LOW


def test_clause_speaker_scorer_resolves_contested_and_handles_none_end_to_end() -> None:
    s = QwenSentence(
        sentence_id=1,
        speaker_id=0,
        start_ms=1000,
        end_ms=3000,
        text="重叠加模糊。",
        words=(
            QwenWordToken("重叠", 1000, 1500),
            QwenWordToken("加", 1500, 2000),
            QwenWordToken("模糊", 2000, 3000, punctuation="。"),
        ),
    )
    result = QwenTranscriptionResult(sentences=(s,), words=s.words, raw_response={})
    # Equal 1000ms overlap with spk 1 and spk 2 across the whole clause (no split transition)
    diarized = (
        SpeakerSegment(1, 1000, 3000),
        SpeakerSegment(2, 1000, 3000),
    )

    transcript = align_qwen_with_diarization(
        result,
        diarized,
        clause_speaker_scorer=lambda start_ms, end_ms: (2, 0.14),
    )
    assert len(transcript.turns) == 1
    assert transcript.turns[0].speaker_id == 2
    assert transcript.turns[0].confidence == AlignmentConfidence.MEDIUM

    # Returning None or invalid speaker_id <= 0 falls back safely
    transcript_none = align_qwen_with_diarization(
        result,
        diarized,
        clause_speaker_scorer=lambda start_ms, end_ms: None,
    )
    assert transcript_none.turns[0].speaker_id == 1

    transcript_zero = align_qwen_with_diarization(
        result,
        diarized,
        clause_speaker_scorer=lambda start_ms, end_ms: (0, 0.9),
    )
    assert transcript_zero.turns[0].speaker_id == 1


def test_default_turn_merge_gap_ms_is_1000() -> None:
    diarized = (SpeakerSegment(1, 1000, 5000),)
    clauses = [
        Clause(index=1, sentence_id=1, text="第一句，", start_ms=1000, end_ms=1800, words=()),
        Clause(index=2, sentence_id=1, text="第二句。", start_ms=3000, end_ms=4000, words=()),  # 1200ms gap
    ]

    default_turns = align_clauses_with_diarization(clauses, diarized)
    assert len(default_turns) == 2

    explicit_turns = align_clauses_with_diarization(clauses, diarized, turn_merge_gap_ms=1500)
    assert len(explicit_turns) == 1


def test_source_a_right_overlap_evaluates_full_right_end_across_trailing_gap() -> None:
    # Transition at 81710 followed by a short 140ms trailing segment (81710-81850) before a gap,
    # when next_bound cuts right_eval_end to 82025; evaluating full right_end sees spk 2 (82610-83610).
    words = (
        QwenWordToken("五", 81200, 81450),
        QwenWordToken("六", 81450, 81710),
        QwenWordToken("九", 81710, 82100),
        QwenWordToken("三", 82620, 83000),
        QwenWordToken("一", 83000, 83610, punctuation="。"),
    )
    clause = Clause(
        index=1,
        sentence_id=1,
        text="五六九三一。",
        start_ms=81200,
        end_ms=83610,
        words=words,
    )
    diarized = (
        SpeakerSegment(1, 81000, 81710),
        SpeakerSegment(2, 81710, 81850),
        SpeakerSegment(3, 82200, 82300),
        SpeakerSegment(2, 82610, 83610),
    )

    parts = split_clauses_at_speaker_transitions([clause], diarized)
    assert [p.text for p in parts] == ["五六", "九三一。"]
    assert [p.must_split_prev for p in parts] == [False, True]


def test_source_b_channel_flip_splits_with_noisy_or_pair_scorer() -> None:
    words = (
        QwenWordToken("你们", 1000, 1400),
        QwenWordToken("做过", 1400, 1800),
        QwenWordToken("没有", 1800, 2200),
        QwenWordToken("做过", 2200, 2600, punctuation="。"),
    )
    clause = Clause(
        index=1,
        sentence_id=1,
        text="你们做过没有做过。",
        start_ms=1000,
        end_ms=2600,
        words=words,
    )
    monolithic = (SpeakerSegment(1, 500, 3500),)

    # Without noisy/pair_change/distinct overlap, channel_flip alone does not split
    unsplit = split_clauses_at_speaker_transitions(
        [clause],
        monolithic,
        channel_flip_timestamps_ms=[1800],
    )
    assert len(unsplit) == 1
    assert unsplit[0].must_split_prev is False

    # With noisy_intervals_ms overlap -> splits and marks right piece must_split_prev=True
    split_noisy = split_clauses_at_speaker_transitions(
        [clause],
        monolithic,
        channel_flip_timestamps_ms=[1800],
        noisy_intervals_ms=[(1650, 1950)],
    )
    assert [c.text for c in split_noisy] == ["你们做过", "没有做过。"]
    assert [c.must_split_prev for c in split_noisy] == [False, True]

    # With pair_change_scorer >= 0.25 -> splits; < 0.25 -> does not split
    split_scored = split_clauses_at_speaker_transitions(
        [clause],
        monolithic,
        channel_flip_timestamps_ms=[1800],
        pair_change_scorer=lambda s1, e1, s2, e2: 0.30,
    )
    assert [c.text for c in split_scored] == ["你们做过", "没有做过。"]
    assert [c.must_split_prev for c in split_scored] == [False, True]

    unsplit_low_score = split_clauses_at_speaker_transitions(
        [clause],
        monolithic,
        channel_flip_timestamps_ms=[1800],
        pair_change_scorer=lambda s1, e1, s2, e2: 0.20,
    )
    assert len(unsplit_low_score) == 1

    # Boundary within <=250ms of clause edge or <300ms side duration is ignored
    edge_ignored = split_clauses_at_speaker_transitions(
        [clause],
        monolithic,
        channel_flip_timestamps_ms=[1200, 2400],
        noisy_intervals_ms=[(1000, 2600)],
    )
    assert len(edge_ignored) == 1


def test_source_c_phone_number_repetition_splits_and_alternates_speakers() -> None:
    words = (
        QwenWordToken("你", 77310, 77430),
        QwenWordToken("手机号码", 77430, 78390),
        QwenWordToken("1", 78470, 78550),
        QwenWordToken("8", 78550, 78630),
        QwenWordToken("1", 78630, 79010),
        QwenWordToken("1", 79010, 79390),
        QwenWordToken("8", 79390, 79870),
        QwenWordToken("1", 79870, 79950),
        QwenWordToken("5", 79950, 80030),
        QwenWordToken("5", 80030, 80390),
        QwenWordToken("1", 80390, 80690),
        QwenWordToken("5", 80690, 80990),
        QwenWordToken("5", 80990, 81150),
        QwenWordToken("5", 81150, 81310),
        QwenWordToken("1", 81310, 81510),
        QwenWordToken("5", 81510, 81710),
        QwenWordToken("9", 81710, 82070),
        QwenWordToken("3", 82070, 82370),
        QwenWordToken("3", 82370, 82670),
        QwenWordToken("1", 82670, 82910),
        QwenWordToken("9", 82910, 83150),
        QwenWordToken("3", 83150, 83270),
        QwenWordToken("3", 83270, 83390),
        QwenWordToken("1", 83390, 83630, punctuation="。"),
    )
    sentence = QwenSentence(
        sentence_id=21,
        speaker_id=0,
        start_ms=77310,
        end_ms=83630,
        text="你手机号码1811815515551593319331。",
        words=words,
    )
    qwen_res = QwenTranscriptionResult(sentences=(sentence,), words=words, raw_response={})

    # Monolithic spk 1 covering the whole number clause, while spk 2 is active nearby (+-15s)
    diarized = (
        SpeakerSegment(2, 75000, 76500),
        SpeakerSegment(1, 76600, 84000),
    )

    clauses = split_sentences_into_clauses([sentence])
    split_c = split_clauses_at_speaker_transitions(clauses, diarized)
    assert [c.text for c in split_c] == [
        "你手机号码",
        "181",
        "181",
        "5515",
        "5515",
        "9331",
        "9331。",
    ]
    assert [c.must_split_prev for c in split_c] == [
        False,
        True,
        True,
        True,
        True,
        True,
        True,
    ]

    transcript = align_qwen_with_diarization(qwen_res, diarized)
    assert [(t.speaker_id, t.text) for t in transcript.turns] == [
        (1, "你手机号码"),
        (2, "181"),
        (1, "181"),
        (2, "5515"),
        (1, "5515"),
        (2, "9331"),
        (1, "9331。"),
    ]
    assert transcript.speaker_count == 2


def test_source_c_single_group_triggers_and_stutter_exclusion_guards() -> None:
    diarized = (SpeakerSegment(1, 500, 5000),)

    # Single non-numeric repetition preceded by prompt (>=400ms) and followed by trailing (>=300ms)
    echo_clause = Clause(
        index=1,
        sentence_id=1,
        text="他们两个做补水补水好吧。",
        start_ms=1000,
        end_ms=3400,
        words=(
            QwenWordToken("他们两个做", 1000, 1600),
            QwenWordToken("补水", 1600, 2100),
            QwenWordToken("补水", 2100, 2600),
            QwenWordToken("好吧", 2600, 3400, punctuation="。"),
        ),
    )

    # Without noisy/flip/pair_change -> does not split
    assert len(split_clauses_at_speaker_transitions([echo_clause], diarized)) == 1
    assert (
        len(
            split_clauses_at_speaker_transitions(
                [echo_clause],
                diarized,
                pair_change_scorer=lambda s1, e1, s2, e2: 0.12,
            )
        )
        == 1
    )

    # With pair_change_scorer >= 0.18 -> splits before X1, between X1/X2, and after X2
    split_echo = split_clauses_at_speaker_transitions(
        [echo_clause],
        diarized,
        pair_change_scorer=lambda s1, e1, s2, e2: 0.22,
    )
    assert [c.text for c in split_echo] == ["他们两个做", "补水", "补水", "好吧。"]
    assert [c.must_split_prev for c in split_echo] == [False, True, True, True]

    # Over-splitting guard: common filler/stutter words never split even with noisy + high pair score
    stutter_clauses = [
        Clause(
            index=1,
            sentence_id=1,
            text="我看看看看再说。",
            start_ms=1000,
            end_ms=2600,
            words=(
                QwenWordToken("我", 1000, 1450),
                QwenWordToken("看看", 1450, 1800),
                QwenWordToken("看看", 1800, 2150),
                QwenWordToken("再说", 2150, 2600, punctuation="。"),
            ),
        ),
        Clause(
            index=2,
            sentence_id=2,
            text="真的没有没有办法。",
            start_ms=3000,
            end_ms=4600,
            words=(
                QwenWordToken("真的", 3000, 3450),
                QwenWordToken("没有", 3450, 3800),
                QwenWordToken("没有", 3800, 4150),
                QwenWordToken("办法", 4150, 4600, punctuation="。"),
            ),
        ),
        Clause(
            index=3,
            sentence_id=3,
            text="我就不做不做。",
            start_ms=5000,
            end_ms=6600,
            words=(
                QwenWordToken("我就", 5000, 5450),
                QwenWordToken("不", 5450, 5650),
                QwenWordToken("做", 5650, 5850),
                QwenWordToken("不", 5850, 6050),
                QwenWordToken("做", 6050, 6250, punctuation="。"),
            ),
        ),
        # Short <300ms span repetition is also guarded
        Clause(
            index=4,
            sentence_id=4,
            text="我喜欢补水补水。",
            start_ms=7000,
            end_ms=8200,
            words=(
                QwenWordToken("我喜欢", 7000, 7500),
                QwenWordToken("补水", 7500, 7700),
                QwenWordToken("补水", 7700, 7950, punctuation="。"),
            ),
        ),
    ]
    guarded = split_clauses_at_speaker_transitions(
        stutter_clauses,
        (SpeakerSegment(1, 500, 9000),),
        noisy_intervals_ms=[(1000, 9000)],
        pair_change_scorer=lambda s1, e1, s2, e2: 0.90,
    )
    assert len(guarded) == 4
    assert all(not c.must_split_prev for c in guarded)


def test_stage3_constrained_assignment_uses_scorer_local_set_and_blocks_merge() -> None:
    # Case A: clause_speaker_scorer resolves alternative speaker on must_split_prev boundary
    diarized = (
        SpeakerSegment(1, 10000, 20000),
        SpeakerSegment(2, 22000, 25000),
        SpeakerSegment(3, 12000, 13000),
    )
    clauses = [
        Clause(index=1, sentence_id=1, text="第一句，", start_ms=14000, end_ms=15000, words=()),
        Clause(
            index=2,
            sentence_id=1,
            text="第二句。",
            start_ms=15100,
            end_ms=16000,
            words=(),
            must_split_prev=True,
        ),
    ]

    # Even with modest score (0.05 < acoustic_override_threshold), Stage 3 respects scorer alt speaker
    turns_scored = align_clauses_with_diarization(
        clauses,
        diarized,
        clause_speaker_scorer=lambda s, e: (3, 0.05) if s == 15100 else (1, 0.30),
    )
    assert [(t.speaker_id, t.text) for t in turns_scored] == [(1, "第一句，"), (3, "第二句。")]

    # Case B: without scorer, picks nearest active alternative speaker within +-15000ms
    # (spk 3 is closer than spk 2 here)
    turns_local = align_clauses_with_diarization(clauses, diarized)
    assert [(t.speaker_id, t.text) for t in turns_local] == [(1, "第一句，"), (3, "第二句。")]

    # Case C: when NO alternative speaker exists within +-15000ms, speaker stays 1
    # without inventing speaker IDs, and Pass 3 blocks merging across must_split_prev.
    far_diarized = (
        SpeakerSegment(1, 10000, 20000),
        SpeakerSegment(2, 50000, 52000),  # > 15000ms away
    )
    turns_unmerged = align_clauses_with_diarization(clauses, far_diarized)
    assert [(t.speaker_id, t.text) for t in turns_unmerged] == [(1, "第一句，"), (1, "第二句。")]


def test_align_qwen_with_diarization_forwards_stage2_signals_end_to_end() -> None:
    words = (
        QwenWordToken("你们", 10000, 10400),
        QwenWordToken("确定", 10400, 10800),
        QwenWordToken("确定", 10800, 11200),
        QwenWordToken("这样吗", 11200, 11600, punctuation="。"),
    )
    sentence = QwenSentence(
        sentence_id=1,
        speaker_id=0,
        start_ms=10000,
        end_ms=11600,
        text="你们确定确定这样吗。",
        words=words,
    )
    qwen_res = QwenTranscriptionResult(sentences=(sentence,), words=words, raw_response={})
    diarized = (
        SpeakerSegment(2, 6000, 9500),
        SpeakerSegment(1, 9600, 12500),
    )

    transcript = align_qwen_with_diarization(
        qwen_res,
        diarized,
        noisy_intervals_ms=[(10350, 11250)],
        channel_flip_timestamps_ms=[10800],
        pair_change_scorer=lambda s1, e1, s2, e2: 0.32,
    )
    assert [(t.speaker_id, t.text) for t in transcript.turns] == [
        (1, "你们"),
        (2, "确定"),
        (1, "确定"),
        (2, "这样吗。"),
    ]


def test_source_c_keeps_repetition_unit_atomic_across_diarization_transition() -> None:
    # Regression test: X1 ("9331", 81710-82910) spans a diarization transition at 82430.
    # Source A must NOT re-split inside the atomic Source C repetition unit into "93" / "31".
    words = (
        QwenWordToken("你", 77310, 77430),
        QwenWordToken("手机号码", 77430, 78390),
        QwenWordToken("1", 78470, 78550),
        QwenWordToken("8", 78550, 78630),
        QwenWordToken("1", 78630, 79010),
        QwenWordToken("1", 79010, 79390),
        QwenWordToken("8", 79390, 79870),
        QwenWordToken("1", 79870, 79950),
        QwenWordToken("5", 79950, 80030),
        QwenWordToken("5", 80030, 80390),
        QwenWordToken("1", 80390, 80690),
        QwenWordToken("5", 80690, 80990),
        QwenWordToken("5", 80990, 81150),
        QwenWordToken("5", 81150, 81310),
        QwenWordToken("1", 81310, 81510),
        QwenWordToken("5", 81510, 81710),
        QwenWordToken("9", 81710, 82070),
        QwenWordToken("3", 82070, 82370),
        QwenWordToken("3", 82370, 82670),
        QwenWordToken("1", 82670, 82910),
        QwenWordToken("9", 82910, 83150),
        QwenWordToken("3", 83150, 83270),
        QwenWordToken("3", 83270, 83390),
        QwenWordToken("1", 83390, 83630, punctuation="。"),
    )
    sentence = QwenSentence(
        sentence_id=21,
        speaker_id=0,
        start_ms=77310,
        end_ms=83630,
        text="你手机号码1811815515551593319331。",
        words=words,
    )
    qwen_res = QwenTranscriptionResult(sentences=(sentence,), words=words, raw_response={})
    diarized = (
        SpeakerSegment(1, 77000, 81710),
        SpeakerSegment(2, 81710, 82430),
        SpeakerSegment(1, 82430, 82570),
        SpeakerSegment(1, 82610, 83610),
    )

    transcript = align_qwen_with_diarization(qwen_res, diarized)
    assert [(t.speaker_id, t.text) for t in transcript.turns] == [
        (1, "你手机号码"),
        (2, "181"),
        (1, "181"),
        (2, "5515"),
        (1, "5515"),
        (2, "9331"),
        (1, "9331。"),
    ]


def test_raw_nemotron_inter_clause_scd_and_run_propagation() -> None:
    from funasr_transcriber.qwen_hybrid_aligner import build_scd_report

    # 3 sentences: ch2 -> ch3 (2 clauses) -> ch2, where 3D-Speaker mapped all to spk=1
    s1 = QwenSentence(
        sentence_id=1,
        speaker_id=0,
        start_ms=5400,
        end_ms=8000,
        text="你这边怎么确定？",
        words=(
            QwenWordToken("你这边", 5400, 6500),
            QwenWordToken("怎么确定", 6500, 8000, "？"),
        ),
    )
    s2 = QwenSentence(
        sentence_id=2,
        speaker_id=0,
        start_ms=8040,
        end_ms=10920,
        text="你刚刚说那个，主光针换光子是吧？",
        words=(
            QwenWordToken("你刚刚说那个", 8040, 9200, "，"),
            QwenWordToken("主光针换光子是吧", 9300, 10920, "？"),
        ),
    )
    s3 = QwenSentence(
        sentence_id=3,
        speaker_id=0,
        start_ms=11080,
        end_ms=13400,
        text="对，你可以换光子。",
        words=(
            QwenWordToken("对", 11080, 11400, "，"),
            QwenWordToken("你可以换光子", 11500, 13400, "。"),
        ),
    )
    qwen_res = QwenTranscriptionResult(
        sentences=(s1, s2, s3),
        words=(*s1.words, *s2.words, *s3.words),
        raw_response={},
    )
    # Diarized segments collapsed to spk=1 in [4000, 18000], with spk=2 earlier at [100, 800]
    diarized = [
        SpeakerSegment(2, 100, 800),
        SpeakerSegment(1, 4000, 18000),
    ]
    # Raw Nemotron clearly separates ch=2 [5400, 7700], ch=3 [7960, 10880], ch=2 [11100, 17460]
    raw_nem = [
        SpeakerSegment(2, 5400, 7700),
        SpeakerSegment(3, 7960, 10880),
        SpeakerSegment(2, 11100, 17460),
    ]
    transcript = align_qwen_with_diarization(
        qwen_res,
        diarized,
        raw_nemotron_segments=raw_nem,
        turn_merge_gap_ms=1000,
    )
    assert len(transcript.turns) == 3
    assert [t.speaker_id for t in transcript.turns] == [1, 2, 1]
    assert transcript.turns[1].text == "你刚刚说那个，主光针换光子是吧？"

    report = build_scd_report(
        qwen_res,
        diarized,
        raw_nemotron_segments=raw_nem,
        turn_merge_gap_ms=1000,
    )
    assert report["switch_count"] == 2
    assert report["turn_count"] == 3


def test_split_clause_source_ab_skips_same_raw_nemotron_channel() -> None:
    from funasr_transcriber.qwen_hybrid_aligner import _split_clause_source_ab

    words = (
        QwenWordToken("你今天", 1000, 1700),
        QwenWordToken("过来", 1700, 2400),
        QwenWordToken("看看", 2600, 3300),
        QwenWordToken("这个", 3300, 4000, "。"),
    )
    clause = Clause(
        index=1,
        sentence_id=1,
        text="你今天过来看看这个。",
        start_ms=1000,
        end_ms=4000,
        words=words,
    )
    diarized = (
        SpeakerSegment(1, 1000, 2500),
        SpeakerSegment(2, 2500, 4000),
    )
    raw_nem = (SpeakerSegment(7, 1000, 4000),)

    parts = _split_clause_source_ab(
        clause,
        diarized,
        min_side_ms=200,
        noisy_intervals=[(1000, 4000)],
        channel_flips=[2500],
        pair_change_scorer=lambda *_: 0.55,
        raw_nemotron_segments=raw_nem,
    )
    assert len(parts) == 1
    assert parts[0].text == "你今天过来看看这个。"

    # Source B guard: if one side has raw_ch=None and not has_diff_ov, filler word does not split
    filler_words = (
        QwenWordToken("对", 1000, 1400),
        QwenWordToken("今天过来", 1500, 2400),
        QwenWordToken("看看这个", 2600, 4000, "。"),
    )
    filler_clause = Clause(
        index=2,
        sentence_id=2,
        text="对今天过来看看这个。",
        start_ms=1000,
        end_ms=4000,
        words=filler_words,
    )
    # Wait: only left_text == "对" triggers filler guard when split at 1450
    parts_filler = _split_clause_source_ab(
        filler_clause,
        (),
        min_side_ms=200,
        noisy_intervals=[],
        channel_flips=[1450],
        pair_change_scorer=lambda *_: 0.55,
        raw_nemotron_segments=(SpeakerSegment(7, 1500, 4000),),
    )
    assert len(parts_filler) == 1


def test_split_clause_on_repetitions_guards_same_raw_channel_and_trailing_merge() -> None:
    from funasr_transcriber.qwen_hybrid_aligner import _split_clause_on_repetitions

    # Non-numeric repetition on same raw channel: noisy + far flip should NOT split
    words_no_split = (
        QwenWordToken("可以", 1000, 1500),
        QwenWordToken("可以", 1600, 2100),
        QwenWordToken("安排", 2200, 2800, "。"),
    )
    clause_no_split = Clause(
        index=1,
        sentence_id=1,
        text="可以可以安排。",
        start_ms=1000,
        end_ms=2800,
        words=words_no_split,
    )
    parts_no_split = _split_clause_on_repetitions(
        clause_no_split,
        diarized_segments=(SpeakerSegment(1, 1000, 2800),),
        noisy_intervals=[(1000, 2800)],
        channel_flips=[1050],  # Outside inner boundary [1500-150, 1600+150]
        pair_change_scorer=lambda *_: 0.30,
        raw_nemotron_segments=(SpeakerSegment(3, 1000, 2800),),
    )
    assert len(parts_no_split) == 1

    # Numeric repetition with trailing >= 300ms sharing raw channel with X2 merges trailing into X2
    words_trail = (
        QwenWordToken("18", 1000, 1400),
        QwenWordToken("18", 1500, 1900),
        QwenWordToken("对对", 2000, 2600, "。"),
    )
    clause_trail = Clause(
        index=2,
        sentence_id=2,
        text="1818对对。",
        start_ms=1000,
        end_ms=2600,
        words=words_trail,
    )
    parts_trail = _split_clause_on_repetitions(
        clause_trail,
        diarized_segments=(SpeakerSegment(1, 1000, 1450), SpeakerSegment(2, 1450, 2600)),
        noisy_intervals=[],
        channel_flips=[1450],
        pair_change_scorer=None,
        raw_nemotron_segments=(SpeakerSegment(1, 1000, 1450), SpeakerSegment(2, 1450, 2600)),
    )
    assert [p.text for p, _ in parts_trail] == ["18", "18对对。"]
    assert [p.must_split_prev for p, _ in parts_trail] == [False, True]


def test_assign_speakers_by_constrained_tracklets_cannot_link_and_absorption() -> None:
    import numpy as np
    from funasr_transcriber.qwen_hybrid_aligner import assign_speakers_by_constrained_tracklets

    # Construct turns:
    # A1 (0-4s, ch=1), B1 (4.5-8.5s, ch=2), A2 (9-13s, ch=1), B2 (13.5-17.5s, ch=2),
    # A3 (18-21s, ch=1), B3 (21.5-24.5s, ch=2),
    # Minor M (25-29.5s, ch=3, adjacent Cannot-Link to B3, sim closer to B than A but blocked from B),
    # Short unassigned S (30-31s, ch=None, flanked by M->A4? Let's flank by B4 (31.5-35s, ch=2)),
    # A4 (58-63s, ch=1 - >25s after A3 so new tracklet for A, merged via AHC!).
    clauses = [
        Clause(index=1, sentence_id=1, text="A1。", start_ms=0, end_ms=4000, words=(), must_split_prev=False),
        Clause(index=2, sentence_id=2, text="B1。", start_ms=4500, end_ms=8500, words=(), must_split_prev=True, scd_reason="raw_nem_ch:1->2"),
        Clause(index=3, sentence_id=3, text="A2。", start_ms=9000, end_ms=13000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->1"),
        Clause(index=4, sentence_id=4, text="B2。", start_ms=13500, end_ms=17500, words=(), must_split_prev=True, scd_reason="raw_nem_ch:1->2"),
        Clause(index=5, sentence_id=5, text="A3。", start_ms=18000, end_ms=21000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->1"),
        Clause(index=6, sentence_id=6, text="B3。", start_ms=21500, end_ms=24500, words=(), must_split_prev=True, scd_reason="raw_nem_ch:1->2"),
        Clause(index=7, sentence_id=7, text="M。", start_ms=25000, end_ms=29500, words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->3"),
        Clause(index=8, sentence_id=8, text="S。", start_ms=30000, end_ms=31000, words=(), must_split_prev=True, scd_reason="diar_spk:1->2"),
        Clause(index=9, sentence_id=9, text="B4。", start_ms=31500, end_ms=35000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:1->2"),
        Clause(index=10, sentence_id=10, text="A4。", start_ms=62000, end_ms=67000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->1"),
    ]
    raw_nem = (
        SpeakerSegment(1, 0, 4000),
        SpeakerSegment(2, 4500, 8500),
        SpeakerSegment(1, 9000, 13000),
        SpeakerSegment(2, 13500, 17500),
        SpeakerSegment(1, 18000, 21000),
        SpeakerSegment(2, 21500, 24500),
        SpeakerSegment(3, 25000, 29500),
        SpeakerSegment(2, 31500, 35000),
        SpeakerSegment(1, 62000, 67000),
    )

    emb_a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    # Moderately similar to A (cos=0.75 > 0.58), so only Cannot-Link keeps A & B separate!
    emb_b = np.array([0.75, 0.6614378, 0.0], dtype=np.float32)
    # Minor M has cos=0.80 with A and cos=0.95 with B, but M has Cannot-Link to B -> must absorb into A!
    emb_m = np.array([0.80, 0.60, 0.0], dtype=np.float32)
    emb_s = np.array([0.99, 0.141, 0.0], dtype=np.float32)

    def extractor(s: int, e: int):
        if s == 25000:
            return emb_m
        if s == 30000:
            return emb_s
        if s in (0, 9000, 18000, 62000):
            return emb_a
        return emb_b

    ok = assign_speakers_by_constrained_tracklets(clauses, raw_nem, [], extractor)
    assert ok is True

    # Core speakers: A=1, B=2
    assert clauses[0].speaker_id == 1
    assert clauses[1].speaker_id == 2
    assert clauses[2].speaker_id == 1
    assert clauses[3].speaker_id == 2
    assert clauses[4].speaker_id == 1
    assert clauses[5].speaker_id == 2
    # Minor M absorbed into A (1), NOT B (2) due to Cannot-Link with B
    assert clauses[6].speaker_id == 1
    # Short S flanked by M(1) and B4(2): sandwich rule or constraint assigns without same-speaker SWITCH conflict
    assert clauses[8].speaker_id == 2
    # Distant tracklet A4 merged into A (1)
    assert clauses[9].speaker_id == 1

    # Zero adjacent must_split_prev same-speaker conflicts
    for idx in range(1, len(clauses)):
        if clauses[idx].must_split_prev:
            assert clauses[idx].speaker_id != clauses[idx - 1].speaker_id


def test_align_qwen_with_diarization_constrained_tracklets_end_to_end() -> None:
    import numpy as np

    sentences = []
    all_words = []
    raw_nem = []
    # 6 alternating sentences (ch1 -> ch2 -> ch1 -> ch2 -> ch1 -> ch2), each 4s
    for idx in range(6):
        s_ms = idx * 4500
        e_ms = s_ms + 4000
        ch = 1 if idx % 2 == 0 else 2
        w = QwenWordToken(f"说话{idx}", s_ms, e_ms, "。")
        sentences.append(
            QwenSentence(
                sentence_id=idx + 1,
                speaker_id=0,
                start_ms=s_ms,
                end_ms=e_ms,
                text=f"说话{idx}。",
                words=(w,),
            )
        )
        all_words.append(w)
        raw_nem.append(SpeakerSegment(ch, s_ms, e_ms))

    qwen_res = QwenTranscriptionResult(sentences=tuple(sentences), words=tuple(all_words), raw_response={})
    # Collapsed 3D-Speaker output (only 1 speaker)
    diarized = (SpeakerSegment(1, 0, 30000),)

    emb_1 = np.array([1.0, 0.0], dtype=np.float32)
    emb_2 = np.array([0.70, 0.7141428], dtype=np.float32)

    def extractor(s: int, e: int):
        idx = s // 4500
        return emb_1 if idx % 2 == 0 else emb_2

    transcript = align_qwen_with_diarization(
        qwen_res,
        diarized,
        raw_nemotron_segments=raw_nem,
        span_embedding_extractor=extractor,
    )
    assert transcript.speaker_count == 2
    assert [t.speaker_id for t in transcript.turns] == [1, 2, 1, 2, 1, 2]


def test_constrained_tracklets_merges_multiclause_mid_clause_and_promotes_long_two_turn_speaker() -> None:
    import numpy as np
    from funasr_transcriber.qwen_hybrid_aligner import assign_speakers_by_constrained_tracklets

    # Turn 0 (ch=1): 0-4s
    # Turn 1 (ch=1, multi-clause mid_clause_diar): 4.1-8.5s -> should merge into Turn 0 via safety net!
    # Turn 2..6: alternating ch=2 / ch=1
    # Turn 7 (ch=5, 3s) -> Turn 8 (ch=1, 2s) -> Turn 9 (ch=5, 5 clauses, 14s):
    # Speaker C (ch=5) forms 1 tracklet with 2 SCD turns, 6 clauses >= 5, total 17s >= 15s -> promoted to major speaker 3!
    clauses = [
        Clause(index=1, sentence_id=1, text="A0。", start_ms=0, end_ms=4000, words=(), must_split_prev=False),
        Clause(index=2, sentence_id=1, text="A0续1，", start_ms=4100, end_ms=6000, words=(), must_split_prev=True, scd_reason="mid_clause_diar"),
        Clause(index=3, sentence_id=2, text="A0续2。", start_ms=6100, end_ms=8500, words=(), must_split_prev=False, scd_reason="same_raw_nem_ch:1"),
        Clause(index=4, sentence_id=3, text="B1。", start_ms=9000, end_ms=14000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:1->2"),
        Clause(index=5, sentence_id=4, text="A1。", start_ms=14500, end_ms=19000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->1"),
        Clause(index=6, sentence_id=5, text="B2。", start_ms=19500, end_ms=24000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:1->2"),
        Clause(index=7, sentence_id=6, text="A2。", start_ms=24500, end_ms=29000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->1"),
        Clause(index=8, sentence_id=7, text="B3。", start_ms=29500, end_ms=34000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:1->2"),
        Clause(index=9, sentence_id=8, text="C1。", start_ms=35000, end_ms=38000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->5"),
        Clause(index=10, sentence_id=9, text="A3。", start_ms=38500, end_ms=40500, words=(), must_split_prev=True, scd_reason="raw_nem_ch:5->1"),
        Clause(index=11, sentence_id=10, text="C2a，", start_ms=41000, end_ms=43800, words=(), must_split_prev=True, scd_reason="raw_nem_ch:1->5"),
        Clause(index=12, sentence_id=10, text="C2b，", start_ms=43800, end_ms=46600, words=(), must_split_prev=False, scd_reason="same_raw_nem_ch:5"),
        Clause(index=13, sentence_id=10, text="C2c，", start_ms=46600, end_ms=49400, words=(), must_split_prev=False, scd_reason="same_raw_nem_ch:5"),
        Clause(index=14, sentence_id=10, text="C2d，", start_ms=49400, end_ms=52200, words=(), must_split_prev=False, scd_reason="same_raw_nem_ch:5"),
        Clause(index=15, sentence_id=10, text="C2e。", start_ms=52200, end_ms=55000, words=(), must_split_prev=False, scd_reason="same_raw_nem_ch:5"),
    ]
    raw_nem = (
        SpeakerSegment(1, 0, 8500),
        SpeakerSegment(2, 9000, 14000),
        SpeakerSegment(1, 14500, 19000),
        SpeakerSegment(2, 19500, 24000),
        SpeakerSegment(1, 24500, 29000),
        SpeakerSegment(2, 29500, 34000),
        SpeakerSegment(5, 35000, 38000),
        SpeakerSegment(1, 38500, 40500),
        SpeakerSegment(5, 41000, 55000),
    )
    emb_a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    emb_b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    emb_c = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    def extractor(s: int, e: int):
        if s == 35000 or s >= 41000:
            return emb_c
        if s in (9000, 19500, 29500):
            return emb_b
        return emb_a

    ok = assign_speakers_by_constrained_tracklets(clauses, raw_nem, [], extractor)
    assert ok is True
    # Multi-clause mid_clause_diar merged into Turn 0 (spk=1) and cleared must_split_prev
    assert clauses[1].must_split_prev is False
    assert clauses[0].speaker_id == clauses[1].speaker_id == clauses[2].speaker_id == 1
    # 2-turn long speaker C promoted to core speaker 3
    assert clauses[8].speaker_id == 3
    assert clauses[9].speaker_id == 1
    assert all(c.speaker_id == 3 for c in clauses[10:])


def test_co_channel_coherence_gate_splits_f0_jump_and_adds_cannot_link() -> None:
    import numpy as np
    from funasr_transcriber.qwen_hybrid_aligner import assign_speakers_by_constrained_tracklets

    # Consultant (ch=2, emb_a, 235 Hz) interleaves with ch=3 where two customers alternate:
    # - Customer H (245 Hz, emb_h) at 5..7.6s and 12..14.6s (total 5.2s >= 5s, clean >= 3.5s)
    # - Customer L (195 Hz, emb_l) at 19..21.6s and 26..28.6s on the SAME ch=3, plus 50..64s on ch=4!
    # Gate 1 must split ch=3 on the 50Hz F0 drop (sim(emb_h, emb_l)=0.20 < 0.47),
    # promote Customer H as its own core speaker (since sim < 0.42), and merge Customer L across ch=3 and ch=4.
    clauses = [
        Clause(index=1, sentence_id=1, text="A1。", start_ms=0, end_ms=4500, words=(), must_split_prev=False),
        Clause(index=2, sentence_id=2, text="H1。", start_ms=5000, end_ms=7600, words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->3"),
        Clause(index=3, sentence_id=3, text="A2。", start_ms=8000, end_ms=11500, words=(), must_split_prev=True, scd_reason="raw_nem_ch:3->2"),
        Clause(index=4, sentence_id=4, text="H2。", start_ms=12000, end_ms=14600, words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->3"),
        Clause(index=5, sentence_id=5, text="A3。", start_ms=15000, end_ms=18500, words=(), must_split_prev=True, scd_reason="raw_nem_ch:3->2"),
        Clause(index=6, sentence_id=6, text="L1。", start_ms=19000, end_ms=21600, words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->3"),
        Clause(index=7, sentence_id=7, text="A4。", start_ms=22000, end_ms=25500, words=(), must_split_prev=True, scd_reason="raw_nem_ch:3->2"),
        Clause(index=8, sentence_id=8, text="L2。", start_ms=26000, end_ms=28600, words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->3"),
        Clause(index=9, sentence_id=9, text="A5。", start_ms=30000, end_ms=40000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:3->2"),
        Clause(index=10, sentence_id=10, text="L3。", start_ms=45000, end_ms=52000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->4"),
        Clause(index=11, sentence_id=11, text="A6。", start_ms=53000, end_ms=56000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:4->2"),
        Clause(index=12, sentence_id=12, text="L4。", start_ms=57000, end_ms=64000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->4"),
        Clause(index=13, sentence_id=13, text="A7。", start_ms=65000, end_ms=68000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:4->2"),
        Clause(index=14, sentence_id=14, text="L5。", start_ms=69000, end_ms=75000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->4"),
    ]
    raw_nem = (
        SpeakerSegment(2, 0, 4500),
        SpeakerSegment(3, 5000, 7600),
        SpeakerSegment(2, 8000, 11500),
        SpeakerSegment(3, 12000, 14600),
        SpeakerSegment(2, 15000, 18500),
        SpeakerSegment(3, 19000, 21600),
        SpeakerSegment(2, 22000, 25500),
        SpeakerSegment(3, 26000, 28600),
        SpeakerSegment(2, 30000, 40000),
        SpeakerSegment(4, 45000, 52000),
        SpeakerSegment(2, 53000, 56000),
        SpeakerSegment(4, 57000, 64000),
        SpeakerSegment(2, 65000, 68000),
        SpeakerSegment(4, 69000, 75000),
    )

    emb_a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    emb_h = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    # cos(emb_h, emb_l) = 0.20 < 0.47
    emb_l = np.array([0.0, 0.20, float(np.sqrt(1.0 - 0.04))], dtype=np.float32)

    def emb_extractor(s: int, _e: int):
        if s in (5000, 12000):
            return emb_h
        if s in (19000, 26000) or s >= 45000 and s not in (53000, 65000):
            return emb_l
        return emb_a

    def pitch_extractor(s: int, _e: int):
        if s in (5000, 12000):
            return 245.0
        if s in (19000, 26000) or s >= 45000 and s not in (53000, 65000):
            return 195.0
        return 235.0

    ok = assign_speakers_by_constrained_tracklets(
        clauses,
        raw_nem,
        [],
        emb_extractor,
        span_pitch_extractor=pitch_extractor,
    )
    assert ok is True
    # Consultant A is speaker 1; H1/H2 (spk 2) and L1..L5 (spk 3) are separated despite sharing ch=3
    assert clauses[0].speaker_id == 1
    assert clauses[1].speaker_id == clauses[3].speaker_id
    assert clauses[5].speaker_id == clauses[7].speaker_id == clauses[9].speaker_id == clauses[11].speaker_id == clauses[13].speaker_id
    assert clauses[1].speaker_id != clauses[5].speaker_id
    assert clauses[0].speaker_id != clauses[1].speaker_id
    assert clauses[0].speaker_id != clauses[5].speaker_id


def test_co_channel_coherence_gate2_long_pause_short_tracklet_cannot_link() -> None:
    import numpy as np
    from funasr_transcriber.qwen_hybrid_aligner import assign_speakers_by_constrained_tracklets

    # Short tracklet on ch=1 (5..6.4s + 8..9.4s -> dur=2.8s < 4.5s, onset_f0=250Hz, emb_h)
    # followed by >16s gap (9.4s -> 28.0s = 18.6s) while ch=2 talks, then ch=1 resumes at 28..33s (195Hz, emb_l).
    # Give cos(emb_h, emb_l) = 0.35 (< 0.38 for Gate 2), and no third speaker:
    # Gate 2 splits [5..9.4s] from [28..55s] and adds Cannot-Link, blocking absorption into emb_l!
    clauses = [
        Clause(index=1, sentence_id=1, text="A1。", start_ms=0, end_ms=4500, words=(), must_split_prev=False),
        Clause(index=2, sentence_id=2, text="H1。", start_ms=5000, end_ms=6400, words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->1"),
        Clause(index=3, sentence_id=3, text="A2。", start_ms=6600, end_ms=7800, words=(), must_split_prev=True, scd_reason="raw_nem_ch:1->2"),
        Clause(index=4, sentence_id=4, text="H2。", start_ms=8000, end_ms=9400, words=(), must_split_prev=True, scd_reason="rep_X->X"),
        Clause(index=5, sentence_id=5, text="A3。", start_ms=10000, end_ms=27500, words=(), must_split_prev=True, scd_reason="raw_nem_ch:1->2"),
        Clause(index=6, sentence_id=6, text="L1。", start_ms=28000, end_ms=33000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->1"),
        Clause(index=7, sentence_id=7, text="A4。", start_ms=33500, end_ms=37000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:1->2"),
        Clause(index=8, sentence_id=8, text="L2。", start_ms=37500, end_ms=42500, words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->1"),
        Clause(index=9, sentence_id=9, text="A5。", start_ms=43000, end_ms=46500, words=(), must_split_prev=True, scd_reason="raw_nem_ch:1->2"),
        Clause(index=10, sentence_id=10, text="L3。", start_ms=47000, end_ms=52000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->1"),
        Clause(index=11, sentence_id=11, text="C1。", start_ms=53000, end_ms=58000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:1->3"),
        Clause(index=12, sentence_id=12, text="A6。", start_ms=58500, end_ms=61000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:3->2"),
        Clause(index=13, sentence_id=13, text="C2。", start_ms=61500, end_ms=66500, words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->3"),
        Clause(index=14, sentence_id=14, text="A7。", start_ms=67000, end_ms=69500, words=(), must_split_prev=True, scd_reason="raw_nem_ch:3->2"),
        Clause(index=15, sentence_id=15, text="C3。", start_ms=70000, end_ms=75000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->3"),
    ]
    raw_nem = (
        SpeakerSegment(2, 0, 4500),
        SpeakerSegment(1, 5000, 6400),
        SpeakerSegment(2, 6600, 7800),
        SpeakerSegment(1, 8000, 9400),
        SpeakerSegment(2, 10000, 27500),
        SpeakerSegment(1, 28000, 33000),
        SpeakerSegment(2, 33500, 37000),
        SpeakerSegment(1, 37500, 42500),
        SpeakerSegment(2, 43000, 46500),
        SpeakerSegment(1, 47000, 52000),
        SpeakerSegment(3, 53000, 58000),
        SpeakerSegment(2, 58500, 61000),
        SpeakerSegment(3, 61500, 66500),
        SpeakerSegment(2, 67000, 69500),
        SpeakerSegment(3, 70000, 75000),
    )

    emb_a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    emb_h = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    emb_l = np.array([0.0, 0.35, float(np.sqrt(1.0 - 0.35**2))], dtype=np.float32)
    emb_c = np.array([0.0, 0.10, -float(np.sqrt(1.0 - 0.01))], dtype=np.float32)

    def emb_extractor(s: int, _e: int):
        if s in (5000, 8000):
            return emb_h
        if s in (28000, 37500, 47000):
            return emb_l
        if s in (53000, 61500, 70000):
            return emb_c
        return emb_a

    def pitch_extractor(s: int, _e: int):
        if s in (5000, 8000):
            return 250.0
        if s in (28000, 37500, 47000):
            return 195.0
        if s in (53000, 61500, 70000):
            return 245.0
        return 235.0

    ok = assign_speakers_by_constrained_tracklets(
        clauses,
        raw_nem,
        [],
        emb_extractor,
        span_pitch_extractor=pitch_extractor,
    )
    assert ok is True
    # H1/H2 (ch=1 early) has Cannot-Link with L1/L2/L3 (ch=1 late) and Cannot-Link with A (ch=2),
    # so H1/H2 must NOT merge into L1/L2/L3 despite sharing ch=1 and cos=0.35!
    assert clauses[5].speaker_id == clauses[7].speaker_id == clauses[9].speaker_id
    assert clauses[1].speaker_id != clauses[5].speaker_id
    assert clauses[1].speaker_id == clauses[3].speaker_id


def test_gate1_ignores_noisy_filler_turns_and_sandwich_absorbs_micro_unchanneled() -> None:
    import numpy as np
    from funasr_transcriber.qwen_hybrid_aligner import assign_speakers_by_constrained_tracklets

    # Consultation customer (ch=3, emb_l, 195 Hz) has an early noisy turn (600-800ms / noisy=True, f0=275 Hz)
    # and a filler turn ("嗯嗯嗯", f0=275 Hz), followed by clean content turns ("我今天不能做破皮的。", f0=195 Hz).
    # Gate 1 must NOT split on the noisy/filler 275 Hz turns!
    # Also includes a sub-second ch=None filler ("嗯", 500ms) sandwiched between Spk 1 and Spk 2 while Spk 3 is nearby.
    clauses = [
        Clause(index=1, sentence_id=1, text="A1。", start_ms=0, end_ms=4500, words=(), must_split_prev=False),
        Clause(index=2, sentence_id=2, text="C1。", start_ms=5000, end_ms=8000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->4"),
        Clause(index=3, sentence_id=3, text="A2。", start_ms=8500, end_ms=13000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:4->2"),
        Clause(index=4, sentence_id=4, text="C2。", start_ms=13500, end_ms=16500, words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->4"),
        Clause(index=5, sentence_id=5, text="A3。", start_ms=17000, end_ms=22000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:4->2"),
        Clause(index=6, sentence_id=6, text="C3。", start_ms=22500, end_ms=25500, words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->4"),
        Clause(index=7, sentence_id=7, text="噪声句。", start_ms=26000, end_ms=28000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:4->3"),
        Clause(index=8, sentence_id=8, text="A4。", start_ms=28500, end_ms=33000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:3->2"),
        Clause(index=9, sentence_id=9, text="嗯嗯嗯", start_ms=33500, end_ms=35500, words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->3"),
        Clause(index=10, sentence_id=10, text="A5。", start_ms=36000, end_ms=40000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:3->2"),
        Clause(index=11, sentence_id=11, text="我今天不能做破皮的。", start_ms=40500, end_ms=44500, words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->3"),
        Clause(index=12, sentence_id=12, text="A6。", start_ms=45000, end_ms=49000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:3->2"),
        Clause(index=13, sentence_id=13, text="嗯", start_ms=49200, end_ms=49700, words=(), must_split_prev=True, scd_reason="boundary_flip"),
        Clause(index=14, sentence_id=14, text="时间太长了不想做。", start_ms=50000, end_ms=55000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->3"),
        Clause(index=15, sentence_id=15, text="A7。", start_ms=56000, end_ms=61000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:3->2"),
        Clause(index=16, sentence_id=16, text="好再做个补水。", start_ms=62000, end_ms=67000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->3"),
    ]
    raw_nem = (
        SpeakerSegment(2, 0, 4500),
        SpeakerSegment(4, 5000, 8000),
        SpeakerSegment(2, 8500, 13000),
        SpeakerSegment(4, 13500, 16500),
        SpeakerSegment(2, 17000, 22000),
        SpeakerSegment(4, 22500, 25500),
        SpeakerSegment(3, 26000, 28000),
        SpeakerSegment(2, 28500, 33000),
        SpeakerSegment(3, 33500, 35500),
        SpeakerSegment(2, 36000, 40000),
        SpeakerSegment(3, 40500, 44500),
        SpeakerSegment(2, 45000, 49000),
        # No raw_nem segment at 49200-49700 -> dom_ch=None
        SpeakerSegment(3, 50000, 55000),
        SpeakerSegment(2, 56000, 61000),
        SpeakerSegment(3, 62000, 67000),
    )

    emb_a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    emb_c = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    emb_l = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    def emb_extractor(s: int, _e: int):
        if s in (5000, 13500, 22500):
            return emb_c
        if s == 49200:
            # Noisy micro filler happens to point toward emb_c!
            return emb_c
        if s in (26000, 33500, 40500, 50000, 62000):
            return emb_l
        return emb_a

    def pitch_extractor(s: int, _e: int):
        if s in (26000, 33500):
            return 275.0
        if s in (40500, 50000, 62000):
            return 195.0
        return 235.0

    ok = assign_speakers_by_constrained_tracklets(
        clauses,
        raw_nem,
        [(26000, 28000)],
        emb_extractor,
        span_pitch_extractor=pitch_extractor,
    )
    assert ok is True
    # All ch=3 turns (including early noisy/filler turns) stay united as one speaker!
    assert clauses[6].speaker_id == clauses[8].speaker_id == clauses[10].speaker_id == clauses[13].speaker_id == clauses[15].speaker_id
    # Micro ch=None filler "嗯" at 49200-49700 is absorbed into prev_sp (A) or next_sp (L), NOT Spk C!
    assert clauses[12].speaker_id in (clauses[11].speaker_id, clauses[13].speaker_id)
