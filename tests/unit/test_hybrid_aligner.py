"""Unit tests for FireRed hybrid aligner (SCD + constrained Tracklet+F0 diarization)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from funasr_transcriber.hybrid_aligner import (
    Clause,
    HybridAlignmentResult,
    WordToken,
    _split_clause_on_repetitions,
    _split_clause_source_ab,
    align_asr_with_hybrid_diarization,
    align_clauses_with_diarization,
    assign_speakers_by_constrained_tracklets,
    build_scd_report,
    clauses_from_asr_result,
    find_closest_segment_speaker,
    split_clauses_at_speaker_transitions,
)
from funasr_transcriber.schemas import (
    AlignmentConfidence,
    AsrResult,
    RecognizedSentence,
    SpeakerSegment,
    TimedToken,
)


def test_clauses_from_asr_result_punctuation_and_silence() -> None:
    asr = AsrResult(
        text="你好，今天天气不错。对吧？",
        sentences=(
            RecognizedSentence("你好，今天天气不错。对吧？", 1000, 4000, 0.95),
        ),
        tokens=(
            TimedToken("你好，", 1000, 1500),
            TimedToken("今天", 1550, 2000),
            TimedToken("天气", 2000, 2500),
            TimedToken("不错。", 2500, 3000),
            TimedToken("对吧？", 3200, 4000),
        ),
        duration_ms=4000,
    )

    clauses = clauses_from_asr_result(asr)
    assert len(clauses) == 3
    assert clauses[0].text == "你好，"
    assert clauses[0].start_ms == 1000
    assert clauses[0].end_ms == 1500
    assert clauses[0].sentence_id == 1
    assert clauses[0].words == (WordToken("你好", 1000, 1500, punctuation="，"),)

    assert clauses[1].text == "今天天气不错。"
    assert clauses[1].start_ms == 1550
    assert clauses[1].end_ms == 3000
    assert clauses[1].words[-1] == WordToken("不错", 2500, 3000, punctuation="。")

    assert clauses[2].text == "对吧？"
    assert clauses[2].start_ms == 3200
    assert clauses[2].end_ms == 4000


def test_clauses_from_asr_result_repeated_punctuation_and_leading_punct() -> None:
    asr = AsrResult(
        text="真的吗？！太好了。。",
        sentences=(
            RecognizedSentence("真的吗？！太好了。。", 100, 2500, 0.9),
        ),
        tokens=(
            TimedToken("真的", 100, 600),
            TimedToken("吗？！", 600, 1100),
            TimedToken("太好了。。", 1200, 2500),
        ),
        duration_ms=2500,
    )
    clauses = clauses_from_asr_result(asr)
    assert [c.text for c in clauses] == ["真的吗？！", "太好了。。"]
    assert clauses[0].words[1] == WordToken("吗", 600, 1100, punctuation="？！")
    assert clauses[1].words[0] == WordToken("太好了", 1200, 2500, punctuation="。。")

    leading_asr = AsrResult(
        text="，嗯，好。",
        sentences=(RecognizedSentence("，嗯，好。", 100, 1200, 0.9),),
        tokens=(
            TimedToken("，嗯，", 100, 600),
            TimedToken("好。", 700, 1200),
        ),
        duration_ms=1200,
    )
    leading_clauses = clauses_from_asr_result(leading_asr)
    assert [c.text for c in leading_clauses] == ["，嗯，", "好。"]


def test_clauses_from_asr_result_english_and_numeric_tokens() -> None:
    asr = AsrResult(
        text="Hello, world! Number 181, 3.14。",
        sentences=(
            RecognizedSentence("Hello, world! Number 181, 3.14。", 0, 3200, 0.92),
        ),
        tokens=(
            TimedToken("Hello,", 0, 500),
            TimedToken("world!", 550, 1100),
            TimedToken("Number", 1200, 1700),
            TimedToken("181,", 1750, 2300),
            TimedToken("3.14。", 2400, 3200),
        ),
        duration_ms=3200,
    )
    clauses = clauses_from_asr_result(asr)
    assert [c.text for c in clauses] == ["Hello,", "world!", "Number 181,", "3.14。"]
    assert clauses[0].words == (WordToken("Hello", 0, 500, punctuation=","),)
    assert clauses[2].words == (
        WordToken("Number", 1200, 1700),
        WordToken("181", 1750, 2300, punctuation=","),
    )
    assert clauses[3].words == (WordToken("3.14", 2400, 3200, punctuation="。"),)


def test_clauses_from_asr_result_unpunctuated_tokens_with_punctuated_sentences() -> None:
    asr = AsrResult(
        text="你好，世界。",
        sentences=(RecognizedSentence("你好，世界。", 1000, 3000, 0.9),),
        tokens=(
            TimedToken("你好", 1000, 1800),
            TimedToken("世界", 2000, 3000),
        ),
        duration_ms=3000,
    )
    clauses = clauses_from_asr_result(asr)
    assert [(c.text, c.start_ms, c.end_ms) for c in clauses] == [
        ("你好，", 1000, 1800),
        ("世界。", 2000, 3000),
    ]
    assert clauses[0].words == (WordToken("你好", 1000, 1800, punctuation="，"),)
    assert clauses[1].words == (WordToken("世界", 2000, 3000, punctuation="。"),)


def test_clauses_from_asr_result_missing_tokens_and_edge_fallbacks() -> None:
    # Missing tokens: proportional anchoring fallback
    no_tokens_asr = AsrResult(
        text="第一句，第二句。",
        tokens=(),
        sentences=(RecognizedSentence("第一句，第二句。", 1000, 3000, 0.9),),
        duration_ms=3000,
    )
    no_tok_clauses = clauses_from_asr_result(no_tokens_asr)
    assert [c.text for c in no_tok_clauses] == ["第一句，", "第二句。"]
    assert no_tok_clauses[0].start_ms == 1000
    assert no_tok_clauses[0].end_ms == 2000
    assert no_tok_clauses[1].start_ms == 2000
    assert no_tok_clauses[1].end_ms == 3000
    assert no_tok_clauses[0].words == ()

    # Missing sentences: synthetic sentence from tokens
    no_sent_asr = AsrResult(
        text="你好，世界。",
        tokens=(
            TimedToken("你好，", 500, 1000),
            TimedToken("世界。", 1050, 2000),
        ),
        sentences=(),
        duration_ms=2000,
    )
    no_sent_clauses = clauses_from_asr_result(no_sent_asr)
    assert [(c.text, c.start_ms, c.end_ms) for c in no_sent_clauses] == [
        ("你好，", 500, 1000),
        ("世界。", 1050, 2000),
    ]

    # Token spanning two clauses
    spanning_asr = AsrResult(
        text="你好，世界。",
        sentences=(RecognizedSentence("你好，世界。", 1000, 3000, 0.9),),
        tokens=(TimedToken("你好，世界。", 1000, 3000),),
        duration_ms=3000,
    )
    spanning_clauses = clauses_from_asr_result(spanning_asr)
    assert [c.text for c in spanning_clauses] == ["你好，", "世界。"]
    assert spanning_clauses[0].start_ms == 1000
    assert spanning_clauses[1].end_ms == 3000

    # Silence gap splitting inside unpunctuated clause
    silence_asr = AsrResult(
        text="前面一句后面一句。",
        sentences=(RecognizedSentence("前面一句后面一句。", 1000, 4000, 0.9),),
        tokens=(
            TimedToken("前面一句", 1000, 1800),
            TimedToken("后面一句。", 2400, 4000),  # 600ms silence gap >= 300ms
        ),
        duration_ms=4000,
    )
    silence_clauses = clauses_from_asr_result(silence_asr)
    assert [(c.text, c.start_ms, c.end_ms) for c in silence_clauses] == [
        ("前面一句", 1000, 1800),
        ("后面一句。", 2400, 4000),
    ]

    # Empty AsrResult
    empty_asr = AsrResult(text="", tokens=(), sentences=(), duration_ms=0)
    assert clauses_from_asr_result(empty_asr) == []
    empty_res = align_asr_with_hybrid_diarization(empty_asr, (SpeakerSegment(1, 0, 1000),))
    assert empty_res.clause_count == 0
    assert empty_res.switch_count == 0
    assert empty_res.transcript.turns == ()


def test_align_clauses_with_diarization_turn_switch() -> None:
    diarized = (
        SpeakerSegment(1, 1000, 3000),
        SpeakerSegment(2, 3100, 5000),
    )
    clauses = [
        Clause(index=1, sentence_id=1, text="第一句由说话人一说。", start_ms=1100, end_ms=2900, words=()),
        Clause(index=2, sentence_id=2, text="第二句由说话人二说。", start_ms=3200, end_ms=4800, words=()),
    ]
    turns = align_clauses_with_diarization(clauses, diarized)
    assert len(turns) == 2
    assert turns[0].speaker_id == 1
    assert turns[0].text == "第一句由说话人一说。"
    assert turns[0].source == "firered_hybrid"
    assert turns[1].speaker_id == 2
    assert turns[1].text == "第二句由说话人二说。"


def test_align_clauses_with_diarization_turn_merge() -> None:
    diarized = (SpeakerSegment(1, 1000, 5000),)
    clauses = [
        Clause(index=1, sentence_id=1, text="这是前半句，", start_ms=1000, end_ms=2000, words=()),
        Clause(index=2, sentence_id=1, text="这是后半句。", start_ms=2200, end_ms=3500, words=()),
    ]
    turns = align_clauses_with_diarization(clauses, diarized, turn_merge_gap_ms=1500)
    assert len(turns) == 1
    assert turns[0].speaker_id == 1
    assert turns[0].text == "这是前半句，这是后半句。"
    assert turns[0].start_ms == 1000
    assert turns[0].end_ms == 3500


def test_align_asr_with_hybrid_diarization_end_to_end() -> None:
    asr = AsrResult(
        text="欢迎光临。",
        sentences=(RecognizedSentence("欢迎光临。", 1000, 3000, 0.95),),
        tokens=(
            TimedToken("欢迎", 1000, 1800),
            TimedToken("光临。", 1850, 3000),
        ),
        duration_ms=3000,
    )
    diarized = (SpeakerSegment(1, 1000, 3000),)

    res = align_asr_with_hybrid_diarization(asr, diarized)
    assert isinstance(res, HybridAlignmentResult)
    assert res.transcript.language == "zh"
    assert res.transcript.speaker_count == 1
    assert len(res.transcript.turns) == 1
    assert res.transcript.turns[0].speaker_id == 1
    assert res.transcript.turns[0].text == "欢迎光临。"
    assert res.transcript.turns[0].source == "firered_hybrid"
    assert res.clause_count == 1
    assert res.switch_count == 0
    assert res.duration_seconds >= 0.0
    assert res.scd_report_text == res.scd_report["formatted_txt"]
    json.dumps(res.scd_report, ensure_ascii=False)


def test_word_boundary_split_on_mid_clause_speaker_switch() -> None:
    asr = AsrResult(
        text="还是什么不排斥我很累，你讲你的我听我的就行了。",
        sentences=(
            RecognizedSentence(
                "还是什么不排斥我很累，你讲你的我听我的就行了。",
                537760,
                540640,
                0.92,
            ),
        ),
        tokens=(
            TimedToken("还是", 537760, 538000),
            TimedToken("什么", 538000, 538280),
            TimedToken("不", 538280, 538400),
            TimedToken("排斥", 538400, 538720),
            TimedToken("我很", 538720, 539000),
            TimedToken("累，", 539000, 539200),
            TimedToken("你讲你的", 539240, 539760),
            TimedToken("我听我的就行了。", 539760, 540640),
        ),
        duration_ms=541000,
    )
    diarized = (
        SpeakerSegment(2, 534000, 538300),
        SpeakerSegment(1, 538300, 541000),
    )

    res = align_asr_with_hybrid_diarization(asr, diarized)
    assert [(t.speaker_id, t.text) for t in res.transcript.turns] == [
        (2, "还是什么"),
        (1, "不排斥我很累，"),
        (1, "你讲你的我听我的就行了。"),
    ]
    assert res.transcript.turns[0].end_ms == 538280
    assert res.transcript.turns[1].start_ms == 538280

    merged = align_asr_with_hybrid_diarization(asr, diarized, turn_merge_gap_ms=1000)
    assert len(merged.transcript.turns) == 2
    assert merged.transcript.turns[1].text == "不排斥我很累，你讲你的我听我的就行了。"


def test_word_boundary_split_with_short_gap_and_three_way_switch() -> None:
    words = (
        WordToken("我们", 1000, 1400),
        WordToken("确定", 1400, 1800),
        WordToken("真的吗", 1950, 2500),
        WordToken("没错", 2650, 3200),
        WordToken("就是这样", 3200, 3800, punctuation="。"),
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
        WordToken("这个", 1000, 1400),
        WordToken("方案", 1400, 2000),
        WordToken("完全", 2000, 2600),
        WordToken("可行", 2600, 3200, punctuation="。"),
    )
    clause = Clause(
        index=1,
        sentence_id=1,
        text="这个方案完全可行。",
        start_ms=1000,
        end_ms=3200,
        words=words,
    )
    diarized = (
        SpeakerSegment(1, 900, 3150),
        SpeakerSegment(2, 1800, 2100),
        SpeakerSegment(2, 3120, 3400),
    )

    split_clauses = split_clauses_at_speaker_transitions([clause], diarized)
    assert len(split_clauses) == 1
    assert split_clauses[0].text == "这个方案完全可行。"


def test_zero_overlap_fallback_avoids_multi_speaker_sentence_vote_leak() -> None:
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
    assert [(t.speaker_id, t.text) for t in turns] == [
        (2, "前面说了很长一段话，"),
        (1, "我同意这个看法，"),
        (1, "嗯，"),
        (1, "可以这么做。"),
    ]

    merged_turns = align_clauses_with_diarization(clauses, diarized, turn_merge_gap_ms=1000)
    assert len(merged_turns) == 2
    assert merged_turns[1].text == "我同意这个看法，嗯，可以这么做。"


def test_zero_overlap_fallback_uses_neighbor_beyond_proximity_window() -> None:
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
    assert [(t.speaker_id, t.text) for t in turns] == [
        (2, "声学重打分句，"),
        (2, "短漏检词。"),
    ]

    merged_turns = align_clauses_with_diarization(
        clauses,
        diarized,
        clause_speaker_scorer=scorer,
        max_proximity_ms=2000,
        turn_merge_gap_ms=1000,
    )
    assert len(merged_turns) == 1
    assert merged_turns[0].text == "声学重打分句，短漏检词。"


def test_find_closest_segment_speaker_respects_max_distance() -> None:
    diarized = (SpeakerSegment(2, 5000, 6000),)
    clause = Clause(index=1, sentence_id=1, text="测试。", start_ms=1000, end_ms=1500, words=())

    assert find_closest_segment_speaker(clause, diarized, fallback_speaker=1) == 2
    assert find_closest_segment_speaker(clause, diarized, fallback_speaker=1, max_distance_ms=2000) == 1
    assert find_closest_segment_speaker(clause, diarized, fallback_speaker=1, max_distance_ms=3500) == 2


def test_clause_speaker_scorer_overrides_monolithic_stretch_and_low_conf() -> None:
    diarized = (
        SpeakerSegment(1, 0, 20000),
        SpeakerSegment(2, 22000, 24000),
    )
    clauses = [
        Clause(index=1, sentence_id=1, text="这是第一段，", start_ms=1000, end_ms=3000, words=()),
        Clause(index=2, sentence_id=1, text="这是第二段插话，", start_ms=3500, end_ms=5200, words=()),
        Clause(index=3, sentence_id=1, text="这是短词，", start_ms=5300, end_ms=5700, words=()),
        Clause(index=4, sentence_id=1, text="继续说话。", start_ms=6000, end_ms=8000, words=()),
        Clause(index=5, sentence_id=2, text="漏检补充。", start_ms=20500, end_ms=21500, words=()),
    ]

    calls: list[tuple[int, int]] = []

    def scorer(start_ms: int, end_ms: int) -> tuple[int, float] | None:
        calls.append((start_ms, end_ms))
        if start_ms == 3500:
            return (2, 0.22)
        if start_ms == 5300:
            return (2, 0.30)
        if start_ms == 6000:
            return (2, 0.05)
        if start_ms == 20500:
            return (2, 0.10)
        return (1, 0.25)

    turns = align_clauses_with_diarization(clauses, diarized, clause_speaker_scorer=scorer)

    assert (5300, 5700) not in calls
    assert [(t.speaker_id, t.text) for t in turns] == [
        (1, "这是第一段，"),
        (2, "这是第二段插话，"),
        (1, "这是短词，"),
        (1, "继续说话。"),
        (2, "漏检补充。"),
    ]
    assert turns[1].confidence == AlignmentConfidence.MEDIUM
    assert turns[4].confidence == AlignmentConfidence.LOW

    merged_turns = align_clauses_with_diarization(
        clauses,
        diarized,
        clause_speaker_scorer=scorer,
        turn_merge_gap_ms=1000,
    )
    assert [(t.speaker_id, t.text) for t in merged_turns] == [
        (1, "这是第一段，"),
        (2, "这是第二段插话，"),
        (1, "这是短词，继续说话。"),
        (2, "漏检补充。"),
    ]


def test_clause_speaker_scorer_resolves_contested_and_handles_none_end_to_end() -> None:
    asr = AsrResult(
        text="重叠加模糊。",
        sentences=(RecognizedSentence("重叠加模糊。", 1000, 3000, 0.9),),
        tokens=(
            TimedToken("重叠", 1000, 1500),
            TimedToken("加", 1500, 2000),
            TimedToken("模糊。", 2000, 3000),
        ),
        duration_ms=3000,
    )
    diarized = (
        SpeakerSegment(1, 1000, 3000),
        SpeakerSegment(2, 1000, 3000),
    )

    res = align_asr_with_hybrid_diarization(
        asr,
        diarized,
        clause_speaker_scorer=lambda start_ms, end_ms: (2, 0.14),
    )
    assert len(res.transcript.turns) == 1
    assert res.transcript.turns[0].speaker_id == 2
    assert res.transcript.turns[0].confidence == AlignmentConfidence.MEDIUM

    res_none = align_asr_with_hybrid_diarization(
        asr,
        diarized,
        clause_speaker_scorer=lambda start_ms, end_ms: None,
    )
    assert res_none.transcript.turns[0].speaker_id == 1

    res_zero = align_asr_with_hybrid_diarization(
        asr,
        diarized,
        clause_speaker_scorer=lambda start_ms, end_ms: (0, 0.9),
    )
    assert res_zero.transcript.turns[0].speaker_id == 1


def test_default_turn_merge_gap_ms_is_disabled() -> None:
    diarized = (SpeakerSegment(1, 1000, 5000),)
    touching_clauses = [
        Clause(index=1, sentence_id=1, text="第一句，", start_ms=1000, end_ms=1800, words=()),
        Clause(index=2, sentence_id=1, text="第二句。", start_ms=1800, end_ms=2600, words=()),
    ]
    gapped_clauses = [
        Clause(index=1, sentence_id=1, text="第一句，", start_ms=1000, end_ms=1800, words=()),
        Clause(index=2, sentence_id=1, text="第二句。", start_ms=3000, end_ms=4000, words=()),
    ]

    assert len(align_clauses_with_diarization(touching_clauses, diarized)) == 2
    assert len(align_clauses_with_diarization(touching_clauses, diarized, turn_merge_gap_ms=-1)) == 2
    assert len(align_clauses_with_diarization(touching_clauses, diarized, turn_merge_gap_ms=0)) == 1
    assert len(align_clauses_with_diarization(gapped_clauses, diarized)) == 2
    assert len(align_clauses_with_diarization(gapped_clauses, diarized, turn_merge_gap_ms=1500)) == 1


def test_source_a_right_overlap_evaluates_full_right_end_across_trailing_gap() -> None:
    words = (
        WordToken("五", 81200, 81450),
        WordToken("六", 81450, 81710),
        WordToken("九", 81710, 82100),
        WordToken("三", 82620, 83000),
        WordToken("一", 83000, 83610, punctuation="。"),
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
        WordToken("你们", 1000, 1400),
        WordToken("做过", 1400, 1800),
        WordToken("没有", 1800, 2200),
        WordToken("做过", 2200, 2600, punctuation="。"),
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

    unsplit = split_clauses_at_speaker_transitions(
        [clause],
        monolithic,
        channel_flip_timestamps_ms=[1800],
    )
    assert len(unsplit) == 1
    assert unsplit[0].must_split_prev is False

    split_noisy = split_clauses_at_speaker_transitions(
        [clause],
        monolithic,
        channel_flip_timestamps_ms=[1800],
        noisy_intervals_ms=[(1650, 1950)],
    )
    assert [c.text for c in split_noisy] == ["你们做过", "没有做过。"]
    assert [c.must_split_prev for c in split_noisy] == [False, True]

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

    edge_ignored = split_clauses_at_speaker_transitions(
        [clause],
        monolithic,
        channel_flip_timestamps_ms=[1200, 2400],
        noisy_intervals_ms=[(1000, 2600)],
    )
    assert len(edge_ignored) == 1


def test_source_c_phone_number_repetition_splits_and_alternates_speakers() -> None:
    tokens = (
        TimedToken("你", 77310, 77430),
        TimedToken("手机号码", 77430, 78390),
        TimedToken("1", 78470, 78550),
        TimedToken("8", 78550, 78630),
        TimedToken("1", 78630, 79010),
        TimedToken("1", 79010, 79390),
        TimedToken("8", 79390, 79870),
        TimedToken("1", 79870, 79950),
        TimedToken("5", 79950, 80030),
        TimedToken("5", 80030, 80390),
        TimedToken("1", 80390, 80690),
        TimedToken("5", 80690, 80990),
        TimedToken("5", 80990, 81150),
        TimedToken("5", 81150, 81310),
        TimedToken("1", 81310, 81510),
        TimedToken("5", 81510, 81710),
        TimedToken("9", 81710, 82070),
        TimedToken("3", 82070, 82370),
        TimedToken("3", 82370, 82670),
        TimedToken("1", 82670, 82910),
        TimedToken("9", 82910, 83150),
        TimedToken("3", 83150, 83270),
        TimedToken("3", 83270, 83390),
        TimedToken("1。", 83390, 83630),
    )
    text = "你手机号码1811815515551593319331。"
    asr = AsrResult(
        text=text,
        sentences=(RecognizedSentence(text, 77310, 83630, 0.9),),
        tokens=tokens,
        duration_ms=84000,
    )
    diarized = (
        SpeakerSegment(2, 75000, 76500),
        SpeakerSegment(1, 76600, 84000),
    )

    clauses = clauses_from_asr_result(asr)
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
    assert [c.must_split_prev for c in split_c] == [False, True, True, True, True, True, True]

    res = align_asr_with_hybrid_diarization(asr, diarized)
    assert [(t.speaker_id, t.text) for t in res.transcript.turns] == [
        (1, "你手机号码"),
        (2, "181"),
        (1, "181"),
        (2, "5515"),
        (1, "5515"),
        (2, "9331"),
        (1, "9331。"),
    ]
    assert res.transcript.speaker_count == 2


def test_source_c_single_group_triggers_and_stutter_exclusion_guards() -> None:
    diarized = (SpeakerSegment(1, 500, 5000),)
    echo_clause = Clause(
        index=1,
        sentence_id=1,
        text="他们两个做补水补水好吧。",
        start_ms=1000,
        end_ms=3400,
        words=(
            WordToken("他们两个做", 1000, 1600),
            WordToken("补水", 1600, 2100),
            WordToken("补水", 2100, 2600),
            WordToken("好吧", 2600, 3400, punctuation="。"),
        ),
    )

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

    split_echo = split_clauses_at_speaker_transitions(
        [echo_clause],
        diarized,
        pair_change_scorer=lambda s1, e1, s2, e2: 0.22,
    )
    assert [c.text for c in split_echo] == ["他们两个做", "补水", "补水", "好吧。"]
    assert [c.must_split_prev for c in split_echo] == [False, True, True, True]

    stutter_clauses = [
        Clause(
            index=1,
            sentence_id=1,
            text="我看看看看再说。",
            start_ms=1000,
            end_ms=2600,
            words=(
                WordToken("我", 1000, 1450),
                WordToken("看看", 1450, 1800),
                WordToken("看看", 1800, 2150),
                WordToken("再说", 2150, 2600, punctuation="。"),
            ),
        ),
        Clause(
            index=2,
            sentence_id=2,
            text="真的没有没有办法。",
            start_ms=3000,
            end_ms=4600,
            words=(
                WordToken("真的", 3000, 3450),
                WordToken("没有", 3450, 3800),
                WordToken("没有", 3800, 4150),
                WordToken("办法", 4150, 4600, punctuation="。"),
            ),
        ),
        Clause(
            index=3,
            sentence_id=3,
            text="我就不做不做。",
            start_ms=5000,
            end_ms=6600,
            words=(
                WordToken("我就", 5000, 5450),
                WordToken("不", 5450, 5650),
                WordToken("做", 5650, 5850),
                WordToken("不", 5850, 6050),
                WordToken("做", 6050, 6250, punctuation="。"),
            ),
        ),
        Clause(
            index=4,
            sentence_id=4,
            text="我喜欢补水补水。",
            start_ms=7000,
            end_ms=8200,
            words=(
                WordToken("我喜欢", 7000, 7500),
                WordToken("补水", 7500, 7700),
                WordToken("补水", 7700, 7950, punctuation="。"),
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

    turns_scored = align_clauses_with_diarization(
        clauses,
        diarized,
        clause_speaker_scorer=lambda s, e: (3, 0.05) if s == 15100 else (1, 0.30),
    )
    assert [(t.speaker_id, t.text) for t in turns_scored] == [(1, "第一句，"), (3, "第二句。")]

    turns_local = align_clauses_with_diarization(clauses, diarized)
    assert [(t.speaker_id, t.text) for t in turns_local] == [(1, "第一句，"), (3, "第二句。")]

    far_diarized = (
        SpeakerSegment(1, 10000, 20000),
        SpeakerSegment(2, 50000, 52000),
    )
    turns_unmerged = align_clauses_with_diarization(clauses, far_diarized)
    assert [(t.speaker_id, t.text) for t in turns_unmerged] == [(1, "第一句，"), (1, "第二句。")]


def test_align_asr_with_hybrid_diarization_forwards_stage2_signals_end_to_end() -> None:
    asr = AsrResult(
        text="你们确定确定这样吗。",
        sentences=(RecognizedSentence("你们确定确定这样吗。", 10000, 11600, 0.9),),
        tokens=(
            TimedToken("你们", 10000, 10400),
            TimedToken("确定", 10400, 10800),
            TimedToken("确定", 10800, 11200),
            TimedToken("这样吗。", 11200, 11600),
        ),
        duration_ms=12500,
    )
    diarized = (
        SpeakerSegment(2, 6000, 9500),
        SpeakerSegment(1, 9600, 12500),
    )

    res = align_asr_with_hybrid_diarization(
        asr,
        diarized,
        noisy_intervals_ms=[(10350, 11250)],
        channel_flip_timestamps_ms=[10800],
        pair_change_scorer=lambda s1, e1, s2, e2: 0.32,
    )
    assert [(t.speaker_id, t.text) for t in res.transcript.turns] == [
        (1, "你们"),
        (2, "确定"),
        (1, "确定"),
        (2, "这样吗。"),
    ]


def test_source_c_keeps_repetition_unit_atomic_across_diarization_transition() -> None:
    tokens = (
        TimedToken("你", 77310, 77430),
        TimedToken("手机号码", 77430, 78390),
        TimedToken("1", 78470, 78550),
        TimedToken("8", 78550, 78630),
        TimedToken("1", 78630, 79010),
        TimedToken("1", 79010, 79390),
        TimedToken("8", 79390, 79870),
        TimedToken("1", 79870, 79950),
        TimedToken("5", 79950, 80030),
        TimedToken("5", 80030, 80390),
        TimedToken("1", 80390, 80690),
        TimedToken("5", 80690, 80990),
        TimedToken("5", 80990, 81150),
        TimedToken("5", 81150, 81310),
        TimedToken("1", 81310, 81510),
        TimedToken("5", 81510, 81710),
        TimedToken("9", 81710, 82070),
        TimedToken("3", 82070, 82370),
        TimedToken("3", 82370, 82670),
        TimedToken("1", 82670, 82910),
        TimedToken("9", 82910, 83150),
        TimedToken("3", 83150, 83270),
        TimedToken("3", 83270, 83390),
        TimedToken("1。", 83390, 83630),
    )
    text = "你手机号码1811815515551593319331。"
    asr = AsrResult(
        text=text,
        sentences=(RecognizedSentence(text, 77310, 83630, 0.9),),
        tokens=tokens,
        duration_ms=84000,
    )
    diarized = (
        SpeakerSegment(1, 77000, 81710),
        SpeakerSegment(2, 81710, 82430),
        SpeakerSegment(1, 82430, 82570),
        SpeakerSegment(1, 82610, 83610),
    )

    res = align_asr_with_hybrid_diarization(asr, diarized)
    assert [(t.speaker_id, t.text) for t in res.transcript.turns] == [
        (1, "你手机号码"),
        (2, "181"),
        (1, "181"),
        (2, "5515"),
        (1, "5515"),
        (2, "9331"),
        (1, "9331。"),
    ]


def test_raw_nemotron_inter_clause_scd_and_run_propagation() -> None:
    s1 = RecognizedSentence("你这边怎么确定？", 5400, 8000, 0.9)
    s2 = RecognizedSentence("你刚刚说那个，主光针换光子是吧？", 8040, 10920, 0.9)
    s3 = RecognizedSentence("对，你可以换光子。", 11080, 13400, 0.9)
    tokens = (
        TimedToken("你这边", 5400, 6500),
        TimedToken("怎么确定？", 6500, 8000),
        TimedToken("你刚刚说那个，", 8040, 9200),
        TimedToken("主光针换光子是吧？", 9300, 10920),
        TimedToken("对，", 11080, 11400),
        TimedToken("你可以换光子。", 11500, 13400),
    )
    asr = AsrResult(
        text="你这边怎么确定？你刚刚说那个，主光针换光子是吧？对，你可以换光子。",
        sentences=(s1, s2, s3),
        tokens=tokens,
        duration_ms=18000,
    )
    diarized = [
        SpeakerSegment(2, 100, 800),
        SpeakerSegment(1, 4000, 18000),
    ]
    raw_nem = [
        SpeakerSegment(2, 5400, 7700),
        SpeakerSegment(3, 7960, 10880),
        SpeakerSegment(2, 11100, 17460),
    ]
    res = align_asr_with_hybrid_diarization(
        asr,
        diarized,
        raw_nemotron_segments=raw_nem,
        turn_merge_gap_ms=1000,
    )
    assert len(res.transcript.turns) == 3
    assert [t.speaker_id for t in res.transcript.turns] == [1, 2, 1]
    assert res.transcript.turns[1].text == "你刚刚说那个，主光针换光子是吧？"
    assert res.switch_count == 2
    assert res.scd_report["turn_count"] == 3

    report = build_scd_report(
        asr,
        diarized,
        raw_nemotron_segments=raw_nem,
        turn_merge_gap_ms=1000,
    )
    assert report["switch_count"] == 2
    assert report["turn_count"] == 3
    assert "纯相邻换人检测结果" in str(report["formatted_txt"])


def test_split_clause_source_ab_skips_same_raw_nemotron_channel() -> None:
    words = (
        WordToken("你今天", 1000, 1700),
        WordToken("过来", 1700, 2400),
        WordToken("看看", 2600, 3300),
        WordToken("这个", 3300, 4000, punctuation="。"),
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

    filler_words = (
        WordToken("对", 1000, 1400),
        WordToken("今天过来", 1500, 2400),
        WordToken("看看这个", 2600, 4000, punctuation="。"),
    )
    filler_clause = Clause(
        index=2,
        sentence_id=2,
        text="对今天过来看看这个。",
        start_ms=1000,
        end_ms=4000,
        words=filler_words,
    )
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
    words_no_split = (
        WordToken("可以", 1000, 1500),
        WordToken("可以", 1600, 2100),
        WordToken("安排", 2200, 2800, punctuation="。"),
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
        channel_flips=[1050],
        pair_change_scorer=lambda *_: 0.30,
        raw_nemotron_segments=(SpeakerSegment(3, 1000, 2800),),
    )
    assert len(parts_no_split) == 1

    words_trail = (
        WordToken("18", 1000, 1400),
        WordToken("18", 1500, 1900),
        WordToken("对对", 2000, 2600, punctuation="。"),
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
    emb_b = np.array([0.75, 0.6614378, 0.0], dtype=np.float32)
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
    assert clauses[0].speaker_id == 1
    assert clauses[1].speaker_id == 2
    assert clauses[2].speaker_id == 1
    assert clauses[3].speaker_id == 2
    assert clauses[4].speaker_id == 1
    assert clauses[5].speaker_id == 2
    assert clauses[6].speaker_id == 1
    assert clauses[8].speaker_id == 2
    assert clauses[9].speaker_id == 1

    for idx in range(1, len(clauses)):
        if clauses[idx].must_split_prev:
            assert clauses[idx].speaker_id != clauses[idx - 1].speaker_id


def test_align_asr_with_hybrid_diarization_constrained_tracklets_end_to_end() -> None:
    sentences = []
    all_tokens = []
    raw_nem = []
    for idx in range(6):
        s_ms = idx * 4500
        e_ms = s_ms + 4000
        ch = 1 if idx % 2 == 0 else 2
        tok = TimedToken(f"说话{idx}。", s_ms, e_ms)
        sentences.append(RecognizedSentence(f"说话{idx}。", s_ms, e_ms, 0.9))
        all_tokens.append(tok)
        raw_nem.append(SpeakerSegment(ch, s_ms, e_ms))

    asr = AsrResult(
        text="".join(s.text for s in sentences),
        sentences=tuple(sentences),
        tokens=tuple(all_tokens),
        duration_ms=30000,
    )
    diarized = (SpeakerSegment(1, 0, 30000),)

    emb_1 = np.array([1.0, 0.0], dtype=np.float32)
    emb_2 = np.array([0.70, 0.7141428], dtype=np.float32)

    def extractor(s: int, e: int):
        idx = s // 4500
        return emb_1 if idx % 2 == 0 else emb_2

    res = align_asr_with_hybrid_diarization(
        asr,
        diarized,
        raw_nemotron_segments=raw_nem,
        span_embedding_extractor=extractor,
    )
    assert res.transcript.speaker_count == 2
    assert [t.speaker_id for t in res.transcript.turns] == [1, 2, 1, 2, 1, 2]
    assert res.switch_count == 5
    assert res.clause_count == 6


def test_constrained_tracklets_merges_multiclause_mid_clause_and_promotes_long_two_turn_speaker() -> None:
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
    assert clauses[1].must_split_prev is False
    assert clauses[0].speaker_id == clauses[1].speaker_id == clauses[2].speaker_id == 1
    assert clauses[8].speaker_id == 3
    assert clauses[9].speaker_id == 1
    assert all(c.speaker_id == 3 for c in clauses[10:])


def test_co_channel_coherence_gate_splits_f0_jump_and_adds_cannot_link() -> None:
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
    assert clauses[0].speaker_id == 1
    assert clauses[1].speaker_id == clauses[3].speaker_id
    assert (
        clauses[5].speaker_id
        == clauses[7].speaker_id
        == clauses[9].speaker_id
        == clauses[11].speaker_id
        == clauses[13].speaker_id
    )
    assert clauses[1].speaker_id != clauses[5].speaker_id
    assert clauses[0].speaker_id != clauses[1].speaker_id
    assert clauses[0].speaker_id != clauses[5].speaker_id


def test_co_channel_coherence_gate2_long_pause_short_tracklet_cannot_link() -> None:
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
    assert clauses[5].speaker_id == clauses[7].speaker_id == clauses[9].speaker_id
    assert clauses[1].speaker_id != clauses[5].speaker_id
    assert clauses[1].speaker_id == clauses[3].speaker_id


def test_gate1_ignores_noisy_filler_turns_and_sandwich_absorbs_micro_unchanneled() -> None:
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
    assert (
        clauses[6].speaker_id
        == clauses[8].speaker_id
        == clauses[10].speaker_id
        == clauses[13].speaker_id
        == clauses[15].speaker_id
    )
    assert clauses[12].speaker_id in (clauses[11].speaker_id, clauses[13].speaker_id)


def test_split_clauses_short_circuits_pair_change_scorer_when_decided() -> None:
    pair_calls: list[tuple[int, int, int, int]] = []

    def tracking_pair_scorer(s1: int, e1: int, s2: int, e2: int) -> float:
        pair_calls.append((s1, e1, s2, e2))
        return 0.01

    # Source B: when noisy_intervals already overlaps split range, pair_change_scorer is skipped.
    clause_ab = Clause(
        index=1,
        sentence_id=1,
        start_ms=0,
        end_ms=2000,
        text="我们看看方案，明天上线",
        words=(
            WordToken("我们", 0, 500),
            WordToken("看看", 500, 900),
            WordToken("方案，", 900, 1200),
            WordToken("明天", 1200, 1600),
            WordToken("上线", 1600, 2000),
        ),
    )
    parts_ab = _split_clause_source_ab(
        clause_ab,
        diarized_segments=(SpeakerSegment(1, 0, 2000),),
        min_side_ms=200,
        noisy_intervals=((800, 1300),),
        channel_flips=(1000,),
        pair_change_scorer=tracking_pair_scorer,
    )
    assert len(parts_ab) == 2
    assert pair_calls == []

    # Source C: when flip already decides repetition split (or same raw ch skips it), scorer is skipped.
    clause_rep = Clause(
        index=1,
        sentence_id=2,
        start_ms=0,
        end_ms=2000,
        text="一八一，一八一",
        words=(
            WordToken("一八一", 0, 900),
            WordToken("一八一", 1000, 1900),
        ),
    )
    parts_rep = _split_clause_on_repetitions(
        clause_rep,
        diarized_segments=(SpeakerSegment(1, 0, 950), SpeakerSegment(2, 950, 2000)),
        noisy_intervals=(),
        channel_flips=(),
        pair_change_scorer=tracking_pair_scorer,
    )
    assert len(parts_rep) == 2
    assert pair_calls == []


def test_assign_speakers_by_constrained_tracklets_prewarms_turn_spans() -> None:
    clauses = [
        Clause(index=1, sentence_id=1, start_ms=0, end_ms=4000, text="你好大家今天", words=()),
        Clause(index=2, sentence_id=2, start_ms=4500, end_ms=9000, text="世界真美妙啊", words=(), must_split_prev=True, scd_reason="raw_nem_ch:1->2"),
        Clause(index=3, sentence_id=3, start_ms=9500, end_ms=14000, text="继续讨论一下", words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->1"),
        Clause(index=4, sentence_id=4, start_ms=14500, end_ms=19000, text="好的没问题呀", words=(), must_split_prev=True, scd_reason="raw_nem_ch:1->2"),
    ]
    raw_nem = (
        SpeakerSegment(1, 0, 4000),
        SpeakerSegment(2, 4500, 9000),
        SpeakerSegment(1, 9500, 14000),
        SpeakerSegment(2, 14500, 19000),
    )
    prewarmed: list[list[tuple[int, int]]] = []

    def emb_extractor(s: int, _e: int):
        return np.array([1.0, 0.0] if s in (0, 9500) else [0.0, 1.0], dtype=np.float32)

    emb_extractor.prewarm = lambda spans: prewarmed.append(list(spans))  # type: ignore[attr-defined]

    ok = assign_speakers_by_constrained_tracklets(
        clauses,
        raw_nem,
        (),
        emb_extractor,
    )
    assert ok is True
    assert prewarmed == [[(0, 4000), (4500, 9000), (9500, 14000), (14500, 19000)]]



def test_co_channel_split_converging_tracklets_do_not_lock_cannot_link() -> None:
    # Turn at 8000ms transiently dips in embedding/F0 vs turn 0ms (triggers Gate 1),
    # but subsequent turns in both tracklets converge to the same speaker (>0.62, <25Hz).
    clauses = [
        Clause(index=1, sentence_id=1, text="A0，", start_ms=0, end_ms=4200, words=(), must_split_prev=False),
        Clause(index=2, sentence_id=2, text="B0，", start_ms=4500, end_ms=7800, words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->1"),
        Clause(index=3, sentence_id=3, text="A1，", start_ms=8000, end_ms=11500, words=(), must_split_prev=True, scd_reason="raw_nem_ch:1->2"),
        Clause(index=4, sentence_id=4, text="B1，", start_ms=12000, end_ms=15500, words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->1"),
        Clause(index=5, sentence_id=5, text="A2，", start_ms=16000, end_ms=22500, words=(), must_split_prev=True, scd_reason="raw_nem_ch:1->2"),
        Clause(index=6, sentence_id=6, text="B2，", start_ms=23000, end_ms=27000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:2->1"),
        Clause(index=7, sentence_id=7, text="A3。", start_ms=27500, end_ms=34000, words=(), must_split_prev=True, scd_reason="raw_nem_ch:1->2"),
    ]
    raw_nem = (
        SpeakerSegment(2, 0, 4200),
        SpeakerSegment(1, 4500, 7800),
        SpeakerSegment(2, 8000, 11500),
        SpeakerSegment(1, 12000, 15500),
        SpeakerSegment(2, 16000, 22500),
        SpeakerSegment(1, 23000, 27000),
        SpeakerSegment(2, 27500, 34000),
    )
    emb_b = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    emb_a_dip = np.array([0.0, 0.30, float(np.sqrt(1.0 - 0.09))], dtype=np.float32)
    emb_a_main = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    def emb_ext(s: int, _e: int):
        if s in (4500, 12000, 23000):
            return emb_b
        if s == 8000:
            return emb_a_dip
        return emb_a_main

    def f0_ext(s: int, _e: int):
        if s in (4500, 12000, 23000):
            return 140.0
        if s == 8000:
            return 240.0
        return 210.0

    ok = assign_speakers_by_constrained_tracklets(
        clauses,
        raw_nem,
        [],
        emb_ext,
        span_pitch_extractor=f0_ext,
    )
    assert ok is True
    assert clauses[0].speaker_id == clauses[2].speaker_id == clauses[4].speaker_id == clauses[6].speaker_id
    assert clauses[1].speaker_id == clauses[3].speaker_id == clauses[5].speaker_id
    assert clauses[0].speaker_id != clauses[1].speaker_id


def test_narrowband_partner_floor_blocks_weak_large_absorption() -> None:
    # Narrowband speakers A and B (>100s each) alternate >=30 times with high inter-speaker cosine (0.80).
    # Later unrelated speaker C (>=20s, >=5 clauses, cos=0.68 to B) must NOT be absorbed into B.
    clauses: list[Clause] = []
    raw_nem: list[SpeakerSegment] = []
    t_ms = 0
    for idx in range(60):
        ch = 1 if idx % 2 == 0 else 2
        dur = 4000
        clauses.append(
            Clause(
                index=idx + 1,
                sentence_id=idx + 1,
                text=f"轮{idx}。",
                start_ms=t_ms,
                end_ms=t_ms + dur,
                words=(),
                must_split_prev=(idx > 0),
                scd_reason=f"raw_nem_ch:{3 - ch}->{ch}" if idx > 0 else "init",
            )
        )
        raw_nem.append(SpeakerSegment(ch, t_ms, t_ms + dur))
        t_ms += dur + 500
    # Wait >30s then add speaker C (5 turns x 4500ms = 22.5s >= 20s) separated by A turns
    # so all 5 turns of C form a single coherent tracklet with raw_cos = 0.68 to B.
    t_ms += 35000
    x_starts: list[int] = []
    a_late_starts: list[int] = []
    for k in range(5):
        x_starts.append(t_ms)
        dur = 4500
        clauses.append(
            Clause(
                index=len(clauses) + 1,
                sentence_id=len(clauses) + 1,
                text=f"外{k}。",
                start_ms=t_ms,
                end_ms=t_ms + dur,
                words=(),
                must_split_prev=True,
                scd_reason="raw_nem_ch:2->3" if k == 0 else "raw_nem_ch:1->3",
            )
        )
        raw_nem.append(SpeakerSegment(3, t_ms, t_ms + dur))
        t_ms += dur + 500
        if k < 4:
            a_late_starts.append(t_ms)
            clauses.append(
                Clause(
                    index=len(clauses) + 1,
                    sentence_id=len(clauses) + 1,
                    text=f"应{k}。",
                    start_ms=t_ms,
                    end_ms=t_ms + 1500,
                    words=(),
                    must_split_prev=True,
                    scd_reason="raw_nem_ch:3->1",
                )
            )
            raw_nem.append(SpeakerSegment(1, t_ms, t_ms + 1500))
            t_ms += 2000

    emb_a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    # cos(A, B) = 0.80
    emb_b = np.array([0.80, 0.60, 0.0], dtype=np.float32)
    # cos(C, B) = 0.80*0.40 + 0.60*0.60 = 0.68 (< 0.80 - 0.05 = 0.75)
    rem = float(np.sqrt(max(0.0, 1.0 - 0.40**2 - 0.60**2)))
    emb_x = np.array([0.40, 0.60, rem], dtype=np.float32)

    def emb_ext(s: int, _e: int):
        if s in x_starts:
            return emb_x
        if s in a_late_starts:
            return emb_a
        return emb_a if ((s // 4500) % 2 == 0) else emb_b

    ok = assign_speakers_by_constrained_tracklets(clauses, raw_nem, [], emb_ext)
    assert ok is True
    assert len({c.speaker_id for c in clauses}) == 3
    x_spks = {c.speaker_id for c in clauses if c.start_ms in x_starts}
    assert len(x_spks) == 1
    assert next(iter(x_spks)) not in (clauses[0].speaker_id, clauses[1].speaker_id)


def test_annotate_adjacent_speaker_changes_splits_cross_channel_after_long_none_gap() -> None:
    from funasr_transcriber.hybrid_aligner import annotate_adjacent_speaker_changes

    clauses = [
        Clause(index=1, sentence_id=1, text="之前那句，", start_ms=0, end_ms=2000, words=()),
        Clause(index=2, sentence_id=1, text="这单次还是三次？", start_ms=3000, end_ms=5000, words=()),
        Clause(index=3, sentence_id=2, text="嗯，", start_ms=6000, end_ms=6300, words=()),
        Clause(index=4, sentence_id=2, text="对。", start_ms=9000, end_ms=9300, words=()),
        Clause(index=5, sentence_id=2, text="其实是这样的，", start_ms=10000, end_ms=13000, words=()),
    ]
    diar = (SpeakerSegment(1, 0, 14000),)
    raw_nem = (
        SpeakerSegment(1, 0, 2000),
        SpeakerSegment(4, 3000, 5000),
        SpeakerSegment(1, 10000, 13000),
    )

    out = annotate_adjacent_speaker_changes(clauses, diar, raw_nemotron_segments=raw_nem)
    assert out[1].must_split_prev is True
    assert out[1].scd_reason == "raw_nem_ch:1->4"
    assert out[2].must_split_prev is False
    assert out[3].must_split_prev is False
    assert out[4].must_split_prev is True
    assert out[4].scd_reason == "raw_nem_ch:4->1"


def test_annotate_adjacent_speaker_changes_bridges_short_none_and_splits_return_to_prev_channel() -> None:
    from funasr_transcriber.hybrid_aligner import annotate_adjacent_speaker_changes

    clauses_bridge = [
        Clause(index=1, sentence_id=1, text="皮脂膜的保护嘛。", start_ms=1000, end_ms=3000, words=()),
        Clause(index=2, sentence_id=2, text="嗯，", start_ms=4200, end_ms=4400, words=()),
        Clause(index=3, sentence_id=2, text="有一点点敏感。", start_ms=4500, end_ms=7000, words=()),
    ]
    diar_bridge = (
        SpeakerSegment(1, 1000, 3500),
        SpeakerSegment(2, 4100, 4450),
        SpeakerSegment(1, 4450, 7500),
    )
    raw_nem_bridge = (
        SpeakerSegment(1, 1000, 3000),
        SpeakerSegment(1, 4500, 7000),
    )
    out_bridge = annotate_adjacent_speaker_changes(
        clauses_bridge, diar_bridge, raw_nemotron_segments=raw_nem_bridge
    )
    assert out_bridge[1].must_split_prev is False
    assert out_bridge[2].must_split_prev is False

    clauses_return = [
        Clause(index=1, sentence_id=1, text="第一段说话。", start_ms=0, end_ms=4000, words=()),
        Clause(index=2, sentence_id=2, text="放下吧。", start_ms=7000, end_ms=8000, words=()),
        Clause(index=3, sentence_id=2, text="在坐着是吧？", start_ms=11000, end_ms=12000, words=()),
        Clause(index=4, sentence_id=3, text="第二段继续。", start_ms=12500, end_ms=15500, words=()),
    ]
    diar_return = (
        SpeakerSegment(1, 0, 5000),
        SpeakerSegment(2, 6500, 12200),
        SpeakerSegment(1, 12400, 16000),
    )
    raw_nem_return = (
        SpeakerSegment(1, 0, 4000),
        SpeakerSegment(1, 12500, 15500),
    )
    out_return = annotate_adjacent_speaker_changes(
        clauses_return, diar_return, raw_nemotron_segments=raw_nem_return
    )
    assert out_return[1].must_split_prev is True
    assert out_return[1].scd_reason == "diar_spk:1->2"
    assert out_return[2].must_split_prev is False
    assert out_return[3].must_split_prev is True
    assert out_return[3].scd_reason == "raw_nem_ch:none->1"
def test_align_clauses_propagates_noisy_intervals_to_turn_overlap() -> None:
    clauses = [
        Clause(index=1, sentence_id=1, text="第一句正常，", start_ms=100, end_ms=2000, words=()),
        Clause(index=2, sentence_id=2, text="第二句重叠嘈杂，", start_ms=2500, end_ms=4500, words=()),
        Clause(index=3, sentence_id=3, text="第三句正常。", start_ms=5000, end_ms=7000, words=()),
    ]
    diar = (
        SpeakerSegment(1, 0, 2200),
        SpeakerSegment(2, 2300, 4700),
        SpeakerSegment(1, 4800, 7200),
    )
    turns_fallback = align_clauses_with_diarization(
        clauses,
        diar,
        noisy_intervals_ms=[(2600, 3200)],
        turn_merge_gap_ms=None,
    )
    assert [t.overlap for t in turns_fallback] == [False, True, False]

    # Also verify constrained tracklet path preserves noisy overlap
    emb_ext = lambda s, e: np.array([1.0, 0.0], dtype=np.float32) if e <= 2200 or s >= 4800 else np.array([0.0, 1.0], dtype=np.float32)
    raw_nem = (
        SpeakerSegment(1, 100, 2000),
        SpeakerSegment(2, 2500, 4500),
        SpeakerSegment(1, 5000, 7000),
    )
    turns_constrained = align_clauses_with_diarization(
        clauses,
        diar,
        noisy_intervals_ms=[(2600, 3200)],
        raw_nemotron_segments=raw_nem,
        span_embedding_extractor=emb_ext,
        turn_merge_gap_ms=None,
    )
    assert [t.overlap for t in turns_constrained] == [False, True, False]
