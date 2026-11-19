"""Hybrid aligner uniting FireRed ASR output with 3D-Speaker + Nemotron diarization.

Uses sentence punctuation, token-level timestamps, and silence gaps to partition
FireRed ``AsrResult`` text into clauses, splits mid-clause speaker transitions on
word boundaries (Source A0 / A / B / C), performs adjacent speaker-change
detection (SCD), assigns global speakers via constrained tracklet+F0 clustering
(with Stage 3 constrained fallback), and reassembles conversational turns.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Any, Callable, Sequence
import unicodedata

import numpy as np

from .schemas import (
    AlignmentConfidence,
    AsrResult,
    RecognizedSentence,
    SpeakerSegment,
    TimedToken,
    Transcript,
    Turn,
)

LOGGER = logging.getLogger(__name__)

PUNCTUATIONS = {
    ",", "。", "，", "？", "！", "、", "；", "：", "…",
    "?", "!", ";", ":",
}

FILLER_STUTTER_WORDS: frozenset[str] = frozenset({
    "我", "你", "他", "她", "的", "了", "是", "不", "没", "没有",
    "好", "嗯", "啊", "哦", "呃", "对", "做", "看", "想",
    "不做", "看看", "做做", "想想",
})

CHINESE_NUMERAL_CHARS: frozenset[str] = frozenset("零一二三四五六七八九十两幺")

ClauseSpeakerScorer = Callable[[int, int], tuple[int, float] | None]
PairChangeScorer = Callable[[int, int, int, int], float | None]
SpanEmbeddingExtractor = Callable[[int, int], Any]
SpanPitchExtractor = Callable[[int, int], float | None]


@dataclass(frozen=True, slots=True)
class WordToken:
    """Word/character token with separated trailing punctuation for boundary splits."""

    text: str
    start_ms: int
    end_ms: int
    punctuation: str = ""


@dataclass(slots=True)
class Clause:
    """A minimal semantic clause delimited by punctuation or natural pause."""

    index: int
    sentence_id: int
    text: str
    start_ms: int
    end_ms: int
    words: tuple[WordToken, ...]
    orig_speaker_id: int = 0
    must_split_prev: bool = False
    scd_reason: str = ""
    speaker_id: int = 0

    @property
    def duration_ms(self) -> int:
        return max(1, self.end_ms - self.start_ms)


@dataclass(frozen=True, slots=True)
class HybridAlignmentResult:
    """Combined output of FireRed hybrid alignment and SCD-only diagnostics."""

    transcript: Transcript
    scd_report: dict[str, object]
    duration_seconds: float
    clause_count: int
    switch_count: int

    @property
    def scd_report_text(self) -> str:
        return str(self.scd_report.get("formatted_txt", ""))


@dataclass(frozen=True, slots=True)
class _RepetitionMatch:
    start_idx: int
    group_len: int
    s1: int
    e1: int
    s2: int
    e2: int
    is_numeric: bool


def _norm_no_space(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    return "".join(ch for ch in normalized if not ch.isspace())


def _norm_no_punct(text: str) -> str:
    return "".join(ch for ch in _norm_no_space(text) if ch not in PUNCTUATIONS)


def _timed_token_to_word(token: TimedToken) -> WordToken:
    raw = token.text.strip()
    idx = len(raw)
    while idx > 0 and raw[idx - 1] in PUNCTUATIONS:
        idx -= 1
    return WordToken(
        text=raw[:idx],
        start_ms=token.start_ms,
        end_ms=token.end_ms,
        punctuation=raw[idx:],
    )


def _split_sentence_text_into_clauses(text: str) -> list[str]:
    """Split sentence text on punctuation while grouping consecutive punctuation."""
    raw_pieces: list[str] = []
    current: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        current.append(ch)
        if ch in PUNCTUATIONS:
            while i + 1 < n and text[i + 1] in PUNCTUATIONS:
                i += 1
                current.append(text[i])
            piece = "".join(current).strip()
            if piece:
                raw_pieces.append(piece)
            current = []
        i += 1
    if current:
        piece = "".join(current).strip()
        if piece:
            raw_pieces.append(piece)

    if len(raw_pieces) > 1 and all(ch in PUNCTUATIONS for ch in raw_pieces[0]):
        raw_pieces[1] = raw_pieces[0] + raw_pieces[1]
        raw_pieces.pop(0)
    return raw_pieces


def _group_tokens_by_sentence(
    tokens: Sequence[TimedToken],
    sentences: Sequence[RecognizedSentence],
) -> list[list[TimedToken]]:
    """Assign monotonic TimedTokens sequentially to RecognizedSentences."""
    grouped: list[list[TimedToken]] = [[] for _ in sentences]
    if not tokens or not sentences:
        return grouped

    ordered = sorted(tokens, key=lambda item: (item.start_ms, item.end_ms))
    tok_cursor = 0
    n_toks = len(ordered)

    for s_idx, sent in enumerate(sentences):
        if s_idx == len(sentences) - 1:
            grouped[s_idx].extend(ordered[tok_cursor:])
            tok_cursor = n_toks
            break
        next_sent = sentences[s_idx + 1]
        while tok_cursor < n_toks:
            tok = ordered[tok_cursor]
            mid = (tok.start_ms + tok.end_ms) / 2.0
            if mid >= next_sent.start_ms:
                break
            if mid > sent.end_ms and (mid - sent.end_ms) > (next_sent.start_ms - mid):
                break
            grouped[s_idx].append(tok)
            tok_cursor += 1
    return grouped


def _split_words_on_silence(
    clause_text: str,
    words: tuple[WordToken, ...],
    max_silence_gap_ms: int | None,
) -> list[tuple[str, tuple[WordToken, ...]]]:
    """Split a clause at internal word silence gaps >= max_silence_gap_ms."""
    if max_silence_gap_ms is None or len(words) < 2:
        return [(clause_text, words)]

    groups: list[tuple[str, tuple[WordToken, ...]]] = []
    cur: list[WordToken] = []
    for idx, word in enumerate(words):
        cur.append(word)
        has_gap = (
            idx + 1 < len(words)
            and (words[idx + 1].start_ms - word.end_ms) >= max_silence_gap_ms
        )
        if has_gap or idx == len(words) - 1:
            if len(groups) == 0 and idx == len(words) - 1:
                return [(clause_text, words)]
            sub_words = tuple(cur)
            sub_text = "".join(w.text + w.punctuation for w in sub_words).strip()
            if sub_text:
                groups.append((sub_text, sub_words))
            cur = []
    return groups if groups else [(clause_text, words)]


def _match_clauses_by_char_cursor(
    raw_clauses: Sequence[str],
    sent_tokens: Sequence[TimedToken],
    *,
    strip_punct: bool,
) -> list[tuple[str, tuple[WordToken, ...]]] | None:
    """Sequentially match raw clause texts against TimedTokens by normalized char lengths."""
    tok_chunks: list[tuple[TimedToken, str]] = []
    for tok in sent_tokens:
        norm = _norm_no_punct(tok.text) if strip_punct else _norm_no_space(tok.text)
        if norm:
            tok_chunks.append((tok, norm))

    if not tok_chunks:
        return None

    matched: list[tuple[str, tuple[WordToken, ...]]] = []
    tok_idx = 0
    char_off = 0  # offset inside tok_chunks[tok_idx][1] when a token spans two clauses

    for c_text in raw_clauses:
        target = _norm_no_punct(c_text) if strip_punct else _norm_no_space(c_text)
        target_len = len(target)
        if target_len == 0:
            if matched:
                prev_text, prev_words = matched[-1]
                if prev_words:
                    last_w = prev_words[-1]
                    updated = replace(last_w, punctuation=last_w.punctuation + c_text)
                    matched[-1] = (prev_text + c_text, (*prev_words[:-1], updated))
                else:
                    matched[-1] = (prev_text + c_text, prev_words)
            continue

        c_words: list[WordToken] = []
        collected = 0
        while collected < target_len and tok_idx < len(tok_chunks):
            tok, norm = tok_chunks[tok_idx]
            rem_norm = norm[char_off:]
            rem_len = len(rem_norm)
            need = target_len - collected

            if rem_len <= need:
                if char_off == 0:
                    w = _timed_token_to_word(tok)
                    if strip_punct:
                        w = WordToken(text=rem_norm, start_ms=tok.start_ms, end_ms=tok.end_ms)
                    c_words.append(w)
                else:
                    total_len = max(1, len(norm))
                    dur = tok.end_ms - tok.start_ms
                    sub_start = tok.start_ms + round(dur * (char_off / total_len))
                    sub_end = max(sub_start + 1, tok.end_ms)
                    c_words.append(
                        _timed_token_to_word(
                            TimedToken(
                                text=rem_norm if strip_punct else tok.text[char_off:],
                                start_ms=sub_start,
                                end_ms=sub_end,
                            )
                        )
                    )
                collected += rem_len
                tok_idx += 1
                char_off = 0
            else:
                # Single TimedToken spans across a clause boundary: split proportionally.
                total_len = max(1, len(norm))
                dur = tok.end_ms - tok.start_ms
                sub_start = tok.start_ms + round(dur * (char_off / total_len))
                sub_end = tok.start_ms + round(dur * ((char_off + need) / total_len))
                sub_end = min(tok.end_ms, max(sub_start + 1, sub_end))
                sub_slice = rem_norm[:need]
                c_words.append(
                    _timed_token_to_word(
                        TimedToken(text=sub_slice, start_ms=sub_start, end_ms=sub_end)
                    )
                )
                collected += need
                char_off += need

        if not c_words:
            return None

        if strip_punct:
            # Attach clause leading/trailing punctuation from c_text onto WordTokens.
            lead_idx = 0
            while lead_idx < len(c_text) and c_text[lead_idx] in PUNCTUATIONS:
                lead_idx += 1
            if lead_idx > 0:
                c_words[0] = replace(c_words[0], text=c_text[:lead_idx] + c_words[0].text)
            trail_idx = len(c_text)
            while trail_idx > lead_idx and c_text[trail_idx - 1] in PUNCTUATIONS:
                trail_idx -= 1
            if trail_idx < len(c_text):
                c_words[-1] = replace(
                    c_words[-1],
                    punctuation=c_words[-1].punctuation + c_text[trail_idx:],
                )

        matched.append((c_text, tuple(c_words)))

    # Attach any leftover pure-punctuation tokens to the last clause.
    while tok_idx < len(tok_chunks):
        return None

    return matched


def _fallback_anchor_clauses(
    sentence: RecognizedSentence,
    raw_clauses: Sequence[str],
    sent_tokens: Sequence[TimedToken],
) -> list[tuple[str, int, int, tuple[WordToken, ...]]]:
    """Proportional / token-char-map fallback when tokens are missing or misaligned."""
    s_start = sentence.start_ms
    s_end = max(s_start + 1, sentence.end_ms)
    s_dur = s_end - s_start
    total_len = max(1, sum(len(c) for c in raw_clauses))

    if not sent_tokens:
        results: list[tuple[str, int, int, tuple[WordToken, ...]]] = []
        curr_ms = s_start
        for idx, c_text in enumerate(raw_clauses):
            if idx == len(raw_clauses) - 1:
                c_start = curr_ms
                c_end = max(c_start + 1, s_end)
            else:
                c_dur = max(1, round(s_dur * (len(c_text) / total_len)))
                c_start = curr_ms
                c_end = min(s_end, c_start + c_dur)
                if c_end <= c_start:
                    c_end = c_start + 1
            curr_ms = min(s_end, c_end)
            results.append((c_text, c_start, c_end, ()))
        return results

    # Partial mismatch fallback: character map over sent_tokens (like _anchor_clause_boundaries).
    token_char_map: list[tuple[int, int, int]] = []
    for t_idx, tok in enumerate(sent_tokens):
        for _ in _norm_no_space(tok.text) or tok.text:
            token_char_map.append((tok.start_ms, tok.end_ms, t_idx))

    results = []
    char_idx = 0
    curr_start = s_start
    used_tok_idx = -1
    for c_idx, c_text in enumerate(raw_clauses):
        c_len = max(1, len(_norm_no_space(c_text)))
        next_char_idx = char_idx + c_len
        if token_char_map and char_idx < len(token_char_map):
            c_start = token_char_map[char_idx][0]
            if c_idx == 0:
                c_start = min(c_start, s_start)
            end_idx = min(next_char_idx - 1, len(token_char_map) - 1)
            c_end = token_char_map[end_idx][1]
            if c_idx == len(raw_clauses) - 1:
                c_end = max(c_end, s_end)
            t_slice_start = max(used_tok_idx + 1, token_char_map[char_idx][2])
            t_slice_end = token_char_map[end_idx][2]
            if t_slice_end >= t_slice_start:
                c_words = tuple(
                    _timed_token_to_word(sent_tokens[k])
                    for k in range(t_slice_start, t_slice_end + 1)
                )
                used_tok_idx = t_slice_end
            else:
                c_words = ()
        else:
            c_dur = max(1, round(s_dur * (len(c_text) / total_len)))
            c_start = curr_start
            c_end = min(s_end, curr_start + c_dur)
            c_words = ()

        c_start = max(s_start, c_start)
        c_end = max(c_start + 1, min(s_end, c_end))
        results.append((c_text, c_start, c_end, c_words))
        curr_start = c_end
        char_idx = next_char_idx

    return results


def clauses_from_asr_result(
    asr_result: AsrResult,
    *,
    max_silence_gap_ms: int | None = 300,
) -> list[Clause]:
    """Convert a FireRed ``AsrResult`` into punctuation/pause-delimited ``Clause`` objects."""
    if asr_result.sentences:
        sentences = list(asr_result.sentences)
    elif asr_result.tokens:
        text = asr_result.text or "".join(t.text for t in asr_result.tokens)
        sentences = [
            RecognizedSentence(
                text=text,
                start_ms=asr_result.tokens[0].start_ms,
                end_ms=max(asr_result.tokens[0].start_ms + 1, asr_result.tokens[-1].end_ms),
                asr_confidence=1.0,
            )
        ]
    elif asr_result.text.strip():
        sentences = [
            RecognizedSentence(
                text=asr_result.text,
                start_ms=0,
                end_ms=max(10, asr_result.duration_ms),
                asr_confidence=1.0,
            )
        ]
    else:
        return []

    grouped_tokens = _group_tokens_by_sentence(asr_result.tokens, sentences)
    clauses: list[Clause] = []

    for s_idx, sentence in enumerate(sentences):
        raw_clauses = _split_sentence_text_into_clauses(sentence.text)
        if not raw_clauses:
            continue
        sent_tokens = grouped_tokens[s_idx]
        sentence_id = s_idx + 1

        matched: list[tuple[str, tuple[WordToken, ...]]] | None = None
        if sent_tokens:
            tok_norm = "".join(_norm_no_space(t.text) for t in sent_tokens)
            sent_norm = _norm_no_space(sentence.text)
            if tok_norm.casefold() == sent_norm.casefold():
                matched = _match_clauses_by_char_cursor(
                    raw_clauses, sent_tokens, strip_punct=False
                )
            else:
                tok_np = "".join(_norm_no_punct(t.text) for t in sent_tokens)
                sent_np = _norm_no_punct(sentence.text)
                if tok_np.casefold() == sent_np.casefold():
                    matched = _match_clauses_by_char_cursor(
                        raw_clauses, sent_tokens, strip_punct=True
                    )

        if matched is not None:
            for c_text, c_words in matched:
                for sub_text, sub_words in _split_words_on_silence(
                    c_text, c_words, max_silence_gap_ms
                ):
                    c_start = sub_words[0].start_ms
                    c_end = max(c_start + 10, sub_words[-1].end_ms)
                    clauses.append(
                        Clause(
                            index=len(clauses) + 1,
                            sentence_id=sentence_id,
                            text=sub_text,
                            start_ms=c_start,
                            end_ms=c_end,
                            words=sub_words,
                        )
                    )
        else:
            anchored = _fallback_anchor_clauses(sentence, raw_clauses, sent_tokens)
            for c_text, c_start, c_end, c_words in anchored:
                if c_words:
                    for sub_text, sub_words in _split_words_on_silence(
                        c_text, c_words, max_silence_gap_ms
                    ):
                        sc_start = sub_words[0].start_ms
                        sc_end = max(sc_start + 10, sub_words[-1].end_ms)
                        clauses.append(
                            Clause(
                                index=len(clauses) + 1,
                                sentence_id=sentence_id,
                                text=sub_text,
                                start_ms=sc_start,
                                end_ms=sc_end,
                                words=sub_words,
                            )
                        )
                else:
                    clauses.append(
                        Clause(
                            index=len(clauses) + 1,
                            sentence_id=sentence_id,
                            text=c_text,
                            start_ms=c_start,
                            end_ms=c_end,
                            words=(),
                        )
                    )

    return clauses


def _compute_interval_overlaps(
    start_ms: int,
    end_ms: int,
    diarized_segments: Sequence[SpeakerSegment],
) -> dict[int, int]:
    """Return total overlap in milliseconds per speaker_id for [start_ms, end_ms]."""
    overlaps: dict[int, int] = {}
    for seg in diarized_segments:
        if seg.end_ms <= start_ms or seg.start_ms >= end_ms:
            continue
        ov = max(0, min(end_ms, seg.end_ms) - max(start_ms, seg.start_ms))
        if ov > 0:
            overlaps[seg.speaker_id] = overlaps.get(seg.speaker_id, 0) + ov
    return overlaps


def _find_closest_segment(
    start_ms: int,
    end_ms: int,
    diarized_segments: Sequence[SpeakerSegment],
) -> tuple[int, int] | None:
    """Return (speaker_id, distance_ms) of the temporally nearest segment, or None if empty."""
    if not diarized_segments:
        return None

    closest_dist: int | None = None
    closest_spk = diarized_segments[0].speaker_id

    for seg in diarized_segments:
        if seg.end_ms < start_ms:
            dist = start_ms - seg.end_ms
        elif seg.start_ms > end_ms:
            dist = seg.start_ms - end_ms
        else:
            return seg.speaker_id, 0

        if closest_dist is None or dist < closest_dist:
            closest_dist = dist
            closest_spk = seg.speaker_id

    return (closest_spk, closest_dist) if closest_dist is not None else None


def find_closest_segment_speaker(
    clause: Clause,
    diarized_segments: Sequence[SpeakerSegment],
    fallback_speaker: int = 1,
    *,
    max_distance_ms: int | None = None,
) -> int:
    """Find the speaker of the temporally nearest segment when no direct overlap exists."""
    closest = _find_closest_segment(clause.start_ms, clause.end_ms, diarized_segments)
    if closest is None:
        return fallback_speaker
    closest_spk, closest_dist = closest
    if max_distance_ms is not None and closest_dist > max_distance_ms:
        return fallback_speaker
    return closest_spk


def _extract_transition_timestamps(
    start_ms: int,
    end_ms: int,
    diarized_segments: Sequence[SpeakerSegment],
    coalesce_gap_ms: int = 200,
) -> list[int]:
    """Identify candidate speaker-switch timestamps strictly inside (start_ms, end_ms)."""
    clipped: list[tuple[int, int, int]] = []
    for seg in diarized_segments:
        if seg.end_ms <= start_ms or seg.start_ms >= end_ms:
            continue
        clipped.append((max(start_ms, seg.start_ms), min(end_ms, seg.end_ms), seg.speaker_id))

    if len(clipped) < 2:
        return []

    clipped.sort(key=lambda item: (item[0], item[1]))

    coalesced: list[tuple[int, int, int]] = []
    for s, e, spk in clipped:
        if coalesced and coalesced[-1][2] == spk and s - coalesced[-1][1] <= coalesce_gap_ms:
            prev_s, prev_e, _ = coalesced[-1]
            coalesced[-1] = (prev_s, max(prev_e, e), spk)
        else:
            coalesced.append((s, e, spk))

    transitions: list[int] = []
    active_s, active_e, active_spk = coalesced[0]
    for s, e, spk in coalesced[1:]:
        if e <= active_e:
            continue
        if spk != active_spk:
            t_trans = (active_e + s) // 2
            if start_ms < t_trans < end_ms and (not transitions or t_trans > transitions[-1]):
                transitions.append(t_trans)
        active_s, active_e, active_spk = s, e, spk

    return transitions


def _normalize_noisy_intervals(
    noisy_intervals_ms: Sequence[tuple[int, int]] | None,
) -> tuple[tuple[int, int], ...]:
    if not noisy_intervals_ms:
        return ()
    cleaned: list[tuple[int, int]] = []
    for interval in noisy_intervals_ms:
        if len(interval) < 2:
            continue
        s, e = int(interval[0]), int(interval[1])
        if e > s:
            cleaned.append((s, e))
    cleaned.sort()
    return tuple(cleaned)


def _normalize_channel_flips(
    channel_flip_timestamps_ms: Sequence[int] | None,
) -> tuple[int, ...]:
    if not channel_flip_timestamps_ms:
        return ()
    return tuple(sorted({int(ts) for ts in channel_flip_timestamps_ms}))


def _intervals_overlap(
    start_ms: int,
    end_ms: int,
    intervals: Sequence[tuple[int, int]],
) -> bool:
    return any(ns < end_ms and ne > start_ms for ns, ne in intervals)


def _is_number_token_seq(tokens: Sequence[str]) -> bool:
    joined = "".join(tokens)
    return bool(joined) and all(ch.isdigit() or ch in CHINESE_NUMERAL_CHARS for ch in joined)


def _build_subclause(
    parent: Clause,
    words: tuple[WordToken, ...],
    text: str,
    *,
    must_split_prev: bool = False,
    scd_reason: str = "",
) -> Clause:
    c_start = words[0].start_ms
    c_end = max(c_start + 10, words[-1].end_ms)
    return Clause(
        index=parent.index,
        sentence_id=parent.sentence_id,
        text=text,
        start_ms=c_start,
        end_ms=c_end,
        words=words,
        orig_speaker_id=parent.orig_speaker_id,
        must_split_prev=must_split_prev,
        scd_reason=scd_reason if must_split_prev else "",
    )


def _has_distinct_dominant_overlaps(
    left_start: int,
    left_end: int,
    right_start: int,
    right_eval_end: int,
    right_end: int,
    diarized_segments: Sequence[SpeakerSegment],
    min_side_ms: int,
) -> bool:
    """Return True if left and right spans are dominated by different diarized speakers."""
    left_ov = _compute_interval_overlaps(left_start, left_end, diarized_segments)
    if not left_ov:
        return False
    best_l_spk, best_l_ov = max(left_ov.items(), key=lambda item: item[1])
    total_l_ov = sum(left_ov.values())
    if best_l_ov < min_side_ms or best_l_ov < 0.55 * total_l_ov:
        return False

    def _right_valid(ov: dict[int, int]) -> bool:
        if not ov:
            return False
        best_r_spk, best_r_ov = max(ov.items(), key=lambda item: item[1])
        total_r_ov = sum(ov.values())
        return (
            best_r_spk != best_l_spk
            and best_r_ov >= min_side_ms
            and best_r_ov >= 0.55 * total_r_ov
        )

    right_ov = _compute_interval_overlaps(right_start, right_eval_end, diarized_segments)
    if _right_valid(right_ov):
        return True

    if right_eval_end < right_end:
        right_ov_full = _compute_interval_overlaps(right_start, right_end, diarized_segments)
        return _right_valid(right_ov_full)

    return False


def _dominant_segment_id(
    start_ms: int,
    end_ms: int,
    segments: Sequence[SpeakerSegment],
    *,
    min_ov_ms: int = 100,
    min_share: float = 0.45,
) -> int | None:
    """Return dominant speaker/channel ID for [start_ms, end_ms] if overlap is sufficient."""
    if not segments:
        return None
    ov = _compute_interval_overlaps(start_ms, end_ms, segments)
    if not ov:
        return None
    best_id, best_ov = max(ov.items(), key=lambda item: item[1])
    tot_ov = sum(ov.values())
    dur = max(1, end_ms - start_ms)
    if best_ov < min(min_ov_ms, int(0.35 * dur)) or best_ov < min_share * tot_ov:
        return None
    return int(best_id)


def _split_clause_on_repetitions(
    clause: Clause,
    diarized_segments: Sequence[SpeakerSegment],
    noisy_intervals: Sequence[tuple[int, int]],
    channel_flips: Sequence[int],
    pair_change_scorer: PairChangeScorer | None,
    raw_nemotron_segments: Sequence[SpeakerSegment] = (),
) -> list[tuple[Clause, bool]]:
    """Source C: split verbatim X -> X confirmation repetitions at token boundaries."""
    words = clause.words
    n = len(words)
    if n < 2:
        return [(clause, False)]

    candidates: list[_RepetitionMatch] = []
    i = 0
    while i < n:
        matched: _RepetitionMatch | None = None
        max_len = min(6, (n - i) // 2)
        for group_len in range(max_len, 0, -1):
            x1 = words[i : i + group_len]
            x2 = words[i + group_len : i + 2 * group_len]
            t1 = [w.text.strip() for w in x1]
            t2 = [w.text.strip() for w in x2]
            if not all(t1) or t1 != t2:
                continue

            joined = "".join(t1)
            if len(joined) < 2:
                continue
            if joined in FILLER_STUTTER_WORDS or all(tok in FILLER_STUTTER_WORDS for tok in t1):
                continue

            s1 = x1[0].start_ms
            e1 = max(s1 + 10, x1[-1].end_ms)
            s2 = x2[0].start_ms
            e2 = max(s2 + 10, x2[-1].end_ms)
            if (e1 - s1) < 300 or (e2 - s2) < 300:
                continue

            matched = _RepetitionMatch(
                start_idx=i,
                group_len=group_len,
                s1=s1,
                e1=e1,
                s2=s2,
                e2=e2,
                is_numeric=_is_number_token_seq(t1),
            )
            break

        if matched is not None:
            candidates.append(matched)
            i += 2 * matched.group_len
        else:
            i += 1

    if not candidates:
        return [(clause, False)]

    transitions = _extract_transition_timestamps(clause.start_ms, clause.end_ms, diarized_segments)
    numeric_group_count = sum(1 for cand in candidates if cand.is_numeric)

    pending_eval: list[tuple[_RepetitionMatch, bool, bool, bool]] = []
    pair_spans_to_prewarm: list[tuple[int, int]] = []
    for cand in candidates:
        has_noisy = bool(noisy_intervals) and _intervals_overlap(cand.s1, cand.e2, noisy_intervals)
        has_flip = any(cand.s1 <= ts <= cand.e2 for ts in channel_flips) or any(
            cand.s1 < tr < cand.e2 for tr in transitions
        )
        if not has_flip and diarized_segments:
            ov1 = _compute_interval_overlaps(cand.s1, cand.e1, diarized_segments)
            ov2 = _compute_interval_overlaps(cand.s2, cand.e2, diarized_segments)
            if ov1 and ov2:
                spk1 = max(ov1.items(), key=lambda item: item[1])[0]
                spk2 = max(ov2.items(), key=lambda item: item[1])[0]
                if spk1 != spk2:
                    has_flip = True

        same_raw_channel = False
        if raw_nemotron_segments:
            rov1 = _compute_interval_overlaps(cand.s1, cand.e1, raw_nemotron_segments)
            rov2 = _compute_interval_overlaps(cand.s2, cand.e2, raw_nemotron_segments)
            if rov1 and rov2:
                rch1 = max(rov1.items(), key=lambda item: item[1])[0]
                rch2 = max(rov2.items(), key=lambda item: item[1])[0]
                if rch1 != rch2:
                    has_flip = True
                else:
                    same_raw_channel = True

        has_multi_number = cand.is_numeric and numeric_group_count >= 2
        if not cand.is_numeric and same_raw_channel:
            has_flip = any(
                cand.e1 - 150 <= ts <= cand.s2 + 150 for ts in channel_flips
            ) or any(
                cand.e1 - 150 <= tr <= cand.s2 + 150 for tr in transitions
            )
            if not has_flip:
                continue

        already_accepted = (
            (has_noisy and not (not cand.is_numeric and same_raw_channel))
            or has_flip
            or has_multi_number
        )
        pending_eval.append((cand, same_raw_channel, already_accepted, True))
        if not already_accepted and pair_change_scorer is not None:
            pair_spans_to_prewarm.append((cand.s1, cand.e1))
            pair_spans_to_prewarm.append((cand.s2, cand.e2))

    if pair_spans_to_prewarm and pair_change_scorer is not None:
        pair_prewarm = getattr(pair_change_scorer, "prewarm", None)
        if callable(pair_prewarm):
            pair_prewarm(pair_spans_to_prewarm)

    accepted: list[_RepetitionMatch] = []
    for cand, _same_raw, already_accepted, _ in pending_eval:
        if already_accepted:
            accepted.append(cand)
            continue
        if pair_change_scorer is not None:
            score = pair_change_scorer(cand.s1, cand.e1, cand.s2, cand.e2)
            if score is not None and score >= 0.18:
                accepted.append(cand)

    if not accepted:
        return [(clause, False)]

    split_ranges: list[tuple[int, int, bool, bool]] = []
    cursor = 0
    for cand in accepted:
        if cursor < cand.start_idx:
            prefix_start = words[cursor].start_ms
            prefix_end = max(prefix_start + 10, words[cand.start_idx - 1].end_ms)
            prefix_dur = prefix_end - prefix_start
            if cursor == 0:
                if prefix_dur >= 400:
                    split_ranges.append((0, cand.start_idx, clause.must_split_prev, False))
                    x1_start = cand.start_idx
                    x1_must_split = True
                else:
                    x1_start = 0
                    x1_must_split = clause.must_split_prev
            elif prefix_dur >= 300:
                split_ranges.append((cursor, cand.start_idx, True, False))
                x1_start = cand.start_idx
                x1_must_split = True
            else:
                prev_s, _, prev_must, prev_atomic = split_ranges[-1]
                split_ranges[-1] = (prev_s, cand.start_idx, prev_must, prev_atomic)
                x1_start = cand.start_idx
                x1_must_split = True
        else:
            x1_start = cand.start_idx
            x1_must_split = clause.must_split_prev if cursor == 0 else True

        mid_idx = cand.start_idx + cand.group_len
        end_idx = cand.start_idx + 2 * cand.group_len
        split_ranges.append((x1_start, mid_idx, x1_must_split, True))
        split_ranges.append((mid_idx, end_idx, True, True))
        cursor = end_idx

    if cursor < n:
        trail_start = words[cursor].start_ms
        trail_end = max(trail_start + 10, words[-1].end_ms)
        if (trail_end - trail_start) >= 300:
            same_trail_raw_ch = False
            if raw_nemotron_segments and split_ranges:
                x2_s, x2_e, _, _ = split_ranges[-1]
                x2_start = words[x2_s].start_ms
                x2_end = max(x2_start + 10, words[x2_e - 1].end_ms)
                x2_raw_ch = _dominant_segment_id(x2_start, x2_end, raw_nemotron_segments)
                trail_raw_ch = _dominant_segment_id(trail_start, trail_end, raw_nemotron_segments)
                if x2_raw_ch is not None and trail_raw_ch is not None and x2_raw_ch == trail_raw_ch:
                    same_trail_raw_ch = True
            if same_trail_raw_ch:
                prev_s, _, prev_must, prev_atomic = split_ranges[-1]
                split_ranges[-1] = (prev_s, n, prev_must, prev_atomic)
            else:
                split_ranges.append((cursor, n, True, False))
        else:
            prev_s, _, prev_must, prev_atomic = split_ranges[-1]
            split_ranges[-1] = (prev_s, n, prev_must, prev_atomic)

    subclauses: list[tuple[Clause, bool]] = []
    for r_start, r_end, must_split, is_atomic in split_ranges:
        sub_words = words[r_start:r_end]
        sub_text = "".join(w.text + w.punctuation for w in sub_words).strip()
        if sub_text:
            subclauses.append(
                (
                    _build_subclause(
                        clause,
                        sub_words,
                        sub_text,
                        must_split_prev=must_split,
                        scd_reason=(
                            clause.scd_reason
                            if (r_start == 0 and must_split)
                            else ("rep_X->X" if must_split else "")
                        ),
                    ),
                    is_atomic,
                )
            )
    return subclauses if subclauses else [(clause, False)]


def _snap_split_at_timestamp(
    words: tuple[WordToken, ...],
    split_ts_ms: int,
    min_side_duration_ms: int,
) -> tuple[
    tuple[WordToken, ...],
    tuple[WordToken, ...],
    str,
    str,
    int,
    int,
    int,
    int,
] | None:
    """Snap a split timestamp to the nearest word boundary if both sides meet min duration."""
    best_k = min(
        range(1, len(words)),
        key=lambda k: abs(((words[k - 1].end_ms + words[k].start_ms) / 2.0) - split_ts_ms),
    )
    boundary_ms = (words[best_k - 1].end_ms + words[best_k].start_ms) / 2.0
    max_snap_ms = max(
        600,
        words[best_k - 1].end_ms - words[best_k - 1].start_ms,
        words[best_k].end_ms - words[best_k].start_ms,
    )
    if abs(boundary_ms - split_ts_ms) > max_snap_ms:
        return None

    left_words = words[:best_k]
    right_words = words[best_k:]
    left_text = "".join(w.text + w.punctuation for w in left_words).strip()
    right_text = "".join(w.text + w.punctuation for w in right_words).strip()
    if not left_text or not right_text:
        return None

    left_start = left_words[0].start_ms
    left_end = max(left_start + 10, left_words[-1].end_ms)
    right_start = right_words[0].start_ms
    right_end = max(right_start + 10, right_words[-1].end_ms)
    if (left_end - left_start) < min_side_duration_ms or (
        right_end - right_start
    ) < min_side_duration_ms:
        return None

    return (
        left_words,
        right_words,
        left_text,
        right_text,
        left_start,
        left_end,
        right_start,
        right_end,
    )


def _split_clause_source_ab(
    clause: Clause,
    diarized_segments: Sequence[SpeakerSegment],
    min_side_ms: int,
    noisy_intervals: Sequence[tuple[int, int]],
    channel_flips: Sequence[int],
    pair_change_scorer: PairChangeScorer | None,
    raw_nemotron_segments: Sequence[SpeakerSegment] = (),
) -> list[Clause]:
    """Recursively split a clause using raw Nemotron transitions, Source A (diarization), and Source B (flips)."""
    words = clause.words
    if len(words) < 2:
        return [clause]

    def _recurse(
        left_words: tuple[WordToken, ...],
        right_words: tuple[WordToken, ...],
        left_text: str,
        right_text: str,
        reason: str = "mid_clause_transition",
    ) -> list[Clause]:
        left_clause = _build_subclause(
            clause,
            left_words,
            left_text,
            must_split_prev=clause.must_split_prev,
            scd_reason=clause.scd_reason,
        )
        right_clause = _build_subclause(
            clause,
            right_words,
            right_text,
            must_split_prev=True,
            scd_reason=reason,
        )
        return [
            *_split_clause_source_ab(
                left_clause, diarized_segments, min_side_ms,
                noisy_intervals, channel_flips, pair_change_scorer,
                raw_nemotron_segments,
            ),
            *_split_clause_source_ab(
                right_clause, diarized_segments, min_side_ms,
                noisy_intervals, channel_flips, pair_change_scorer,
                raw_nemotron_segments,
            ),
        ]

    # Source A0: Raw Nemotron channel transitions inside clause
    if raw_nemotron_segments:
        raw_transitions = _extract_transition_timestamps(
            clause.start_ms, clause.end_ms, raw_nemotron_segments
        )
        for idx, t_trans in enumerate(raw_transitions):
            snapped = _snap_split_at_timestamp(words, t_trans, min_side_ms)
            if snapped is None:
                continue
            (
                left_words, right_words, left_text, right_text,
                left_start, left_end, right_start, right_end,
            ) = snapped
            next_bound = raw_transitions[idx + 1] if idx + 1 < len(raw_transitions) else clause.end_ms
            right_eval_end = (
                min(right_end, next_bound)
                if min(right_end, next_bound) - right_start >= min_side_ms
                else right_end
            )
            if _has_distinct_dominant_overlaps(
                left_start, left_end, right_start, right_eval_end, right_end,
                raw_nemotron_segments, min_side_ms,
            ):
                return _recurse(left_words, right_words, left_text, right_text, "mid_clause_raw_nem")

    transitions = _extract_transition_timestamps(clause.start_ms, clause.end_ms, diarized_segments)

    # Source A: diarization speaker transitions
    for idx, t_trans in enumerate(transitions):
        snapped = _snap_split_at_timestamp(words, t_trans, min_side_ms)
        if snapped is None:
            continue
        (
            left_words, right_words, left_text, right_text,
            left_start, left_end, right_start, right_end,
        ) = snapped

        next_bound = transitions[idx + 1] if idx + 1 < len(transitions) else clause.end_ms
        right_eval_end = (
            min(right_end, next_bound)
            if min(right_end, next_bound) - right_start >= min_side_ms
            else right_end
        )

        if raw_nemotron_segments:
            left_raw_ch = _dominant_segment_id(left_start, left_end, raw_nemotron_segments)
            right_raw_ch = _dominant_segment_id(right_start, right_eval_end, raw_nemotron_segments)
            if left_raw_ch is not None and right_raw_ch is not None and left_raw_ch == right_raw_ch:
                continue

        if _has_distinct_dominant_overlaps(
            left_start, left_end, right_start, right_eval_end, right_end,
            diarized_segments, min_side_ms,
        ):
            return _recurse(left_words, right_words, left_text, right_text, "mid_clause_diar")

    # Source B: Nemotron channel flip timestamps strictly inside (start + 250, end - 250)
    flip_candidates = [
        ts for ts in channel_flips if clause.start_ms + 250 < ts < clause.end_ms - 250
    ]
    if flip_candidates:
        all_bounds = sorted(set(transitions) | set(flip_candidates))
        for t_flip in flip_candidates:
            snapped = _snap_split_at_timestamp(words, t_flip, 300)
            if snapped is None:
                continue
            (
                left_words, right_words, left_text, right_text,
                left_start, left_end, right_start, right_end,
            ) = snapped

            next_bounds = [b for b in all_bounds if b > t_flip]
            next_bound = next_bounds[0] if next_bounds else clause.end_ms
            right_eval_end = (
                min(right_end, next_bound)
                if min(right_end, next_bound) - right_start >= 300
                else right_end
            )

            has_diff_ov = bool(diarized_segments) and _has_distinct_dominant_overlaps(
                left_start, left_end, right_start, right_eval_end, right_end,
                diarized_segments, min_side_ms,
            )
            if raw_nemotron_segments:
                left_raw_ch = _dominant_segment_id(left_start, left_end, raw_nemotron_segments)
                right_raw_ch = _dominant_segment_id(right_start, right_eval_end, raw_nemotron_segments)
                if left_raw_ch is not None and right_raw_ch is not None and left_raw_ch == right_raw_ch:
                    continue
                if (left_raw_ch is None or right_raw_ch is None) and not has_diff_ov:
                    if (
                        left_text.strip("。，！？、 ") in FILLER_STUTTER_WORDS
                        or right_text.strip("。，！？、 ") in FILLER_STUTTER_WORDS
                    ):
                        continue
            has_noisy = bool(noisy_intervals) and _intervals_overlap(
                left_start, right_end, noisy_intervals
            )
            has_pair_change = False
            if not has_diff_ov and not has_noisy and pair_change_scorer is not None:
                score = pair_change_scorer(left_start, left_end, right_start, right_eval_end)
                if score is not None and score >= 0.25:
                    has_pair_change = True

            if has_diff_ov or has_noisy or has_pair_change:
                return _recurse(left_words, right_words, left_text, right_text, "mid_clause_channel_flip")

    return [clause]


def _split_single_clause(
    clause: Clause,
    diarized_segments: Sequence[SpeakerSegment],
    min_side_ms: int,
    noisy_intervals: Sequence[tuple[int, int]] = (),
    channel_flips: Sequence[int] = (),
    pair_change_scorer: PairChangeScorer | None = None,
    raw_nemotron_segments: Sequence[SpeakerSegment] = (),
) -> list[Clause]:
    """Split a clause using Source C repetitions first, then Source A/B transitions."""
    if len(clause.words) < 2:
        return [clause]

    rep_parts = _split_clause_on_repetitions(
        clause,
        diarized_segments=diarized_segments,
        noisy_intervals=noisy_intervals,
        channel_flips=channel_flips,
        pair_change_scorer=pair_change_scorer,
        raw_nemotron_segments=raw_nemotron_segments,
    )

    result: list[Clause] = []
    for part, is_atomic_rep in rep_parts:
        if is_atomic_rep:
            result.append(part)
        else:
            result.extend(
                _split_clause_source_ab(
                    part,
                    diarized_segments=diarized_segments,
                    min_side_ms=min_side_ms,
                    noisy_intervals=noisy_intervals,
                    channel_flips=channel_flips,
                    pair_change_scorer=pair_change_scorer,
                    raw_nemotron_segments=raw_nemotron_segments,
                )
            )
    return result


def annotate_adjacent_speaker_changes(
    clauses: Sequence[Clause],
    diarized_segments: Sequence[SpeakerSegment],
    *,
    raw_nemotron_segments: Sequence[SpeakerSegment] | None = None,
    channel_flip_timestamps_ms: Sequence[int] | None = None,
) -> list[Clause]:
    """Mark inter-clause must_split_prev when raw Nemotron channel (or diarization) changes."""
    if not clauses:
        return []
    raw_segs = tuple(raw_nemotron_segments or ())
    flips = _normalize_channel_flips(channel_flip_timestamps_ms)

    dom_raw = [
        _dominant_segment_id(c.start_ms, c.end_ms, raw_segs) if raw_segs else None
        for c in clauses
    ]
    dom_diar = [
        _dominant_segment_id(c.start_ms, c.end_ms, diarized_segments)
        for c in clauses
    ]

    annotated: list[Clause] = []
    turn_raw_ch: int | None = None
    prev_turn_raw_ch: int | None = None

    for i, c in enumerate(clauses):
        cur_raw = dom_raw[i]
        if i == 0:
            annotated.append(replace(c, index=1))
            turn_raw_ch = cur_raw
        elif c.must_split_prev:
            annotated.append(
                replace(
                    c,
                    index=i + 1,
                    scd_reason=c.scd_reason or "mid_clause_split",
                )
            )
            if turn_raw_ch is not None:
                prev_turn_raw_ch = turn_raw_ch
            turn_raw_ch = cur_raw
        else:
            prev_c = clauses[i - 1]
            must_split = False
            reason = "continuity"

            if cur_raw is not None and turn_raw_ch is not None:
                if cur_raw != turn_raw_ch:
                    must_split = True
                    reason = f"raw_nem_ch:{turn_raw_ch}->{cur_raw}"
                else:
                    reason = f"same_raw_nem_ch:{cur_raw}"
            elif cur_raw is not None and prev_turn_raw_ch is not None:
                if cur_raw == prev_turn_raw_ch:
                    must_split = True
                    reason = f"raw_nem_ch:none->{cur_raw}"
                else:
                    reason = f"same_raw_nem_ch:{cur_raw}"
            elif (
                cur_raw is None
                and dom_raw[i - 1] is not None
                and i + 1 < len(clauses)
                and dom_raw[i + 1] == dom_raw[i - 1]
                and (clauses[i + 1].start_ms - prev_c.end_ms) <= 2500
            ):
                reason = f"same_raw_nem_ch:{dom_raw[i - 1]}"
            elif dom_diar[i] is not None and dom_diar[i - 1] is not None:
                if dom_diar[i] != dom_diar[i - 1]:
                    must_split = True
                    reason = f"diar_spk:{dom_diar[i - 1]}->{dom_diar[i]}"
                else:
                    reason = f"same_diar_spk:{dom_diar[i]}"
            else:
                hit_flips = [
                    ts for ts in flips
                    if (prev_c.end_ms - 250) <= ts <= (c.start_ms + 250)
                ]
                if hit_flips:
                    must_split = True
                    reason = f"boundary_flip@{hit_flips[0]}ms"

            annotated.append(
                replace(
                    c,
                    index=i + 1,
                    must_split_prev=must_split,
                    scd_reason=reason,
                )
            )
            if must_split:
                if turn_raw_ch is not None:
                    prev_turn_raw_ch = turn_raw_ch
                turn_raw_ch = cur_raw
            elif cur_raw is not None and turn_raw_ch is None:
                turn_raw_ch = cur_raw

    return annotated


def split_clauses_at_speaker_transitions(
    clauses: Sequence[Clause],
    diarized_segments: Sequence[SpeakerSegment],
    *,
    min_side_ms: int = 200,
    noisy_intervals_ms: Sequence[tuple[int, int]] | None = None,
    channel_flip_timestamps_ms: Sequence[int] | None = None,
    pair_change_scorer: PairChangeScorer | None = None,
    raw_nemotron_segments: Sequence[SpeakerSegment] | None = None,
) -> list[Clause]:
    """Split clauses that span mid-clause transitions, channel flips, or repetitions, and annotate inter-clause SCD."""
    if not clauses:
        return []

    noisy_intervals = _normalize_noisy_intervals(noisy_intervals_ms)
    channel_flips = _normalize_channel_flips(channel_flip_timestamps_ms)
    raw_segs = tuple(raw_nemotron_segments or ())

    result: list[Clause] = []
    for clause in clauses:
        parts = _split_single_clause(
            clause,
            diarized_segments,
            min_side_ms=min_side_ms,
            noisy_intervals=noisy_intervals,
            channel_flips=channel_flips,
            pair_change_scorer=pair_change_scorer,
            raw_nemotron_segments=raw_segs,
        )
        for part in parts:
            result.append(replace(part, index=len(result) + 1))

    if raw_segs:
        result = annotate_adjacent_speaker_changes(
            result,
            diarized_segments,
            raw_nemotron_segments=raw_segs,
            channel_flip_timestamps_ms=channel_flip_timestamps_ms,
        )
    return result


def _find_nearest_attributed_neighbor(
    idx: int,
    clause: Clause,
    clauses: Sequence[Clause],
    attributed_clauses: Sequence[dict[str, object]],
    clause_overlaps: Sequence[dict[int, int]],
    *,
    max_gap_ms: int = 5000,
) -> int | None:
    """Find speaker of the nearest temporally close clause (prev attributed or next direct overlap)."""
    best_dist: int | None = None
    best_spk: int | None = None

    if attributed_clauses:
        prev_item = attributed_clauses[-1]
        prev_clause: Clause = prev_item["clause"]  # type: ignore[assignment]
        prev_dist = max(0, clause.start_ms - prev_clause.end_ms)
        if prev_dist <= max_gap_ms:
            best_dist = prev_dist
            best_spk = prev_item["speaker_id"]  # type: ignore[assignment]

    for j in range(idx + 1, len(clauses)):
        next_ov = clause_overlaps[j]
        if not next_ov:
            continue
        next_clause = clauses[j]
        next_dist = max(0, next_clause.start_ms - clause.end_ms)
        if next_dist <= max_gap_ms and (best_dist is None or next_dist < best_dist):
            best_spk = max(next_ov.items(), key=lambda item: item[1])[0]
        break

    return best_spk


def _span_distance(start_a: int, end_a: int, start_b: int, end_b: int) -> int:
    if end_a < start_b:
        return start_b - end_a
    if start_a > end_b:
        return start_a - end_b
    return 0


def _pick_local_alternative_speaker(
    *,
    clause: Clause,
    prev_spk: int,
    clause_overlap: dict[int, int],
    diarized_segments: Sequence[SpeakerSegment],
    attributed_clauses: Sequence[dict[str, object]],
    window_ms: int = 15000,
    allow_global_fallback: bool = False,
) -> int | None:
    """Pick an alternative speaker from the local active speaker set within +-window_ms."""
    win_start = clause.start_ms - window_ms
    win_end = clause.end_ms + window_ms

    total_dur: dict[int, int] = {}
    min_dist: dict[int, int] = {}

    def _record(spk: int, s: int, e: int) -> None:
        if spk < 1 or spk == prev_spk:
            return
        if e <= win_start or s >= win_end:
            return
        dur = max(1, min(e, win_end) - max(s, win_start))
        dist = _span_distance(clause.start_ms, clause.end_ms, s, e)
        total_dur[spk] = total_dur.get(spk, 0) + dur
        if spk not in min_dist or dist < min_dist[spk]:
            min_dist[spk] = dist

    for seg in diarized_segments:
        _record(seg.speaker_id, seg.start_ms, seg.end_ms)

    for item in attributed_clauses:
        if item["confidence"] != AlignmentConfidence.HIGH:
            continue
        spk: int = item["speaker_id"]  # type: ignore[assignment]
        other: Clause = item["clause"]  # type: ignore[assignment]
        _record(spk, other.start_ms, other.end_ms)

    if not total_dur and allow_global_fallback:
        for seg in diarized_segments:
            if seg.speaker_id >= 1 and seg.speaker_id != prev_spk:
                dur = max(1, seg.end_ms - seg.start_ms)
                dist = _span_distance(clause.start_ms, clause.end_ms, seg.start_ms, seg.end_ms)
                total_dur[seg.speaker_id] = total_dur.get(seg.speaker_id, 0) + dur
                if seg.speaker_id not in min_dist or dist < min_dist[seg.speaker_id]:
                    min_dist[seg.speaker_id] = dist
        for item in attributed_clauses:
            spk_cand: int = item["speaker_id"]  # type: ignore[assignment]
            other_c: Clause = item["clause"]  # type: ignore[assignment]
            if spk_cand >= 1 and spk_cand != prev_spk:
                dur = other_c.duration_ms
                dist = _span_distance(clause.start_ms, clause.end_ms, other_c.start_ms, other_c.end_ms)
                total_dur[spk_cand] = total_dur.get(spk_cand, 0) + dur
                if spk_cand not in min_dist or dist < min_dist[spk_cand]:
                    min_dist[spk_cand] = dist

    if not total_dur:
        return (2 if prev_spk == 1 else 1) if allow_global_fallback else None

    return max(
        total_dur.keys(),
        key=lambda spk: (clause_overlap.get(spk, 0), -min_dist[spk], total_dur[spk]),
    )


def assign_speakers_by_constrained_tracklets(
    clauses: list[Clause],
    raw_nemotron_segments: Sequence[SpeakerSegment],
    noisy_intervals: Sequence[tuple[int, int]],
    span_embedding_extractor: SpanEmbeddingExtractor,
    span_pitch_extractor: SpanPitchExtractor | None = None,
) -> bool:
    """Assign global speaker IDs via constrained tracklet AHC and core-speaker convergence."""
    if not clauses:
        return False

    norm_noisy = _normalize_noisy_intervals(noisy_intervals)

    raw_turns: list[list[Clause]] = []
    for idx, c in enumerate(clauses):
        if idx == 0 or c.must_split_prev:
            raw_turns.append([c])
        else:
            raw_turns[-1].append(c)

    if len(raw_turns) < 2:
        return False

    def _turn_dom_ch(turn_clauses: Sequence[Clause]) -> int | None:
        if not raw_nemotron_segments:
            return None
        weights: dict[int, int] = {}
        for c in turn_clauses:
            ch = _dominant_segment_id(c.start_ms, c.end_ms, raw_nemotron_segments)
            if ch is not None:
                weights[ch] = weights.get(ch, 0) + max(1, c.end_ms - c.start_ms)
        if not weights:
            return None
        return max(weights.items(), key=lambda item: item[1])[0]

    # Safety net: merge consecutive SCD turns if same non-None dom_ch and mid_clause_* boundary
    turns: list[list[Clause]] = []
    turn_dom_chs: list[int | None] = []
    for turn_clauses in raw_turns:
        dom_ch = _turn_dom_ch(turn_clauses)
        if (
            turns
            and dom_ch is not None
            and turn_dom_chs[-1] == dom_ch
            and turn_clauses[0].scd_reason.startswith("mid_clause_")
        ):
            turn_clauses[0].must_split_prev = False
            turns[-1].extend(turn_clauses)
        else:
            turns.append(list(turn_clauses))
            turn_dom_chs.append(dom_ch)

    if len(turns) < 2:
        return False

    def _normalize_vec(vec: Any) -> np.ndarray | None:
        if vec is None:
            return None
        arr = np.asarray(vec, dtype=np.float64)
        if arr.ndim != 1 or arr.size == 0:
            return None
        norm = float(np.linalg.norm(arr))
        if norm <= 1e-8:
            return None
        return arr / norm

    n_turns = len(turns)
    turn_starts: list[int] = []
    turn_ends: list[int] = []
    turn_speech_dur: list[int] = []
    turn_clean_dur: list[int] = []
    turn_is_noisy: list[bool] = []
    turn_embs: list[np.ndarray | None] = []
    turn_f0s: list[float | None] = []

    span_prewarm = getattr(span_embedding_extractor, "prewarm", None)
    if callable(span_prewarm):
        span_prewarm(
            [
                (tc[0].start_ms, max(tc[0].start_ms + 250, tc[-1].end_ms))
                for tc in turns
            ]
        )

    for turn_clauses in turns:
        s_ms = turn_clauses[0].start_ms
        e_ms = turn_clauses[-1].end_ms
        sp_dur = sum(max(10, c.end_ms - c.start_ms) for c in turn_clauses)
        cl_dur = sum(
            max(10, c.end_ms - c.start_ms)
            for c in turn_clauses
            if not _intervals_overlap(c.start_ms, c.end_ms, norm_noisy)
        )
        noisy = cl_dur == 0
        emb = _normalize_vec(span_embedding_extractor(s_ms, max(s_ms + 250, e_ms)))
        f0_val: float | None = None
        if span_pitch_extractor is not None:
            if len(turn_clauses) == 1:
                f0_val = span_pitch_extractor(s_ms, e_ms)
            else:
                long_clause_f0s = [
                    val
                    for c in turn_clauses
                    if c.duration_ms >= 500
                    and (val := span_pitch_extractor(c.start_ms, c.end_ms)) is not None
                ]
                clause_f0s = long_clause_f0s or [
                    val
                    for c in turn_clauses
                    if (val := span_pitch_extractor(c.start_ms, c.end_ms)) is not None
                ]
                if clause_f0s:
                    f0_val = float(np.median(clause_f0s))
                else:
                    f0_val = span_pitch_extractor(s_ms, e_ms)
        turn_starts.append(s_ms)
        turn_ends.append(e_ms)
        turn_speech_dur.append(sp_dur)
        turn_clean_dur.append(cl_dur)
        turn_is_noisy.append(noisy)
        turn_embs.append(emb)
        turn_f0s.append(float(f0_val) if f0_val is not None else None)

    _strip_chars = "".join(PUNCTUATIONS) + " "

    def _is_clean_content_turn(m: int) -> bool:
        if turn_is_noisy[m] or turn_speech_dur[m] < 1500:
            return False
        stripped = "".join(c.text for c in turns[m]).strip(_strip_chars)
        if not stripped or stripped in FILLER_STUTTER_WORDS:
            return False
        if len(set(stripped)) == 1 and stripped[0] in FILLER_STUTTER_WORDS:
            return False
        return True

    # Build local tracklets (max_gap_ms = 25000, never allowing t_idx - 1 and t_idx in same tracklet)
    tracklets: list[list[int]] = []
    tracklet_ch: list[int | None] = []
    turn_to_tracklet: list[int] = []
    active_by_key: dict[tuple[Any, ...], int] = {}
    co_channel_splits: list[tuple[int, int]] = []
    co_channel_split_tids: set[int] = set()
    max_gap_ms = 25000

    for t_idx in range(n_turns):
        dom_ch = turn_dom_chs[t_idx]
        prev_dom_ch = turn_dom_chs[t_idx - 1] if t_idx > 0 else None
        if t_idx > 0 and dom_ch is not None and dom_ch == prev_dom_ch:
            key: tuple[Any, ...] = ("alt", dom_ch, t_idx % 2)
        elif dom_ch is not None:
            key = ("ch", dom_ch)
        else:
            key = ("unk", t_idx % 2)

        cand_tid = active_by_key.get(key)
        can_join = (
            cand_tid is not None
            and tracklets[cand_tid][-1] != t_idx - 1
            and (turn_starts[t_idx] - turn_ends[tracklets[cand_tid][-1]]) <= max_gap_ms
        )
        split_from_cand: int | None = None
        if can_join and span_pitch_extractor is not None and key[0] == "ch":
            assert cand_tid is not None
            members = tracklets[cand_tid]
            gap = turn_starts[t_idx] - turn_ends[members[-1]]
            tr_dur = sum(turn_speech_dur[m] for m in members)
            if tr_dur <= 12000:
                cur_f0 = turn_f0s[t_idx]
                cur_emb = turn_embs[t_idx]
                clean_f0s = [
                    turn_f0s[m]
                    for m in members
                    if _is_clean_content_turn(m) and turn_f0s[m] is not None
                ]
                gate1 = False
                if _is_clean_content_turn(t_idx) and cur_f0 is not None and clean_f0s:
                    tr_f0 = float(np.median(clean_f0s))
                    first_clean_m = next(
                        m for m in members if _is_clean_content_turn(m) and turn_f0s[m] is not None
                    )
                    first_clean_emb = turn_embs[first_clean_m]
                    sim_clean = (
                        float(np.dot(cur_emb, first_clean_emb))
                        if cur_emb is not None and first_clean_emb is not None
                        else 1.0
                    )
                    gate1 = abs(cur_f0 - tr_f0) >= 28.0 and sim_clean < 0.45

                onset_f0 = turn_f0s[members[0]]
                first_emb = turn_embs[members[0]]
                sim_first = (
                    float(np.dot(cur_emb, first_emb))
                    if cur_emb is not None and first_emb is not None
                    else 1.0
                )
                has_rep_turn = any(
                    "rep_" in c.scd_reason for m in members for c in turns[m]
                )
                gate2 = (
                    gap > 16000
                    and tr_dur < 4500
                    and has_rep_turn
                    and cur_f0 is not None
                    and onset_f0 is not None
                    and abs(cur_f0 - onset_f0) >= 25.0
                    and sim_first < 0.38
                )
                if gate1 or gate2:
                    can_join = False
                    split_from_cand = cand_tid

        if can_join:
            assert cand_tid is not None
            tracklets[cand_tid].append(t_idx)
            tid = cand_tid
        else:
            tid = len(tracklets)
            tracklets.append([t_idx])
            tracklet_ch.append(dom_ch)
            active_by_key[key] = tid
            if split_from_cand is not None:
                # Defer Cannot-Link / split promotion until tracklet centroids stabilize.
                co_channel_splits.append((split_from_cand, tid))
        turn_to_tracklet.append(tid)

    # Build handoff_counts and Cannot-Link constraints
    n_tracklets = len(tracklets)
    cannot_link: dict[int, set[int]] = {tid: set() for tid in range(n_tracklets)}
    adj_handoff_counts: dict[tuple[int, int], int] = {}

    def _add_cannot_link(ta: int, tb: int, *, is_adjacent: bool = False) -> None:
        if ta == tb:
            return
        cannot_link[ta].add(tb)
        cannot_link[tb].add(ta)
        if is_adjacent:
            pair = (min(ta, tb), max(ta, tb))
            adj_handoff_counts[pair] = adj_handoff_counts.get(pair, 0) + 1

    for t_idx in range(1, n_turns):
        _add_cannot_link(
            turn_to_tracklet[t_idx - 1],
            turn_to_tracklet[t_idx],
            is_adjacent=True,
        )

    tracklet_spans = [
        (turn_starts[members[0]], turn_ends[members[-1]])
        for members in tracklets
    ]
    for ta in range(n_tracklets):
        ch_a = tracklet_ch[ta]
        if ch_a is None:
            continue
        sa, ea = tracklet_spans[ta]
        for tb in range(ta + 1, n_tracklets):
            ch_b = tracklet_ch[tb]
            if ch_b is None or ch_a == ch_b:
                continue
            sb, eb = tracklet_spans[tb]
            if max(sa, sb) - min(ea, eb) <= 15000:
                _add_cannot_link(ta, tb)

    def _weighted_centroid(turn_indices: Sequence[int]) -> np.ndarray | None:
        preferred = [
            t for t in turn_indices
            if turn_embs[t] is not None and not turn_is_noisy[t] and turn_speech_dur[t] >= 800
        ]
        chosen = preferred if preferred else [t for t in turn_indices if turn_embs[t] is not None]
        if not chosen:
            return None
        first_emb = turn_embs[chosen[0]]
        assert first_emb is not None
        acc = np.zeros_like(first_emb, dtype=np.float64)
        for t in chosen:
            emb = turn_embs[t]
            if emb is not None:
                acc += float(turn_speech_dur[t]) * emb
        return _normalize_vec(acc)

    def _turns_f0(turn_indices: Sequence[int]) -> float | None:
        preferred_f0s = [
            turn_f0s[t]
            for t in turn_indices
            if turn_f0s[t] is not None and turn_speech_dur[t] >= 1000
        ]
        vals = (
            preferred_f0s
            if preferred_f0s
            else [turn_f0s[t] for t in turn_indices if turn_f0s[t] is not None]
        )
        return float(np.median(vals)) if vals else None

    def _pitch_bonus(
        f0_a: float | None,
        f0_b: float | None,
        *,
        strict: bool = True,
    ) -> float:
        if f0_a is None or f0_b is None:
            return 0.0
        diff = abs(f0_a - f0_b)
        if diff <= 12.0:
            return 0.06
        if strict and diff > 15.0:
            return -min(0.20, (diff - 15.0) / 80.0)
        if not strict and diff >= 25.0:
            return -min(0.18, (diff - 20.0) / 140.0)
        return 0.0

    tracklet_dur: dict[int, int] = {}
    tracklet_clean_dur: dict[int, int] = {}
    tracklet_centroid: dict[int, np.ndarray] = {}
    tracklet_f0: dict[int, float | None] = {}
    for tid, members in enumerate(tracklets):
        tracklet_dur[tid] = sum(turn_speech_dur[t] for t in members)
        tracklet_clean_dur[tid] = sum(turn_clean_dur[t] for t in members)
        cent = _weighted_centroid(members)
        if cent is not None:
            tracklet_centroid[tid] = cent
        tracklet_f0[tid] = _turns_f0(members)

    # Lock co-channel splits only if accumulated tracklet centroids/F0 still diverge;
    # transient single-turn fluctuations that converge acoustically should re-merge cleanly.
    for ta, tb in co_channel_splits:
        ca_vec = tracklet_centroid.get(ta)
        cb_vec = tracklet_centroid.get(tb)
        fa_val = tracklet_f0.get(ta)
        fb_val = tracklet_f0.get(tb)
        f0_diff_ab = (
            abs(fa_val - fb_val)
            if (fa_val is not None and fb_val is not None)
            else 0.0
        )
        if (
            ca_vec is not None
            and cb_vec is not None
            and float(np.dot(ca_vec, cb_vec)) >= 0.62
            and f0_diff_ab < 25.0
        ):
            continue
        _add_cannot_link(ta, tb)
        co_channel_split_tids.add(ta)
        co_channel_split_tids.add(tb)

    candidate_tids = [
        tid for tid in range(n_tracklets)
        if tid in tracklet_centroid
        and (
            tracklet_dur[tid] >= 4000
            or (len(tracklets[tid]) >= 2 and tracklet_dur[tid] >= 2500)
            or (tid in co_channel_split_tids and tracklet_dur[tid] >= 2500)
        )
    ]
    if len(candidate_tids) < 2:
        return False

    # Constrained AHC on candidate tracklets
    candidate_set = set(candidate_tids)
    clusters: dict[int, list[int]] = {tid: [tid] for tid in candidate_tids}
    cluster_cl: dict[int, set[int]] = {
        tid: {other for other in cannot_link[tid] if other in candidate_set}
        for tid in candidate_tids
    }

    def _cluster_dur(members: Sequence[int]) -> int:
        return sum(tracklet_dur[m] for m in members)

    def _cluster_clean_dur(members: Sequence[int]) -> int:
        return sum(tracklet_clean_dur[m] for m in members)

    def _cluster_centroid(members: Sequence[int]) -> np.ndarray:
        acc = np.zeros_like(tracklet_centroid[members[0]], dtype=np.float64)
        for m in members:
            acc += float(tracklet_dur[m]) * tracklet_centroid[m]
        norm = float(np.linalg.norm(acc))
        return acc / norm if norm > 1e-8 else tracklet_centroid[members[0]]

    def _cluster_f0(members: Sequence[int]) -> float | None:
        return _turns_f0([t for m in members for t in tracklets[m]])

    cluster_centroids: dict[int, np.ndarray] = {
        tid: tracklet_centroid[tid] for tid in candidate_tids
    }
    cluster_durs: dict[int, int] = {
        tid: tracklet_dur[tid] for tid in candidate_tids
    }
    cluster_f0s: dict[int, float | None] = {
        tid: tracklet_f0[tid] for tid in candidate_tids
    }

    def _union_cannot_link(keep_cid: int, drop_cid: int) -> None:
        cluster_cl[keep_cid] |= cluster_cl[drop_cid]
        cluster_cl[keep_cid].discard(keep_cid)
        cluster_cl[keep_cid].discard(drop_cid)
        for x in list(cluster_cl[drop_cid]):
            if x in cluster_cl:
                cluster_cl[x].discard(drop_cid)
                if x != keep_cid:
                    cluster_cl[x].add(keep_cid)
        cluster_cl.pop(drop_cid, None)

    def _cluster_adj_handoffs(mems_a: Sequence[int], mems_b: Sequence[int]) -> int:
        return sum(
            adj_handoff_counts.get((min(ta, tb), max(ta, tb)), 0)
            for ta in mems_a
            for tb in mems_b
        )

    while len(clusters) > 1:
        cids = sorted(clusters.keys())
        # In narrowband/degraded recordings, two guaranteed-distinct frequent speakers
        # can exhibit high inter-speaker cosine (>= 0.75). Avoid absorbing large (>=20s)
        # chunks into a core cluster below that empirically observed floor.
        partner_floor: dict[int, float] = {}
        for cid in cids:
            if cluster_durs[cid] < 100000:
                continue
            max_p_cos = -1.0
            for other in cluster_cl[cid]:
                if (
                    other in clusters
                    and cluster_durs[other] >= 60000
                    and _cluster_adj_handoffs(clusters[cid], clusters[other]) >= 30
                ):
                    p_cos = float(np.dot(cluster_centroids[cid], cluster_centroids[other]))
                    if p_cos >= 0.75:
                        max_p_cos = max(max_p_cos, p_cos)
            if max_p_cos > 0.0:
                partner_floor[cid] = max_p_cos

        best_pair: tuple[int, int] | None = None
        best_sim = -1.0
        for i, ca in enumerate(cids):
            cent_a = cluster_centroids[ca]
            dur_a = cluster_durs[ca]
            cl_a = cluster_cl[ca]
            f0_a = cluster_f0s[ca]
            for cb in cids[i + 1 :]:
                if cb in cl_a or ca in cluster_cl[cb]:
                    continue
                th = 0.58 if (dur_a >= 25000 and cluster_durs[cb] >= 25000) else 0.52
                raw_sim = float(np.dot(cent_a, cluster_centroids[cb]))
                if (
                    ca in partner_floor
                    and cluster_durs[cb] >= 20000
                    and raw_sim < partner_floor[ca] - 0.05
                ):
                    continue
                if (
                    cb in partner_floor
                    and dur_a >= 20000
                    and raw_sim < partner_floor[cb] - 0.05
                ):
                    continue
                sim = raw_sim + _pitch_bonus(
                    f0_a, cluster_f0s[cb], strict=False
                )
                if sim >= th and sim > best_sim:
                    best_sim = sim
                    best_pair = (ca, cb)
        if best_pair is None:
            break
        ca, cb = best_pair
        clusters[ca].extend(clusters.pop(cb))
        cluster_durs[ca] = _cluster_dur(clusters[ca])
        cluster_durs.pop(cb, None)
        cluster_centroids[ca] = _cluster_centroid(clusters[ca])
        cluster_centroids.pop(cb, None)
        cluster_f0s[ca] = _cluster_f0(clusters[ca])
        cluster_f0s.pop(cb, None)
        _union_cannot_link(ca, cb)

    # Core Speaker Selection
    major_cids = sorted(
        [
            cid for cid, members in clusters.items()
            if _cluster_dur(members) >= 9000
            and _cluster_clean_dur(members) >= 4000
            and (
                sum(len(tracklets[m]) for m in members) >= 3
                or (
                    _cluster_dur(members) >= 15000
                    and sum(len(turns[t]) for m in members for t in tracklets[m]) >= 5
                )
            )
        ],
        key=lambda c: min(tracklets[m][0] for m in clusters[c]),
    )
    if len(major_cids) < 2:
        if len(clusters) < 2:
            return False
        top2 = sorted(
            clusters.keys(),
            key=lambda c: _cluster_dur(clusters[c]),
            reverse=True,
        )[:2]
        major_cids = sorted(top2, key=lambda c: min(tracklets[m][0] for m in clusters[c]))

    major_set = set(major_cids)
    split_minor_cids = sorted(
        [
            cid for cid in clusters
            if cid not in major_set
            and any(m in co_channel_split_tids for m in clusters[cid])
            and _cluster_dur(clusters[cid]) >= 5000
            and _cluster_clean_dur(clusters[cid]) >= 3500
        ],
        key=lambda c: _cluster_dur(clusters[c]),
        reverse=True,
    )
    for scid in split_minor_cids:
        s_cent = cluster_centroids[scid]
        s_f0 = cluster_f0s[scid]
        s_cl = cluster_cl[scid]
        best_major_sim = -1.0
        for target_cid in major_cids:
            if target_cid in s_cl or scid in cluster_cl[target_cid]:
                continue
            raw_sim = float(np.dot(s_cent, cluster_centroids[target_cid]))
            sim = raw_sim + _pitch_bonus(s_f0, cluster_f0s[target_cid])
            if raw_sim >= 0.42 and sim > best_major_sim:
                best_major_sim = sim
        if best_major_sim < 0.42:
            major_cids.append(scid)
            major_set.add(scid)

    major_cids = sorted(
        major_cids,
        key=lambda c: min(tracklets[m][0] for m in clusters[c]),
    )
    minor_cids = sorted(
        [cid for cid in clusters if cid not in major_set],
        key=lambda c: _cluster_dur(clusters[c]),
        reverse=True,
    )

    def _clusters_temporally_close(
        ca_members: Sequence[int],
        cb_members: Sequence[int],
        max_dist_ms: int = 45000,
    ) -> bool:
        for ma in ca_members:
            sa, ea = tracklet_spans[ma]
            for mb in cb_members:
                sb, eb = tracklet_spans[mb]
                if max(sa, sb) - min(ea, eb) <= max_dist_ms:
                    return True
        return False

    for mcid in minor_cids:
        best_target: int | None = None
        best_sim = -1.0
        m_cent = cluster_centroids[mcid]
        m_f0 = cluster_f0s[mcid]
        m_cl = cluster_cl[mcid]
        m_members = clusters[mcid]
        for target_cid in major_cids:
            if target_cid in m_cl or mcid in cluster_cl[target_cid]:
                continue
            raw_sim = float(np.dot(m_cent, cluster_centroids[target_cid]))
            prox_bonus = (
                0.06
                if raw_sim >= 0.25 and _clusters_temporally_close(m_members, clusters[target_cid])
                else 0.0
            )
            sim = raw_sim + _pitch_bonus(m_f0, cluster_f0s[target_cid]) + prox_bonus
            if sim >= 0.30 and sim > best_sim:
                best_sim = sim
                best_target = target_cid
        if best_target is not None:
            clusters[best_target].extend(clusters.pop(mcid))
            cluster_durs[best_target] = _cluster_dur(clusters[best_target])
            cluster_durs.pop(mcid, None)
            cluster_centroids[best_target] = _cluster_centroid(clusters[best_target])
            cluster_centroids.pop(mcid, None)
            cluster_f0s[best_target] = _cluster_f0(clusters[best_target])
            cluster_f0s.pop(mcid, None)
            _union_cannot_link(best_target, mcid)

    turn_spk: dict[int, int] = {}
    spk_turns: dict[int, list[int]] = {}
    for spk_idx, cid in enumerate(major_cids, start=1):
        assigned_turns: list[int] = []
        for tid in clusters[cid]:
            for t_idx in tracklets[tid]:
                turn_spk[t_idx] = spk_idx
                assigned_turns.append(t_idx)
        spk_turns[spk_idx] = assigned_turns

    spk_centroids: dict[int, np.ndarray] = {}
    spk_f0s: dict[int, float | None] = {}
    for spk_idx, t_list in spk_turns.items():
        cent = _weighted_centroid(t_list)
        if cent is not None:
            spk_centroids[spk_idx] = cent
        spk_f0s[spk_idx] = _turns_f0(t_list)

    all_spks = list(range(1, len(major_cids) + 1))
    spk_tracklets: dict[int, set[int]] = {
        spk_idx: set(clusters[cid])
        for spk_idx, cid in enumerate(major_cids, start=1)
    }

    def _forbidden_spks_for_tracklet(tid: int) -> set[int]:
        cl_tids = cannot_link.get(tid, set())
        if not cl_tids:
            return set()
        return {
            sp for sp, tids in spk_tracklets.items()
            if cl_tids & tids
        }

    # Attribute unassigned multi-turn tracklets as coherent units
    for tid, members in enumerate(tracklets):
        if any(m in turn_spk for m in members) or len(members) < 2:
            continue
        if tid not in tracklet_centroid:
            continue
        forbidden = _forbidden_spks_for_tracklet(tid)
        adj_spks: set[int] = set()
        for m in members:
            if (m - 1) in turn_spk:
                adj_spks.add(turn_spk[m - 1])
            if (m + 1) in turn_spk:
                adj_spks.add(turn_spk[m + 1])
        cands = [sp for sp in all_spks if sp not in forbidden and sp not in adj_spks]
        if not cands:
            cands = [sp for sp in all_spks if sp not in forbidden]
        if not cands:
            cands = list(all_spks)
        tr_s = turn_starts[members[0]]
        tr_e = turn_ends[members[-1]]
        tr_cent = tracklet_centroid[tid]
        tr_f0 = tracklet_f0[tid]
        tr_noisy = tracklet_clean_dur[tid] < 1500
        tr_local: dict[int, float] = {sp: 0.0 for sp in all_spks}
        for other_idx, other_sp in turn_spk.items():
            if turn_ends[other_idx] >= tr_s - 45000 and turn_starts[other_idx] <= tr_e + 45000:
                dist = max(0, turn_starts[other_idx] - tr_e, tr_s - turn_ends[other_idx])
                tr_local[other_sp] += 1.0 / (1.0 + dist / 10000.0)
        chosen_tr_sp = max(
            cands,
            key=lambda sp: (
                (
                    (float(np.dot(tr_cent, spk_centroids[sp])) + _pitch_bonus(tr_f0, spk_f0s.get(sp)))
                    * (0.4 if tr_noisy else 1.0)
                    if sp in spk_centroids
                    else 0.0
                )
                + (0.12 if tr_local[sp] > 0.0 else 0.0)
                + 0.03 * min(tr_local[sp], 3.0)
            ),
        )
        for m in members:
            turn_spk[m] = chosen_tr_sp

    for t_idx in range(n_turns):
        if t_idx in turn_spk:
            continue
        prev_sp = turn_spk.get(t_idx - 1)
        next_sp = turn_spk.get(t_idx + 1)
        s_ms = turn_starts[t_idx]
        e_ms = turn_ends[t_idx]
        sp_dur = turn_speech_dur[t_idx]
        dom_ch = turn_dom_chs[t_idx]
        noisy = turn_is_noisy[t_idx]
        emb = turn_embs[t_idx]
        cur_f0 = turn_f0s[t_idx]
        forbidden = _forbidden_spks_for_tracklet(turn_to_tracklet[t_idx])

        local_counts: dict[int, float] = {sp: 0.0 for sp in all_spks}
        for other_idx, other_sp in turn_spk.items():
            if other_idx == t_idx:
                continue
            if turn_ends[other_idx] >= s_ms - 25000 and turn_starts[other_idx] <= e_ms + 25000:
                dist = max(0, turn_starts[other_idx] - e_ms, s_ms - turn_ends[other_idx])
                local_counts[other_sp] += 1.0 / (1.0 + dist / 10000.0)

        use_pitch = not (noisy and sp_dur < 800)

        def _sim(sp: int) -> float:
            if emb is None or sp not in spk_centroids:
                return 0.0
            bonus = _pitch_bonus(cur_f0, spk_f0s.get(sp)) if use_pitch else 0.0
            return float(np.dot(emb, spk_centroids[sp])) + bonus

        chosen_sp: int | None = None
        if prev_sp is not None and next_sp is not None and prev_sp != next_sp:
            is_micro_or_unchanneled = (
                (dom_ch is None and (sp_dur <= 1200 or noisy))
                or sp_dur <= 700
            )
            if is_micro_or_unchanneled:
                chosen_sp = prev_sp if _sim(prev_sp) >= _sim(next_sp) else next_sp
            else:
                other_spks = [
                    sp for sp in all_spks if sp not in (prev_sp, next_sp) and sp not in forbidden
                ]
                max_other_sim = max((_sim(sp) for sp in other_spks), default=0.0)
                if not any(local_counts[sp] > 0.0 for sp in other_spks) and (
                    sp_dur < 2000 or dom_ch is None or max_other_sim < 0.45
                ):
                    if prev_sp not in forbidden and next_sp not in forbidden:
                        chosen_sp = prev_sp if _sim(prev_sp) >= _sim(next_sp) else next_sp
                    elif prev_sp not in forbidden:
                        chosen_sp = prev_sp
                    elif next_sp not in forbidden:
                        chosen_sp = next_sp

        if chosen_sp is None:
            cands = [
                sp for sp in all_spks if sp not in (prev_sp, next_sp) and sp not in forbidden
            ]
            if not cands:
                cands = [sp for sp in all_spks if sp != prev_sp and sp not in forbidden]
            if not cands:
                cands = [sp for sp in all_spks if sp not in forbidden]
            if not cands:
                cands = [sp for sp in all_spks if sp not in (prev_sp, next_sp)]
            if not cands:
                cands = list(all_spks)
            chosen_sp = max(
                cands,
                key=lambda sp: (
                    _sim(sp) * (0.4 if noisy else 1.0)
                    + (0.12 if local_counts[sp] > 0.0 else 0.0)
                    + 0.05 * min(local_counts[sp], 3.0)
                ),
            )

        turn_spk[t_idx] = chosen_sp

    if len(all_spks) > 2:
        first_seen: dict[int, int] = {}
        for t_idx in range(n_turns):
            sp = turn_spk[t_idx]
            if sp not in first_seen and not turn_is_noisy[t_idx] and turn_speech_dur[t_idx] >= 1000:
                first_seen[sp] = t_idx
        for t_idx in range(n_turns):
            sp = turn_spk[t_idx]
            if sp not in first_seen:
                first_seen[sp] = t_idx
        non_primary = sorted(
            [sp for sp in all_spks if sp != 1 and sp in first_seen],
            key=lambda sp: first_seen[sp],
        )
        spk_remap = {1: 1}
        for new_idx, old_sp in enumerate(non_primary, start=2):
            spk_remap[old_sp] = new_idx
        for t_idx in range(n_turns):
            turn_spk[t_idx] = spk_remap.get(turn_spk[t_idx], turn_spk[t_idx])

    for t_idx, turn_clauses in enumerate(turns):
        sp = turn_spk[t_idx]
        for c in turn_clauses:
            c.speaker_id = sp
        if t_idx > 0 and turn_spk[t_idx] == turn_spk[t_idx - 1]:
            turn_clauses[0].must_split_prev = False

    return True


def _align_split_clauses_with_diarization(
    split_clauses: list[Clause],
    diarized_segments: Sequence[SpeakerSegment],
    *,
    turn_merge_gap_ms: int | None = None,
    default_speaker: int = 1,
    clause_speaker_scorer: ClauseSpeakerScorer | None = None,
    noisy_intervals_ms: Sequence[tuple[int, int]] | None = None,
    raw_nemotron_segments: Sequence[SpeakerSegment] | None = None,
    span_embedding_extractor: SpanEmbeddingExtractor | None = None,
    span_pitch_extractor: SpanPitchExtractor | None = None,
    acoustic_uncertain_threshold: float = 0.08,
    acoustic_override_threshold: float = 0.12,
    acoustic_min_clause_ms: int = 600,
    max_proximity_ms: int = 2000,
    source: str = "firered_hybrid",
) -> tuple[Turn, ...]:
    if not split_clauses:
        return ()

    raw_segs = tuple(raw_nemotron_segments or ())
    norm_noisy = _normalize_noisy_intervals(noisy_intervals_ms)
    used_constrained = False
    if span_embedding_extractor is not None:
        used_constrained = assign_speakers_by_constrained_tracklets(
            split_clauses,
            raw_segs,
            norm_noisy,
            span_embedding_extractor,
            span_pitch_extractor=span_pitch_extractor,
        )

    attributed_clauses: list[dict[str, object]] = []
    if used_constrained:
        for clause in split_clauses:
            is_noisy = (
                _intervals_overlap(clause.start_ms, clause.end_ms, norm_noisy)
                if norm_noisy
                else False
            )
            attributed_clauses.append(
                {
                    "clause": clause,
                    "speaker_id": clause.speaker_id,
                    "confidence": AlignmentConfidence.HIGH,
                    "overlap": is_noisy,
                }
            )
    else:
        clause_overlaps = [
            _compute_interval_overlaps(clause.start_ms, clause.end_ms, diarized_segments)
            for clause in split_clauses
        ]

        last_known_speaker = default_speaker

        for i, clause in enumerate(split_clauses):
            c_dur = clause.duration_ms
            speaker_overlaps = clause_overlaps[i]

            if speaker_overlaps:
                sorted_ov = sorted(speaker_overlaps.items(), key=lambda item: item[1], reverse=True)
                best_spk, best_ov = sorted_ov[0]
                second_ov = sorted_ov[1][1] if len(sorted_ov) > 1 else 0
                ratio = best_ov / c_dur
                has_overlap = sum(1 for ov in speaker_overlaps.values() if ov / c_dur >= 0.20) > 1
                is_contested = has_overlap or (best_ov - second_ov < 0.25 * c_dur)

                if ratio >= 0.60 and not is_contested:
                    conf = AlignmentConfidence.HIGH
                elif ratio >= 0.30:
                    conf = AlignmentConfidence.MEDIUM
                else:
                    conf = AlignmentConfidence.LOW

                if clause_speaker_scorer is not None and (
                    conf != AlignmentConfidence.HIGH or is_contested or c_dur >= acoustic_min_clause_ms
                ):
                    scored = clause_speaker_scorer(clause.start_ms, clause.end_ms)
                    if scored is not None and scored[0] >= 1:
                        aco_spk, aco_score = scored
                        if conf != AlignmentConfidence.HIGH or is_contested:
                            if aco_score >= acoustic_uncertain_threshold:
                                if aco_spk == best_spk:
                                    conf = (
                                        AlignmentConfidence.HIGH
                                        if aco_score >= acoustic_override_threshold
                                        else AlignmentConfidence.MEDIUM
                                    )
                                else:
                                    best_spk = aco_spk
                                    conf = (
                                        AlignmentConfidence.MEDIUM
                                        if aco_score >= acoustic_override_threshold
                                        else AlignmentConfidence.LOW
                                    )
                        elif aco_spk != best_spk and aco_score >= acoustic_override_threshold:
                            best_spk = aco_spk
                            conf = AlignmentConfidence.MEDIUM

                last_known_speaker = best_spk
            else:
                has_overlap = False
                resolved = False

                if clause_speaker_scorer is not None:
                    scored = clause_speaker_scorer(clause.start_ms, clause.end_ms)
                    if scored is not None and scored[0] >= 1:
                        aco_spk, aco_score = scored
                        if aco_score >= acoustic_uncertain_threshold:
                            best_spk = aco_spk
                            conf = (
                                AlignmentConfidence.MEDIUM
                                if aco_score >= acoustic_override_threshold
                                else AlignmentConfidence.LOW
                            )
                            resolved = True

                if not resolved:
                    closest = _find_closest_segment(clause.start_ms, clause.end_ms, diarized_segments)
                    if closest is not None and closest[1] <= max_proximity_ms:
                        best_spk = closest[0]
                        conf = AlignmentConfidence.LOW
                        resolved = True
                    else:
                        neighbor_spk = _find_nearest_attributed_neighbor(
                            i, clause, split_clauses, attributed_clauses, clause_overlaps
                        )
                        if neighbor_spk is not None:
                            best_spk = neighbor_spk
                            conf = AlignmentConfidence.LOW
                            resolved = True
                        elif closest is not None:
                            best_spk = closest[0]
                            conf = AlignmentConfidence.LOW
                            resolved = True

                if not resolved:
                    best_spk = last_known_speaker
                    conf = AlignmentConfidence.LOW

                last_known_speaker = best_spk

            if norm_noisy and _intervals_overlap(clause.start_ms, clause.end_ms, norm_noisy):
                has_overlap = True

            attributed_clauses.append(
                {
                    "clause": clause,
                    "speaker_id": best_spk,
                    "confidence": conf,
                    "overlap": has_overlap,
                }
            )

        dom_raw = [
            _dominant_segment_id(c.start_ms, c.end_ms, raw_segs) if raw_segs else None
            for c in split_clauses
        ]

        # Stage 3: Constrained global speaker assignment at must_split_prev boundaries
        for i in range(1, len(attributed_clauses)):
            clause = split_clauses[i]
            if not clause.must_split_prev:
                continue
            prev_spk: int = attributed_clauses[i - 1]["speaker_id"]  # type: ignore[assignment]
            curr_spk: int = attributed_clauses[i]["speaker_id"]  # type: ignore[assignment]
            if curr_spk != prev_spk:
                continue

            alt_spk: int | None = None
            alt_conf = AlignmentConfidence.LOW

            if clause_speaker_scorer is not None:
                scored = clause_speaker_scorer(clause.start_ms, clause.end_ms)
                if scored is not None and scored[0] >= 1 and scored[0] != prev_spk:
                    alt_spk = scored[0]
                    alt_conf = AlignmentConfidence.MEDIUM

            if alt_spk is None:
                alt_spk = _pick_local_alternative_speaker(
                    clause=clause,
                    prev_spk=prev_spk,
                    clause_overlap=clause_overlaps[i],
                    diarized_segments=diarized_segments,
                    attributed_clauses=attributed_clauses,
                    window_ms=15000,
                    allow_global_fallback=bool(raw_segs),
                )
                if alt_spk is not None and clause_overlaps[i].get(alt_spk, 0) > 0:
                    alt_conf = AlignmentConfidence.MEDIUM

            if alt_spk is not None and alt_spk != prev_spk:
                attributed_clauses[i]["speaker_id"] = alt_spk
                attributed_clauses[i]["confidence"] = alt_conf
                run_raw = dom_raw[i]
                if run_raw is not None:
                    for j in range(i + 1, len(attributed_clauses)):
                        if split_clauses[j].must_split_prev:
                            break
                        if split_clauses[j].start_ms - split_clauses[j - 1].end_ms > 2500:
                            break
                        if dom_raw[j] == run_raw or (
                            dom_raw[j] is None and split_clauses[j].duration_ms <= 600
                        ):
                            attributed_clauses[j]["speaker_id"] = alt_spk
                        else:
                            break

    # Third pass: Reassemble attributed clauses into conversational turns
    turns: list[Turn] = []
    curr_spk: int | None = None
    curr_start: int = 0
    curr_end: int = 0
    curr_texts: list[str] = []
    curr_overlap = False
    curr_conf = AlignmentConfidence.HIGH

    def _flush_turn() -> None:
        nonlocal curr_spk, curr_start, curr_end, curr_texts, curr_overlap, curr_conf
        if curr_spk is None or not curr_texts:
            return
        turn_text = "".join(curr_texts).strip()
        if turn_text:
            turns.append(
                Turn(
                    index=len(turns) + 1,
                    speaker_id=curr_spk,
                    start_ms=curr_start,
                    end_ms=max(curr_start + 10, curr_end),
                    text=turn_text,
                    source=source,
                    confidence=curr_conf,
                    overlap=curr_overlap,
                )
            )
        curr_texts.clear()
        curr_spk = None

    for item in attributed_clauses:
        c: Clause = item["clause"]  # type: ignore[assignment]
        spk: int = item["speaker_id"]  # type: ignore[assignment]
        conf: AlignmentConfidence = item["confidence"]  # type: ignore[assignment]
        ov: bool = item["overlap"]  # type: ignore[assignment]

        if curr_spk is None:
            curr_spk = spk
            curr_start = c.start_ms
            curr_end = c.end_ms
            curr_texts.append(c.text)
            curr_overlap = ov
            curr_conf = conf
        elif (
            turn_merge_gap_ms is not None
            and turn_merge_gap_ms >= 0
            and curr_spk == spk
            and not c.must_split_prev
            and (c.start_ms - curr_end <= turn_merge_gap_ms)
        ):
            curr_texts.append(c.text)
            curr_end = max(curr_end, c.end_ms)
            curr_overlap = curr_overlap or ov
            if conf == AlignmentConfidence.LOW:
                curr_conf = AlignmentConfidence.LOW
            elif conf == AlignmentConfidence.MEDIUM and curr_conf == AlignmentConfidence.HIGH:
                curr_conf = AlignmentConfidence.MEDIUM
        else:
            _flush_turn()
            curr_spk = spk
            curr_start = c.start_ms
            curr_end = c.end_ms
            curr_texts.append(c.text)
            curr_overlap = ov
            curr_conf = conf

    _flush_turn()
    return tuple(turns)


def align_clauses_with_diarization(
    clauses: Sequence[Clause],
    diarized_segments: Sequence[SpeakerSegment],
    *,
    turn_merge_gap_ms: int | None = None,
    default_speaker: int = 1,
    clause_speaker_scorer: ClauseSpeakerScorer | None = None,
    noisy_intervals_ms: Sequence[tuple[int, int]] | None = None,
    channel_flip_timestamps_ms: Sequence[int] | None = None,
    pair_change_scorer: PairChangeScorer | None = None,
    raw_nemotron_segments: Sequence[SpeakerSegment] | None = None,
    span_embedding_extractor: SpanEmbeddingExtractor | None = None,
    span_pitch_extractor: SpanPitchExtractor | None = None,
    acoustic_uncertain_threshold: float = 0.08,
    acoustic_override_threshold: float = 0.12,
    acoustic_min_clause_ms: int = 600,
    max_proximity_ms: int = 2000,
    source: str = "firered_hybrid",
) -> tuple[Turn, ...]:
    """Project clauses onto authoritative 3D-Speaker + Nemotron segments and merge turns."""
    if not clauses:
        return ()

    split_clauses = split_clauses_at_speaker_transitions(
        clauses,
        diarized_segments,
        noisy_intervals_ms=noisy_intervals_ms,
        channel_flip_timestamps_ms=channel_flip_timestamps_ms,
        pair_change_scorer=pair_change_scorer,
        raw_nemotron_segments=raw_nemotron_segments,
    )
    return _align_split_clauses_with_diarization(
        split_clauses,
        diarized_segments,
        turn_merge_gap_ms=turn_merge_gap_ms,
        default_speaker=default_speaker,
        clause_speaker_scorer=clause_speaker_scorer,
        noisy_intervals_ms=noisy_intervals_ms,
        raw_nemotron_segments=raw_nemotron_segments,
        span_embedding_extractor=span_embedding_extractor,
        span_pitch_extractor=span_pitch_extractor,
        acoustic_uncertain_threshold=acoustic_uncertain_threshold,
        acoustic_override_threshold=acoustic_override_threshold,
        acoustic_min_clause_ms=acoustic_min_clause_ms,
        max_proximity_ms=max_proximity_ms,
        source=source,
    )


def _build_scd_report_from_split_clauses(
    split_clauses: Sequence[Clause],
    *,
    raw_nemotron_segments: Sequence[SpeakerSegment] | None = None,
    noisy_intervals_ms: Sequence[tuple[int, int]] | None = None,
    turn_merge_gap_ms: int | None = None,
) -> dict[str, object]:
    """Format pure Adjacent Speaker-Change Detection (SCD-only) report from split clauses."""
    from .exporters import format_timestamp

    noisy_ivs = _normalize_noisy_intervals(noisy_intervals_ms)
    raw_segs = tuple(raw_nemotron_segments or ())

    clause_items: list[dict[str, object]] = []
    scd_turns: list[dict[str, object]] = []
    alt_idx = 0
    switch_count = 0

    for i, c in enumerate(split_clauses):
        dom_raw = _dominant_segment_id(c.start_ms, c.end_ms, raw_segs) if raw_segs else None
        is_noisy = _intervals_overlap(c.start_ms, c.end_ms, noisy_ivs) if noisy_ivs else False
        if i == 0:
            decision = "START"
            reason = f"init(raw_ch={dom_raw})" if dom_raw is not None else "init"
        elif c.must_split_prev:
            decision = "SWITCH"
            reason = c.scd_reason or "must_split"
            switch_count += 1
            alt_idx = 1 - alt_idx
        else:
            decision = "SAME"
            reason = c.scd_reason or (
                f"same_raw_nem_ch:{dom_raw}" if dom_raw is not None else "continuity"
            )

        label = "A" if alt_idx == 0 else "B"
        clause_items.append(
            {
                "index": i + 1,
                "start_ms": c.start_ms,
                "end_ms": c.end_ms,
                "timestamp": format_timestamp(c.start_ms),
                "decision": decision,
                "reason": reason,
                "alternating_label": label,
                "dominant_raw_nemotron_channel": dom_raw,
                "is_noisy": is_noisy,
                "text": c.text,
            }
        )

        if (
            scd_turns
            and decision == "SAME"
            and turn_merge_gap_ms is not None
            and turn_merge_gap_ms >= 0
            and (c.start_ms - int(scd_turns[-1]["end_ms"])) <= turn_merge_gap_ms
        ):
            scd_turns[-1]["end_ms"] = max(int(scd_turns[-1]["end_ms"]), c.end_ms)
            scd_turns[-1]["text"] = str(scd_turns[-1]["text"]) + c.text
            scd_turns[-1]["clause_count"] = int(scd_turns[-1]["clause_count"]) + 1
            if is_noisy:
                scd_turns[-1]["is_noisy"] = True
        else:
            scd_turns.append(
                {
                    "turn_index": len(scd_turns) + 1,
                    "start_ms": c.start_ms,
                    "end_ms": c.end_ms,
                    "timestamp": format_timestamp(c.start_ms),
                    "boundary_type": decision,
                    "reason": reason,
                    "alternating_label": label,
                    "dominant_raw_nemotron_channel": dom_raw,
                    "is_noisy": is_noisy,
                    "clause_count": 1,
                    "text": c.text,
                }
            )

    lines: list[str] = [
        f"# 纯相邻换人检测结果 (SCD-Only) — 共 {len(split_clauses)} 个子句, 检出 {switch_count} 次换人, 合并为 {len(scd_turns)} 个话轮",
        "# 说明：此文件不依赖全局说话人聚类 ID，仅展示相邻子句是否触发换人（SWITCH vs SAME），用交替标签 A/B 标识相邻换人边界。",
        "",
        "=== 一、按换人边界切分的话轮 (Turns) ===",
    ]
    for t in scd_turns:
        noisy_tag = " [嘈杂]" if t["is_noisy"] else ""
        ch_tag = (
            f" raw_ch={t['dominant_raw_nemotron_channel']}"
            if t["dominant_raw_nemotron_channel"] is not None
            else ""
        )
        lines.append(
            f"[{t['timestamp']}] [{t['boundary_type']} | {t['reason']}{ch_tag}{noisy_tag}] 轮次{t['alternating_label']}：{t['text']}"
        )

    lines.append("")
    lines.append("=== 二、逐子句 (Clause) 相邻换人检测明细 ===")
    for item in clause_items:
        noisy_tag = " [嘈杂]" if item["is_noisy"] else ""
        ch_tag = (
            f" raw_ch={item['dominant_raw_nemotron_channel']}"
            if item["dominant_raw_nemotron_channel"] is not None
            else ""
        )
        lines.append(
            f"[{item['timestamp']}] #{item['index']:03d} ({item['start_ms']}-{item['end_ms']}ms) [{item['decision']:6s} | {item['reason']}{ch_tag}{noisy_tag}] -> {item['text']}"
        )

    return {
        "clause_count": len(split_clauses),
        "switch_count": switch_count,
        "turn_count": len(scd_turns),
        "turns": scd_turns,
        "clauses": clause_items,
        "formatted_txt": "\n".join(lines) + "\n",
    }


def build_scd_report(
    asr_input: AsrResult | Sequence[Clause],
    diarized_segments: Sequence[SpeakerSegment],
    *,
    raw_nemotron_segments: Sequence[SpeakerSegment] | None = None,
    noisy_intervals_ms: Sequence[tuple[int, int]] | None = None,
    channel_flip_timestamps_ms: Sequence[int] | None = None,
    pair_change_scorer: PairChangeScorer | None = None,
    turn_merge_gap_ms: int | None = None,
) -> dict[str, object]:
    """Build pure Adjacent Speaker-Change Detection (SCD-only) report without global speaker ID assignment."""
    base_clauses = (
        clauses_from_asr_result(asr_input)
        if isinstance(asr_input, AsrResult)
        else list(asr_input)
    )
    split_clauses = split_clauses_at_speaker_transitions(
        base_clauses,
        diarized_segments,
        noisy_intervals_ms=noisy_intervals_ms,
        channel_flip_timestamps_ms=channel_flip_timestamps_ms,
        pair_change_scorer=pair_change_scorer,
        raw_nemotron_segments=raw_nemotron_segments,
    )
    return _build_scd_report_from_split_clauses(
        split_clauses,
        raw_nemotron_segments=raw_nemotron_segments,
        noisy_intervals_ms=noisy_intervals_ms,
        turn_merge_gap_ms=turn_merge_gap_ms,
    )


def align_asr_with_hybrid_diarization(
    asr_result: AsrResult,
    diarized_segments: Sequence[SpeakerSegment],
    *,
    raw_nemotron_segments: Sequence[SpeakerSegment] | None = None,
    noisy_intervals_ms: Sequence[tuple[int, int]] | None = None,
    channel_flip_timestamps_ms: Sequence[int] | None = None,
    clause_speaker_scorer: ClauseSpeakerScorer | None = None,
    pair_change_scorer: PairChangeScorer | None = None,
    span_embedding_extractor: SpanEmbeddingExtractor | None = None,
    span_pitch_extractor: SpanPitchExtractor | None = None,
    turn_merge_gap_ms: int | None = None,
    language: str = "zh",
) -> HybridAlignmentResult:
    """Align a FireRed ``AsrResult`` using hybrid SCD + constrained Tracklet+F0 diarization."""
    started = perf_counter()
    base_clauses = clauses_from_asr_result(asr_result)
    split_clauses = split_clauses_at_speaker_transitions(
        base_clauses,
        diarized_segments,
        noisy_intervals_ms=noisy_intervals_ms,
        channel_flip_timestamps_ms=channel_flip_timestamps_ms,
        pair_change_scorer=pair_change_scorer,
        raw_nemotron_segments=raw_nemotron_segments,
    )
    scd_report = _build_scd_report_from_split_clauses(
        split_clauses,
        raw_nemotron_segments=raw_nemotron_segments,
        noisy_intervals_ms=noisy_intervals_ms,
        turn_merge_gap_ms=turn_merge_gap_ms,
    )
    turns = _align_split_clauses_with_diarization(
        [replace(c) for c in split_clauses],
        diarized_segments,
        turn_merge_gap_ms=turn_merge_gap_ms,
        clause_speaker_scorer=clause_speaker_scorer,
        noisy_intervals_ms=noisy_intervals_ms,
        raw_nemotron_segments=raw_nemotron_segments,
        span_embedding_extractor=span_embedding_extractor,
        span_pitch_extractor=span_pitch_extractor,
        source="firered_hybrid",
    )
    speaker_count = len({t.speaker_id for t in turns}) if turns else 1
    transcript = Transcript(
        language=language,
        speaker_count=speaker_count,
        turns=turns,
        warnings=(),
    )
    return HybridAlignmentResult(
        transcript=transcript,
        scd_report=scd_report,
        duration_seconds=perf_counter() - started,
        clause_count=int(scd_report["clause_count"]),
        switch_count=int(scd_report["switch_count"]),
    )
