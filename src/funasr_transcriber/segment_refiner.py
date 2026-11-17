"""Pre-ASR acoustic segment refinement using concurrent Nemotron-3 multi-label diarization."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .schemas import SpeakerSegment

ChannelEmbeddingScorer = Callable[
    [int, Sequence[tuple[int, int]]],
    dict[int, float] | None,
]


def _merge_intervals(intervals: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or contiguous intervals (start_ms, end_ms)."""
    valid = [(s, e) for s, e in intervals if e > s]
    if not valid:
        return []
    sorted_ivs = sorted(valid, key=lambda x: (x[0], x[1]))
    merged = [sorted_ivs[0]]
    for s, e in sorted_ivs[1:]:
        last_s, last_e = merged[-1]
        if s <= last_e:
            merged[-1] = (last_s, max(last_e, e))
        else:
            merged.append((s, e))
    return merged


def _subtract_intervals(
    intervals: Sequence[tuple[int, int]],
    exclude: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Return sorted disjoint sub-intervals of `intervals` not covered by `exclude`."""
    if not intervals:
        return []
    if not exclude:
        return [(s, e) for s, e in intervals if e > s]
    result: list[tuple[int, int]] = []
    j = 0
    n_ex = len(exclude)
    for s, e in intervals:
        cur = s
        while j < n_ex and exclude[j][1] <= cur:
            j += 1
        k = j
        while k < n_ex and exclude[k][0] < e:
            ex_s, ex_e = exclude[k]
            if ex_s > cur:
                result.append((cur, ex_s))
            cur = max(cur, ex_e)
            if cur >= e:
                break
            k += 1
        if cur < e:
            result.append((cur, e))
    return result


def _compute_channel_profiles(
    nemotron_segments: Sequence[SpeakerSegment],
) -> dict[int, dict[str, Any]]:
    """Compute per-channel intervals, solo intervals, total duration, and solo ratio."""
    channels = sorted({s.speaker_id for s in nemotron_segments})
    channel_intervals: dict[int, list[tuple[int, int]]] = {}
    for c in channels:
        channel_intervals[c] = _merge_intervals(
            [(s.start_ms, s.end_ms) for s in nemotron_segments if s.speaker_id == c]
        )

    profiles: dict[int, dict[str, Any]] = {}
    for c in channels:
        c_ivs = channel_intervals[c]
        tot_ms = sum(e - s for s, e in c_ivs)

        other_raw: list[tuple[int, int]] = []
        for other_c, ivs in channel_intervals.items():
            if other_c != c:
                other_raw.extend(ivs)
        other_merged = _merge_intervals(other_raw)
        solo_intervals = _subtract_intervals(c_ivs, other_merged)
        solo_ms = sum(e - s for s, e in solo_intervals)
        solo_ratio = solo_ms / tot_ms if tot_ms > 0 else 0.0

        profiles[c] = {
            "intervals": c_ivs,
            "solo_intervals": solo_intervals,
            "total_ms": tot_ms,
            "solo_ms": solo_ms,
            "solo_ratio": solo_ratio,
        }
    return profiles


def _match_channel_by_embedding(
    channel_id: int,
    solo_intervals: Sequence[tuple[int, int]],
    base_spks_set: set[int],
    channel_embedding_scorer: ChannelEmbeddingScorer,
    min_embedding_score: float,
    min_embedding_margin: float,
) -> int | None:
    """Match an unassigned Nemotron channel to a base speaker using acoustic centroids."""
    if not solo_intervals:
        return None
    raw_scores = channel_embedding_scorer(channel_id, solo_intervals)
    if not raw_scores:
        return None
    ranked = sorted(
        (
            (int(spk), float(sim))
            for spk, sim in raw_scores.items()
            if int(spk) in base_spks_set
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    if len(ranked) < 2:
        return None
    best_spk, best_sim = ranked[0]
    if best_sim < min_embedding_score:
        return None
    if (best_sim - ranked[1][1]) < min_embedding_margin:
        return None
    return best_spk


def align_nemotron_to_base_speakers(
    base_segments: Sequence[SpeakerSegment],
    nemotron_segments: Sequence[SpeakerSegment],
    min_overlap_ms: int = 500,
    min_purity: float = 0.50,
    *,
    enable_dynamic_spawning: bool = True,
    spawn_min_total_ms: int = 15000,
    spawn_min_solo_ratio: float = 0.70,
    spawn_max_concurrent_ratio: float = 0.25,
    channel_embedding_scorer: ChannelEmbeddingScorer | None = None,
    min_embedding_score: float = 0.23,
    min_embedding_margin: float = 0.05,
    return_lineage: bool = False,
) -> tuple[dict[int, int], list[SpeakerSegment]] | tuple[dict[int, int], list[SpeakerSegment], dict[str, Any]]:
    """Map Nemotron-3 speaker channels onto 3D-Speaker authoritative speaker space.

    3D-Speaker provides the baseline speaker clusters.
    Primary Nemotron channels are matched via bipartite overlap (Hungarian matching).
    Unassigned excess Nemotron channels are first checked against optional acoustic
    speaker-centroid embeddings on their non-overlapping solo intervals; otherwise
    they are evaluated for dynamic candidate speaker spawning when meeting duration
    and solo speech thresholds, or fall back to dominant base speaker projection
    only if purity >= min_purity and overlap >= min_overlap_ms.
    """
    base_spks = sorted({s.speaker_id for s in base_segments})
    nem_spks = sorted({s.speaker_id for s in nemotron_segments})
    if not base_spks or not nem_spks:
        if return_lineage:
            return {}, [], {
                "primary_channels": set(),
                "spawned_channels": set(),
                "projected_channels": set(),
                "embedding_matched_channels": set(),
                "mapped_channel_ids": [],
            }
        return {}, []

    cost_matrix = np.zeros((len(base_spks), len(nem_spks)), dtype=float)
    for b in base_segments:
        i = base_spks.index(b.speaker_id)
        for n in nemotron_segments:
            j = nem_spks.index(n.speaker_id)
            ov = max(0, min(b.end_ms, n.end_ms) - max(b.start_ms, n.start_ms))
            cost_matrix[i, j] += ov

    profiles = _compute_channel_profiles(nemotron_segments)
    k = len(base_spks)
    m = len(nem_spks)
    base_spks_set = set(base_spks)
    mapping: dict[int, int] = {}
    assigned_cols: set[int] = set()
    primary_channels: set[int] = set()
    spawned_channels: set[int] = set()
    projected_channels: set[int] = set()
    embedding_matched_channels: set[int] = set()

    if k <= m:
        row_ind, col_ind = linear_sum_assignment(-cost_matrix)
        for r, c in zip(row_ind, col_ind):
            mapping[nem_spks[c]] = base_spks[r]
            assigned_cols.add(c)
            primary_channels.add(nem_spks[c])

        unassigned_cols = [c for c in range(m) if c not in assigned_cols]
        unassigned_cols.sort(
            key=lambda c: profiles.get(nem_spks[c], {}).get("total_ms", 0),
            reverse=True,
        )

        next_spawned_id = (max(base_spks) if base_spks else 0) + 1

        for c in unassigned_cols:
            channel_id = nem_spks[c]
            prof = profiles.get(channel_id, {})

            if len(base_spks) >= 2 and channel_embedding_scorer is not None:
                matched_spk = _match_channel_by_embedding(
                    channel_id,
                    prof.get("solo_intervals", []),
                    base_spks_set,
                    channel_embedding_scorer,
                    min_embedding_score,
                    min_embedding_margin,
                )
                if matched_spk is not None:
                    mapping[channel_id] = matched_spk
                    assigned_cols.add(c)
                    embedding_matched_channels.add(channel_id)
                    continue

            col_ov = cost_matrix[:, c]
            tot_ov = float(np.sum(col_ov))
            tot_ms = prof.get("total_ms", 0)
            solo_ratio = prof.get("solo_ratio", 0.0)

            should_spawn = False
            if (
                enable_dynamic_spawning
                and tot_ms >= spawn_min_total_ms
                and solo_ratio >= spawn_min_solo_ratio
            ):
                concurrent_with_primary_ms = 0
                if tot_ov > 0:
                    best_r = int(np.argmax(col_ov))
                    target_base_spk = base_spks[best_r]
                    matched_col = next(
                        (col for col in assigned_cols if mapping.get(nem_spks[col]) == target_base_spk),
                        None,
                    )
                    if matched_col is not None:
                        primary_channel = nem_spks[matched_col]
                        p_intervals = profiles.get(primary_channel, {}).get("intervals", [])
                        for cs, ce in prof.get("intervals", []):
                            for ps, pe in p_intervals:
                                ov = min(ce, pe) - max(cs, ps)
                                if ov > 0:
                                    concurrent_with_primary_ms += ov

                concurrent_ratio = (
                    concurrent_with_primary_ms / tot_ms if tot_ms > 0 else 0.0
                )
                if concurrent_ratio <= spawn_max_concurrent_ratio:
                    should_spawn = True

            if should_spawn:
                mapping[channel_id] = next_spawned_id
                assigned_cols.add(c)
                spawned_channels.add(channel_id)
                next_spawned_id += 1
            else:
                if tot_ov >= min_overlap_ms:
                    best_r = int(np.argmax(col_ov))
                    purity = float(col_ov[best_r]) / tot_ov if tot_ov > 0 else 0.0
                    if purity >= min_purity:
                        mapping[channel_id] = base_spks[best_r]
                        projected_channels.add(channel_id)
    else:
        row_ind, col_ind = linear_sum_assignment(-cost_matrix)
        for r, c in zip(row_ind, col_ind):
            mapping[nem_spks[c]] = base_spks[r]
            primary_channels.add(nem_spks[c])

    valid_nem = [s for s in nemotron_segments if s.speaker_id in mapping]
    sorted_nem = sorted(valid_nem, key=lambda s: (s.start_ms, s.end_ms))
    mapped_segments = [
        SpeakerSegment(
            speaker_id=mapping[s.speaker_id],
            start_ms=s.start_ms,
            end_ms=s.end_ms,
        )
        for s in sorted_nem
    ]
    mapped_channel_ids = [s.speaker_id for s in sorted_nem]

    if return_lineage:
        lineage = {
            "primary_channels": primary_channels,
            "spawned_channels": spawned_channels,
            "projected_channels": projected_channels,
            "embedding_matched_channels": embedding_matched_channels,
            "mapped_channel_ids": mapped_channel_ids,
        }
        return mapping, mapped_segments, lineage
    return mapping, mapped_segments


def refine_segments_with_nemotron(
    base_segments: Sequence[SpeakerSegment],
    nemotron_segments: Sequence[SpeakerSegment],
    *,
    max_overlap_ratio: float = 0.60,
    min_independent_ms: int = 250,
    enable_dynamic_spawning: bool = True,
    spawn_min_total_ms: int = 15000,
    spawn_min_solo_ratio: float = 0.70,
    spawn_max_concurrent_ratio: float = 0.25,
    enable_coverage_guard: bool = True,
    guard_min_interval_ms: int = 1000,
    min_base_retention_ratio: float = 0.50,
    channel_embedding_scorer: ChannelEmbeddingScorer | None = None,
    min_embedding_score: float = 0.23,
    min_embedding_margin: float = 0.05,
) -> tuple[tuple[SpeakerSegment, ...], dict[str, int]]:
    """Refine 3D-Speaker coarse segments with high-resolution Nemotron multi-label activity.

    If 3D-Speaker missed a turn transition (e.g. attributed全程 to Speaker 1, but
    Nemotron reveals Speaker 2 spoke with substantial non-overlapping speech),
    split the segment into acoustic intervals. If Nemotron also shows heavy
    overlap (> max_overlap_ratio), keep it unbroken to preserve primary sentence context.

    Includes 4-rule speaker interval coverage guard:
    a) Base Non-Host Interval Shield (preserves >= guard_min_interval_ms non-host segments).
    b) Channel Lineage Validation (forbids projected excess channels from overwriting non-host base intervals).
    c) Forward Takeover Suppression (preserves non-host base segment onset against host takeover).
    d) Minimum Retention Floor (ensures >= min_base_retention_ratio retention of non-host base segments).
    """
    if not base_segments or not nemotron_segments:
        return tuple(base_segments), {"splits": 0, "inserted_count": 0}

    _, aligned_nemotron, lineage = align_nemotron_to_base_speakers(
        base_segments,
        nemotron_segments,
        enable_dynamic_spawning=enable_dynamic_spawning,
        spawn_min_total_ms=spawn_min_total_ms,
        spawn_min_solo_ratio=spawn_min_solo_ratio,
        spawn_max_concurrent_ratio=spawn_max_concurrent_ratio,
        channel_embedding_scorer=channel_embedding_scorer,
        min_embedding_score=min_embedding_score,
        min_embedding_margin=min_embedding_margin,
        return_lineage=True,
    )
    if not aligned_nemotron:
        return tuple(base_segments), {"splits": 0, "inserted_count": 0}

    mapped_channel_ids = lineage["mapped_channel_ids"]
    projected_channels = lineage["projected_channels"]

    # Determine host (primary) speaker by total duration in base_segments
    speaker_durations: dict[int, int] = {}
    for seg in base_segments:
        speaker_durations[seg.speaker_id] = (
            speaker_durations.get(seg.speaker_id, 0) + (seg.end_ms - seg.start_ms)
        )
    host_spk = max(speaker_durations, key=speaker_durations.get) if speaker_durations else 1

    refined: list[SpeakerSegment] = []
    splits = 0
    total_inserted = 0

    for s in base_segments:
        s_dur = s.end_ms - s.start_ms
        is_non_host = (s.speaker_id != host_spk)
        is_protected_non_host = (
            enable_coverage_guard
            and is_non_host
            and s_dur >= guard_min_interval_ms
        )

        others = [
            (n, ch) for n, ch in zip(aligned_nemotron, mapped_channel_ids)
            if n.speaker_id != s.speaker_id
            and max(s.start_ms, n.start_ms) < min(s.end_ms, n.end_ms)
        ]
        if not others:
            refined.append(s)
            continue

        raw_inserted = []
        for o, o_ch in others:
            # Rule 1b: Channel Lineage Validation
            # Forbid projected/excess channels mapped to host from overwriting non-host base intervals
            if (
                enable_coverage_guard
                and is_non_host
                and o.speaker_id == host_spk
                and o_ch in projected_channels
            ):
                continue

            o_start = max(s.start_ms, o.start_ms)
            o_end = min(s.end_ms, o.end_ms)
            o_dur = o_end - o_start
            if o_dur < min_independent_ms:
                continue

            s_nem = [
                n for n in aligned_nemotron
                if n.speaker_id == s.speaker_id
                and max(o_start, n.start_ms) < min(o_end, n.end_ms)
            ]
            overlap_ms = sum(
                min(o_end, n.end_ms) - max(o_start, n.start_ms)
                for n in s_nem
            )
            ratio = overlap_ms / o_dur if o_dur > 0 else 0.0
            if ratio <= max_overlap_ratio and (o_dur - overlap_ms) >= min_independent_ms:
                raw_inserted.append((o.speaker_id, o_start, o_end))

        raw_inserted.sort(key=lambda x: (x[1], x[2]))
        inserted: list[tuple[int, int, int]] = []
        last_ins_end = -1
        for ins_spk, ins_start, ins_end in raw_inserted:
            if ins_start < last_ins_end:
                ins_start = last_ins_end
            if ins_end >= ins_start + min_independent_ms:
                inserted.append((ins_spk, ins_start, ins_end))
                last_ins_end = ins_end

        # Rules 1a & 1d: Base Non-Host Interval Shield & Minimum Retention Floor
        if is_protected_non_host and inserted:
            host_absorbed_ms = sum(
                ins_end - ins_start
                for ins_spk, ins_start, ins_end in inserted
                if ins_spk == host_spk
            )
            max_host_absorption = (1.0 - min_base_retention_ratio) * s_dur
            if host_absorbed_ms > max_host_absorption:
                # Reject host insertions that exceed the absorption budget
                inserted = [
                    (spk, start, end)
                    for spk, start, end in inserted
                    if spk != host_spk
                ]

        if not inserted:
            refined.append(s)
            continue

        splits += 1
        total_inserted += len(inserted)
        current_start = s.start_ms
        for i, (ins_spk, ins_start, ins_end) in enumerate(inserted):
            s_nem_before = [
                n for n in aligned_nemotron
                if n.speaker_id == s.speaker_id
                and n.start_ms < ins_start and n.end_ms > current_start
            ]
            if s_nem_before:
                part1_end = max(n.end_ms for n in s_nem_before)
                part1_end = min(part1_end, ins_start)
                if part1_end > current_start + 100:
                    refined.append(SpeakerSegment(s.speaker_id, current_start, part1_end))
                    current_start = part1_end
            else:
                # Rule 1c: Forward Takeover Suppression
                # When s_nem_before is empty and s is a non-host base segment,
                # do not allow ins_start = current_start if ins_spk == host_spk
                if enable_coverage_guard and is_non_host and ins_spk == host_spk:
                    if ins_start > current_start + 100:
                        refined.append(SpeakerSegment(s.speaker_id, current_start, ins_start))
                        current_start = ins_start
                else:
                    ins_start = current_start

            s_nem_after = [
                n for n in aligned_nemotron
                if n.speaker_id == s.speaker_id
                and n.end_ms > ins_end and n.start_ms < s.end_ms
            ]
            next_start = min(
                [n.start_ms for n in s_nem_after],
                default=ins_end,
            )
            if i + 1 < len(inserted):
                next_start = min(next_start, inserted[i+1][1])

            if next_start > ins_end and next_start - ins_end < 300:
                ins_end = next_start

            refined.append(SpeakerSegment(ins_spk, ins_start, ins_end))
            current_start = max(next_start, ins_end)

        if s.end_ms > current_start + 100:
            refined.append(SpeakerSegment(s.speaker_id, current_start, s.end_ms))

    authoritative_channels = (
        set(lineage["primary_channels"])
        | set(lineage["embedding_matched_channels"])
        | set(lineage["spawned_channels"])
    ) - set(projected_channels)
    base_coverage = _merge_intervals([(s.start_ms, s.end_ms) for s in base_segments])
    uncovered_by_spk: dict[int, list[tuple[int, int]]] = {}
    for n, ch in zip(aligned_nemotron, mapped_channel_ids):
        if ch not in authoritative_channels:
            continue
        for u_start, u_end in _subtract_intervals(
            [(n.start_ms, n.end_ms)], base_coverage
        ):
            if u_end > u_start:
                uncovered_by_spk.setdefault(n.speaker_id, []).append((u_start, u_end))

    uncovered_candidates: list[tuple[int, int, int]] = []
    for spk_id, ivs in uncovered_by_spk.items():
        for u_start, u_end in _merge_intervals(ivs):
            if u_end - u_start >= min_independent_ms:
                uncovered_candidates.append((spk_id, u_start, u_end))

    uncovered_candidates.sort(key=lambda item: (item[1], -(item[2] - item[1]), item[0]))
    accepted_uncovered_ivs: list[tuple[int, int]] = []
    for spk_id, u_start, u_end in uncovered_candidates:
        u_dur = u_end - u_start
        solo_parts = _subtract_intervals([(u_start, u_end)], accepted_uncovered_ivs)
        solo_ms = sum(e - s for s, e in solo_parts)
        overlap_ms = u_dur - solo_ms
        ratio = overlap_ms / u_dur if u_dur > 0 else 0.0
        if not accepted_uncovered_ivs or (
            ratio <= max_overlap_ratio and solo_ms >= min_independent_ms
        ):
            refined.append(SpeakerSegment(spk_id, u_start, u_end))
            accepted_uncovered_ivs = _merge_intervals(
                accepted_uncovered_ivs + [(u_start, u_end)]
            )

    refined.sort(key=lambda seg: (seg.start_ms, seg.end_ms))

    cleaned: list[SpeakerSegment] = []
    prev_e = -1
    for seg in refined:
        if seg.end_ms <= prev_e + 100:
            continue
        cur_s = max(seg.start_ms, prev_e)
        cur_e = max(seg.end_ms, cur_s + 100)
        cleaned.append(SpeakerSegment(seg.speaker_id, cur_s, cur_e))
        prev_e = cur_e

    return tuple(cleaned), {"splits": splits, "inserted_count": total_inserted}
