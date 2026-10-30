"""Milestone 2 Empirical Challenge Test Suite.

Adversarial testing for:
1. Turn 28~38 (245s~298s) Turn Alternation Emulation with Nemotron Ch 6 (Li Yifeng)
2. Asymmetric Host Barrier Stress (marginal crosstalk < 0.70 rejection, participant protection)
3. Single-Speaker & Multi-Speaker Historical Benchmark Regression Invariance (wenzhou, 对话录音, 刘洋洋)
"""

import json
from pathlib import Path
import unittest
import numpy as np

from funasr_transcriber.clause_reassembler import (
    compute_bipartite_speaker_mapping,
    reassemble_transcript_with_nemotron,
)
from funasr_transcriber.schemas import (
    AlignmentConfidence,
    SpeakerSegment,
    TimedToken,
    Transcript,
    Turn,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class TestMilestone2EmpiricalChallenge(unittest.TestCase):
    """Empirical challenge tests for Milestone 2 clause reassembly & turn alternation."""

    def test_245s_298s_turn_alternation_full_meeting(self):
        """Verify Li Yifeng is spawned as Speaker 4 and turns strictly alternate with Host (Speaker 1)."""
        t_path = PROJECT_ROOT / "outputs/runtime/results/08-18_宏脉系统高级应用与AI赋能实战解析_stage1_auto/transcript.json"
        nem_path = PROJECT_ROOT / "outputs/runtime/08-18_nemotron_segments_70min.json"
        if not nem_path.exists():
            nem_path = Path("/tmp/nemotron_segments_70min.json")
        if not t_path.exists() or not nem_path.exists():
            self.skipTest("Required test fixtures not present on ai_server")

        with open(t_path, encoding="utf-8") as f:
            t_dict = json.load(f)
        with open(nem_path, encoding="utf-8") as f:
            nem_raw = json.load(f)

        turns = [
            Turn(
                index=t["index"],
                speaker_id=t["speaker"],
                start_ms=t["start_ms"],
                end_ms=t["end_ms"],
                text=t["text"],
                source=t.get("source", "primary_asr"),
                confidence=AlignmentConfidence(t.get("alignment_confidence", "high")),
                overlap=t.get("overlap", False),
            )
            for t in t_dict["turns"]
        ]
        transcript = Transcript(
            language=t_dict.get("language", "zh"),
            speaker_count=t_dict.get("speaker_count", 3),
            turns=tuple(turns),
            warnings=(),
        )
        nem_segs = [
            SpeakerSegment(
                speaker_id=s["speaker_id"],
                start_ms=s["start_ms"],
                end_ms=s["end_ms"],
            )
            for s in nem_raw
        ]

        res = reassemble_transcript_with_nemotron(transcript, nem_segs)

        # 1. Li Yifeng Channel 6 must spawn as candidate speaker (Speaker 4)
        self.assertEqual(res.speaker_mapping.get(6), 4)

        # 2. Authoritative speaker count must reflect new spawned speaker (3 -> 4)
        self.assertEqual(res.transcript.speaker_count, 4)

        # 3. In key dialogue slice 240s ~ 305s, turns must strictly alternate between Spk 1 and Spk 4
        slice_turns = [
            t for t in res.transcript.turns
            if 235000 <= t.start_ms <= 305000 or 235000 <= t.end_ms <= 305000
        ]
        self.assertGreaterEqual(len(slice_turns), 8, "Must produce at least 8 alternating turn segments")

        spk_sequence = [t.speaker_id for t in slice_turns]
        # Verify strict alternation: no two consecutive turns have the same speaker
        for i in range(len(spk_sequence) - 1):
            self.assertNotEqual(
                spk_sequence[i],
                spk_sequence[i + 1],
                f"Consecutive turns {i} and {i+1} have the same speaker: {spk_sequence}",
            )

        # Check expected alternating pattern
        self.assertEqual(spk_sequence, [1, 4, 1, 4, 1, 4, 1, 4, 1])

        # 4. Text integrity must be 100% identical
        orig_text = "".join(t.text for t in transcript.turns)
        new_text = "".join(t.text for t in res.transcript.turns)
        self.assertEqual(orig_text, new_text)

    def test_245s_298s_isolated_slice_with_token_anchoring(self):
        """Verify token timestamp boundary anchoring avoids drift on isolated key slice."""
        t_path = PROJECT_ROOT / "outputs/runtime/results/08-18_宏脉系统高级应用与AI赋能实战解析_stage1_auto/transcript.json"
        diag_path = PROJECT_ROOT / "outputs/runtime/results/08-18_宏脉系统高级应用与AI赋能实战解析_stage1_auto/diagnostics.json"
        nem_path = PROJECT_ROOT / "outputs/runtime/08-18_nemotron_segments_70min.json"
        if not nem_path.exists():
            nem_path = Path("/tmp/nemotron_segments_70min.json")
        if not t_path.exists() or not diag_path.exists() or not nem_path.exists():
            self.skipTest("Required test fixtures not present on ai_server")

        with open(t_path, encoding="utf-8") as f:
            t_dict = json.load(f)
        with open(diag_path, encoding="utf-8") as f:
            diag = json.load(f)
        with open(nem_path, encoding="utf-8") as f:
            nem_raw = json.load(f)

        # Build isolated slice transcript with baseline Speaker 1 only
        slice_turns = [
            Turn(
                index=t["index"],
                speaker_id=1,
                start_ms=t["start_ms"],
                end_ms=t["end_ms"],
                text=t["text"],
                source=t.get("source", "primary_asr"),
                confidence=AlignmentConfidence.HIGH,
                overlap=False,
            )
            for t in t_dict["turns"]
            if 28 <= t["index"] <= 33
        ]
        slice_transcript = Transcript(
            language="zh",
            speaker_count=1,
            turns=tuple(slice_turns),
            warnings=(),
        )

        slice_nem = [
            SpeakerSegment(
                speaker_id=s["speaker_id"],
                start_ms=s["start_ms"],
                end_ms=s["end_ms"],
            )
            for s in nem_raw
            if 235000 <= s["start_ms"] <= 305000 or 235000 <= s["end_ms"] <= 305000
        ]

        tokens = []
        for s in diag.get("asr", {}).get("sentences", []):
            sms = s["start_ms"]
            ems = s["end_ms"]
            if 235000 <= sms <= 305000:
                txt = s["text"]
                dur = max(1, ems - sms)
                n = max(1, len(txt))
                c_len = max(1, dur // n)
                for i, ch in enumerate(txt):
                    tokens.append(TimedToken(ch, sms + i * c_len, min(ems, sms + (i + 1) * c_len)))

        res = reassemble_transcript_with_nemotron(slice_transcript, slice_nem, tokens=tokens)

        # Speaker count updated 1 -> 2
        self.assertEqual(res.transcript.speaker_count, 2)

        # Resulting turns strictly alternate
        spk_seq = [t.speaker_id for t in res.transcript.turns]
        for i in range(len(spk_seq) - 1):
            self.assertNotEqual(spk_seq[i], spk_seq[i + 1])

        # Text integrity preserved
        self.assertEqual(
            "".join(t.text for t in slice_transcript.turns),
            "".join(t.text for t in res.transcript.turns),
        )

    def test_spawning_disabled_legacy_regression_parity(self):
        """Verify disabling dynamic spawning collapses Channel 6 back into Speaker 1."""
        t_path = PROJECT_ROOT / "outputs/runtime/results/08-18_宏脉系统高级应用与AI赋能实战解析_stage1_auto/transcript.json"
        nem_path = PROJECT_ROOT / "outputs/runtime/08-18_nemotron_segments_70min.json"
        if not nem_path.exists():
            nem_path = Path("/tmp/nemotron_segments_70min.json")
        if not t_path.exists() or not nem_path.exists():
            self.skipTest("Required test fixtures not present on ai_server")

        with open(t_path, encoding="utf-8") as f:
            t_dict = json.load(f)
        with open(nem_path, encoding="utf-8") as f:
            nem_raw = json.load(f)

        turns = [
            Turn(
                index=t["index"],
                speaker_id=t["speaker"],
                start_ms=t["start_ms"],
                end_ms=t["end_ms"],
                text=t["text"],
                source="primary_asr",
                confidence=AlignmentConfidence.HIGH,
                overlap=False,
            )
            for t in t_dict["turns"]
        ]
        transcript = Transcript("zh", 3, tuple(turns), ())
        nem_segs = [SpeakerSegment(s["speaker_id"], s["start_ms"], s["end_ms"]) for s in nem_raw]

        res = reassemble_transcript_with_nemotron(transcript, nem_segs, enable_dynamic_spawning=False)
        self.assertEqual(res.speaker_mapping.get(6), 1, "Channel 6 must collapse into Host (Speaker 1)")
        self.assertEqual(res.transcript.speaker_count, 3, "Speaker count must not inflate beyond 3")

    def test_asymmetric_host_barrier_marginal_crosstalk_blocked(self):
        """Verify marginal host crosstalk (< 0.70) does not reassign participant clauses."""
        t1 = Turn(1, 1, 0, 10000, "主讲人陈述开场白，介绍本次会议核心议题。", "primary_asr", AlignmentConfidence.HIGH, False)
        t2 = Turn(2, 2, 10000, 14000, "参会人发言，详细描述。", "primary_asr", AlignmentConfidence.HIGH, False)
        trans = Transcript("zh", 2, (t1, t2), ())

        # Stress test multiple marginal crosstalk ratios: 0.50, 0.65, 0.699
        for host_dur_ms in [1000, 1300, 1390]:
            nem_segs = [
                SpeakerSegment(1, 0, 10000),
                SpeakerSegment(1, 10000, 10000 + host_dur_ms),
                SpeakerSegment(2, 12000, 14000),
            ]
            res = reassemble_transcript_with_nemotron(trans, nem_segs, min_interruption_ratio=0.50)
            self.assertEqual(len(res.interruption_events), 0, f"Host bleed {host_dur_ms}ms should be blocked")
            t2_spks = [t.speaker_id for t in res.transcript.turns if t.start_ms >= 10000]
            self.assertEqual(t2_spks, [2], "Participant turn must remain Speaker 2")

    def test_asymmetric_host_barrier_active_participant_overlap_blocked(self):
        """Verify high host overlap (>= 0.70) is blocked if participant has active speech (curr_spk_ov > 0)."""
        t1 = Turn(1, 1, 0, 10000, "主讲人陈述开场白，介绍本次会议核心议题。", "primary_asr", AlignmentConfidence.HIGH, False)
        t2 = Turn(2, 2, 10000, 14000, "参会人发言，详细描述。", "primary_asr", AlignmentConfidence.HIGH, False)
        trans = Transcript("zh", 2, (t1, t2), ())

        nem_segs = [
            SpeakerSegment(1, 0, 10000),
            SpeakerSegment(1, 10000, 11800),  # Host overlaps 1800ms
            SpeakerSegment(2, 11500, 11800),  # Participant still active for 300ms (curr_spk_ov > 0)
            SpeakerSegment(2, 12500, 14000),
        ]
        res = reassemble_transcript_with_nemotron(trans, nem_segs, min_interruption_ratio=0.50)
        self.assertEqual(len(res.interruption_events), 0, "Host takeover must be blocked by active participant speech")
        t2_spks = [t.speaker_id for t in res.transcript.turns if t.start_ms >= 10000]
        self.assertEqual(t2_spks, [2])

    def test_asymmetric_host_barrier_genuine_host_takeover_accepted(self):
        """Verify genuine host speech (ratio >= 0.70 and curr_spk_ov == 0) is correctly attributed."""
        t1 = Turn(1, 1, 0, 10000, "主讲人陈述开场白，介绍本次会议核心议题。", "primary_asr", AlignmentConfidence.HIGH, False)
        t2 = Turn(2, 2, 10000, 14000, "参会人发言，详细描述。", "primary_asr", AlignmentConfidence.HIGH, False)
        trans = Transcript("zh", 2, (t1, t2), ())

        # Clause 1 duration is ~2182ms. Host overlaps 1900ms (ratio ~0.87 > 0.70), Spk 2 starts at 12500ms (curr_spk_ov == 0)
        nem_segs = [
            SpeakerSegment(1, 0, 10000),
            SpeakerSegment(1, 10000, 11900),
            SpeakerSegment(2, 12500, 14000),
        ]
        res = reassemble_transcript_with_nemotron(trans, nem_segs, min_interruption_ratio=0.50)
        self.assertEqual(len(res.interruption_events), 1)
        event = res.interruption_events[0]
        self.assertEqual(event.original_speaker, 2)
        self.assertEqual(event.assigned_speaker, 1)

    def test_asymmetric_host_barrier_reverse_direction_threshold(self):
        """Verify participant interrupting host requires standard threshold (0.50) without 0.70 host barrier."""
        t1 = Turn(1, 1, 0, 10000, "这是主讲人很长的一段开场白，包含多个从句的阐述。", "primary_asr", AlignmentConfidence.HIGH, False)
        t2 = Turn(2, 2, 10000, 14000, "参会人发言，详细描述。", "primary_asr", AlignmentConfidence.HIGH, False)
        trans = Transcript("zh", 2, (t1, t2), ())

        # Clause 1 of t1 is ~5833ms. Participant (Spk 2) overlaps 3100ms (53.1% > 50%)
        nem_segs = [
            SpeakerSegment(2, 0, 3100),
            SpeakerSegment(1, 5833, 10000),
            SpeakerSegment(2, 10000, 14000),
        ]
        res = reassemble_transcript_with_nemotron(trans, nem_segs, min_interruption_ratio=0.50)
        self.assertEqual(len(res.interruption_events), 1)
        event = res.interruption_events[0]
        self.assertEqual(event.original_speaker, 1)
        self.assertEqual(event.assigned_speaker, 2)

    def test_single_speaker_wenzhou_regression_invariance(self):
        """Verify 1-speaker benchmark preserves speaker_count=1 and does not fragment monologue."""
        w_path = PROJECT_ROOT / "outputs/runtime/wenzhou_local_45s/transcript.json"
        if not w_path.exists():
            self.skipTest("wenzhou transcript not found")

        with open(w_path, encoding="utf-8") as f:
            d = json.load(f)

        turns = [
            Turn(
                index=t["index"],
                speaker_id=t["speaker"],
                start_ms=t["start_ms"],
                end_ms=t["end_ms"],
                text=t["text"],
                source="primary_asr",
                confidence=AlignmentConfidence.HIGH,
                overlap=False,
            )
            for t in d["turns"]
        ]
        trans = Transcript("zh", 1, tuple(turns), ())

        # Injected with noise burst channels (<15s) and concurrent crosstalk
        nem_segs = [
            SpeakerSegment(1, 3290, 44935),
            SpeakerSegment(2, 10000, 15000),  # 5s noise burst
            SpeakerSegment(3, 20000, 32000),  # 12s burst concurrent with Ch 1
        ]

        res = reassemble_transcript_with_nemotron(trans, nem_segs)
        self.assertEqual(res.transcript.speaker_count, 1, "wenzhou must remain strictly 1 speaker")
        self.assertEqual({t.speaker_id for t in res.transcript.turns}, {1})

    def test_two_speaker_dialogue1_regression_invariance(self):
        """Verify 2-speaker benchmark absorbs spurious Ch 3 and maintains speaker_count=2."""
        d_path = PROJECT_ROOT / "outputs/runtime/results/对话录音-1_1_current/transcript.json"
        nem_path = PROJECT_ROOT / "outputs/runtime/results/对话录音-1_1_pure_nemotron3/transcript.json"
        if not d_path.exists() or not nem_path.exists():
            self.skipTest("对话录音-1_1 fixtures not found")

        with open(d_path, encoding="utf-8") as f:
            d = json.load(f)
        with open(nem_path, encoding="utf-8") as f:
            d_nem = json.load(f)

        turns = [
            Turn(
                index=t["index"],
                speaker_id=t["speaker"],
                start_ms=t["start_ms"],
                end_ms=t["end_ms"],
                text=t["text"],
                source="primary_asr",
                confidence=AlignmentConfidence.HIGH,
                overlap=False,
            )
            for t in d["turns"]
        ]
        trans = Transcript("zh", d.get("speaker_count", 2), tuple(turns), ())
        nem_segs = [
            SpeakerSegment(t["speaker"], t["start_ms"], t["end_ms"])
            for t in d_nem["turns"]
        ]

        res = reassemble_transcript_with_nemotron(trans, nem_segs)
        self.assertEqual(res.transcript.speaker_count, 2, "对话录音 must remain strictly 2 speakers")
        self.assertEqual({t.speaker_id for t in res.transcript.turns}, {1, 2})

    def test_three_speaker_liuyangyang_regression_invariance(self):
        """Verify 3-speaker benchmark maintains Hungarian mapping {1:1, 2:2, 3:3} and speaker_count=3."""
        t_path = PROJECT_ROOT / "outputs/runtime/results/刘洋洋_transcript/transcript.json"
        nem_path = PROJECT_ROOT / "outputs/runtime/results/刘洋洋_nemotron_llm/transcript.json"
        if not t_path.exists() or not nem_path.exists():
            self.skipTest("刘洋洋 fixtures not found")

        with open(t_path, encoding="utf-8") as f:
            d = json.load(f)
        with open(nem_path, encoding="utf-8") as f:
            d_nem = json.load(f)

        turns = [
            Turn(
                index=t["index"],
                speaker_id=t["speaker"],
                start_ms=t["start_ms"],
                end_ms=t["end_ms"],
                text=t["text"],
                source="primary_asr",
                confidence=AlignmentConfidence.HIGH,
                overlap=False,
            )
            for t in d["turns"]
        ]
        trans = Transcript("zh", d.get("speaker_count", 3), tuple(turns), ())
        nem_segs = [
            SpeakerSegment(t["speaker"], t["start_ms"], t["end_ms"])
            for t in d_nem["turns"]
        ]

        res = reassemble_transcript_with_nemotron(trans, nem_segs)
        self.assertEqual(res.speaker_mapping, {1: 1, 2: 2, 3: 3})
        self.assertEqual(res.transcript.speaker_count, 3, "刘洋洋 must remain strictly 3 speakers")
        self.assertEqual({t.speaker_id for t in res.transcript.turns}, {1, 2, 3})


if __name__ == "__main__":
    unittest.main()
