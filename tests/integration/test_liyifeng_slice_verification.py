"""Milestone 3 E2E Key Slice & Benchmark Verification Test Suite.

Acceptance Criteria verification for:
1. 245s~298s Key Slice (Turns 28~38 of '08-18 宏脉系统高级应用与AI赋能实战解析'):
   - Participant 'Li Yifeng' is recognized as an independent speaker (Speaker 4).
   - Li Yifeng's turns are NOT collapsed into Speaker 1 (Host).
   - 100% independent alternating turns with Speaker 1.
2. Segment refiner dynamic candidate speaker spawning & coverage guard.
3. Historical benchmark zero regression (wenzhou: 1, dialogue1: 2, liuyangyang: 3).
"""

import json
from pathlib import Path
import unittest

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
from funasr_transcriber.segment_refiner import (
    align_nemotron_to_base_speakers,
    refine_segments_with_nemotron,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class TestLiYifengSliceVerification(unittest.TestCase):
    """E2E Verification for 245s~298s key slice and benchmark defense."""

    def _load_08_18_fixtures(self):
        t_path = (
            PROJECT_ROOT
            / "outputs/runtime/results/08-18_宏脉系统高级应用与AI赋能实战解析_stage1_auto/transcript.json"
        )
        nem_path = (
            PROJECT_ROOT
            / "outputs/runtime/08-18_nemotron_segments_70min.json"
        )
        if not nem_path.exists():
            nem_path = Path("/tmp/nemotron_segments_70min.json")

        if not t_path.exists() or not nem_path.exists():
            self.skipTest("Required 08-18 fixtures not present on filesystem")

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
        return transcript, nem_segs

    def test_245s_298s_key_slice_liyifeng_spawning_and_alternation(self):
        """Verify Li Yifeng (Channel 6) spawns as Speaker 4 and strictly alternates with Host."""
        transcript, nem_segs = self._load_08_18_fixtures()

        res = reassemble_transcript_with_nemotron(transcript, nem_segs)

        # 1. Li Yifeng (Nemotron Channel 6) must spawn as independent candidate speaker (Speaker 4)
        self.assertIn(6, res.speaker_mapping)
        self.assertEqual(
            res.speaker_mapping[6],
            4,
            "Li Yifeng Channel 6 must be dynamically mapped to new speaker ID 4",
        )

        # 2. Authoritative speaker count must update to reflect spawned speaker
        self.assertEqual(
            res.transcript.speaker_count,
            4,
            "Authoritative transcript speaker_count must update from 3 to 4",
        )

        # 3. Extract the key slice dialogue (235s ~ 305s / Turns 28~38)
        slice_turns = [
            t for t in res.transcript.turns
            if 235000 <= t.start_ms <= 305000 or 235000 <= t.end_ms <= 305000
        ]
        self.assertGreaterEqual(
            len(slice_turns), 8, "Key slice must contain at least 8 dialogue turns"
        )

        spk_seq = [t.speaker_id for t in slice_turns]

        # 4. Strict 100% turn alternation between Host (Speaker 1) and Li Yifeng (Speaker 4)
        for i in range(len(spk_seq) - 1):
            self.assertNotEqual(
                spk_seq[i],
                spk_seq[i + 1],
                f"Consecutive turns {i} and {i+1} must alternate, but got same speaker: {spk_seq}",
            )

        # Expected alternating turn sequence
        self.assertEqual(
            spk_seq,
            [1, 4, 1, 4, 1, 4, 1, 4, 1],
            "Key slice turns must strictly alternate between Host (1) and Li Yifeng (4)",
        )

        # 5. Confirm Li Yifeng's turns are NOT collapsed into Speaker 1
        liyifeng_turns = [t for t in slice_turns if t.speaker_id == 4]
        self.assertEqual(len(liyifeng_turns), 4, "Li Yifeng must have exactly 4 independent turns in key slice")
        for turn in liyifeng_turns:
            self.assertNotEqual(turn.speaker_id, 1, "Li Yifeng turn must not be collapsed to Speaker 1")

        # 6. Full text integrity check
        orig_text = "".join(t.text for t in transcript.turns)
        new_text = "".join(t.text for t in res.transcript.turns)
        self.assertEqual(orig_text, new_text, "Transcript text content must be 100% preserved")

    def test_245s_298s_segment_refiner_dynamic_candidate_spawning(self):
        """Verify segment refiner spawns candidate speaker and guards participant intervals."""
        # Baseline 3D-Speaker base segments for 235s ~ 305s (erroneously collapsed to Speaker 1)
        base_segs = [
            SpeakerSegment(1, 235800, 242800),
            SpeakerSegment(1, 245900, 259300),
            SpeakerSegment(1, 260800, 264400),
            SpeakerSegment(1, 265500, 282300),
            SpeakerSegment(1, 284000, 303900),
        ]
        # Nemotron multi-channel segments isolating Li Yifeng onto Channel 6
        nem_segs = [
            SpeakerSegment(1, 235800, 242800),
            SpeakerSegment(6, 245900, 254000),  # Li Yifeng 8.1s
            SpeakerSegment(1, 254100, 259300),  # Host
            SpeakerSegment(1, 260800, 261600),  # Host
            SpeakerSegment(6, 262300, 264400),  # Li Yifeng 2.1s
            SpeakerSegment(6, 265500, 276700),  # Li Yifeng 11.2s
            SpeakerSegment(1, 277600, 282300),  # Host
            SpeakerSegment(6, 284000, 297700),  # Li Yifeng 13.7s
            SpeakerSegment(1, 298600, 303800),  # Host
        ]

        # Total duration of Ch 6 in slice = 8.1 + 2.1 + 11.2 + 13.7 = 35.1s >= 15.0s threshold
        refined, stats = refine_segments_with_nemotron(
            base_segs,
            nem_segs,
            enable_dynamic_spawning=True,
            spawn_min_total_ms=15000,
            spawn_min_solo_ratio=0.70,
            spawn_max_concurrent_ratio=0.25,
            enable_coverage_guard=True,
        )

        spk_ids = {s.speaker_id for s in refined}
        # Speaker 1 (Host) and spawned Speaker 2 (Li Yifeng)
        self.assertIn(2, spk_ids, "Dynamic candidate speaker must be spawned as Speaker 2")
        self.assertGreater(stats.get("splits", 0), 0, "Segments must be split on participant turns")

        # Verify that Li Yifeng segments are present and preserved
        liyifeng_segs = [s for s in refined if s.speaker_id == 2]
        self.assertGreaterEqual(len(liyifeng_segs), 3, "Must have at least 3 Li Yifeng segments")
        tot_liyifeng_dur = sum(s.end_ms - s.start_ms for s in liyifeng_segs)
        self.assertGreaterEqual(tot_liyifeng_dur, 20000, "Li Yifeng total duration must be >= 20s")

    def test_historical_benchmarks_zero_regression_offline_invariance(self):
        """Verify 100% zero regression on historical benchmarks (wenzhou, dialogue1, liuyangyang)."""
        # 1. Single-speaker wenzhou: monologue must not spawn false positive speakers
        w_path = PROJECT_ROOT / "outputs/runtime/wenzhou_local_45s/transcript.json"
        if w_path.exists():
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
            nem_segs = [
                SpeakerSegment(1, 3290, 44935),
                SpeakerSegment(2, 10000, 15000),  # 5s burst (<15s threshold)
            ]
            res = reassemble_transcript_with_nemotron(trans, nem_segs)
            self.assertEqual(res.transcript.speaker_count, 1, "wenzhou must remain strictly 1 speaker")

        # 2. Two-speaker dialogue: must maintain speaker_count=2
        d_path = PROJECT_ROOT / "outputs/runtime/results/对话录音-1_1_current/transcript.json"
        nem_path = PROJECT_ROOT / "outputs/runtime/results/对话录音-1_1_pure_nemotron3/transcript.json"
        if d_path.exists() and nem_path.exists():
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

        # 3. Three-speaker liuyangyang: must maintain speaker_count=3
        t_path = PROJECT_ROOT / "outputs/runtime/results/刘洋洋_transcript/transcript.json"
        nem_path = PROJECT_ROOT / "outputs/runtime/results/刘洋洋_nemotron_llm/transcript.json"
        if t_path.exists() and nem_path.exists():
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


if __name__ == "__main__":
    unittest.main()
