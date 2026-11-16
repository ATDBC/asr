"""Evaluation tool uniting Qwen-Audio ASR with 3D-Speaker + Nemotron diarization.

Supports evaluating with cached Qwen JSON or live DashScope API.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Callable

from funasr_transcriber.audio import normalize_audio
from funasr_transcriber.config import AppConfig, load_config
from funasr_transcriber.exporters import export_transcript, format_timestamp
from funasr_transcriber.nemotron_client import NemotronWorkerClient
from funasr_transcriber.qwen_client import QwenTranscriberClient, parse_qwen_transcription
from funasr_transcriber.qwen_hybrid_aligner import align_qwen_with_diarization, build_scd_report
from funasr_transcriber.schemas import SpeakerSegment
from funasr_transcriber.segment_refiner import refine_segments_with_nemotron
from funasr_transcriber.speaker_diarization import SpeakerDiarizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
LOGGER = logging.getLogger("eval_qwen_hybrid")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Align Qwen-Audio ASR with 3D-Speaker + Nemotron diarization",
    )
    parser.add_argument(
        "--audio",
        "-a",
        type=Path,
        required=True,
        help="Path to input audio file",
    )
    parser.add_argument(
        "--qwen-cache",
        type=Path,
        default=None,
        help="Path to cached Qwen transcription JSON (avoids API calls)",
    )
    parser.add_argument(
        "--refine-cache",
        type=Path,
        default=None,
        help="Path to cached refined transcript.json (avoids running diarization)",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        default=None,
        help="Directory to save aligned transcript.txt and transcript.json",
    )
    parser.add_argument(
        "--config",
        "-c",
        type=Path,
        default=None,
        help="Path to config.toml",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="这是医美/口腔机构的面诊录音",
        help="Optional context prompt passed to DashScope Qwen-Audio parameters.corpus.text (pass empty string to disable)",
    )
    parser.add_argument(
        "--turn-merge-gap-ms",
        type=int,
        default=1000,
        help="Maximum gap to merge same-speaker clauses into turns (default: 1000ms)",
    )
    return parser.parse_args()


def load_segments_from_transcript_json(path: Path) -> list[SpeakerSegment]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    segments = []
    for t in data.get("turns", []):
        spk = t.get("speaker") or t.get("speaker_id") or 1
        s = int(t["start_ms"])
        e = int(t["end_ms"])
        segments.append(SpeakerSegment(int(spk), s, e))
    return segments


def prepare_job_audio(audio_path: Path, cfg: AppConfig) -> tuple[Path, Path]:
    """Normalize input audio to 16kHz mono PCM WAV inside cfg.paths.work_dir/job-<stem>."""
    job_dir = cfg.paths.work_dir.resolve() / f"job-{audio_path.stem}"
    job_dir.mkdir(parents=True, exist_ok=True)
    normalized_wav = (job_dir / "normalized.wav").resolve()
    LOGGER.info("Normalizing %s -> %s", audio_path.name, normalized_wav)
    normalize_audio(
        audio_path,
        normalized_wav,
        max_seconds=cfg.general.max_audio_seconds,
    )
    return job_dir, normalized_wav


def run_live_diarization(
    audio_path: Path,
    cfg: AppConfig,
    diarizer: SpeakerDiarizer,
) -> tuple[
    list[SpeakerSegment],
    list[SpeakerSegment],
    Callable[[int, int], tuple[int, float] | None],
    Callable[[int, int, int, int], float | None],
    Callable[[int, int], Any],
    Callable[[int, int], float | None],
    list[list[int]],
    list[int],
]:
    """Run 3D-Speaker + Nemotron on GPU0, refine segments, and build acoustic scorers."""
    job_dir, normalized_wav = prepare_job_audio(audio_path, cfg)

    LOGGER.info("Running 3D-Speaker diarization on GPU0...")
    base_segments = diarizer.diarize(normalized_wav)
    LOGGER.info("3D-Speaker generated %d segments", len(base_segments))

    LOGGER.info("Running Nemotron-3 diarization on GPU0...")
    with NemotronWorkerClient(
        worker_python=cfg.nemotron.worker_python,
        model_dir=cfg.paths.model_dir,
        timeout_seconds=cfg.nemotron.timeout_seconds,
        stderr_log_path=job_dir / "nemotron-eval.log",
    ) as nem_client:
        nem_segments, nem_metrics = nem_client.diarize_with_resource_metrics(normalized_wav)
    noisy_intervals_ms = list(nem_metrics.get("noisy_intervals_ms") or [])
    channel_flip_timestamps_ms = list(nem_metrics.get("channel_flip_timestamps_ms") or [])
    LOGGER.info(
        "Nemotron generated %d segments (noisy=%d, flips=%d)",
        len(nem_segments),
        len(noisy_intervals_ms),
        len(channel_flip_timestamps_ms),
    )

    LOGGER.info("Building CAMPPlus base-speaker centroid scorer for excess Nemotron channels...")
    channel_embedding_scorer = diarizer.make_channel_embedding_scorer(
        normalized_wav,
        base_segments,
    )

    LOGGER.info("Refining base segments with raw Nemotron channels...")
    refined_segs, stats = refine_segments_with_nemotron(
        base_segments,
        nem_segments,
        channel_embedding_scorer=channel_embedding_scorer,
    )
    LOGGER.info("Refined segments: %d (%s)", len(refined_segs), stats)

    LOGGER.info("Building CAMPPlus clause-level and adjacent-pair scorers...")
    clause_speaker_scorer = diarizer.make_clause_speaker_scorer(
        normalized_wav,
        refined_segs,
    )
    pair_change_scorer = diarizer.make_pair_change_scorer(normalized_wav)
    span_embedding_extractor = diarizer.make_span_embedding_extractor(normalized_wav)
    span_pitch_extractor = diarizer.make_span_pitch_extractor(normalized_wav)
    return (
        list(refined_segs),
        list(nem_segments),
        clause_speaker_scorer,
        pair_change_scorer,
        span_embedding_extractor,
        span_pitch_extractor,
        noisy_intervals_ms,
        channel_flip_timestamps_ms,
    )


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    audio_path = args.audio.resolve()
    if not audio_path.is_file():
        LOGGER.error("Audio file not found: %s", audio_path)
        return 1

    out_dir = args.output_dir or Path("outputs/runtime/qwen_hybrid") / audio_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Obtain Qwen transcription result
    if args.qwen_cache and args.qwen_cache.is_file():
        LOGGER.info("Loading cached Qwen ASR from %s", args.qwen_cache)
        with args.qwen_cache.open("r", encoding="utf-8") as f:
            qwen_raw = json.load(f)
        qwen_res = parse_qwen_transcription(qwen_raw)
    else:
        LOGGER.info("Calling DashScope Qwen-Audio API for %s...", audio_path.name)
        client = QwenTranscriberClient(prompt=args.prompt)
        qwen_res = client.transcribe(audio_path)
        raw_path = out_dir / "qwen_raw.json"
        raw_path.write_text(json.dumps(qwen_res.raw_response, ensure_ascii=False, indent=2), encoding="utf-8")
        LOGGER.info("Saved raw Qwen ASR response to %s", raw_path)

    LOGGER.info(
        "Qwen transcription: %d sentences, %d words",
        len(qwen_res.sentences),
        len(qwen_res.words),
    )

    # 2. Obtain authoritative diarization segments & perform hybrid alignment
    if args.refine_cache and args.refine_cache.is_file():
        LOGGER.info("Loading cached refined segments from %s", args.refine_cache)
        diarized_segments = load_segments_from_transcript_json(args.refine_cache)
        LOGGER.info("Using %d authoritative diarization segments", len(diarized_segments))
        LOGGER.info("Aligning Qwen words/clauses with authoritative diarization...")
        transcript = align_qwen_with_diarization(
            qwen_res,
            diarized_segments,
            turn_merge_gap_ms=args.turn_merge_gap_ms,
        )
    else:
        with SpeakerDiarizer(cfg) as diarizer:
            (
                diarized_segments,
                raw_nemotron_segments,
                clause_speaker_scorer,
                pair_change_scorer,
                span_embedding_extractor,
                span_pitch_extractor,
                noisy_intervals_ms,
                channel_flip_timestamps_ms,
            ) = run_live_diarization(audio_path, cfg, diarizer)
            LOGGER.info("Using %d authoritative diarization segments", len(diarized_segments))
            LOGGER.info("Building pure Adjacent Speaker-Change Detection (SCD-only) report...")
            scd_report = build_scd_report(
                qwen_res,
                diarized_segments,
                raw_nemotron_segments=raw_nemotron_segments,
                noisy_intervals_ms=noisy_intervals_ms,
                channel_flip_timestamps_ms=channel_flip_timestamps_ms,
                pair_change_scorer=pair_change_scorer,
                turn_merge_gap_ms=args.turn_merge_gap_ms,
            )
            scd_txt_path = out_dir / "scd_only.txt"
            scd_json_path = out_dir / "scd_only.json"
            scd_txt_path.write_text(str(scd_report["formatted_txt"]), encoding="utf-8")
            scd_json_payload = {k: v for k, v in scd_report.items() if k != "formatted_txt"}
            scd_json_path.write_text(
                json.dumps(scd_json_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            LOGGER.info(
                "Saved SCD-only report (%d switches, %d turns) to %s",
                scd_report["switch_count"],
                scd_report["turn_count"],
                scd_txt_path,
            )
            LOGGER.info("Aligning Qwen words/clauses with authoritative diarization...")
            transcript = align_qwen_with_diarization(
                qwen_res,
                diarized_segments,
                turn_merge_gap_ms=args.turn_merge_gap_ms,
                clause_speaker_scorer=clause_speaker_scorer,
                noisy_intervals_ms=noisy_intervals_ms,
                channel_flip_timestamps_ms=channel_flip_timestamps_ms,
                pair_change_scorer=pair_change_scorer,
                raw_nemotron_segments=raw_nemotron_segments,
                span_embedding_extractor=span_embedding_extractor,
                span_pitch_extractor=span_pitch_extractor,
            )

    LOGGER.info(
        "Aligned result: %d turns, %d unique speakers",
        len(transcript.turns),
        transcript.speaker_count,
    )

    # 3. Export results
    txt_path, json_path = export_transcript(transcript, out_dir, overwrite=True)
    LOGGER.info("Exported transcript to:")
    LOGGER.info("  TXT : %s", txt_path)
    LOGGER.info("  JSON: %s", json_path)

    print("\n" + "=" * 70)
    print("=== Aligned Conversational Turns ===")
    print("=" * 70)
    for t in transcript.turns:
        print(f"[{format_timestamp(t.start_ms)}] 说话人{t.speaker_id}：{t.text}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
