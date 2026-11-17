"""Deterministic 3D-Speaker diarization extracted from the original service."""

from __future__ import annotations

from dataclasses import asdict
import gc
from pathlib import Path
import sys
from typing import Any, Callable, Sequence

import numpy as np

from .config import AppConfig
from .errors import ModelError, TranscriptionError
from .schemas import SpeakerSegment


def seeded_cluster(
    cluster: Callable[..., Any],
    embeddings: np.ndarray,
    speaker_num: int | None,
    seed: int,
) -> np.ndarray:
    np.random.seed(seed)
    return np.asarray(
        cluster(embeddings, speaker_num=speaker_num),
        dtype="int64",
    )


def compute_adaptive_eigengaps(
    eig_vals: Sequence[float] | np.ndarray,
    min_num_spks: int = 1,
    floor: float = 0.02,
) -> list[float]:
    """Compute relative-scaled eigengaps for scale-invariant speaker count estimation.

    Raw eigenvalue differences grow with spectral scale, biasing naive argmax
    towards higher cluster counts in long recordings. Dividing candidate gaps by
    the preceding eigenvalue scale eliminates this upward drift while preserving
    clear single-speaker detection.
    """
    lambdas = np.asarray(eig_vals, dtype="float64")
    num_candidates = len(lambdas) - 1
    if num_candidates <= 0:
        return [0.0]

    if min_num_spks <= 1:
        raw_k1 = float(lambdas[1] - lambdas[0]) if len(lambdas) > 1 else 0.0
        raw_multi = [
            float(lambdas[idx + 1] - lambdas[idx])
            for idx in range(1, num_candidates)
        ]
        max_raw_multi = max(raw_multi) if raw_multi else 0.0
        is_single_speaker = raw_k1 > max_raw_multi
    else:
        is_single_speaker = False

    scores: list[float] = []
    for i in range(num_candidates):
        k = i + min_num_spks
        if k == 1:
            scores.append(0.0)
        else:
            raw = float(lambdas[i + 1] - lambdas[i])
            denom = max(float(lambdas[i]), floor)
            scores.append(raw / denom)

    if min_num_spks <= 1:
        multi_scores = scores[1:]
        max_multi = max(multi_scores) if multi_scores else 0.0
        if is_single_speaker:
            scores[0] = max_multi + 1.0
        else:
            scores[0] = -1.0

    return scores


# Helper functions for Stage 1 Normalized Laplacian Spectral Clustering
def _normalized_laplacian(M):
    import scipy.sparse
    M_clean = np.asarray(M, dtype="float64").copy()
    np.fill_diagonal(M_clean, 0.0)
    M_clean = np.maximum(M_clean, 0.0)
    d = np.sum(M_clean, axis=1)
    mask = d > 1e-10
    d_inv_sqrt = np.zeros_like(d)
    d_inv_sqrt[mask] = 1.0 / np.sqrt(d[mask])
    D_inv_sqrt = scipy.sparse.diags(d_inv_sqrt)
    N = M_clean.shape[0]
    return scipy.sparse.eye(N, dtype="float64") - D_inv_sqrt @ M_clean @ D_inv_sqrt


def _normalized_spec_embs(inner, L, k_oracle=None):
    import scipy.sparse.linalg
    if k_oracle is None or k_oracle == "auto":
        k_oracle = inner.k if (getattr(inner, "k", None) is not None and inner.k != "auto") else None
    k_eval = min(inner.max_num_spks + 1, L.shape[0])
    lambdas, eig_vecs = scipy.sparse.linalg.eigsh(L, k=k_eval, which="SM")
    if isinstance(k_oracle, int) and k_oracle > 0:
        num_of_spk = k_oracle
    else:
        lambda_gap_list = inner.getEigenGaps(
            lambdas[inner.min_num_spks - 1 : inner.max_num_spks + 1]
        )
        num_of_spk = int(np.argmax(lambda_gap_list)) + inner.min_num_spks

    emb = eig_vecs[:, :num_of_spk]
    norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-10
    return emb / norms, num_of_spk


def relabel_by_first_appearance(labels: list[int] | np.ndarray) -> list[int]:
    mapping: dict[int, int] = {}
    output: list[int] = []
    for raw_label in labels:
        label = int(raw_label)
        if label not in mapping:
            mapping[label] = len(mapping) + 1
        output.append(mapping[label])
    return output


def _normalized_embeddings(embeddings: np.ndarray) -> np.ndarray:
    values = np.asarray(embeddings, dtype="float32")
    return values / (np.linalg.norm(values, axis=1, keepdims=True) + 1e-8)


def merge_oversegmented_clusters(
    embeddings: np.ndarray,
    cluster_labels: np.ndarray | list[int],
    threshold: float,
    min_fraction: float = 0.6,
    relative_ratio: float = 0.55,
    major_cluster_min_fraction: float = 0.10,
    major_cluster_merge_threshold: float = 0.88,
    min_major_items: int = 16,
    scale_ratio_damping: float = 0.50,
    target_speaker_count: int | None = None,
    speaker_count: int | None = None,
) -> list[int]:
    """Merge over-split clusters whose similarity is high AND stable.

    A bare mean threshold is fragile: recordings with two similar speakers
    sit just above the line, while genuine over-segmentation shows broad
    support across all cross-cluster pairs.  A candidate pair therefore
    must additionally show that at least ``min_fraction`` of its cross
    pairs reach ``threshold`` and that the cross mean is at least
    ``relative_ratio`` of the clusters' own within-cluster means.
    """

    normalized = _normalized_embeddings(embeddings)
    labels = [int(label) for label in cluster_labels]
    members: dict[int, list[int]] = {}
    for index, label in enumerate(labels):
        members.setdefault(label, []).append(index)
    groups = {label: list(indexes) for label, indexes in members.items()}
    if speaker_count is not None and target_speaker_count is None:
        target_speaker_count = speaker_count
    target_count = (
        int(target_speaker_count)
        if isinstance(target_speaker_count, int)
        or (isinstance(target_speaker_count, str) and target_speaker_count.isdigit())
        else None
    )

    total_items = max(1, len(labels))
    while len(groups) > 1:
        if target_count is not None and len(groups) <= target_count:
            break
        ids = list(groups)
        best_pair: tuple[int, int] | None = None
        best_value = -1.0
        for left_index, left in enumerate(ids):
            for right in ids[left_index + 1:]:
                len_left = len(groups[left])
                len_right = len(groups[right])
                centroid_left = normalized[groups[left]].mean(axis=0)
                centroid_left = centroid_left / (np.linalg.norm(centroid_left) + 1e-8)
                centroid_right = normalized[groups[right]].mean(axis=0)
                centroid_right = centroid_right / (np.linalg.norm(centroid_right) + 1e-8)
                centroid_sim = float(centroid_left @ centroid_right)

                scale_ratio = min(len_left, len_right) / max(len_left, len_right)
                adaptive_threshold = threshold + (
                    major_cluster_merge_threshold - threshold
                ) * (1.0 - scale_ratio)
                is_major_pair = (
                    len_left >= min_major_items
                    and len_right >= min_major_items
                    and (len_left / total_items) >= major_cluster_min_fraction
                    and (len_right / total_items) >= major_cluster_min_fraction
                )
                required_sim = (
                    major_cluster_merge_threshold if is_major_pair else adaptive_threshold
                )
                if centroid_sim < required_sim:
                    continue

                cross = normalized[groups[left]] @ normalized[groups[right]].T
                value = float(cross.mean())
                if value < threshold:
                    continue
                if float((cross >= threshold).mean()) < min_fraction:
                    continue
                within = []
                for group in (groups[left], groups[right]):
                    if len(group) > 1:
                        matrix = normalized[group] @ normalized[group].T
                        within.append(
                            float(matrix[np.triu_indices(len(group), 1)].mean())
                        )
                if within and value < relative_ratio * min(within):
                    continue
                if value > best_value:
                    best_value = value
                    best_pair = (left, right)
        if best_pair is None:
            break
        keep, drop = best_pair
        groups[keep].extend(groups.pop(drop))

    by_embedding: dict[int, int] = {}
    ordered_groups = sorted(groups.values(), key=min)
    for new_label, indexes in enumerate(ordered_groups):
        for index in indexes:
            by_embedding[index] = new_label
    return [by_embedding[index] for index in range(len(labels))]


def _merge_adjacent(
    segments: list[tuple[float, float, int]],
    max_gap_seconds: float,
) -> list[tuple[float, float, int]]:
    merged: list[list[float | int]] = []
    for start, end, speaker in sorted(segments):
        if end <= start:
            continue
        if (
            merged
            and int(merged[-1][2]) == int(speaker)
            and start - float(merged[-1][1]) <= max_gap_seconds
        ):
            merged[-1][1] = max(float(merged[-1][1]), end)
        else:
            merged.append([start, end, int(speaker)])
    return [
        (float(start), float(end), int(speaker))
        for start, end, speaker in merged
    ]


def smooth_segments(
    segments: list[tuple[float, float, int]],
    max_middle_seconds: float = 0.8,
    max_middle_ratio: float = 0.25,
    max_gap_seconds: float = 0.2,
) -> list[tuple[float, float, int]]:
    normalized = _merge_adjacent(segments, 0.0)
    changed = True
    while changed:
        changed = False
        output: list[tuple[float, float, int]] = []
        index = 0
        while index < len(normalized):
            if index + 2 >= len(normalized):
                output.append(normalized[index])
                index += 1
                continue
            left, middle, right = normalized[index:index + 3]
            middle_seconds = middle[1] - middle[0]
            window_seconds = max(right[1] - left[0], 1e-8)
            if (
                left[2] == right[2]
                and middle[2] != left[2]
                and middle_seconds <= max_middle_seconds
                and middle_seconds / window_seconds <= max_middle_ratio
                and max(0.0, middle[0] - left[1]) <= max_gap_seconds
                and max(0.0, right[0] - middle[1]) <= max_gap_seconds
            ):
                output.append((left[0], right[1], left[2]))
                index += 3
                changed = True
            else:
                output.append(left)
                index += 1
        normalized = _merge_adjacent(output, max_gap_seconds)
    return normalized


def _compress_overlapping_chunks(
    segments: list[tuple[float, float, int]],
) -> list[tuple[float, float, int]]:
    compressed: list[list[float | int]] = []
    for raw_start, raw_end, raw_speaker in segments:
        start, end, speaker = float(raw_start), float(raw_end), int(raw_speaker)
        if not compressed:
            compressed.append([start, end, speaker])
            continue
        previous = compressed[-1]
        if speaker == int(previous[2]) and start <= float(previous[1]):
            previous[1] = max(float(previous[1]), end)
            continue
        if start < float(previous[1]):
            boundary = (float(previous[1]) + start) / 2
            previous[1] = boundary
            start = boundary
        compressed.append([start, end, speaker])
    return [
        (float(start), float(end), int(speaker))
        for start, end, speaker in compressed
        if float(end) > float(start)
    ]


class SpeakerDiarizer:
    """3D-Speaker adapter with no dependency on the legacy application."""

    def __init__(self, config: AppConfig):
        self.config = config
        self.repo_dir = (
            config.paths.model_dir / "3d-speaker" / "3D-Speaker"
        ).resolve()
        if not self.repo_dir.is_dir():
            raise ModelError(f"3D-Speaker repository not found: {self.repo_dir}")
        if str(self.repo_dir) not in sys.path:
            sys.path.insert(0, str(self.repo_dir))
        self.model_cache_dir = (
            config.paths.model_dir / "modelscope"
        ).resolve()
        self._load_runtime()

    @classmethod
    def from_config(cls, config: AppConfig) -> "SpeakerDiarizer":
        return cls(config)

    def _load_runtime(self) -> None:
        try:
            import soundfile as sf
            import torch
            import torchaudio.functional as audio_functional
            from modelscope.pipelines import pipeline
            from modelscope.utils.constant import Tasks
            from speakerlab.utils.builder import build
            from speakerlab.utils.config import Config
            from speakerlab.utils.utils import (
                circle_pad,
                silent_print,
            )
        except Exception as exc:
            raise ModelError(f"unable to import 3D-Speaker runtime: {exc}") from exc

        self.torch = torch
        self.sf = sf
        self.audio_functional = audio_functional
        self.pipeline_factory = pipeline
        self.Tasks = Tasks
        self.build = build
        self.Config = Config
        self.circle_pad = circle_pad
        self.silent_print = silent_print
        self.device = torch.device(self.config.general.device)
        self.embedding_model, self.feature_extractor = self._load_embedding_model()
        self.vad_model = self._load_vad_model()
        self.cluster = self._load_cluster()
        self.sample_rate = self.feature_extractor.sample_rate
        self.batch_size = 64

    def _load_embedding_model(self):
        specification = {
            "model_id": "iic/speech_campplus_sv_zh_en_16k-common_advanced",
            "revision": "v1.0.0",
            "model_ckpt": "campplus_cn_en_common.pt",
            "embedding_model": {
                "obj": "speakerlab.models.campplus.DTDNN.CAMPPlus",
                "args": {"feat_dim": 80, "embedding_size": 192},
            },
            "feature_extractor": {
                "obj": "speakerlab.process.processor.FBank",
                "args": {
                    "n_mels": 80,
                    "sample_rate": 16000,
                    "mean_nor": True,
                },
            },
        }
        cache_dir = (
            self.model_cache_dir
            / "iic"
            / "speech_campplus_sv_zh_en_16k-common_advanced"
        )
        if not cache_dir.is_dir():
            raise ModelError(
                f"diarization embedding model not found: {cache_dir}"
            )
        config = self.Config(specification)
        feature_extractor = self.build("feature_extractor", config)
        embedding_model = self.build("embedding_model", config)
        state = self.torch.load(
            str(cache_dir / specification["model_ckpt"]),
            map_location="cpu",
        )
        embedding_model.load_state_dict(state)
        embedding_model.eval().to(self.device)
        return embedding_model, feature_extractor

    def _load_vad_model(self):
        cache_dir = (
            self.model_cache_dir
            / "iic"
            / "speech_fsmn_vad_zh-cn-16k-common-pytorch"
        )
        if not cache_dir.is_dir():
            raise ModelError(f"diarization VAD model not found: {cache_dir}")
        device = str(self.device)
        with self.silent_print():
            return self.pipeline_factory(
                task=self.Tasks.voice_activity_detection,
                model=str(cache_dir),
                device=device,
                **asdict(self.config.vad),
                disable_pbar=True,
                disable_update=True,
            )

    def _load_cluster(self):
        diarization = self.config.diarization
        specification = {
            "cluster": {
                "obj": "speakerlab.process.cluster.CommonClustering",
                "args": {
                    "cluster_type": "spectral",
                    "mer_cos": None,
                    "min_num_spks": diarization.min_speakers,
                    "max_num_spks": diarization.max_speakers,
                    "min_cluster_size": 4,
                    "oracle_num": diarization.speaker_count,
                    "pval": 0.012,
                },
            }
        }
        cluster = self.build("cluster", self.Config(specification))
        inner = getattr(cluster, "cluster", None)
        if inner is not None:
            if hasattr(inner, "getEigenGaps"):
                inner.getEigenGaps = lambda eig_vals: compute_adaptive_eigengaps(
                    eig_vals, min_num_spks=diarization.min_speakers, floor=0.02
                )
            inner.get_laplacian = _normalized_laplacian
            inner.get_spec_embs = lambda L, k_oracle=None: _normalized_spec_embs(inner, L, k_oracle)
        return cluster

    def _load_audio(self, wav_path: Path):
        data, sample_rate = self.sf.read(
            str(wav_path),
            dtype="float32",
            always_2d=True,
        )
        wav = self.torch.from_numpy(data.T).mean(dim=0, keepdim=True)
        target_rate = getattr(self, "sample_rate", 16000)
        if sample_rate != target_rate:
            wav = self.audio_functional.resample(
                wav,
                orig_freq=sample_rate,
                new_freq=target_rate,
            )
        return wav

    def _vad(self, wav) -> list[tuple[float, float]]:
        kwargs = asdict(self.config.vad)
        results = self.vad_model(wav[0], **kwargs)[0]
        return [
            (float(start) / 1000, float(end) / 1000)
            for start, end in results.get("value", [])
            if end > start
        ]

    def _chunks(self, start: float, end: float) -> list[tuple[float, float]]:
        duration = self.config.diarization.chunk_seconds
        step = self.config.diarization.chunk_step_seconds
        chunks: list[tuple[float, float]] = []
        current = start
        while current + duration < end + step:
            chunks.append((current, min(current + duration, end)))
            current += step
        return chunks

    def _extract_embeddings(self, chunks, wav) -> np.ndarray:
        waveforms = [
            wav[0, int(start * self.sample_rate):int(end * self.sample_rate)]
            for start, end in chunks
        ]
        max_length = max(item.shape[0] for item in waveforms)
        batches = [
            self.circle_pad(item, max_length)
            for item in waveforms
        ]
        stacked = self.torch.stack(batches).unsqueeze(1)
        embeddings = []
        with self.torch.no_grad():
            for start in range(0, len(chunks), self.batch_size):
                waveform_batch = stacked[start:start + self.batch_size].to(
                    self.device
                )
                features = self.torch.vmap(self.feature_extractor)(waveform_batch)
                embeddings.append(self.embedding_model(features).cpu())
        return self.torch.cat(embeddings, dim=0).numpy()

    def diarize(
        self,
        wav_path: Path,
        speaker_count: int | None = None,
    ) -> tuple[SpeakerSegment, ...]:
        try:
            wav = self._load_audio(wav_path)
            vad_segments = self._vad(wav)
            chunks = [
                chunk
                for start, end in vad_segments
                for chunk in self._chunks(start, end)
            ]
            if not chunks:
                return ()
            effective_speaker_count = (
                speaker_count
                if speaker_count is not None
                else self.config.diarization.speaker_count
            )
            embeddings = self._extract_embeddings(chunks, wav)
            labels = seeded_cluster(
                self.cluster,
                embeddings,
                effective_speaker_count,
                self.config.general.random_seed,
            )
            labels = merge_oversegmented_clusters(
                embeddings,
                labels,
                self.config.diarization.merge_cosine,
                self.config.diarization.merge_min_fraction,
                self.config.diarization.merge_relative_ratio,
                major_cluster_min_fraction=self.config.diarization.major_cluster_min_fraction,
                major_cluster_merge_threshold=self.config.diarization.major_cluster_merge_threshold,
                scale_ratio_damping=self.config.diarization.scale_ratio_damping,
                target_speaker_count=effective_speaker_count,
            )
            labels = relabel_by_first_appearance(labels)
            raw_segments = [
                (start, end, speaker)
                for (start, end), speaker in zip(chunks, labels)
            ]
            smoothed = smooth_segments(_compress_overlapping_chunks(raw_segments))
            return tuple(
                SpeakerSegment(
                    speaker_id=speaker,
                    start_ms=int(round(start * 1000)),
                    end_ms=int(round(end * 1000)),
                )
                for start, end, speaker in smoothed
                if end > start
            )
        except (ModelError, TranscriptionError):
            raise
        except Exception as exc:
            raise TranscriptionError(f"speaker diarization failed: {exc}") from exc

    def speaker_centroids(
        self,
        wav_path: Path,
        segments: tuple[SpeakerSegment, ...],
    ) -> dict[int, np.ndarray]:
        wav = self._load_audio(wav_path)
        output: dict[int, np.ndarray] = {}
        for speaker in sorted({item.speaker_id for item in segments}):
            chunks = [
                (item.start_ms / 1000, item.end_ms / 1000)
                for item in segments
                if item.speaker_id == speaker
            ]
            if not chunks:
                continue
            solo_chunks = [
                (c_start, c_end)
                for c_start, c_end in chunks
                if not any(
                    other.speaker_id != speaker
                    and (other.start_ms / 1000) < c_end
                    and (other.end_ms / 1000) > c_start
                    for other in segments
                )
            ]
            target_chunks = solo_chunks if solo_chunks else chunks
            embeddings = _normalized_embeddings(
                self._extract_embeddings(target_chunks, wav)
            )
            centroid = embeddings.mean(axis=0)
            output[speaker] = centroid / (np.linalg.norm(centroid) + 1e-8)
        return output

    def embedding_for_audio(self, wav_path: Path) -> np.ndarray:
        wav = self._load_audio(wav_path)
        duration = wav.shape[-1] / self.sample_rate
        if duration <= 0:
            raise TranscriptionError(f"empty separated track: {wav_path}")
        embedding = self._extract_embeddings([(0.0, duration)], wav)[0]
        return embedding / (np.linalg.norm(embedding) + 1e-8)

    def embeddings_for_audios(
        self, wav_paths: Sequence[Path]
    ) -> list[np.ndarray]:
        if not wav_paths:
            return []
        waveforms = []
        for path in wav_paths:
            wav = self._load_audio(path)
            duration = wav.shape[-1] / self.sample_rate
            if duration <= 0:
                raise TranscriptionError(f"empty separated track: {path}")
            waveforms.append(wav[0])
        max_length = max(item.shape[0] for item in waveforms)
        batches = [self.circle_pad(item, max_length) for item in waveforms]
        stacked = self.torch.stack(batches).unsqueeze(1)
        embeddings = []
        with self.torch.no_grad():
            for start in range(0, len(wav_paths), self.batch_size):
                waveform_batch = stacked[start : start + self.batch_size].to(
                    self.device
                )
                features = self.torch.vmap(self.feature_extractor)(waveform_batch)
                embeddings.append(self.embedding_model(features).cpu())
        all_embs = self.torch.cat(embeddings, dim=0).numpy()
        return [
            emb / (np.linalg.norm(emb) + 1e-8)
            for emb in all_embs
        ]

    def _chunk_intervals_ms(
        self,
        intervals_ms: Sequence[tuple[int, int]],
        wav: Any,
        *,
        min_interval_ms: int = 200,
    ) -> list[tuple[float, float]]:
        """Convert millisecond spans into bounded, non-silent sub-chunks in seconds."""
        sample_rate = getattr(self, "sample_rate", 16000)
        total_samples = int(wav.shape[-1])
        total_duration_s = total_samples / sample_rate
        min_samples = max(400, int(round(min_interval_ms * sample_rate / 1000)))
        diarization_cfg = getattr(getattr(self, "config", None), "diarization", None)
        chunk_seconds = float(
            getattr(
                diarization_cfg,
                "chunk_seconds",
                getattr(self, "chunk_seconds", 1.5),
            )
        )
        chunk_step_seconds = float(
            getattr(
                diarization_cfg,
                "chunk_step_seconds",
                getattr(self, "chunk_step_seconds", 0.75),
            )
        )

        chunks: list[tuple[float, float]] = []
        for start_ms, end_ms in intervals_ms:
            s = max(0.0, float(start_ms) / 1000.0)
            e = min(total_duration_s, float(end_ms) / 1000.0)
            s_idx = int(round(s * sample_rate))
            e_idx = int(round(e * sample_rate))
            if e_idx - s_idx < min_samples:
                continue
            seg = wav[0, s_idx:e_idx]
            arr = seg.detach().cpu().numpy() if hasattr(seg, "detach") else np.asarray(seg)
            rms = float(np.sqrt(np.mean(np.square(arr)))) if arr.size else 0.0
            if rms < 1e-5:
                continue

            if e - s <= chunk_seconds:
                sub_chunks = [(s, e)]
            else:
                sub_chunks = []
                cur = s
                while cur + chunk_seconds < e + chunk_step_seconds:
                    sub_chunks.append((cur, min(cur + chunk_seconds, e)))
                    cur += chunk_step_seconds
            for cs, ce in sub_chunks:
                if int(round(ce * sample_rate)) - int(round(cs * sample_rate)) >= 400:
                    chunks.append((cs, ce))
        return chunks

    def _compute_centroids_from_wav(
        self,
        wav: Any,
        segments: Sequence[SpeakerSegment],
        *,
        min_interval_ms: int = 200,
    ) -> dict[int, np.ndarray]:
        """Compute L2-normalized CAMPPlus centroids from an already-loaded waveform."""
        output: dict[int, np.ndarray] = {}
        for speaker in sorted({item.speaker_id for item in segments}):
            all_intervals = [
                (item.start_ms, item.end_ms)
                for item in segments
                if item.speaker_id == speaker
            ]
            if not all_intervals:
                continue
            solo_intervals = [
                (s_ms, e_ms)
                for s_ms, e_ms in all_intervals
                if not any(
                    other.speaker_id != speaker
                    and other.start_ms < e_ms
                    and other.end_ms > s_ms
                    for other in segments
                )
            ]
            chunks = (
                self._chunk_intervals_ms(
                    solo_intervals, wav, min_interval_ms=min_interval_ms
                )
                if solo_intervals
                else []
            )
            if not chunks:
                chunks = self._chunk_intervals_ms(
                    all_intervals, wav, min_interval_ms=min_interval_ms
                )
            if not chunks:
                continue
            embeddings = _normalized_embeddings(
                self._extract_embeddings(chunks, wav)
            )
            centroid = embeddings.mean(axis=0)
            output[speaker] = centroid / (np.linalg.norm(centroid) + 1e-8)
        return output

    def score_intervals_against_centroids(
        self,
        wav_path: Path,
        centroids: dict[int, np.ndarray],
        intervals_ms: Sequence[tuple[int, int]],
        *,
        min_interval_ms: int = 200,
        wav: Any = None,
    ) -> dict[int, float] | None:
        """Score acoustic intervals against speaker centroids using CAMPPlus cosine similarity."""
        if not centroids or not intervals_ms:
            return None
        loaded_wav = self._load_audio(wav_path) if wav is None else wav
        chunks = self._chunk_intervals_ms(
            intervals_ms, loaded_wav, min_interval_ms=min_interval_ms
        )
        if not chunks:
            return None
        embeddings = _normalized_embeddings(
            self._extract_embeddings(chunks, loaded_wav)
        )
        query = embeddings.mean(axis=0)
        query = query / (np.linalg.norm(query) + 1e-8)
        return {
            int(spk): float(
                np.dot(query, centroid / (np.linalg.norm(centroid) + 1e-8))
            )
            for spk, centroid in centroids.items()
        }

    def make_channel_embedding_scorer(
        self,
        wav_path: Path,
        base_segments: Sequence[SpeakerSegment],
        *,
        min_interval_ms: int = 200,
        wav: Any = None,
    ) -> Callable[[int, Sequence[tuple[int, int]]], dict[int, float] | None]:
        """Build a cached scorer mapping Nemotron solo intervals to base-speaker similarities."""
        loaded_wav = self._load_audio(wav_path) if wav is None else wav
        centroids = self._compute_centroids_from_wav(
            loaded_wav, base_segments, min_interval_ms=min_interval_ms
        )

        def _score_channel(
            _channel_id: int, intervals_ms: Sequence[tuple[int, int]]
        ) -> dict[int, float] | None:
            return self.score_intervals_against_centroids(
                wav_path,
                centroids,
                intervals_ms,
                min_interval_ms=min_interval_ms,
                wav=loaded_wav,
            )

        return _score_channel

    def make_clause_speaker_scorer(
        self,
        wav_path: Path,
        segments: Sequence[SpeakerSegment],
        *,
        min_interval_ms: int = 200,
        wav: Any = None,
        span_embedding_extractor: Callable[[int, int], np.ndarray | None] | None = None,
    ) -> Callable[[int, int], tuple[int, float] | None]:
        """Build a lazy cached clause scorer returning (best_speaker_id, similarity_margin)."""
        loaded_wav = self._load_audio(wav_path) if wav is None else wav
        embed_span = (
            span_embedding_extractor
            if span_embedding_extractor is not None
            else self.make_span_embedding_extractor(
                wav_path,
                min_interval_ms=min_interval_ms,
                wav=loaded_wav,
            )
        )
        centroids: dict[int, np.ndarray] | None = None
        score_cache: dict[tuple[int, int], tuple[int, float] | None] = {}

        def _score_clause(start_ms: int, end_ms: int) -> tuple[int, float] | None:
            nonlocal centroids
            key = (int(start_ms), int(end_ms))
            if key in score_cache:
                return score_cache[key]
            if key[1] - key[0] < min_interval_ms:
                score_cache[key] = None
                return None
            if centroids is None:
                centroids = self._compute_centroids_from_wav(
                    loaded_wav, segments, min_interval_ms=min_interval_ms
                )
            if not centroids:
                score_cache[key] = None
                return None
            query = embed_span(key[0], key[1])
            if query is None:
                score_cache[key] = None
                return None
            sims = {
                int(spk): float(np.dot(query, centroid / (np.linalg.norm(centroid) + 1e-8)))
                for spk, centroid in centroids.items()
            }
            ranked = sorted(sims.items(), key=lambda item: item[1], reverse=True)
            best_spk, best_sim = ranked[0]
            if len(ranked) == 1:
                margin = max(0.0, float(best_sim))
            else:
                margin = max(0.0, float(best_sim - ranked[1][1]))
            scored = (int(best_spk), margin)
            score_cache[key] = scored
            return scored

        return _score_clause

    def make_span_embedding_extractor(
        self,
        wav_path: Path,
        *,
        min_interval_ms: int = 200,
        wav: Any = None,
        span_cache: dict[tuple[int, int], np.ndarray | None] | None = None,
    ) -> Callable[[int, int], np.ndarray | None]:
        """Build a cached extractor returning 192-D L2-normalized CAMPPlus embeddings for spans."""
        loaded_wav = self._load_audio(wav_path) if wav is None else wav
        cache: dict[tuple[int, int], np.ndarray | None] = (
            span_cache if span_cache is not None else {}
        )

        def _extract_group_chunks(
            pending: list[tuple[tuple[int, int], list[tuple[float, float]]]],
        ) -> None:
            has_wav_shape = hasattr(loaded_wav, "shape") and len(getattr(loaded_wav, "shape", ())) >= 2
            sample_rate = getattr(self, "sample_rate", 16000)
            if not has_wav_shape or len(pending) <= 1:
                for key, chunks in pending:
                    embeddings = _normalized_embeddings(
                        self._extract_embeddings(chunks, loaded_wav)
                    )
                    emb = embeddings.mean(axis=0)
                    norm = float(np.linalg.norm(emb))
                    cache[key] = (emb / norm) if norm > 1e-8 else None
                return

            # Group identical sample-count chunks into uniform batches to keep cos=1.000 exactness.
            by_length: dict[int, list[tuple[int, int, tuple[float, float]]]] = {}
            span_chunk_embs: list[list[np.ndarray | None]] = [
                [None] * len(chunks) for _, chunks in pending
            ]
            for span_idx, (_, chunks) in enumerate(pending):
                for local_idx, chunk in enumerate(chunks):
                    n_samples = int(chunk[1] * sample_rate) - int(chunk[0] * sample_rate)
                    by_length.setdefault(n_samples, []).append(
                        (span_idx, local_idx, chunk)
                    )

            for group_items in by_length.values():
                group_chunks = [item[2] for item in group_items]
                normed = _normalized_embeddings(
                    self._extract_embeddings(group_chunks, loaded_wav)
                )
                for row_idx, (span_idx, local_idx, _) in enumerate(group_items):
                    span_chunk_embs[span_idx][local_idx] = normed[row_idx]

            for span_idx, (key, _) in enumerate(pending):
                rows = [row for row in span_chunk_embs[span_idx] if row is not None]
                if not rows:
                    cache[key] = None
                    continue
                emb = np.stack(rows, axis=0).mean(axis=0)
                norm = float(np.linalg.norm(emb))
                cache[key] = (emb / norm) if norm > 1e-8 else None

        def _prewarm(spans_ms: Sequence[tuple[int, int]]) -> None:
            pending: list[tuple[tuple[int, int], list[tuple[float, float]]]] = []
            seen: set[tuple[int, int]] = set()
            for start_ms, end_ms in spans_ms:
                key = (int(start_ms), int(end_ms))
                if key in cache or key in seen:
                    continue
                seen.add(key)
                if key[1] - key[0] < min_interval_ms:
                    cache[key] = None
                    continue
                chunks = self._chunk_intervals_ms(
                    [key],
                    loaded_wav,
                    min_interval_ms=min_interval_ms,
                )
                if not chunks:
                    cache[key] = None
                    continue
                pending.append((key, chunks))
            if pending:
                _extract_group_chunks(pending)

        def _embed_span(start_ms: int, end_ms: int) -> np.ndarray | None:
            key = (int(start_ms), int(end_ms))
            if key not in cache:
                _prewarm([key])
            return cache[key]

        _embed_span.prewarm = _prewarm  # type: ignore[attr-defined]
        return _embed_span

    def make_span_pitch_extractor(
        self,
        wav_path: Path,
        *,
        min_interval_ms: int = 200,
        wav: Any = None,
    ) -> Callable[[int, int], float | None]:
        """Build a cached extractor returning median voiced F0 (Hz) for spans."""
        import librosa

        sample_rate = int(getattr(self, "sample_rate", 16000))
        loaded_wav = self._load_audio(wav_path) if wav is None else wav
        if hasattr(loaded_wav, "detach"):
            loaded_wav = loaded_wav.detach().cpu().numpy()
        wav_np = np.asarray(loaded_wav, dtype=np.float32).reshape(-1)
        pitch_cache: dict[tuple[int, int], float | None] = {}

        def _extract_pitch(start_ms: int, end_ms: int) -> float | None:
            key = (int(start_ms), int(end_ms))
            if key in pitch_cache:
                return pitch_cache[key]
            if key[1] - key[0] < min_interval_ms:
                pitch_cache[key] = None
                return None
            s_idx = max(0, int(round(key[0] * sample_rate / 1000.0)))
            e_idx = max(s_idx, int(round(key[1] * sample_rate / 1000.0)))
            seg = wav_np[s_idx:e_idx]
            if len(seg) < 2048:
                pitch_cache[key] = None
                return None
            f0 = librosa.yin(seg, fmin=80, fmax=400, sr=sample_rate)
            rms = librosa.feature.rms(y=seg)[0]
            n_frames = min(len(f0), len(rms))
            if n_frames == 0:
                pitch_cache[key] = None
                return None
            f0_aligned = f0[:n_frames]
            rms_aligned = rms[:n_frames]
            voiced = f0_aligned[
                (rms_aligned > np.percentile(rms_aligned, 40))
                & (f0_aligned > 90.0)
                & (f0_aligned < 350.0)
            ]
            result = float(np.median(voiced)) if len(voiced) >= 3 else None
            pitch_cache[key] = result
            return result

        return _extract_pitch

    def make_pair_change_scorer(
        self,
        wav_path: Path,
        *,
        min_interval_ms: int = 250,
        wav: Any = None,
        span_embedding_extractor: Callable[[int, int], np.ndarray | None] | None = None,
    ) -> Callable[[int, int, int, int], float | None]:
        """Build a cached scorer returning CAMPPlus cosine distance 1 - cos(e1, e2) between two spans."""
        embed_span = (
            span_embedding_extractor
            if span_embedding_extractor is not None
            else self.make_span_embedding_extractor(
                wav_path,
                min_interval_ms=min_interval_ms,
                wav=wav,
            )
        )
        pair_prewarm = getattr(embed_span, "prewarm", None)

        def _prewarm_pairs(spans_ms: Sequence[tuple[int, int]]) -> None:
            if not callable(pair_prewarm):
                return
            eligible = [
                (int(s), int(e))
                for s, e in spans_ms
                if int(e) - int(s) >= min_interval_ms
            ]
            if eligible:
                pair_prewarm(eligible)

        def _score_pair(s1: int, e1: int, s2: int, e2: int) -> float | None:
            if int(e1) - int(s1) < min_interval_ms or int(e2) - int(s2) < min_interval_ms:
                return None
            if callable(pair_prewarm):
                pair_prewarm([(s1, e1), (s2, e2)])
            emb1 = embed_span(s1, e1)
            emb2 = embed_span(s2, e2)
            if emb1 is None or emb2 is None:
                return None
            return float(1.0 - np.dot(emb1, emb2))

        _score_pair.prewarm = _prewarm_pairs  # type: ignore[attr-defined]
        return _score_pair

    def resource_inventory(self) -> dict[str, object]:
        """Describe inspectable 3D-Speaker modules without running inference."""

        from .resource_profile import module_inventory

        embedding = module_inventory("embedding", self.embedding_model)
        vad_candidate = getattr(self.vad_model, "model", None)
        if (
            vad_candidate is None
            or not hasattr(vad_candidate, "parameters")
            or not hasattr(vad_candidate, "buffers")
        ):
            vad: dict[str, object] = {"available": False}
        else:
            vad = module_inventory("vad", vad_candidate)
        return {"embedding": embedding, "vad": vad}

    def diarize_with_resource_metrics(
        self,
        wav_path: Path,
        speaker_count: int | None = None,
    ) -> tuple[tuple[SpeakerSegment, ...], dict[str, int | None]]:
        """Run diarization and capture PyTorch memory only for opt-in profiling."""

        torch = self.torch
        if not torch.cuda.is_available():
            return self.diarize(wav_path, speaker_count=speaker_count), {
                "allocated_before_bytes": None,
                "reserved_before_bytes": None,
                "allocated_after_bytes": None,
                "reserved_after_bytes": None,
                "peak_allocated_bytes": None,
                "peak_reserved_bytes": None,
            }
        torch.cuda.synchronize()
        before_allocated = int(torch.cuda.memory_allocated())
        before_reserved = int(torch.cuda.memory_reserved())
        torch.cuda.reset_peak_memory_stats()
        segments = self.diarize(wav_path, speaker_count=speaker_count)
        torch.cuda.synchronize()
        return segments, {
            "allocated_before_bytes": before_allocated,
            "reserved_before_bytes": before_reserved,
            "allocated_after_bytes": int(torch.cuda.memory_allocated()),
            "reserved_after_bytes": int(torch.cuda.memory_reserved()),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        }

    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        self._closed = True
        for name in (
            "embedding_model",
            "vad_model",
            "feature_extractor",
            "cluster",
        ):
            if hasattr(self, name):
                setattr(self, name, None)
        gc.collect()
        torch = getattr(self, "torch", None)
        device = getattr(self, "device", None)
        if (
            torch is not None
            and getattr(device, "type", None) == "cuda"
        ):
            torch.cuda.empty_cache()

    def __enter__(self) -> "SpeakerDiarizer":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
