from pathlib import Path

import numpy as np
import torch

from funasr_transcriber.schemas import SpeakerSegment
from funasr_transcriber.speaker_diarization import (
    SpeakerDiarizer,
    compute_adaptive_eigengaps,
    merge_oversegmented_clusters,
    relabel_by_first_appearance,
    seeded_cluster,
    smooth_segments,
)


def test_seeded_cluster_reseeds_each_call():
    seen = []

    def cluster(embeddings, speaker_num):
        seen.append(np.random.random())
        return np.array([1, 0, 1])

    embeddings = np.eye(3, dtype="float32")
    first = seeded_cluster(cluster, embeddings, speaker_num=None, seed=0)
    second = seeded_cluster(cluster, embeddings, speaker_num=None, seed=0)

    assert seen[0] == seen[1]
    assert first.tolist() == second.tolist()


def test_labels_follow_first_speech_time():
    assert relabel_by_first_appearance([7, 4, 7, 9]) == [1, 2, 1, 3]


def test_merge_combines_similar_oversplit_clusters():
    embeddings = np.array(
        [[1.0, 0.0], [0.98, 0.02], [0.99, -0.01], [0.97, 0.03]],
        dtype="float32",
    )
    labels = np.array([0, 0, 1, 1])

    merged = merge_oversegmented_clusters(embeddings, labels, threshold=0.95)

    assert len(set(merged)) == 1


def test_merge_keeps_distinct_clusters():
    embeddings = np.array(
        [[1.0, 0.0], [0.98, 0.02], [0.0, 1.0], [0.02, 0.98]],
        dtype="float32",
    )
    labels = np.array([0, 0, 1, 1])

    merged = merge_oversegmented_clusters(embeddings, labels, threshold=0.50)

    assert len(set(merged)) == 2


def test_merge_rejects_unstable_cross_similarity():
    # Half the cross pairs are near-orthogonal: the mean passes 0.23
    # but only 50% of pairs reach it, below the 0.6 stability floor.
    embeddings = np.array(
        [[1.0, 0.0], [0.99, 0.141], [1.0, 0.0], [0.0, 1.0]],
        dtype="float32",
    )
    labels = np.array([0, 0, 1, 1])

    blocked = merge_oversegmented_clusters(embeddings, labels, threshold=0.23)
    assert len(set(blocked)) == 2

    allowed = merge_oversegmented_clusters(
        embeddings, labels, threshold=0.23, min_fraction=0.4
    )
    assert len(set(allowed)) == 1


def test_merge_rejects_similarity_below_within_cluster_ratio():
    # Cross pairs consistently reach 0.31 (fraction 1.0) but each cluster
    # is internally near-identical, so 0.31 is far below 0.55 x within.
    embeddings = np.array(
        [[1.0, 0.0], [1.0, 0.0], [0.309, 0.951], [0.309, 0.951]],
        dtype="float32",
    )
    labels = np.array([0, 0, 1, 1])

    blocked = merge_oversegmented_clusters(embeddings, labels, threshold=0.23)
    assert len(set(blocked)) == 2

    allowed = merge_oversegmented_clusters(
        embeddings, labels, threshold=0.23, relative_ratio=0.3
    )
    assert len(set(allowed)) == 1


def test_smoothing_collapses_short_aba_flicker():
    result = smooth_segments(
        [(0.0, 2.0, 1), (2.0, 2.5, 2), (2.5, 4.0, 1)],
        max_middle_seconds=0.8,
        max_middle_ratio=0.25,
        max_gap_seconds=0.2,
    )

    assert result == [(0.0, 4.0, 1)]


def test_close_releases_owned_cuda_models_and_is_idempotent():
    calls = []

    class Cuda:
        @staticmethod
        def empty_cache():
            calls.append("empty_cache")

    class Torch:
        cuda = Cuda()

    class Device:
        type = "cuda"

    diarizer = object.__new__(SpeakerDiarizer)
    diarizer.torch = Torch()
    diarizer.device = Device()
    diarizer.embedding_model = object()
    diarizer.vad_model = object()
    diarizer.feature_extractor = object()
    diarizer.cluster = object()

    diarizer.close()
    diarizer.close()

    assert diarizer.embedding_model is None
    assert diarizer.vad_model is None
    assert calls == ["empty_cache"]


def test_speaker_inventory_reports_embedding_and_uninspectable_vad():
    diarizer = object.__new__(SpeakerDiarizer)
    diarizer.embedding_model = torch.nn.Linear(2, 1)
    diarizer.vad_model = object()

    inventory = diarizer.resource_inventory()

    assert inventory["embedding"]["parameter_count"] == 3
    assert inventory["vad"] == {"available": False}


def test_merge_protects_major_clusters_from_aggressive_merging():
    # Two large clusters (20 items each) with centroid cosine ~ 0.82.
    # Without major cluster guard, a liberal threshold/ratio would merge them.
    # Major cluster guard blocks merge because 0.82 < 0.88.
    rng = np.random.RandomState(42)
    c0 = np.tile([1.0, 0.0], (20, 1)) + rng.normal(0, 0.02, (20, 2))
    c1 = np.tile([0.82, 0.57], (20, 1)) + rng.normal(0, 0.02, (20, 2))
    embeddings = np.vstack([c0, c1]).astype("float32")
    labels = np.array([0] * 20 + [1] * 20)

    merged = merge_oversegmented_clusters(
        embeddings,
        labels,
        threshold=0.23,
        relative_ratio=0.55,
        major_cluster_min_fraction=0.10,
        major_cluster_merge_threshold=0.88,
        min_major_items=16,
    )
    assert len(set(merged)) == 2


def test_merge_allows_major_clusters_if_truly_identical():
    # Two large clusters with near-identical centroids (cosine ~ 0.99 >= 0.88).
    rng = np.random.RandomState(42)
    c0 = np.tile([1.0, 0.0], (20, 1)) + rng.normal(0, 0.01, (20, 2))
    c1 = np.tile([0.999, 0.01], (20, 1)) + rng.normal(0, 0.01, (20, 2))
    embeddings = np.vstack([c0, c1]).astype("float32")
    labels = np.array([0] * 20 + [1] * 20)

    merged = merge_oversegmented_clusters(
        embeddings,
        labels,
        threshold=0.23,
        relative_ratio=0.55,
        major_cluster_min_fraction=0.10,
        major_cluster_merge_threshold=0.88,
        min_major_items=16,
    )
    assert len(set(merged)) == 1


def test_merge_absorbs_minor_oversegmented_cluster():
    # Cluster 0 is major (30 items), cluster 1 is minor fragment (4 items).
    # Even though centroid cosine is 0.82 < 0.88, cluster 1 is minor, so it is absorbed.
    rng = np.random.RandomState(42)
    c0 = np.tile([1.0, 0.0], (30, 1)) + rng.normal(0, 0.02, (30, 2))
    c1 = np.tile([0.82, 0.57], (4, 1)) + rng.normal(0, 0.02, (4, 2))
    embeddings = np.vstack([c0, c1]).astype("float32")
    labels = np.array([0] * 30 + [1] * 4)

    merged = merge_oversegmented_clusters(
        embeddings,
        labels,
        threshold=0.23,
        relative_ratio=0.55,
        major_cluster_min_fraction=0.10,
        major_cluster_merge_threshold=0.88,
        min_major_items=16,
    )
    assert len(set(merged)) == 1



def test_adaptive_eigengaps_selects_expected_speaker_counts():
    # Multi-speaker cases with scale drift
    lambdas_2spk = np.array([0.0, 0.451, 1.155, 1.669, 2.420, 2.709, 2.762])
    gaps_2spk = compute_adaptive_eigengaps(lambdas_2spk, min_num_spks=1)
    assert int(np.argmax(gaps_2spk)) + 1 == 2

    lambdas_3spk = np.array([0.0, 0.858, 1.122, 1.910, 3.242, 4.033, 4.286])
    gaps_3spk = compute_adaptive_eigengaps(lambdas_3spk, min_num_spks=1)
    assert int(np.argmax(gaps_3spk)) + 1 == 3

    # Single-speaker case
    lambdas_1spk = np.array([0.0, 1.445, 1.609, 1.863, 2.050, 2.100])
    gaps_1spk = compute_adaptive_eigengaps(lambdas_1spk, min_num_spks=1)
    assert int(np.argmax(gaps_1spk)) + 1 == 1


def test_adaptive_eigengaps_handles_short_arrays():
    assert compute_adaptive_eigengaps([]) == [0.0]
    assert compute_adaptive_eigengaps([0.0]) == [0.0]


def test_merge_preserves_clusters_when_target_speaker_count_specified():
    # Setup identical to test_merge_absorbs_minor_oversegmented_cluster:
    # Cluster 0 is major (30 items), cluster 1 is minor fragment (4 items).
    # Centroid cosine is 0.82 >= 0.23, so without target_speaker_count it collapses to 1.
    rng = np.random.RandomState(42)
    c0 = np.tile([1.0, 0.0], (30, 1)) + rng.normal(0, 0.02, (30, 2))
    c1 = np.tile([0.82, 0.57], (4, 1)) + rng.normal(0, 0.02, (4, 2))
    embeddings = np.vstack([c0, c1]).astype("float32")
    labels = np.array([0] * 30 + [1] * 4)

    # Without target_speaker_count, collapses to 1:
    merged_auto = merge_oversegmented_clusters(
        embeddings,
        labels,
        threshold=0.23,
        relative_ratio=0.55,
        major_cluster_min_fraction=0.10,
        major_cluster_merge_threshold=0.88,
        min_major_items=16,
    )
    assert len(set(merged_auto)) == 1

    # With target_speaker_count=2, clusters are guarded against collapsing below 2:
    merged_fixed = merge_oversegmented_clusters(
        embeddings,
        labels,
        threshold=0.23,
        relative_ratio=0.55,
        major_cluster_min_fraction=0.10,
        major_cluster_merge_threshold=0.88,
        min_major_items=16,
        target_speaker_count=2,
    )
    assert len(set(merged_fixed)) == 2

    # With speaker_count alias keyword argument:
    merged_alias = merge_oversegmented_clusters(
        embeddings,
        labels,
        threshold=0.23,
        relative_ratio=0.55,
        major_cluster_min_fraction=0.10,
        major_cluster_merge_threshold=0.88,
        min_major_items=16,
        speaker_count=2,
    )
    assert len(set(merged_alias)) == 2


def test_merge_preserves_four_clusters_when_target_speaker_count_is_four():
    rng = np.random.RandomState(42)
    c0 = np.tile([1.0, 0.0, 0.0, 0.0], (20, 1)) + rng.normal(0, 0.02, (20, 4))
    c1 = np.tile([0.0, 1.0, 0.0, 0.0], (20, 1)) + rng.normal(0, 0.02, (20, 4))
    c2 = np.tile([0.0, 0.0, 1.0, 0.0], (20, 1)) + rng.normal(0, 0.02, (20, 4))
    c3 = np.tile([0.0, 0.0, 0.0, 1.0], (20, 1)) + rng.normal(0, 0.02, (20, 4))
    embeddings = np.vstack([c0, c1, c2, c3]).astype("float32")
    labels = np.array([0] * 20 + [1] * 20 + [2] * 20 + [3] * 20)

    merged = merge_oversegmented_clusters(
        embeddings,
        labels,
        threshold=0.23,
        target_speaker_count=4,
    )
    assert len(set(merged)) == 4


def test_merge_allows_merging_down_to_target_speaker_count():
    # 5 clusters where clusters 0 and 4 are virtually identical
    rng = np.random.RandomState(42)
    c0 = np.tile([1.0, 0.0, 0.0, 0.0], (20, 1)) + rng.normal(0, 0.01, (20, 4))
    c1 = np.tile([0.0, 1.0, 0.0, 0.0], (20, 1)) + rng.normal(0, 0.01, (20, 4))
    c2 = np.tile([0.0, 0.0, 1.0, 0.0], (20, 1)) + rng.normal(0, 0.01, (20, 4))
    c3 = np.tile([0.0, 0.0, 0.0, 1.0], (20, 1)) + rng.normal(0, 0.01, (20, 4))
    c4 = np.tile([0.99, 0.01, 0.0, 0.0], (10, 1)) + rng.normal(0, 0.01, (10, 4))
    embeddings = np.vstack([c0, c1, c2, c3, c4]).astype("float32")
    labels = np.array([0] * 20 + [1] * 20 + [2] * 20 + [3] * 20 + [4] * 10)

    # With target_speaker_count=4: clusters 0 and 4 merge, bringing total from 5 to 4, then stops
    merged = merge_oversegmented_clusters(
        embeddings,
        labels,
        threshold=0.23,
        target_speaker_count=4,
    )
    assert len(set(merged)) == 4


def test_merge_protects_minor_clusters_from_host_absorption():
    # Major cluster has 100 items, minor cluster has 10 items (scale_ratio = 0.10).
    # Centroid similarity is ~0.70 (well above base threshold 0.23, but below adaptive ~0.81).
    rng = np.random.RandomState(42)
    c0 = np.tile([1.0, 0.0], (100, 1)) + rng.normal(0, 0.02, (100, 2))
    c1 = np.tile([0.70, 0.714], (10, 1)) + rng.normal(0, 0.02, (10, 2))
    embeddings = np.vstack([c0, c1]).astype('float32')
    labels = np.array([0] * 100 + [1] * 10)

    # Adaptive merge guard protects the minor cluster from being swallowed
    merged = merge_oversegmented_clusters(
        embeddings,
        labels,
        threshold=0.23,
        major_cluster_merge_threshold=0.88,
    )
    assert len(set(merged)) == 2


def test_normalized_laplacian_properties():
    from funasr_transcriber.speaker_diarization import _normalized_laplacian
    # Construct a simple connected symmetric adjacency
    A = np.array([[0.0, 0.9, 0.1], [0.9, 0.0, 0.8], [0.1, 0.8, 0.0]], dtype='float64')
    L = _normalized_laplacian(A)
    # L_sym must be symmetric and have non-negative diagonal elements <= 1.0
    L_dense = np.asarray(L)
    assert np.allclose(L_dense, L_dense.T)
    assert np.all(np.diag(L_dense) >= 0.0)
    # The smallest eigenvalue of normalized Laplacian for connected graph is 0
    evals = np.linalg.eigvalsh(L_dense)
    assert np.isclose(evals[0], 0.0, atol=1e-5)
def test_make_span_embedding_extractor_and_pair_change_scorer():
    diarizer = object.__new__(SpeakerDiarizer)
    extract_calls = []

    diarizer._load_audio = lambda wav_path: "dummy_wav"

    def fake_chunk_intervals(intervals_ms, wav, min_interval_ms=200):
        s, e = intervals_ms[0]
        if e - s < min_interval_ms:
            return []
        return [(s / 1000.0, e / 1000.0)]

    def fake_extract_embeddings(chunks, wav):
        extract_calls.append(chunks)
        s, _ = chunks[0]
        if s < 2.0:
            return np.array([[3.0, 4.0]], dtype="float32")
        return np.array([[0.0, 5.0]], dtype="float32")

    diarizer._chunk_intervals_ms = fake_chunk_intervals
    diarizer._extract_embeddings = fake_extract_embeddings

    shared_cache = {}
    extractor = diarizer.make_span_embedding_extractor(
        Path("dummy.wav"), min_interval_ms=200, span_cache=shared_cache
    )
    assert extractor(100, 250) is None
    emb1 = extractor(500, 1500)
    assert emb1 is not None
    np.testing.assert_allclose(emb1, np.array([0.6, 0.8], dtype="float32"), atol=1e-6)
    assert (500, 1500) in shared_cache
    # Cached hit does not call _extract_embeddings again
    emb1_cached = extractor(500, 1500)
    assert emb1_cached is emb1
    assert len(extract_calls) == 1

    pair_scorer = diarizer.make_pair_change_scorer(
        Path("dummy.wav"), min_interval_ms=200, wav="dummy_wav"
    )
    dist = pair_scorer(500, 1500, 2500, 3500)
    # cos([0.6, 0.8], [0.0, 1.0]) = 0.8 -> dist = 0.2
    assert dist is not None
    assert abs(dist - 0.2) < 1e-6
    assert pair_scorer(100, 200, 2500, 3500) is None


def test_make_span_pitch_extractor_extracts_and_caches_voiced_f0():
    diarizer = object.__new__(SpeakerDiarizer)
    sr = 16000
    t_1s = np.arange(sr, dtype=np.float32) / sr
    tone_200 = 0.3 * np.sin(2.0 * np.pi * 200.0 * t_1s)
    silence = np.zeros(sr, dtype=np.float32)
    tone_250 = 0.3 * np.sin(2.0 * np.pi * 250.0 * t_1s)
    wav_1d = np.concatenate([tone_200, silence, tone_250, silence[:8000]])
    wav_tensor = torch.from_numpy(wav_1d).unsqueeze(0)

    load_calls = []

    def fake_load_audio(_wav_path):
        load_calls.append(1)
        return wav_tensor

    diarizer._load_audio = fake_load_audio

    extractor = diarizer.make_span_pitch_extractor(Path("dummy.wav"), min_interval_ms=200)
    assert len(load_calls) == 1

    f0_200 = extractor(0, 1000)
    assert f0_200 is not None
    assert abs(f0_200 - 200.0) < 5.0
    # Cached hit returns exact same float without error
    assert extractor(0, 1000) == f0_200

    # Silence returns None
    assert extractor(1000, 2000) is None

    # Higher voiced pitch
    f0_250 = extractor(2000, 3000)
    assert f0_250 is not None
    assert abs(f0_250 - 250.0) < 5.0

    # Short intervals below min_interval_ms or < 2048 samples return None
    assert extractor(0, 150) is None
    short_extractor = diarizer.make_span_pitch_extractor(
        Path("dummy.wav"),
        min_interval_ms=50,
        wav=wav_1d,
    )
    assert short_extractor(0, 100) is None


def test_clause_scorer_lazy_centroids_and_shared_prewarm_batching():
    diarizer = object.__new__(SpeakerDiarizer)
    diarizer.sample_rate = 16000
    centroid_calls = []
    extract_batches = []
    wav_tensor = torch.ones((1, 16000 * 6), dtype=torch.float32) * 0.1

    def fake_compute_centroids(wav, segments, min_interval_ms=200):
        centroid_calls.append(len(segments))
        return {
            1: np.array([1.0, 0.0], dtype="float32"),
            2: np.array([0.0, 1.0], dtype="float32"),
        }

    def fake_extract_embeddings(chunks, wav):
        extract_batches.append([int(round((e - s) * 16000)) for s, e in chunks])
        out = []
        for s, _e in chunks:
            out.append([3.0, 4.0] if s < 2.0 else [0.0, 5.0])
        return np.array(out, dtype="float32")

    diarizer._load_audio = lambda _p: wav_tensor
    diarizer._compute_centroids_from_wav = fake_compute_centroids
    diarizer._extract_embeddings = fake_extract_embeddings

    shared_cache = {}
    shared_embedder = diarizer.make_span_embedding_extractor(
        Path("dummy.wav"), wav=wav_tensor, span_cache=shared_cache
    )
    clause_scorer = diarizer.make_clause_speaker_scorer(
        Path("dummy.wav"),
        (SpeakerSegment(1, 0, 2000), SpeakerSegment(2, 2000, 4000)),
        wav=wav_tensor,
        span_embedding_extractor=shared_embedder,
    )
    pair_scorer = diarizer.make_pair_change_scorer(
        Path("dummy.wav"),
        min_interval_ms=250,
        wav=wav_tensor,
        span_embedding_extractor=shared_embedder,
    )

    # Centroids must not be computed until the clause scorer is actually invoked.
    assert centroid_calls == []

    # Prewarm batches equal-length chunks together in one call.
    shared_embedder.prewarm([(0, 500), (2500, 3000), (4000, 4800)])
    assert len(extract_batches) == 2
    assert sorted(len(batch) for batch in extract_batches) == [1, 2]
    assert set(shared_cache) == {(0, 500), (2500, 3000), (4000, 4800)}

    # pair_scorer.prewarm skips short spans (<250ms) and caches new eligible spans.
    pair_scorer.prewarm([(0, 220), (3000, 3500)])
    assert (0, 220) not in shared_cache
    assert (3000, 3500) in shared_cache
    assert len(extract_batches) == 3

    # Pair scorer hits the shared cache without re-running _extract_embeddings and still checks min_interval_ms=250.
    assert abs((pair_scorer(0, 500, 2500, 3000) or 0.0) - 0.2) < 1e-6
    assert len(extract_batches) == 3
    assert pair_scorer(0, 220, 2500, 3000) is None

    # First clause scorer call lazily builds centroids once and hits shared span_cache.
    scored = clause_scorer(0, 500)
    assert scored is not None and scored[0] == 2
    assert centroid_calls == [2]
    assert len(extract_batches) == 3
    assert clause_scorer(0, 500) == scored
    assert centroid_calls == [2]
