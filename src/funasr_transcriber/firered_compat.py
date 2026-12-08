"""Small compatibility and acceleration shims for the pinned FireRed runtime."""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
import os
from typing import Any

_DISABLED_VALUES = {"0", "false", "off", "no"}


def fast_aed_compat_enabled() -> bool:
    """Return whether the FireRed AED fast fbank/decoder path is enabled.

    Enabled by default for production and benchmarking; set
    ``FUNASR_FIRERED_FAST_COMPAT=0`` to fall back to the unmodified upstream
    implementation without changing code.
    """

    raw = os.environ.get("FUNASR_FIRERED_FAST_COMPAT", "1").strip().lower()
    return raw not in _DISABLED_VALUES


def bf16_forced_align_compatible(
    forced_align: Callable[..., Any],
    *,
    bf16_dtype: object | None = None,
) -> Callable[..., Any]:
    """Cast only BF16 log probabilities at the torchaudio boundary.

    The installed torchaudio CUDA kernel accepts FP16/FP32/FP64 but rejects
    BF16.  Keeping this conversion at the boundary leaves the AED model in its
    configured production precision.
    """

    @wraps(forced_align)
    def wrapped(log_probs: Any, targets: Any, *args: Any, **kwargs: Any) -> Any:
        dtype = getattr(log_probs, "dtype", None)
        expected = bf16_dtype
        if expected is None:
            try:
                import torch

                expected = torch.bfloat16
            except ImportError:
                expected = "bfloat16"
        if dtype == expected or str(dtype).lower() in {"bf16", "bfloat16", "torch.bfloat16"}:
            log_probs = log_probs.float()
        return forced_align(log_probs, targets, *args, **kwargs)

    return wrapped


def install_bf16_forced_align_compat() -> None:
    """Patch torchaudio once in the worker process before FireRed is loaded."""

    import torchaudio.functional

    if getattr(torchaudio.functional, "_funasr_bf16_forced_align", False):
        return
    torchaudio.functional.forced_align = bf16_forced_align_compatible(
        torchaudio.functional.forced_align
    )
    torchaudio.functional._funasr_bf16_forced_align = True


class FastTorchaudioFeatExtractor:
    """Drop-in Kaldi-compatible Fbank + CMVN extractor accelerated on device.

    Matches FireRed's ``ASRFeatExtractor`` call signature and Kaldi options
    (80 mel bins, 25 ms frame length, 10 ms shift, povey window, snip_edges=True,
    dither=0.0) while avoiding per-sample Python ``.tolist()`` and per-frame
    ``get_frame(i)`` loops.
    """

    def __init__(self, orig_feat_extractor: Any, device: str | Any = "cuda:0") -> None:
        import torch

        self._orig = orig_feat_extractor
        self.cmvn = getattr(orig_feat_extractor, "cmvn", None)
        self.fbank = getattr(orig_feat_extractor, "fbank", None)
        self.device = torch.device(device)
        self._means = None
        self._istd = None
        if self.cmvn is not None:
            self._means = torch.tensor(
                self.cmvn.means,
                dtype=torch.float32,
                device=self.device,
            )
            self._istd = torch.tensor(
                self.cmvn.inverse_std_variences,
                dtype=torch.float32,
                device=self.device,
            )

    def _load_wav(self, wav_item: Any) -> tuple[int, Any]:
        if isinstance(wav_item, str):
            try:
                import kaldiio

                sample_rate, wav_np = kaldiio.load_mat(wav_item)
                return int(sample_rate), wav_np
            except Exception:
                import soundfile as sf

                wav_np, sample_rate = sf.read(wav_item, dtype="int16")
                return int(sample_rate), wav_np
        if isinstance(wav_item, (tuple, list)) and len(wav_item) == 2:
            return int(wav_item[0]), wav_item[1]
        raise ValueError(f"unsupported wav input type: {type(wav_item).__name__}")

    def __call__(
        self,
        wav_paths: Any,
        wav_uttids: Any,
    ) -> tuple[Any, Any, list[float], list[Any], list[Any]]:
        import numpy as np
        import torch
        import torchaudio

        if not wav_paths:
            return None, None, [], [], []

        feats: list[Any] = []
        lengths: list[int] = []
        durs: list[float] = []
        return_wav_paths: list[Any] = []
        return_wav_uttids: list[Any] = []

        with torch.no_grad():
            for wav_item, uttid in zip(wav_paths, wav_uttids):
                sample_rate, wav_np = self._load_wav(wav_item)
                wav_arr = np.ascontiguousarray(wav_np)
                if wav_arr.ndim != 1:
                    wav_arr = wav_arr.reshape(-1)
                num_samples = int(wav_arr.shape[0])
                dur = num_samples / float(sample_rate) if sample_rate > 0 else 0.0
                min_samples = int(round(sample_rate * 0.025))
                if num_samples < min_samples or min_samples <= 0:
                    continue

                waveform = (
                    torch.from_numpy(wav_arr)
                    .to(device=self.device, dtype=torch.float32)
                    .unsqueeze(0)
                )
                fb = torchaudio.compliance.kaldi.fbank(
                    waveform,
                    sample_frequency=float(sample_rate),
                    num_mel_bins=80,
                    frame_length=25.0,
                    frame_shift=10.0,
                    dither=0.0,
                    snip_edges=True,
                    window_type="povey",
                    use_energy=False,
                    preemphasis_coefficient=0.97,
                    remove_dc_offset=True,
                    round_to_power_of_two=True,
                    blackman_coeff=0.42,
                    low_freq=20.0,
                    high_freq=0.0,
                    vtln_low=100.0,
                    vtln_high=-500.0,
                    vtln_warp=1.0,
                )
                if fb.size(0) < 1:
                    continue
                if self._means is not None and self._istd is not None:
                    fb = (fb - self._means) * self._istd
                feats.append(fb)
                lengths.append(int(fb.size(0)))
                durs.append(dur)
                return_wav_paths.append(wav_item)
                return_wav_uttids.append(uttid)

            if not feats:
                return None, None, [], [], []

            max_len = max(lengths)
            feat_dim = int(feats[0].size(-1))
            feats_pad = torch.zeros(
                (len(feats), max_len, feat_dim),
                dtype=torch.float32,
                device=self.device,
            )
            for idx, fb in enumerate(feats):
                feats_pad[idx, : fb.size(0)] = fb
            lengths_tensor = torch.tensor(
                lengths,
                dtype=torch.long,
                device=self.device,
            )
        return feats_pad, lengths_tensor, durs, return_wav_paths, return_wav_uttids


def fast_batch_beam_search(
    decoder: Any,
    encoder_outputs: Any,
    src_masks: Any,
    beam_size: int = 1,
    nbest: int = 1,
    decode_max_len: int = 0,
    softmax_smoothing: float = 1.0,
    length_penalty: float = 0.0,
    eos_penalty: float = 1.0,
    elm: Any = None,
    elm_weight: float = 0.0,
    *,
    sync_every: int = 4,
    kv_chunk_size: int = 32,
    fallback: Callable[..., Any] | None = None,
) -> list[list[dict[str, Any]]]:
    """Optimized incremental beam search for FireRed's TransformerDecoder.

    Eliminates redundant per-step Cross-Attention K/V projections by
    precomputing ``[N, n_head, Ti, d_k]`` once and sharing across beams,
    maintains a chunked dynamic Self-Attention KV-cache, removes per-step
    assert GPU->CPU synchronizations, and uses PyTorch SDPA.
    """

    import torch
    import torch.nn.functional as F

    if (elm is not None and elm_weight > 0.0) or getattr(decoder, "training", False):
        if fallback is not None:
            return fallback(
                encoder_outputs,
                src_masks,
                beam_size,
                nbest,
                decode_max_len,
                softmax_smoothing,
                length_penalty,
                eos_penalty,
                elm,
                elm_weight,
            )
        raise RuntimeError("fast_batch_beam_search requires fallback for elm/training mode")

    B = int(beam_size)
    N, Ti, H = encoder_outputs.size()
    device = encoder_outputs.device
    dtype = encoder_outputs.dtype
    maxlen = int(decode_max_len) if decode_max_len > 0 else int(Ti)
    assert eos_penalty > 0.0

    if maxlen <= 0:
        empty = torch.empty(0, dtype=torch.long, device=device)
        nan_conf = torch.tensor(float("nan"), dtype=torch.float32, device=device)
        return [
            [{"yseq": empty, "confidence": nan_conf} for _ in range(int(nbest))]
            for _ in range(N)
        ]

    n_layers = int(decoder.n_layers)
    first_attn = decoder.layer_stack[0].self_attn
    n_head = int(first_attn.n_head)
    d_k = int(first_attn.d_k)
    chunk_size = max(1, int(kv_chunk_size))
    check_interval = max(1, int(sync_every))

    with torch.no_grad():
        # Precompute Cross-Attention K/V once on [N, n_head, Ti, d_k] (shared across B beams).
        cross_k_list: list[Any] = []
        cross_v_list: list[Any] = []
        for layer in decoder.layer_stack:
            ca = layer.cross_attn
            kc = ca.w_ks(encoder_outputs).view(N, Ti, n_head, d_k).transpose(1, 2).contiguous()
            vc = ca.w_vs(encoder_outputs).view(N, Ti, n_head, d_k).transpose(1, 2).contiguous()
            cross_k_list.append(kc)
            cross_v_list.append(vc)

        # Bool attention mask for SDPA: True = attend, False = masked, shape [N, 1, 1, Ti].
        src_mask_bool = src_masks.bool().unsqueeze(1)

        t_ys = torch.full((N * B, 1), decoder.sos_id, dtype=torch.long, device=device)
        scores = torch.full((N, B), -decoder.INF, dtype=torch.float32, device=device)
        scores[:, 0] = 0.0
        scores = scores.view(N * B, 1)

        is_finished = torch.zeros((N * B, 1), dtype=torch.bool, device=device)
        finished_mask_score = torch.full((1, B), -decoder.INF, dtype=torch.float32, device=device)
        finished_mask_score[0, 0] = 0.0
        stride = (
            (B * torch.arange(N, device=device, dtype=torch.long))
            .view(N, 1)
            .expand(N, B)
            .reshape(N * B)
        )
        pe_buf = decoder.positional_encoding.pe.to(device=device, dtype=dtype)

        # Chunked dynamic KV-cache & history buffers to avoid maxlen=Ti peak VRAM bloat.
        cap = min(maxlen, chunk_size)
        self_k_caches = [
            torch.empty((N * B, n_head, cap, d_k), dtype=dtype, device=device)
            for _ in range(n_layers)
        ]
        self_v_caches = [
            torch.empty((N * B, n_head, cap, d_k), dtype=dtype, device=device)
            for _ in range(n_layers)
        ]
        ys_buf = torch.full((N * B, cap + 1), decoder.eos_id, dtype=torch.long, device=device)
        ys_buf[:, 0] = decoder.sos_id
        conf_buf = torch.zeros((N * B, cap + 1), dtype=torch.float32, device=device)
        actual_steps = 0

        for t in range(maxlen):
            if t >= cap:
                new_cap = min(maxlen, cap + chunk_size)
                for l_idx in range(n_layers):
                    new_k = torch.empty((N * B, n_head, new_cap, d_k), dtype=dtype, device=device)
                    new_k[:, :, :t, :] = self_k_caches[l_idx][:, :, :t, :]
                    self_k_caches[l_idx] = new_k

                    new_v = torch.empty((N * B, n_head, new_cap, d_k), dtype=dtype, device=device)
                    new_v[:, :, :t, :] = self_v_caches[l_idx][:, :, :t, :]
                    self_v_caches[l_idx] = new_v

                new_ys = torch.full(
                    (N * B, new_cap + 1),
                    decoder.eos_id,
                    dtype=torch.long,
                    device=device,
                )
                new_ys[:, : t + 1] = ys_buf[:, : t + 1]
                ys_buf = new_ys

                new_conf = torch.zeros((N * B, new_cap + 1), dtype=torch.float32, device=device)
                new_conf[:, : t + 1] = conf_buf[:, : t + 1]
                conf_buf = new_conf
                cap = new_cap

            x = decoder.tgt_word_emb(t_ys) * decoder.scale + pe_buf[:, t : t + 1, :]
            t1 = t + 1

            for l_idx, layer in enumerate(decoder.layer_stack):
                # 1. Incremental Self-Attention with true KV cache.
                residual = x
                xn = layer.self_attn_norm(x)
                sa = layer.self_attn
                q = sa.w_qs(xn).view(N * B, 1, n_head, d_k).transpose(1, 2)
                kn = sa.w_ks(xn).view(N * B, 1, n_head, d_k).transpose(1, 2)
                vn = sa.w_vs(xn).view(N * B, 1, n_head, d_k).transpose(1, 2)
                self_k_caches[l_idx][:, :, t:t1, :] = kn
                self_v_caches[l_idx][:, :, t:t1, :] = vn
                k_full = self_k_caches[l_idx][:, :, :t1, :]
                v_full = self_v_caches[l_idx][:, :, :t1, :]

                sa_out = F.scaled_dot_product_attention(q, k_full, v_full)
                sa_out = sa_out.transpose(1, 2).contiguous().view(N * B, 1, H)
                x = residual + sa.fc(sa_out)

                # 2. Cross-Attention sharing [N, n_head, Ti, d_k] across all B beams.
                residual = x
                xn = layer.cross_attn_norm(x)
                ca = layer.cross_attn
                qc = ca.w_qs(xn).view(N, B, n_head, d_k).transpose(1, 2)
                ca_out = F.scaled_dot_product_attention(
                    qc,
                    cross_k_list[l_idx],
                    cross_v_list[l_idx],
                    attn_mask=src_mask_bool,
                )
                ca_out = ca_out.transpose(1, 2).contiguous().view(N * B, 1, H)
                x = residual + ca.fc(ca_out)

                # 3. Positionwise FFN.
                residual = x
                x = residual + layer.mlp(layer.mlp_norm(x))

            dec_last = decoder.layer_norm_out(x).squeeze(1)
            t_logit = decoder.tgt_word_prj(dec_last)
            t_scores = F.log_softmax(t_logit.float() / softmax_smoothing, dim=-1)

            if eos_penalty != 1.0:
                t_scores[:, decoder.eos_id] *= eos_penalty

            t_topB_scores, t_topB_ys = torch.topk(t_scores, k=B, dim=1)
            t_topB_scores = torch.where(is_finished, finished_mask_score, t_topB_scores)
            t_topB_ys = torch.where(is_finished, decoder.eos_id, t_topB_ys)

            scores = (scores + t_topB_scores).view(N, B * B)
            scores, topB_score_ids = torch.topk(scores, k=B, dim=1)
            scores = scores.view(-1, 1)

            t_ys = torch.gather(
                t_topB_ys.view(N, B * B),
                dim=1,
                index=topB_score_ids,
            ).view(N * B, 1)
            t_conf = torch.exp(
                torch.gather(
                    t_topB_scores.view(N, B * B),
                    dim=1,
                    index=topB_score_ids,
                ).view(N * B, 1)
            )

            if B > 1:
                topB_row_in_B = torch.div(
                    topB_score_ids,
                    B,
                    rounding_mode="floor",
                ).view(N * B)
                topB_row = topB_row_in_B + stride
                ys_buf[:, :t1] = ys_buf[topB_row, :t1]
                conf_buf[:, :t1] = conf_buf[topB_row, :t1]
                for l_idx in range(n_layers):
                    self_k_caches[l_idx][:, :, :t1, :] = self_k_caches[l_idx][
                        topB_row, :, :t1, :
                    ]
                    self_v_caches[l_idx][:, :, :t1, :] = self_v_caches[l_idx][
                        topB_row, :, :t1, :
                    ]

            ys_buf[:, t1 : t1 + 1] = t_ys
            conf_buf[:, t1 : t1 + 1] = t_conf
            actual_steps = t1

            is_finished = t_ys.eq(decoder.eos_id)
            if ((t + 1) % check_interval == 0) or (t + 1 == maxlen):
                if is_finished.all().item():
                    break

        ys = ys_buf[:, : actual_steps + 1].view(N, B, -1)
        confidences = conf_buf[:, : actual_steps + 1]
        scores = scores.view(N, B)
        ys_lengths = torch.sum(torch.ne(ys, decoder.eos_id), dim=-1).int()
        if length_penalty > 0.0:
            penalty = torch.pow((5.0 + ys_lengths.float()) / 6.0, length_penalty)
            scores = scores / penalty
        _, nbest_ids = torch.topk(scores, k=int(nbest), dim=1)
        index = (
            nbest_ids + B * torch.arange(N, device=device, dtype=torch.long).view(N, 1)
        ).view(-1)
        nbest_ys = ys.view(N * B, -1)[index].view(N, nbest_ids.size(1), -1)
        nbest_ys_lengths = ys_lengths.view(N * B)[index].view(N, -1)
        nbest_confidences = confidences[index].view(N, nbest_ids.size(1), -1)

        nbest_hyps: list[list[dict[str, Any]]] = []
        lengths_cpu = nbest_ys_lengths.cpu().tolist()
        for n in range(N):
            n_hyps: list[dict[str, Any]] = []
            for i in range(nbest_ids.size(1)):
                length = int(lengths_cpu[n][i])
                conf = nbest_confidences[n, i, 1:length].mean()
                n_hyps.append({"yseq": nbest_ys[n, i, 1:length], "confidence": conf})
            nbest_hyps.append(n_hyps)
        return nbest_hyps


def install_fast_fbank_compat(asr: Any, device: str | Any) -> bool:
    """Replace ``asr.feat_extractor`` with GPU-accelerated torchaudio Kaldi fbank."""

    if not fast_aed_compat_enabled():
        return False
    orig = getattr(asr, "feat_extractor", None)
    if orig is None or getattr(orig, "_funasr_fast_fbank", False):
        return False
    wrapper = FastTorchaudioFeatExtractor(orig, device=device)
    wrapper._funasr_fast_fbank = True  # type: ignore[attr-defined]
    asr.feat_extractor = wrapper
    return True


def install_fast_decoder_compat(
    asr: Any,
    *,
    sync_every: int = 4,
    kv_chunk_size: int = 32,
) -> bool:
    """Patch ``asr.model.decoder.batch_beam_search`` with the fast KV-cache decoder."""

    if not fast_aed_compat_enabled():
        return False
    model = getattr(asr, "model", None)
    decoder = getattr(model, "decoder", None)
    orig_beam_search = getattr(decoder, "batch_beam_search", None)
    if decoder is None or not callable(orig_beam_search):
        return False
    if getattr(decoder, "_funasr_fast_decoder", False):
        return False

    @wraps(orig_beam_search)
    def wrapped_beam_search(
        encoder_outputs: Any,
        src_masks: Any,
        beam_size: int = 1,
        nbest: int = 1,
        decode_max_len: int = 0,
        softmax_smoothing: float = 1.0,
        length_penalty: float = 0.0,
        eos_penalty: float = 1.0,
        elm: Any = None,
        elm_weight: float = 0.0,
    ) -> list[list[dict[str, Any]]]:
        return fast_batch_beam_search(
            decoder,
            encoder_outputs,
            src_masks,
            beam_size=beam_size,
            nbest=nbest,
            decode_max_len=decode_max_len,
            softmax_smoothing=softmax_smoothing,
            length_penalty=length_penalty,
            eos_penalty=eos_penalty,
            elm=elm,
            elm_weight=elm_weight,
            sync_every=sync_every,
            kv_chunk_size=kv_chunk_size,
            fallback=orig_beam_search,
        )

    decoder.batch_beam_search = wrapped_beam_search
    decoder._funasr_fast_decoder = True
    return True


def install_fast_aed_compat(
    asr: Any,
    device: str | Any,
    *,
    sync_every: int = 4,
    kv_chunk_size: int = 32,
) -> dict[str, bool]:
    """Install both P0 AED accelerations (GPU fbank + fast KV-cache decoder)."""

    if getattr(asr, "asr_type", "aed") != "aed":
        return {"fast_fbank": False, "fast_decoder": False}
    return {
        "fast_fbank": install_fast_fbank_compat(asr, device=device),
        "fast_decoder": install_fast_decoder_compat(
            asr,
            sync_every=sync_every,
            kv_chunk_size=kv_chunk_size,
        ),
    }
