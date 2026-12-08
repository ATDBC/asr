from __future__ import annotations

from types import SimpleNamespace
import pytest

from funasr_transcriber.firered_compat import (
    FastTorchaudioFeatExtractor,
    bf16_forced_align_compatible,
    fast_aed_compat_enabled,
    fast_batch_beam_search,
    install_fast_aed_compat,
)


class _Tensor:
    def __init__(self, dtype: str):
        self.dtype = dtype
        self.float_calls = 0

    def float(self):
        self.float_calls += 1
        return _Tensor("float32")


def test_forced_align_wrapper_casts_only_bf16_log_probs():
    received = []

    def forced_align(log_probs, targets, **kwargs):
        received.append((log_probs, targets, kwargs))
        return "alignment"

    wrapped = bf16_forced_align_compatible(forced_align, bf16_dtype="bf16")
    bf16 = _Tensor("bf16")
    fp32 = _Tensor("float32")
    targets = object()

    assert wrapped(bf16, targets, blank=0) == "alignment"
    assert received[-1][0].dtype == "float32"
    assert received[-1][1] is targets
    assert received[-1][2] == {"blank": 0}
    assert bf16.float_calls == 1

    assert wrapped(fp32, targets, blank=0) == "alignment"
    assert received[-1][0] is fp32
    assert fp32.float_calls == 0


def test_fast_aed_compat_env_toggle(monkeypatch):
    monkeypatch.delenv("FUNASR_FIRERED_FAST_COMPAT", raising=False)
    assert fast_aed_compat_enabled() is True
    for off in ("0", "false", "OFF", "no"):
        monkeypatch.setenv("FUNASR_FIRERED_FAST_COMPAT", off)
        assert fast_aed_compat_enabled() is False
    monkeypatch.setenv("FUNASR_FIRERED_FAST_COMPAT", "1")
    assert fast_aed_compat_enabled() is True


def _build_tiny_firered_decoder(vocab: int = 12, d_model: int = 16, n_head: int = 4, n_layers: int = 2):
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    import torch.nn.functional as F

    class TinyMHA(nn.Module):
        def __init__(self):
            super().__init__()
            self.n_head = n_head
            self.d_k = d_model // n_head
            self.d_model = d_model
            self.w_qs = nn.Linear(d_model, d_model)
            self.w_ks = nn.Linear(d_model, d_model, bias=False)
            self.w_vs = nn.Linear(d_model, d_model)
            self.fc = nn.Linear(d_model, d_model)

        def forward(self, q, k, v, mask=None):
            bs = q.size(0)
            qh = self.w_qs(q).view(bs, -1, self.n_head, self.d_k).transpose(1, 2)
            kh = self.w_ks(k).view(bs, -1, self.n_head, self.d_k).transpose(1, 2)
            vh = self.w_vs(v).view(bs, -1, self.n_head, self.d_k).transpose(1, 2)
            attn = torch.matmul(qh, kh.transpose(2, 3)) / (self.d_k ** 0.5)
            if mask is not None:
                m = mask.unsqueeze(1).eq(0)
                attn = attn.masked_fill(m, float("-inf"))
                attn = torch.softmax(attn, dim=-1).masked_fill(m, 0.0)
            else:
                attn = torch.softmax(attn, dim=-1)
            out = torch.matmul(attn, vh).transpose(1, 2).contiguous().view(bs, -1, self.d_model)
            return self.fc(out)

    class TinyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn_norm = nn.LayerNorm(d_model)
            self.self_attn = TinyMHA()
            self.cross_attn_norm = nn.LayerNorm(d_model)
            self.cross_attn = TinyMHA()
            self.mlp_norm = nn.LayerNorm(d_model)
            self.mlp = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model))

        def forward(self, dec_input, enc_output, self_attn_mask, cross_attn_mask, cache=None):
            x = dec_input
            res = x
            x = self.self_attn_norm(x)
            if cache is not None:
                xq = x[:, -1:, :]
                res = res[:, -1:, :]
                self_attn_mask = self_attn_mask[:, -1:, :]
            else:
                xq = x
            x = res + self.self_attn(xq, x, x, mask=self_attn_mask)
            x = x + self.cross_attn(self.cross_attn_norm(x), enc_output, enc_output, mask=cross_attn_mask)
            x = x + self.mlp(self.mlp_norm(x))
            if cache is not None:
                x = torch.cat([cache, x], dim=1)
            return x

    class TinyPE(nn.Module):
        def __init__(self):
            super().__init__()
            pe = torch.randn(1, 64, d_model) * 0.1
            self.register_buffer("pe", pe)

        def forward(self, x):
            return self.pe[:, : x.size(1)]

    class TinyDecoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.INF = 1e10
            self.pad_id = 0
            self.sos_id = 1
            self.eos_id = 2
            self.n_layers = n_layers
            self.scale = d_model ** 0.5
            self.tgt_word_emb = nn.Embedding(vocab, d_model, padding_idx=0)
            self.positional_encoding = TinyPE()
            self.layer_stack = nn.ModuleList([TinyLayer() for _ in range(n_layers)])
            self.layer_norm_out = nn.LayerNorm(d_model)
            self.tgt_word_prj = nn.Linear(d_model, vocab, bias=False)
            self.tgt_word_prj.weight = self.tgt_word_emb.weight

        def batch_beam_search(
            self,
            encoder_outputs,
            src_masks,
            beam_size=1,
            nbest=1,
            decode_max_len=0,
            softmax_smoothing=1.0,
            length_penalty=0.0,
            eos_penalty=1.0,
            elm=None,
            elm_weight=0.0,
        ):
            B = beam_size
            N, Ti, H = encoder_outputs.size()
            maxlen = decode_max_len if decode_max_len > 0 else Ti
            enc = encoder_outputs.unsqueeze(1).repeat(1, B, 1, 1).view(N * B, Ti, H)
            smask = src_masks.unsqueeze(1).repeat(1, B, 1, 1).view(N * B, -1, Ti)
            ys = torch.ones(N * B, 1, dtype=torch.long).fill_(self.sos_id)
            confs = torch.zeros(N * B, 1)
            caches = [None] * self.n_layers
            scores = torch.tensor([0.0] + [-self.INF] * (B - 1)).repeat(N).view(N * B, 1)
            is_finished = torch.zeros_like(scores)
            for _ in range(maxlen):
                T = ys.size(1)
                tgt_mask = torch.tril(torch.ones(T, T, dtype=torch.uint8)).unsqueeze(0).expand(N * B, T, T)
                dec = self.tgt_word_emb(ys) * self.scale + self.positional_encoding(ys)
                for i, layer in enumerate(self.layer_stack):
                    dec = layer(dec, enc, tgt_mask, smask, cache=caches[i])
                    caches[i] = dec
                dec = self.layer_norm_out(dec)
                t_scores = F.log_softmax(self.tgt_word_prj(dec[:, -1]) / softmax_smoothing, dim=-1)
                if eos_penalty != 1.0:
                    t_scores[:, self.eos_id] *= eos_penalty
                top_s, top_y = torch.topk(t_scores, k=B, dim=1)
                mask_s = torch.tensor([0.0] + [-self.INF] * (B - 1)).view(1, B).repeat(N * B, 1)
                top_s = top_s * (1 - is_finished) + mask_s * is_finished
                top_y = top_y * (1 - is_finished.long()) + self.eos_id * is_finished.long()
                scores = (scores + top_s).view(N, B * B)
                scores, top_ids = torch.topk(scores, k=B, dim=1)
                scores = scores.view(-1, 1)
                stride = B * torch.arange(N).view(N, 1).repeat(1, B).view(N * B)
                row = torch.div(top_ids, B, rounding_mode="floor").view(N * B) + stride
                ys = torch.cat([ys[row], torch.gather(top_y.view(N, B * B), 1, top_ids).view(N * B, 1)], dim=1)
                t_conf = torch.exp(torch.gather(top_s.view(N, B * B), 1, top_ids).view(N * B, 1))
                confs = torch.cat([confs[row], t_conf], dim=1)
                caches = [c[row] for c in caches]
                is_finished = ys[:, -1:].eq(self.eos_id).float()
                if is_finished.sum().item() == N * B:
                    break
            scores = scores.view(N, B)
            ys = ys.view(N, B, -1)
            ys_lengths = torch.sum(torch.ne(ys, self.eos_id), dim=-1).int()
            if length_penalty > 0.0:
                scores = scores / torch.pow((5 + ys_lengths.float()) / 6.0, length_penalty)
            _, nbest_ids = torch.topk(scores, k=nbest, dim=1)
            idx = (nbest_ids + B * torch.arange(N).view(N, 1)).view(-1)
            nbest_ys = ys.view(N * B, -1)[idx].view(N, nbest, -1)
            nbest_lens = ys_lengths.view(N * B)[idx].view(N, -1)
            nbest_confs = confs[idx].view(N, nbest, -1)
            out = []
            for n in range(N):
                out.append([
                    {
                        "yseq": nbest_ys[n, i, 1 : nbest_lens[n, i]],
                        "confidence": nbest_confs[n, i, 1 : nbest_lens[n, i]].mean(),
                    }
                    for i in range(nbest)
                ])
            return out

    torch.manual_seed(42)
    dec = TinyDecoder().eval()
    return torch, dec


@pytest.mark.parametrize("beam_size", [1, 3])
@pytest.mark.parametrize("sync_every", [1, 4])
def test_fast_batch_beam_search_matches_reference_with_chunked_kv_cache(beam_size, sync_every):
    torch, dec = _build_tiny_firered_decoder()
    torch.manual_seed(7)
    enc_out = torch.randn(3, 11, 16)
    src_mask = torch.ones(3, 1, 11, dtype=torch.uint8)
    src_mask[1, 0, 7:] = 0
    src_mask[2, 0, 5:] = 0

    ref = dec.batch_beam_search(
        enc_out,
        src_mask,
        beam_size=beam_size,
        nbest=1,
        decode_max_len=11,
        softmax_smoothing=1.25,
        length_penalty=0.6,
        eos_penalty=1.0,
    )
    fast = fast_batch_beam_search(
        dec,
        enc_out,
        src_mask,
        beam_size=beam_size,
        nbest=1,
        decode_max_len=11,
        softmax_smoothing=1.25,
        length_penalty=0.6,
        eos_penalty=1.0,
        sync_every=sync_every,
        kv_chunk_size=3,  # forces multiple chunked KV-cache reallocations
    )

    assert len(fast) == len(ref) == 3
    for r_item, f_item in zip(ref, fast):
        assert torch.equal(f_item[0]["yseq"], r_item[0]["yseq"])
        if r_item[0]["yseq"].numel() > 0:
            assert torch.allclose(f_item[0]["confidence"], r_item[0]["confidence"], atol=1e-5)


def test_fast_batch_beam_search_falls_back_when_elm_is_set():
    torch, dec = _build_tiny_firered_decoder()
    enc_out = torch.randn(1, 5, 16)
    src_mask = torch.ones(1, 1, 5, dtype=torch.uint8)
    called = []

    def fallback(*args):
        called.append(args)
        return [[{"yseq": torch.tensor([3]), "confidence": torch.tensor(0.9)}]]

    out = fast_batch_beam_search(
        dec,
        enc_out,
        src_mask,
        beam_size=2,
        elm=object(),
        elm_weight=0.2,
        fallback=fallback,
    )
    assert len(called) == 1
    assert out[0][0]["yseq"].tolist() == [3]


def test_fast_torchaudio_feat_extractor_contract_and_short_skip():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchaudio")
    import numpy as np

    orig = SimpleNamespace(
        cmvn=SimpleNamespace(
            means=np.zeros(80, dtype=np.float32),
            inverse_std_variences=np.ones(80, dtype=np.float32),
        ),
        fbank=object(),
    )
    extractor = FastTorchaudioFeatExtractor(orig, device="cpu")

    # Empty batch
    assert extractor([], []) == (None, None, [], [], [])

    # Mix of ultra-short clip (skipped) and valid 1.0s & 0.5s clips
    rng = np.random.default_rng(0)
    short_wav = rng.integers(-1000, 1000, size=100, dtype=np.int16)
    wav_a = rng.integers(-1000, 1000, size=16000, dtype=np.int16)
    wav_b = rng.integers(-1000, 1000, size=8000, dtype=np.int16)
    feats, lengths, durs, out_wavs, out_uttids = extractor(
        [(16000, short_wav), (16000, wav_a), (16000, wav_b)],
        ["u_short", "u_a", "u_b"],
    )
    assert out_uttids == ["u_a", "u_b"]
    assert len(out_wavs) == 2
    assert durs == pytest.approx([1.0, 0.5])
    assert lengths.tolist() == [98, 48]
    assert tuple(feats.shape) == (2, 98, 80)
    assert feats.dtype == torch.float32
    # Padded tail of shorter utterance is zero-filled
    assert torch.all(feats[1, 48:, :] == 0.0)


def test_install_fast_aed_compat_idempotent_and_env_guard(monkeypatch):
    pytest.importorskip("torch")
    import numpy as np

    _, dec = _build_tiny_firered_decoder()
    orig_fe = SimpleNamespace(
        cmvn=SimpleNamespace(
            means=np.zeros(80, dtype=np.float32),
            inverse_std_variences=np.ones(80, dtype=np.float32),
        ),
        fbank=object(),
    )
    asr = SimpleNamespace(
        asr_type="aed",
        feat_extractor=orig_fe,
        model=SimpleNamespace(decoder=dec),
    )

    monkeypatch.setenv("FUNASR_FIRERED_FAST_COMPAT", "0")
    assert install_fast_aed_compat(asr, device="cpu") == {
        "fast_fbank": False,
        "fast_decoder": False,
    }
    assert asr.feat_extractor is orig_fe

    monkeypatch.setenv("FUNASR_FIRERED_FAST_COMPAT", "1")
    first = install_fast_aed_compat(asr, device="cpu")
    assert first == {"fast_fbank": True, "fast_decoder": True}
    assert isinstance(asr.feat_extractor, FastTorchaudioFeatExtractor)
    assert getattr(dec, "_funasr_fast_decoder", False) is True

    # Idempotent on second call
    second = install_fast_aed_compat(asr, device="cpu")
    assert second == {"fast_fbank": False, "fast_decoder": False}

    # Skips non-AED
    llm_asr = SimpleNamespace(asr_type="llm", feat_extractor=orig_fe, model=SimpleNamespace(decoder=dec))
    assert install_fast_aed_compat(llm_asr, device="cpu") == {
        "fast_fbank": False,
        "fast_decoder": False,
    }
