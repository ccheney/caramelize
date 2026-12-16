"""Cloudy's Caramel-2 MLX streaming implementation.

Copyright 2026 Cloudy Softwares Inc. (https://cloudy.so), Apache-2.0.
See THIRD_PARTY_CARAMEL2_LICENSE and THIRD_PARTY_CARAMEL2_NOTICE.
Source: https://huggingface.co/naklecha/caramel-2/blob/c9d3330b16626cbbf49339387c67386326aed792/caramel.py
SHA-256: d9950fcaf615df64dcf381fb87fc3a3ec9d662c6e0141121a87ee43009bae47b

Caramel Live changes: retain the streaming path only. Omit the command line,
file output, offline candidate ranking and offline mastering, and their dependencies.
Preserves exact upstream precision (unquantized bfloat16 acoustic model, float32
vocoder, 16-step flow matching) with lossless Apple Silicon optimizations:
2D GEMM flattening, fused multi-step ODE compilation, O(1) KV slice_update +
fast RoPE/RMSNorm, async GPU pipelining, style KV prefix caching, and adaptive
first-chunk TTFA.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT if (ROOT / "model.safetensors").exists() else ROOT / "weights"
VOICES = ("caramel-2-female", "caramel-2-male")
STYLES = {
    "normal": "",
    "thinking": "thoughtful and warm, speaking clearly with little pauses",
    "happy": "warm, smiling, cheerful tone",
    "excited": "joyful, warm and animated, speaking clearly at an easy pace",
    "serious": "serious, lower pitched, slow and restrained",
    "shout": "shouting loudly, projecting the voice over a long distance",
}
SCHEDULES = {
    "cosine125_180": ("cosine", 1.25, 1.80),
    "cosine130_185": ("cosine", 1.30, 1.85),
    "linear120_185": ("linear", 1.20, 1.85),
    "flat125": ("flat", 1.25, 1.25),
}
SAMPLE_RATE = 48000

BOS_ID = 1
AUDIO_START_ID = 101
PAUSE_TOKENS = {"<p:200>": 73442, "<p:500>": 73443, "<p:900>": 73444}
PAUSE_RE = re.compile("(" + "|".join(map(re.escape, PAUSE_TOKENS)) + ")")
_WHITESPACE_RE = re.compile(r"\s+")

_COMPUTE_DTYPE = mx.bfloat16


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

class CaramelTokenizer:
    def __init__(self, path: Path):
        self._tok = Tokenizer.from_file(str(path))

    def encode(self, text: str) -> List[int]:
        text = _WHITESPACE_RE.sub(" ", text.strip())
        if not text:
            raise ValueError("Input text cannot be empty.")
        ids = [BOS_ID]
        if "<p:" not in text:
            ids.extend(self._tok.encode(text, add_special_tokens=False).ids)
            return ids
        for chunk in PAUSE_RE.split(text):
            if chunk in PAUSE_TOKENS:
                ids.append(PAUSE_TOKENS[chunk])
            elif chunk.strip():
                ids.extend(self._tok.encode(chunk.strip(), add_special_tokens=False).ids)
        return ids


# ---------------------------------------------------------------------------
# Caramel-2 Transformer Backbone
# ---------------------------------------------------------------------------

def _rotate_half(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _apply_rope(q: mx.array, k: mx.array, cos: mx.array, sin: mx.array) -> Tuple[mx.array, mx.array]:
    dtype = q.dtype
    qf, kf = q.astype(mx.float32), k.astype(mx.float32)
    return ((qf * cos) + (_rotate_half(qf) * sin)).astype(dtype), ((kf * cos) + (_rotate_half(kf) * sin)).astype(dtype)


class RotaryTable:
    def __init__(self, head_dim: int, theta: float, max_pos: int, orig_max_pos: int,
                 short_factor: List[float], long_factor: List[float], cache_len: int):
        self.head_dim = head_dim
        scale = max_pos / orig_max_pos
        factor = math.sqrt(1.0 + math.log(scale) / math.log(orig_max_pos))
        ext = np.array(long_factor if max_pos > orig_max_pos else short_factor, dtype=np.float32)
        self.use_fast = abs(factor - 1.0) < 1e-6
        if self.use_fast:
            freqs = ext * (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
            self.freqs: Optional[mx.array] = mx.array(freqs, dtype=mx.float32)
            self.cos = None
            self.sin = None
        else:
            inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
            freqs_t = np.outer(np.arange(cache_len, dtype=np.float32), 1.0 / ext) * inv_freq
            angles = np.concatenate([freqs_t, freqs_t], axis=-1)
            self.freqs = None
            self.cos = mx.array(np.cos(angles) * factor, dtype=mx.float32)
            self.sin = mx.array(np.sin(angles) * factor, dtype=mx.float32)

    def apply_one(self, t: mx.array, offset: int | mx.array = 0) -> mx.array:
        if self.use_fast:
            return mx.fast.rope(t, self.head_dim, traditional=False, base=None, scale=1.0, offset=offset, freqs=self.freqs)
        assert self.cos is not None and self.sin is not None
        if isinstance(offset, mx.array):
            cos, sin = self.cos[offset][None, None, None, :], self.sin[offset][None, None, None, :]
        else:
            length = t.shape[2]
            cos, sin = self.cos[offset:offset + length], self.sin[offset:offset + length]
        dtype = t.dtype
        tf = t.astype(mx.float32)
        return ((tf * cos) + (_rotate_half(tf) * sin)).astype(dtype)

    def apply(self, q: mx.array, k: mx.array, offset: int | mx.array = 0) -> Tuple[mx.array, mx.array]:
        return self.apply_one(q, offset), self.apply_one(k, offset)


class Attention(nn.Module):
    def __init__(self, hidden: int, heads: int, kv_heads: int, head_dim: int):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.q_dim = heads * head_dim
        self.kv_dim = kv_heads * head_dim
        self.scale = head_dim ** -0.5
        self.qkv_proj = nn.Linear(hidden, self.q_dim + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, hidden, bias=False)

    def __call__(self, x: mx.array, rope: Optional[RotaryTable], causal: bool,
                 past_kv: Optional[Tuple[mx.array, mx.array]] = None, pos_offset: int = 0,
                 out_slice: Optional[Tuple[int, int]] = None):
        B, L, D = x.shape
        # Flatten (B, L, D) -> (B*L, D) so MLX hits 2D QMM/GEMM kernels instead of 3D batched tiles.
        qkv = self.qkv_proj(x.reshape(B * L, D)).reshape(B, L, -1)
        q, k, v = mx.split(qkv, [self.q_dim, self.q_dim + self.kv_dim], axis=-1)
        k = k.reshape(B, L, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, L, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        if out_slice is not None:
            s0, s1 = out_slice
            Lq = s1 - s0
            q = q[:, s0:s1, :].reshape(B, Lq, self.heads, self.head_dim).transpose(0, 2, 1, 3)
            if rope is not None:
                q = rope.apply_one(q, pos_offset + s0)
                k = rope.apply_one(k, pos_offset)
        else:
            Lq = L
            q = q.reshape(B, L, self.heads, self.head_dim).transpose(0, 2, 1, 3)
            if rope is not None:
                q, k = rope.apply(q, k, pos_offset)
        if past_kv is not None:
            k = mx.concatenate([past_kv[0], k], axis=2)
            v = mx.concatenate([past_kv[1], v], axis=2)
        mask = "causal" if (causal and (L > 1 or past_kv is not None)) else None
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B * Lq, self.q_dim)).reshape(B, Lq, D), (k, v)

    def step(self, x: mx.array, rope: Optional[RotaryTable],
             kc: mx.array, vc: mx.array, pos: mx.array, pos_idx: mx.array, mask: mx.array):
        B = x.shape[0]
        q, k, v = mx.split(self.qkv_proj(x), [self.q_dim, self.q_dim + self.kv_dim], axis=-1)
        q = q.reshape(B, 1, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, 1, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, 1, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        if rope is not None:
            q, k = rope.apply(q, k, pos)
        kc = mx.slice_update(kc, k, pos_idx, axes=[2])
        vc = mx.slice_update(vc, v, pos_idx, axes=[2])
        out = mx.fast.scaled_dot_product_attention(q, kc, vc, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, 1, self.q_dim)), kc, vc


class SwiGLU(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.intermediate = intermediate
        self.gate_up_proj = nn.Linear(hidden, 2 * intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        if x.ndim == 3 and (x.shape[0] > 1 or x.shape[1] > 1):
            B, L, D = x.shape
            g, u = mx.split(self.gate_up_proj(x.reshape(B * L, D)), [self.intermediate], axis=-1)
            return self.down_proj(nn.silu(g) * u).reshape(B, L, D)
        g, u = mx.split(self.gate_up_proj(x), [self.intermediate], axis=-1)
        return self.down_proj(nn.silu(g) * u)


class TransformerBlock(nn.Module):
    def __init__(self, hidden: int, intermediate: int, heads: int, kv_heads: int, head_dim: int, eps: float):
        super().__init__()
        self.self_attn = Attention(hidden, heads, kv_heads, head_dim)
        self.mlp = SwiGLU(hidden, intermediate)
        self.input_layernorm = nn.RMSNorm(hidden, eps=eps)
        self.post_attention_layernorm = nn.RMSNorm(hidden, eps=eps)
        self._eps = eps

    def __call__(self, x: mx.array, rope: Optional[RotaryTable], causal: bool,
                 past_kv: Optional[Tuple[mx.array, mx.array]] = None, pos_offset: int = 0,
                 out_slice: Optional[Tuple[int, int]] = None):
        xn = mx.fast.rms_norm(x, self.input_layernorm.weight, self._eps)
        h, kv = self.self_attn(xn, rope, causal, past_kv, pos_offset, out_slice=out_slice)
        x = (x[:, out_slice[0]:out_slice[1], :] if out_slice is not None else x) + h
        mn = mx.fast.rms_norm(x, self.post_attention_layernorm.weight, self._eps)
        return x + self.mlp(mn), kv

    def step(self, x: mx.array, rope: Optional[RotaryTable], kc: mx.array, vc: mx.array,
             pos: mx.array, pos_idx: mx.array, mask: mx.array):
        xn = mx.fast.rms_norm(x, self.input_layernorm.weight, self._eps)
        h, kc, vc = self.self_attn.step(xn, rope, kc, vc, pos, pos_idx, mask)
        x = x + h
        mn = mx.fast.rms_norm(x, self.post_attention_layernorm.weight, self._eps)
        return x + self.mlp(mn), kc, vc


class TransformerStack(nn.Module):
    def __init__(self, hidden: int, intermediate: int, layers: int, heads: int, kv_heads: int,
                 head_dim: int, eps: float, vocab_size: int = 0, rope: Optional[RotaryTable] = None):
        super().__init__()
        if vocab_size > 0:
            self.embed_tokens = nn.Embedding(vocab_size, hidden)
        self.layers = [TransformerBlock(hidden, intermediate, heads, kv_heads, head_dim, eps) for _ in range(layers)]
        self.norm = nn.RMSNorm(hidden, eps=eps)
        self._eps = eps
        self._rope = rope

    def __call__(self, x: mx.array, causal: bool = True,
                 past_kvs: Optional[Tuple[mx.array, mx.array]] = None, pos_offset: int = 0,
                 out_slice: Optional[Tuple[int, int]] = None):
        kvs = []
        last_idx = len(self.layers) - 1
        for i, layer in enumerate(self.layers):
            past = (past_kvs[0][i], past_kvs[1][i]) if past_kvs is not None else None
            sl = out_slice if (i == last_idx and out_slice is not None) else None
            x, kv = layer(x, self._rope, causal, past, pos_offset, out_slice=sl)
            kvs.append(kv)
        return mx.fast.rms_norm(x, self.norm.weight, self._eps), kvs

    def step(self, x: mx.array, kcs: List[mx.array], vcs: List[mx.array],
             pos: mx.array, pos_idx: mx.array, mask: mx.array):
        nks, nvs = [], []
        for i, layer in enumerate(self.layers):
            x, kc, vc = layer.step(x, self._rope, kcs[i], vcs[i], pos, pos_idx, mask)
            nks.append(kc)
            nvs.append(vc)
        return mx.fast.rms_norm(x, self.norm.weight, self._eps), nks, nvs


class BottleneckQuantizer(nn.Module):
    def __init__(self, dim: int, latent_dim: int, scale: int):
        super().__init__()
        self.scale = float(scale)
        self.in_proj = nn.Linear(dim, latent_dim, bias=True)
        self.out_proj = nn.Linear(latent_dim, dim, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        h = mx.tanh(self.in_proj(x))
        return self.out_proj(mx.round(h * self.scale) / self.scale)


class PatchEncoder(nn.Module):
    def __init__(self, cfg: dict, kv_heads: int, eps: float, rope: RotaryTable, feat_dim: int):
        super().__init__()
        h = cfg["hidden_size"]
        self.special_token = mx.zeros((1, 1, 1, h), dtype=_COMPUTE_DTYPE)
        self.in_proj = nn.Linear(feat_dim, h, bias=True)
        self.encoder = TransformerStack(h, cfg["intermediate_size"], cfg["num_layers"],
                                        cfg["num_heads"], kv_heads, cfg["head_dim"], eps, rope=rope)

    def __call__(self, x: mx.array) -> mx.array:
        B, T, P, _ = x.shape
        h = self.in_proj(x)
        cls = mx.broadcast_to(self.special_token.astype(h.dtype), (B, T, 1, h.shape[-1]))
        # Only token 0 (CLS) is read from the final encoder layer; skip tokens 1..P in layer N-1.
        out, _ = self.encoder(
            mx.concatenate([cls, h], axis=2).reshape(B * T, P + 1, h.shape[-1]),
            causal=False,
            out_slice=(0, 1),
        )
        return out[:, 0, :].reshape(B, T, -1)


class TimeMLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(dim, dim, bias=True)
        self.linear_2 = nn.Linear(dim, dim, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear_2(nn.silu(self.linear_1(x)))


class FlowEstimator(nn.Module):
    def __init__(self, cfg: dict, kv_heads: int, eps: float, rope: RotaryTable, feat_dim: int):
        super().__init__()
        h = cfg["hidden_size"]
        self.hidden = h
        self.in_proj = nn.Linear(feat_dim, h, bias=True)
        self.cond_proj = nn.Linear(feat_dim, h, bias=True)
        self.out_proj = nn.Linear(h, feat_dim, bias=True)
        self.time_mlp = TimeMLP(h)
        self.delta_time_mlp = TimeMLP(h)
        self.decoder = TransformerStack(h, cfg["intermediate_size"], cfg["num_layers"],
                                        cfg["num_heads"], kv_heads, cfg["head_dim"], eps, rope=rope)

    def _sin_emb(self, val: float) -> mx.array:
        half = self.hidden // 2
        freq = np.exp(np.arange(half, dtype=np.float32) * -(math.log(10000.0) / (half - 1)))
        ang = 1000.0 * float(val) * freq
        return mx.array(np.concatenate([np.sin(ang), np.cos(ang)])[None, :], dtype=_COMPUTE_DTYPE)

    def time_table(self, t_span: np.ndarray) -> mx.array:
        dt0 = self.delta_time_mlp(self._sin_emb(0.0))
        table = mx.stack([self.time_mlp(self._sin_emb(float(t))) + dt0 for t in t_span[:-1]], axis=0)[:, :, None, :]
        mx.eval(table)
        return table

    def velocity(self, x: mx.array, both_mu: mx.array, t_emb: mx.array, both_cond: mx.array) -> mx.array:
        xp = self.in_proj(x)
        seq = mx.concatenate([both_mu, mx.broadcast_to(t_emb, (both_mu.shape[0], 1, self.hidden)), both_cond,
                              mx.concatenate([xp, xp], axis=0)], axis=1)
        # Only the trailing patch tokens are projected to velocity; skip prefix tokens in layer N-1.
        start = both_cond.shape[1] + both_mu.shape[1] + 1
        hidden, _ = self.decoder(seq, causal=False, out_slice=(start, seq.shape[1]))
        return self.out_proj(hidden)


class CaramelAcousticModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        b = cfg["backbone"]
        lm_rope = RotaryTable(b["head_dim"], b["rope_theta"], b["max_pos"], b["rope_orig_max_pos"],
                              b["rope_short_factor"], b["rope_long_factor"], cfg["max_length"])
        local_rope = RotaryTable(cfg["flow"]["head_dim"], b["rope_theta"], b["max_pos"], b["rope_orig_max_pos"],
                                 b["rope_short_factor"], b["rope_long_factor"], 64)
        self.base_lm = TransformerStack(b["hidden_size"], b["intermediate_size"], b["num_layers"],
                                        b["num_heads"], b["num_kv_heads"], b["head_dim"], b["rms_eps"],
                                        vocab_size=b["vocab_size"], rope=lm_rope)
        self.residual_lm = TransformerStack(b["hidden_size"], b["intermediate_size"], b["residual_layers"],
                                            b["num_heads"], b["num_kv_heads"], b["head_dim"], b["rms_eps"],
                                            rope=None if b["residual_no_rope"] else lm_rope)
        self.feat_encoder = PatchEncoder(cfg["encoder"], b["num_kv_heads"], b["rms_eps"], local_rope, cfg["feat_dim"])
        self.estimator = FlowEstimator(cfg["flow"], b["num_kv_heads"], b["rms_eps"], local_rope, cfg["feat_dim"])
        self.fsq_layer = BottleneckQuantizer(b["hidden_size"], cfg["fsq_dim"], cfg["fsq_scale"])
        self.enc_to_lm_proj = nn.Linear(cfg["encoder"]["hidden_size"], b["hidden_size"], bias=True)
        self.lm_to_dit_proj = nn.Linear(b["hidden_size"], cfg["flow"]["hidden_size"], bias=True)
        self.res_to_dit_proj = nn.Linear(b["hidden_size"], cfg["flow"]["hidden_size"], bias=True)
        self.fusion_concat_proj = nn.Linear(b["hidden_size"] * 2, b["hidden_size"], bias=True)
        self.stop_proj = nn.Linear(b["hidden_size"], b["hidden_size"], bias=True)
        self.stop_head = nn.Linear(b["hidden_size"], 2, bias=False)

    def load_checkpoint(self, path: Path) -> None:
        raw = mx.load(str(path))
        # Fuse projection weights directly while popping from raw so we never
        # hold three full 2.2 GB copies simultaneously in peak Metal memory.
        fused: dict[str, mx.array] = {}
        for k in list(raw.keys()):
            if k not in raw:
                continue
            dst = k[len("feat_decoder."):] if k.startswith("feat_decoder.estimator.") else k
            if dst.endswith(".self_attn.q_proj.weight"):
                src_pre = k[:-len("q_proj.weight")]
                dst_pre = dst[:-len("q_proj.weight")]
                qw = raw.pop(src_pre + "q_proj.weight").astype(_COMPUTE_DTYPE)
                kw = raw.pop(src_pre + "k_proj.weight").astype(_COMPUTE_DTYPE)
                vw = raw.pop(src_pre + "v_proj.weight").astype(_COMPUTE_DTYPE)
                fused[dst_pre + "qkv_proj.weight"] = mx.concatenate([qw, kw, vw], axis=0)
            elif dst.endswith(".mlp.gate_proj.weight"):
                src_pre = k[:-len("gate_proj.weight")]
                dst_pre = dst[:-len("gate_proj.weight")]
                gw = raw.pop(src_pre + "gate_proj.weight").astype(_COMPUTE_DTYPE)
                uw = raw.pop(src_pre + "up_proj.weight").astype(_COMPUTE_DTYPE)
                fused[dst_pre + "gate_up_proj.weight"] = mx.concatenate([gw, uw], axis=0)
            elif not dst.endswith((".self_attn.k_proj.weight", ".self_attn.v_proj.weight", ".mlp.up_proj.weight")):
                fused[dst] = raw.pop(k).astype(_COMPUTE_DTYPE)
        del raw
        self.load_weights(list(fused.items()), strict=True)
        del fused
        mx.eval(self.parameters())
        mx.clear_cache()


# ---------------------------------------------------------------------------
# Caramel-2 Audio Vocoder
# ---------------------------------------------------------------------------

@mx.compile
def _snake(x: mx.array, a: mx.array, inv_a: mx.array) -> mx.array:
    s = mx.sin(a * x)
    return x + inv_a * (s * s)


def _cconv(x: mx.array, w: mx.array, b: mx.array, pad: int, dil: int = 1, groups: int = 1) -> mx.array:
    if pad > 0:
        x = mx.pad(x, [(0, 0), (pad, 0), (0, 0)])
    return mx.conv1d(x, w, stride=1, padding=0, dilation=dil, groups=groups) + b


class CaramelVocoder:
    def __init__(self, path: Path, rates: List[int]):
        dt = mx.float32
        raw = mx.load(str(path))
        sd = {k: v.astype(dt) for k, v in raw.items()}
        inv = lambda t: (1.0 / (t.astype(mx.float32) + 1e-9)).astype(dt)
        self.dtype = dt
        self.rates = rates
        self.in0_w, self.in0_b, self.in0_g = sd["in0.w"], sd["in0.b"], int(sd["in0.w"].shape[0])
        self.in1_w, self.in1_b = sd["in1.w"], sd["in1.b"]
        self.blocks = []
        eval_list: list[mx.array] = [self.in0_w, self.in0_b, self.in1_w, self.in1_b]
        for bi, stride in enumerate(rates):
            bp = f"b{bi}"
            pad = math.ceil(stride / 2)
            rus = []
            for ri, dil in enumerate((1, 3, 9)):
                rp = f"{bp}.r{ri}"
                a0, ia0 = sd[f"{rp}.a0"], inv(raw[f"{rp}.a0"])
                a2, ia2 = sd[f"{rp}.a2"], inv(raw[f"{rp}.a2"])
                w1, b1, w3, b3 = sd[f"{rp}.w1"], sd[f"{rp}.b1"], sd[f"{rp}.w3"], sd[f"{rp}.b3"]
                eval_list.extend((a0, ia0, w1, b1, a2, ia2, w3, b3))
                rus.append((a0, ia0, w1, b1, int(w1.shape[0]), dil, 6 * dil, a2, ia2, w3, b3))
            sr_s, sr_b = sd[f"{bp}.sr_scale"], sd[f"{bp}.sr_bias"]
            up_a, up_ia = sd[f"{bp}.up_a"], inv(raw[f"{bp}.up_a"])
            up_w, up_b = sd[f"{bp}.up_w"], sd[f"{bp}.up_b"]
            eval_list.extend((sr_s, sr_b, up_a, up_ia, up_w, up_b))
            self.blocks.append((sr_s, sr_b, up_a, up_ia, up_w, up_b, stride, pad * 2 - (stride % 2), rus))
        self.out_a, self.out_ia = sd["out.a"], inv(raw["out.a"])
        self.out_w, self.out_b = sd["out.w"], sd["out.b"]
        eval_list.extend((self.out_a, self.out_ia, self.out_w, self.out_b))
        mx.eval(*eval_list)

    def decode(self, latents: mx.array, state: Optional[dict] = None) -> np.ndarray:
        """Decode a full utterance or carry convolution history between live chunks."""
        dt = self.dtype

        def causal(key, x, w, b, pad, groups=1, dil=1):
            if state is not None:
                # The next chunk needs exactly the inputs covered by left padding.
                if key in state:
                    x = mx.concatenate([state[key], x], axis=1)
                else:
                    x = mx.pad(x, [(0, 0), (pad, 0), (0, 0)])
                state[key] = x[:, -pad:, :]
                pad = 0
            return _cconv(x, w, b, pad=pad, dil=dil, groups=groups)

        x = causal("in", latents.astype(dt), self.in0_w, self.in0_b, 6, self.in0_g)
        x = _cconv(x, self.in1_w, self.in1_b, pad=0)
        for i, (sr_s, sr_b, up_a, up_ia, up_w, up_b, stride, trim, rus) in enumerate(self.blocks):
            x = _snake(x * sr_s + sr_b, up_a, up_ia)
            x = mx.conv_transpose1d(x, up_w, stride=stride, padding=0)
            if state is not None and trim:
                # A transposed convolution overlaps the next block by one stride.
                # Accumulate that tail before bias or the nonlinear residual layers.
                tail = x[:, -trim:, :]
                x = x[:, :-trim, :]
                if i in state:
                    x = mx.concatenate([x[:, :trim, :] + state[i], x[:, trim:, :]], axis=1)
                state[i] = tail
            elif trim:
                x = x[:, :-trim, :]
            x = x + up_b
            for j, (a0, ia0, w1, b1, g1, dil, pad, a2, ia2, w3, b3) in enumerate(rus):
                y = causal((i, j), _snake(x, a0, ia0), w1, b1, pad, g1, dil)
                x = x + _cconv(_snake(y, a2, ia2), w3, b3, pad=0)
            if state is None:
                mx.eval(x)
        x = mx.tanh(causal("out", _snake(x, self.out_a, self.out_ia), self.out_w, self.out_b, 6))
        out = x[0, :, 0].astype(mx.float32)
        mx.eval(out, state or {})
        return np.array(out, dtype=np.float32)


# ---------------------------------------------------------------------------
# High-Level Caramel-2 Engine
# ---------------------------------------------------------------------------

def _guidance_schedule(n_steps: int, name: str = "cosine125_180") -> Tuple[np.ndarray, np.ndarray, int]:
    kind, lo, hi = SCHEDULES[name]
    t = np.linspace(1.0, 0.0, n_steps + 1, dtype=np.float32)
    t = t + (np.cos(math.pi / 2.0 * t) - 1.0 + t)
    zero = max(1, int((n_steps + 1) * 0.04))
    w = [0.0] * zero
    for i in range(n_steps - zero):
        u = i / max(1, n_steps - zero - 1)
        if kind == "cosine":
            u = (1.0 - math.cos(math.pi * u)) / 2.0
        elif kind == "flat":
            u = 0.0
        w.append(lo + (hi - lo) * u)
    return t, np.array(w, dtype=np.float32), zero


class CaramelEngine:
    def __init__(self, weights_dir: Path = WEIGHTS):
        self._stream = mx.new_stream(mx.gpu)
        self.cfg = json.loads((weights_dir / "config.json").read_text())
        self.patch_size = int(self.cfg["patch_size"])
        self.feat_dim = int(self.cfg["feat_dim"])
        self.max_length = int(self.cfg["max_length"])

        self.tokenizer = CaramelTokenizer(weights_dir / "tokenizer.json")
        with mx.stream(self._stream):
            raw_voices = mx.load(str(weights_dir / "voices.safetensors"))
            self.voices: Dict[str, Dict[str, mx.array]] = {
                v: {
                    "bk": raw_voices[f"{v}.bk"].astype(_COMPUTE_DTYPE),
                    "bv": raw_voices[f"{v}.bv"].astype(_COMPUTE_DTYPE),
                    "rk": raw_voices[f"{v}.rk"].astype(_COMPUTE_DTYPE),
                    "rv": raw_voices[f"{v}.rv"].astype(_COMPUTE_DTYPE),
                }
                for v in VOICES
                if f"{v}.bk" in raw_voices
            }
            mx.eval(*[arr for v in self.voices.values() for arr in v.values()])
            self.model = CaramelAcousticModel(self.cfg)
            self.model.load_checkpoint(weights_dir / "model.safetensors")
            self.vocoder = CaramelVocoder(weights_dir / "vocoder.safetensors", self.cfg["vocoder_rates"])

        self._flow_loops: Dict[Tuple[int, str], object] = {}
        self._ar_steps: Dict[Tuple[int, int], object] = {}
        self._sched_cache: Dict[Tuple[int, str], Tuple[mx.array, mx.array, mx.array, int]] = {}
        self._style_prefix_cache: Dict[Tuple[str, str], Tuple[List[int], List[mx.array], List[mx.array], List[mx.array], List[mx.array], int]] = {}
        self._zero_cond = mx.zeros((1, self.patch_size, self.feat_dim), dtype=_COMPUTE_DTYPE)
        mx.eval(self._zero_cond)

    def _get_schedule(self, n_steps: int, schedule: str = "cosine125_180"):
        key = (n_steps, schedule)
        if key not in self._sched_cache:
            t_span, w_np, zero = _guidance_schedule(n_steps, schedule)
            dts = mx.array(t_span[:-1] - t_span[1:], dtype=_COMPUTE_DTYPE)
            ws = mx.array(w_np, dtype=mx.float32)
            t_embs = self.model.estimator.time_table(t_span)
            mx.eval(dts, ws, t_embs)
            self._sched_cache[key] = (dts, ws, t_embs, zero)
        return self._sched_cache[key]

    def _get_flow_loop(self, steps: int, schedule: str):
        key = (steps, schedule)
        if key not in self._flow_loops:
            m = self.model
            est = m.estimator
            dts, ws, t_embs, zero = self._get_schedule(steps, schedule)

            def loop(x: mx.array, lm_h: mx.array, res_h: mx.array, prefix_cond: mx.array) -> mx.array:
                mu = mx.concatenate([m.lm_to_dit_proj(lm_h), m.res_to_dit_proj(res_h)], axis=-1).reshape(1, 2, -1)
                both_mu = mx.concatenate([mu, mx.zeros_like(mu)], axis=0)
                cp = est.cond_proj(prefix_cond)
                both_cond = mx.concatenate([cp, cp], axis=0)
                for j in range(zero, steps):
                    vel = est.velocity(x, both_mu, t_embs[j], both_cond)
                    pos_v, neg_v = vel[:1], vel[1:]
                    pf, nf = pos_v.astype(mx.float32).reshape(1, -1), neg_v.astype(mx.float32).reshape(1, -1)
                    st = mx.sum(pf * nf, axis=1, keepdims=True) / (mx.sum(nf * nf, axis=1, keepdims=True) + 1e-8)
                    base = neg_v * st.reshape(1, 1, 1).astype(pos_v.dtype)
                    guided = base + (ws[j] * (pos_v - base).astype(mx.float32)).astype(pos_v.dtype)
                    x = x - dts[j] * guided
                return x

            self._flow_loops[key] = mx.compile(loop)
        return self._flow_loops[key]

    def _get_ar_step(self, cache_len: int, batch_size: int = 1):
        key = (cache_len, batch_size)
        if key not in self._ar_steps:
            m = self.model
            nb, nr = len(m.base_lm.layers), len(m.residual_lm.layers)
            arange_cl = mx.arange(cache_len, dtype=mx.int32)
            mx.eval(arange_cl)

            def step(pred_feat, pos, *caches):
                bk, bv = list(caches[:nb]), list(caches[nb:2 * nb])
                rk, rv = list(caches[2 * nb:2 * nb + nr]), list(caches[2 * nb + nr:])
                emb = m.enc_to_lm_proj(m.feat_encoder(pred_feat[:, None, :, :]))
                pos_idx = pos.reshape(1)
                mask = (arange_cl <= pos)[None, None, None, :]
                nlm, nbk, nbv = m.base_lm.step(emb, bk, bv, pos, pos_idx, mask)
                nlm_q = m.fsq_layer(nlm)
                next_lm_h = nlm_q[:, 0, :]
                next_stop = mx.argmax(m.stop_head(nn.silu(m.stop_proj(next_lm_h))), axis=-1)
                rin = m.fusion_concat_proj(mx.concatenate([nlm_q, emb], axis=-1))
                nres, nrk, nrv = m.residual_lm.step(rin, rk, rv, pos, pos_idx, mask)
                return (next_stop, next_lm_h, nres[:, 0, :], *nbk, *nbv, *nrk, *nrv)

            self._ar_steps[key] = mx.compile(step)
        return self._ar_steps[key]

    def _get_style_prefix(self, voice: str, style: str):
        key = (voice, style)
        if key not in self._style_prefix_cache:
            v = self.voices[voice]
            ref_len = int(v["bk"].shape[3])
            style_ids = self.tokenizer.encode(f"({STYLES[style]})")
            m = self.model
            tok_mx = mx.array(np.array(style_ids, dtype=np.int32)[None, :], dtype=mx.int32)
            text_emb = m.base_lm.embed_tokens(tok_mx)
            enc_out, base_kvs = m.base_lm(text_emb, causal=True, past_kvs=(v["bk"], v["bv"]), pos_offset=ref_len)
            res_in = m.fusion_concat_proj(mx.concatenate([enc_out, mx.zeros_like(enc_out)], axis=-1))
            _, res_kvs = m.residual_lm(res_in, causal=True, past_kvs=(v["rk"], v["rv"]), pos_offset=ref_len)
            sbk = [kv[0] for kv in base_kvs]
            sbv = [kv[1] for kv in base_kvs]
            srk = [kv[0] for kv in res_kvs]
            srv = [kv[1] for kv in res_kvs]
            mx.eval(*sbk, *sbv, *srk, *srv)
            self._style_prefix_cache[key] = (style_ids, sbk, sbv, srk, srv, ref_len + len(style_ids))
        return self._style_prefix_cache[key]

    def _prepare_prefix(self, text: str, voice: str, style: str, schedule: str,
                        *, max_patches: Optional[int] = None, spoken_ids: Optional[List[int]] = None):
        if voice not in self.voices:
            raise ValueError(f"Unknown voice {voice!r}. Choose from: {', '.join(VOICES)}")
        if style not in STYLES:
            raise ValueError(f"Unknown tone {style!r}. Choose from: {', '.join(STYLES)}")
        if schedule not in SCHEDULES:
            raise ValueError(f"Unknown schedule {schedule!r}. Choose from: {', '.join(SCHEDULES)}")

        v = self.voices[voice]
        if STYLES[style]:
            prompt_text = f"({STYLES[style]}){text}"
            text_ids = self.tokenizer.encode(prompt_text) + [AUDIO_START_ID]
            style_ids, sbk, sbv, srk, srv, style_len = self._get_style_prefix(voice, style)
            if text_ids[:len(style_ids)] == style_ids and len(text_ids) > len(style_ids):
                past_base = (sbk, sbv)
                past_res = (srk, srv)
                pos_offset = style_len
                run_ids = text_ids[len(style_ids):]
            else:
                past_base = (v["bk"], v["bv"])
                past_res = (v["rk"], v["rv"])
                pos_offset = int(v["bk"].shape[3])
                run_ids = text_ids
        else:
            text_ids = (list(spoken_ids) if spoken_ids is not None else self.tokenizer.encode(text)) + [AUDIO_START_ID]
            past_base = (v["bk"], v["bv"])
            past_res = (v["rk"], v["rv"])
            pos_offset = int(v["bk"].shape[3])
            run_ids = text_ids

        prefix_len = pos_offset + len(run_ids)
        cap = min(4096, 6 * (len(text_ids) - 1) + 10)
        # Only tighten cap to max_patches when doing so avoids doubling cache_len past 512,
        # preserving exact upstream Box-Muller RNG prosody on ordinary clauses.
        if max_patches is not None and prefix_len + cap + 4 > 512:
            cap = min(cap, max_patches)
        cache_len = 512
        while cache_len < prefix_len + cap + 4:
            cache_len *= 2
        cache_len = min(cache_len, self.max_length)
        cap = min(cap, max(1, cache_len - prefix_len - 1))

        m = self.model
        tok_mx = mx.array(np.array(run_ids, dtype=np.int32)[None, :], dtype=mx.int32)
        text_emb = m.base_lm.embed_tokens(tok_mx)
        enc_out, base_kvs = m.base_lm(text_emb, causal=True, past_kvs=past_base, pos_offset=pos_offset)
        lm_h = enc_out[:, -1, :]

        res_in = m.fusion_concat_proj(mx.concatenate([enc_out, mx.zeros_like(enc_out)], axis=-1))
        res_out, res_kvs = m.residual_lm(res_in, causal=True, past_kvs=past_res, pos_offset=pos_offset)
        res_h = res_out[:, -1, :]

        pad = cache_len - prefix_len
        caches = (
            *[mx.pad(kv[0], [(0, 0), (0, 0), (0, pad), (0, 0)]) for kv in base_kvs],
            *[mx.pad(kv[1], [(0, 0), (0, 0), (0, pad), (0, 0)]) for kv in base_kvs],
            *[mx.pad(kv[0], [(0, 0), (0, 0), (0, pad), (0, 0)]) for kv in res_kvs],
            *[mx.pad(kv[1], [(0, 0), (0, 0), (0, pad), (0, 0)]) for kv in res_kvs],
        )
        return lm_h, res_h, self._zero_cond, caches, prefix_len, cap, cache_len

    def _patches(self, text: str, voice: str, seed: int, steps: int, style: str,
                 schedule: str, *, max_patches: Optional[int] = None,
                 spoken_ids: Optional[List[int]] = None) -> Iterator[mx.array]:
        with mx.stream(self._stream):
            lm_h, res_h, prefix_cond, caches, prefix_len, cap, cache_len = self._prepare_prefix(
                text, voice, style, schedule, max_patches=max_patches, spoken_ids=spoken_ids
            )
            flow_loop = self._get_flow_loop(steps, schedule)
            ar_step = self._get_ar_step(cache_len, 1)
            # Local deterministic PRNG key avoids mutating global MLX random state across threads.
            _, rng_key = mx.random.split(mx.random.key(int(seed)))
            noise = mx.random.normal((cap, 1, self.patch_size, self.feat_dim), dtype=_COMPUTE_DTYPE, key=rng_key)
            mx.async_eval(lm_h, res_h, noise, *caches)

            stop: Optional[mx.array] = None
            for i in range(cap):
                pred = flow_loop(noise[i], lm_h, res_h, prefix_cond)
                if i == 0:
                    mx.eval(pred)
                    is_last = (i == cap - 1)
                    if not is_last:
                        out = ar_step(pred, mx.array(prefix_len, dtype=mx.int32), *caches)
                        stop, lm_h, res_h, caches = out[0], out[1], out[2], out[3:]
                        prefix_cond = pred
                        mx.async_eval(stop, lm_h, res_h, *caches)
                    yield pred
                    if is_last:
                        break
                    continue

                mx.async_eval(pred)
                is_last = (i == cap - 1) or (i > 2 and stop is not None and int(stop[0].item()) == 1)
                if is_last:
                    mx.eval(pred)
                    yield pred
                    break

                out = ar_step(pred, mx.array(prefix_len + i, dtype=mx.int32), *caches)
                stop, lm_h, res_h, caches = out[0], out[1], out[2], out[3:]
                prefix_cond = pred
                mx.eval(pred)
                mx.async_eval(stop, lm_h, res_h, *caches)
                yield pred

    def decode_vocoder(self, latents: mx.array, state: Optional[dict] = None) -> np.ndarray:
        with mx.stream(self._stream):
            return self.vocoder.decode(latents, state)

    def stream(self, text: str, voice: str = VOICES[0]) -> Iterator[np.ndarray]:
        """Yield contiguous mono samples as the model speaks, without writing a file."""
        state: dict = {}
        pending: list[mx.array] = []
        emitted_chunks = 0
        for patch in self._patches(text, voice, 697, 16, "normal", "cosine125_180"):
            pending.append(patch)
            target = 1 if emitted_chunks == 0 else (2 if emitted_chunks == 1 else 4)
            if len(pending) == target:
                lat = pending[0] if len(pending) == 1 else mx.concatenate(pending, axis=1)
                yield self.decode_vocoder(lat, state)
                pending.clear()
                emitted_chunks += 1
        if pending:
            lat = pending[0] if len(pending) == 1 else mx.concatenate(pending, axis=1)
            yield self.decode_vocoder(lat, state)
