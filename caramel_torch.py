"""Caramel-2 on PyTorch (CUDA or CPU): a port of caramel.py, which needs MLX / Apple Silicon.

Same weights, same maths, same CLI flags. Random noise comes from torch, so a given
--seed gives a different take than the MLX version does.

    .venv/Scripts/python caramel_torch.py --voice caramel-2-male --tone serious -o hi.wav "Hello there."
"""

import argparse
import json
import math
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from scipy import ndimage, signal
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT if (ROOT / "model.safetensors").exists() else ROOT / "weights"
OUT_DIR = ROOT / "generations"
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


class CaramelTokenizer:
    def __init__(self, path: Path):
        self._tok = Tokenizer.from_file(str(path))

    def encode(self, text: str) -> List[int]:
        text = re.sub(r"\s+", " ", text.strip())
        if not text:
            raise ValueError("Input text cannot be empty.")
        ids = [BOS_ID]
        for chunk in PAUSE_RE.split(text):
            if chunk in PAUSE_TOKENS:
                ids.append(PAUSE_TOKENS[chunk])
            elif chunk.strip():
                ids.extend(self._tok.encode(chunk.strip(), add_special_tokens=False).ids)
        return ids


# ---------------------------------------------------------------------------
# Transformer backbone
# ---------------------------------------------------------------------------

def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def _apply_rope(q, k, cos, sin):
    dt = q.dtype
    qf, kf = q.float(), k.float()
    return ((qf * cos) + (_rotate_half(qf) * sin)).to(dt), ((kf * cos) + (_rotate_half(kf) * sin)).to(dt)


class RotaryTable:
    def __init__(self, head_dim, theta, max_pos, orig_max_pos, short_factor, long_factor, cache_len, device):
        scale = max_pos / orig_max_pos
        factor = math.sqrt(1.0 + math.log(scale) / math.log(orig_max_pos))
        inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
        ext = np.array(long_factor if max_pos > orig_max_pos else short_factor, dtype=np.float32)
        freqs = np.outer(np.arange(cache_len, dtype=np.float32), 1.0 / ext) * inv_freq
        angles = np.concatenate([freqs, freqs], axis=-1)
        self.cos = torch.tensor(np.cos(angles) * factor, dtype=torch.float32, device=device)
        self.sin = torch.tensor(np.sin(angles) * factor, dtype=torch.float32, device=device)

    def slice(self, length, offset=0):
        return self.cos[offset:offset + length], self.sin[offset:offset + length]

    def at(self, pos):
        # pos: 1-element int64 tensor on the device (graph-capturable)
        hd = self.cos.shape[-1]
        return self.cos.index_select(0, pos).view(1, 1, 1, hd), self.sin.index_select(0, pos).view(1, 1, 1, hd)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, hidden, heads, kv_heads, head_dim):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = heads, kv_heads, head_dim
        self.rep = heads // kv_heads
        self.q_dim, self.kv_dim = heads * head_dim, kv_heads * head_dim
        self.scale = head_dim ** -0.5
        self.qkv_proj = nn.Linear(hidden, self.q_dim + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, hidden, bias=False)

    def _qkv(self, x):
        B, L, _ = x.shape
        q, k, v = torch.split(self.qkv_proj(x), [self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = q.view(B, L, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.kv_heads, self.head_dim).transpose(1, 2)
        return q, k, v

    def _attend(self, q, k, v, mask):
        k = k.repeat_interleave(self.rep, dim=1)
        v = v.repeat_interleave(self.rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scale)
        B, _, L, _ = out.shape
        return self.o_proj(out.transpose(1, 2).reshape(B, L, self.q_dim))

    def forward(self, x, rope, causal, past_kv=None):
        q, k, v = self._qkv(x)
        if rope is not None:
            q, k = _apply_rope(q, k, *rope)
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        L, S = q.shape[2], k.shape[2]
        mask = None
        if causal and (L > 1 or past_kv is not None):
            # bottom-right aligned causal mask, as MLX's "causal" does when S > L
            mask = torch.ones(L, S, dtype=torch.bool, device=x.device).tril(S - L)
        return self._attend(q, k, v, mask), (k, v)

    def step(self, x, rope, kc, vc, pos, mask):
        q, k, v = self._qkv(x)
        if rope is not None:
            q, k = _apply_rope(q, k, *rope)
        kc.index_copy_(2, pos, k)
        vc.index_copy_(2, pos, v)
        return self._attend(q, kc, vc, mask)


class SwiGLU(nn.Module):
    def __init__(self, hidden, intermediate):
        super().__init__()
        self.intermediate = intermediate
        self.gate_up_proj = nn.Linear(hidden, 2 * intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x):
        g, u = torch.split(self.gate_up_proj(x), self.intermediate, dim=-1)
        return self.down_proj(F.silu(g) * u)


class TransformerBlock(nn.Module):
    def __init__(self, hidden, intermediate, heads, kv_heads, head_dim, eps):
        super().__init__()
        self.self_attn = Attention(hidden, heads, kv_heads, head_dim)
        self.mlp = SwiGLU(hidden, intermediate)
        self.input_layernorm = RMSNorm(hidden, eps)
        self.post_attention_layernorm = RMSNorm(hidden, eps)

    def forward(self, x, rope, causal, past_kv=None):
        h, kv = self.self_attn(self.input_layernorm(x), rope, causal, past_kv)
        x = x + h
        return x + self.mlp(self.post_attention_layernorm(x)), kv

    def step(self, x, rope, kc, vc, pos, mask):
        x = x + self.self_attn.step(self.input_layernorm(x), rope, kc, vc, pos, mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class TransformerStack(nn.Module):
    def __init__(self, hidden, intermediate, layers, heads, kv_heads, head_dim, eps, vocab_size=0, rope=None):
        super().__init__()
        if vocab_size > 0:
            self.embed_tokens = nn.Embedding(vocab_size, hidden)
        self.layers = nn.ModuleList(
            [TransformerBlock(hidden, intermediate, heads, kv_heads, head_dim, eps) for _ in range(layers)])
        self.norm = RMSNorm(hidden, eps)
        self._rope = rope

    def forward(self, x, causal=True, past_kvs=None, pos_offset=0):
        rope = self._rope.slice(x.shape[1], pos_offset) if self._rope is not None else None
        kvs = []
        for i, layer in enumerate(self.layers):
            past = (past_kvs[0][i], past_kvs[1][i]) if past_kvs is not None else None
            x, kv = layer(x, rope, causal, past)
            kvs.append(kv)
        return self.norm(x), kvs

    def step(self, x, kcs, vcs, pos, mask):
        rope = self._rope.at(pos) if self._rope is not None else None
        for i, layer in enumerate(self.layers):
            x = layer.step(x, rope, kcs[i], vcs[i], pos, mask)
        return self.norm(x)


class BottleneckQuantizer(nn.Module):
    def __init__(self, dim, latent_dim, scale):
        super().__init__()
        self.scale = float(scale)
        self.in_proj = nn.Linear(dim, latent_dim, bias=True)
        self.out_proj = nn.Linear(latent_dim, dim, bias=True)

    def forward(self, x):
        h = torch.tanh(self.in_proj(x))
        return self.out_proj(torch.round(h * self.scale) / self.scale)


class PatchEncoder(nn.Module):
    def __init__(self, cfg, kv_heads, eps, rope, feat_dim):
        super().__init__()
        h = cfg["hidden_size"]
        self.special_token = nn.Parameter(torch.zeros(1, 1, 1, h))
        self.in_proj = nn.Linear(feat_dim, h, bias=True)
        self.encoder = TransformerStack(h, cfg["intermediate_size"], cfg["num_layers"],
                                        cfg["num_heads"], kv_heads, cfg["head_dim"], eps, rope=rope)

    def forward(self, x):
        B, T, P, _ = x.shape
        h = self.in_proj(x)
        cls = self.special_token.to(h.dtype).expand(B, T, 1, h.shape[-1])
        out, _ = self.encoder(torch.cat([cls, h], dim=2).reshape(B * T, P + 1, h.shape[-1]), causal=False)
        return out[:, 0, :].reshape(B, T, -1)


class TimeMLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.linear_1 = nn.Linear(dim, dim, bias=True)
        self.linear_2 = nn.Linear(dim, dim, bias=True)

    def forward(self, x):
        return self.linear_2(F.silu(self.linear_1(x)))


class FlowEstimator(nn.Module):
    def __init__(self, cfg, kv_heads, eps, rope, feat_dim):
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

    def _sin_emb(self, val, dtype, device):
        half = self.hidden // 2
        freq = np.exp(np.arange(half, dtype=np.float32) * -(math.log(10000.0) / (half - 1)))
        ang = 1000.0 * float(val) * freq
        return torch.tensor(np.concatenate([np.sin(ang), np.cos(ang)])[None, :], dtype=dtype, device=device)

    def time_table(self, t_span, dtype, device):
        dt0 = self.delta_time_mlp(self._sin_emb(0.0, dtype, device))
        table = torch.stack([self.time_mlp(self._sin_emb(float(t), dtype, device)) + dt0 for t in t_span[:-1]], 0)
        return table[:, :, None, :]

    def velocity(self, x, both_mu, t_emb, both_cond):
        xp = self.in_proj(x)
        seq = torch.cat([both_mu, t_emb.expand(both_mu.shape[0], 1, self.hidden), both_cond,
                         torch.cat([xp, xp], dim=0)], dim=1)
        hidden, _ = self.decoder(seq, causal=False)
        return self.out_proj(hidden[:, both_cond.shape[1] + both_mu.shape[1] + 1:, :])


class CaramelAcousticModel(nn.Module):
    def __init__(self, cfg, device):
        super().__init__()
        b = cfg["backbone"]
        lm_rope = RotaryTable(b["head_dim"], b["rope_theta"], b["max_pos"], b["rope_orig_max_pos"],
                              b["rope_short_factor"], b["rope_long_factor"], cfg["max_length"], device)
        local_rope = RotaryTable(cfg["flow"]["head_dim"], b["rope_theta"], b["max_pos"], b["rope_orig_max_pos"],
                                 b["rope_short_factor"], b["rope_long_factor"], 64, device)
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

    def load_checkpoint(self, path: Path, dtype):
        raw = load_file(str(path))
        renamed = {(k[len("feat_decoder."):] if k.startswith("feat_decoder.estimator.") else k): v
                   for k, v in raw.items()}
        fused, consumed = {}, set()
        for k in list(renamed.keys()):
            if k in consumed:
                continue
            if k.endswith(".self_attn.q_proj.weight"):
                pre = k[:-len("q_proj.weight")]
                qk, kk, vk = pre + "q_proj.weight", pre + "k_proj.weight", pre + "v_proj.weight"
                fused[pre + "qkv_proj.weight"] = torch.cat([renamed[qk], renamed[kk], renamed[vk]], 0)
                consumed.update((qk, kk, vk))
            elif k.endswith(".mlp.gate_proj.weight"):
                pre = k[:-len("gate_proj.weight")]
                gk, uk = pre + "gate_proj.weight", pre + "up_proj.weight"
                fused[pre + "gate_up_proj.weight"] = torch.cat([renamed[gk], renamed[uk]], 0)
                consumed.update((gk, uk))
            elif not k.endswith((".self_attn.k_proj.weight", ".self_attn.v_proj.weight", ".mlp.up_proj.weight")):
                fused[k] = renamed[k]
        self.load_state_dict(fused, strict=True)
        self.to(dtype)


# ---------------------------------------------------------------------------
# Vocoder (channels-last like the MLX original; weights stored in MLX layout)
# ---------------------------------------------------------------------------

def _snake(x, a):
    s = torch.sin(a * x)
    return x + (1.0 / (a + 1e-9)) * (s * s)


def _cconv(x, w, b, pad, dil=1, groups=1):
    # x: (B, L, C); w: torch layout (out, in/groups, K)
    if pad > 0:
        x = F.pad(x, (0, 0, pad, 0))
    y = F.conv1d(x.transpose(1, 2), w, None, stride=1, padding=0, dilation=dil, groups=groups)
    return y.transpose(1, 2) + b


class CaramelVocoder:
    def __init__(self, path: Path, rates, device):
        sd = {k: v.float().to(device) for k, v in load_file(str(path)).items()}
        cw = lambda w: w.permute(0, 2, 1).contiguous()    # MLX conv1d (out,K,in/g) -> torch (out,in/g,K)
        tw = lambda w: w.permute(2, 0, 1).contiguous()    # MLX conv_t (out,K,in) -> torch (in,out,K)
        self.rates = rates
        self.in0_w, self.in0_b, self.in0_g = cw(sd["in0.w"]), sd["in0.b"], int(sd["in0.w"].shape[0])
        self.in1_w, self.in1_b = cw(sd["in1.w"]), sd["in1.b"]
        self.blocks = []
        for bi, stride in enumerate(rates):
            bp = f"b{bi}"
            pad = math.ceil(stride / 2)
            rus = []
            for ri, dil in enumerate((1, 3, 9)):
                rp = f"{bp}.r{ri}"
                rus.append((sd[f"{rp}.a0"], cw(sd[f"{rp}.w1"]), sd[f"{rp}.b1"], int(sd[f"{rp}.w1"].shape[0]),
                            dil, 6 * dil, sd[f"{rp}.a2"], cw(sd[f"{rp}.w3"]), sd[f"{rp}.b3"]))
            self.blocks.append((sd[f"{bp}.sr_scale"], sd[f"{bp}.sr_bias"], sd[f"{bp}.up_a"],
                                tw(sd[f"{bp}.up_w"]), sd[f"{bp}.up_b"], stride, pad * 2 - (stride % 2), rus))
        self.out_a, self.out_w, self.out_b = sd["out.a"], cw(sd["out.w"]), sd["out.b"]

    def decode(self, latents) -> np.ndarray:
        x = _cconv(latents.float(), self.in0_w, self.in0_b, 6, groups=self.in0_g)
        x = _cconv(x, self.in1_w, self.in1_b, pad=0)
        for sr_s, sr_b, up_a, up_w, up_b, stride, trim, rus in self.blocks:
            x = _snake(x * sr_s + sr_b, up_a)
            x = F.conv_transpose1d(x.transpose(1, 2), up_w, None, stride=stride, padding=0).transpose(1, 2)
            if trim:
                x = x[:, :-trim, :]
            x = x + up_b
            for a0, w1, b1, g1, dil, pad, a2, w3, b3 in rus:
                y = _cconv(_snake(x, a0), w1, b1, pad, dil, g1)
                x = x + _cconv(_snake(y, a2), w3, b3, pad=0)
        x = torch.tanh(_cconv(_snake(x, self.out_a), self.out_w, self.out_b, 6))
        return x[0, :, 0].float().cpu().numpy()


# ---------------------------------------------------------------------------
# Mastering and candidate scoring: copied unchanged from caramel.py (numpy only)
# ---------------------------------------------------------------------------

def _master_audio(audio: np.ndarray, rate: int = SAMPLE_RATE, target_lufs: float = -16.0, opus: bool = True) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float64)
    if np.max(np.abs(x)) < 0.001:
        return x.astype(np.float32)
    sos = signal.butter(2, 72, btype="highpass", fs=rate, output="sos")
    y = signal.sosfilt(sos, x)
    w = 2.0 * math.pi * 2700.0 / rate
    a = 10.0 ** (1.0 / 40.0)
    alpha = math.sin(w) / 1.6
    mid = -2.0 * math.cos(w)
    y = signal.lfilter([1.0 + alpha * a, mid, 1.0 - alpha * a],
                       [1.0 + alpha / a, mid, 1.0 - alpha / a], y)
    ffmpeg = shutil.which("ffmpeg") if opus else None
    if ffmpeg:
        scale = min(1.0, 0.80 / max(float(np.max(np.abs(y))), 1e-9))
        fmt = ["-f", "f32le", "-ar", str(rate), "-ac", "1"]
        ff = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error"]
        enc = subprocess.check_output(
            ff + fmt + ["-i", "-", "-c:a", "libopus", "-application", "voip", "-b:a", "48k",
                        "-frame_duration", "20", "-vbr", "on", "-f", "ogg", "-"],
            input=(y * scale).astype("<f4").tobytes(),
        )
        dec = subprocess.check_output(ff + ["-f", "ogg", "-c:a", "libopus", "-i", "-"] + fmt + ["-"], input=enc)
        y = np.frombuffer(dec, "<f4").astype(np.float64)[:len(y)] / scale
    padded = np.pad(y, (0, max(0, round(rate * 0.4) - len(y))))
    with np.errstate(divide="ignore", invalid="ignore"):
        before = float(pyln.Meter(rate).integrated_loudness(padded))
    gain = min(24.0, target_lufs - before) if (np.isfinite(before) and before > -55.0) else 0.0
    size = rate // 1000
    peaks = np.maximum.reduceat(np.abs(y), np.arange(0, len(y), size))
    ceiling = 10.0 ** (-1.35 / 20.0)
    for _ in range(3):
        factor = 10.0 ** (gain / 20.0)
        trim = np.minimum(0.0, 20.0 * np.log10(ceiling / np.maximum(peaks * factor, 1e-9)))
        if trim.min() < 0.0:
            held = ndimage.minimum_filter1d(trim, 45, origin=10, mode="nearest")
            smooth = ndimage.gaussian_filter1d(held, 4, truncate=2.5, mode="nearest")
            env = np.interp(np.arange(len(y)) / size, np.arange(len(smooth)), smooth)
            out = y * (10.0 ** ((gain + env) / 20.0))
        else:
            out = y * factor
        out_pad = np.pad(out, (0, max(0, round(rate * 0.4) - len(out))))
        with np.errstate(divide="ignore", invalid="ignore"):
            after = float(pyln.Meter(rate).integrated_loudness(out_pad))
        if not np.isfinite(after) or not np.isfinite(before) or before <= -55.0 or gain >= 24.0 or (target_lufs - after) < 0.06:
            break
        gain = min(24.0, gain + target_lufs - after)
    peak = float(np.max(np.abs(out)))
    if peak > ceiling:
        out = out * (ceiling / peak)
    return out.astype(np.float32)


def _guidance_schedule(n_steps, name="cosine125_180"):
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


def _score_candidates(candidates: list, ref_feat: np.ndarray, sr: int = SAMPLE_RATE) -> int:
    if len(candidates) == 1:
        return 0
    if ref_feat.ndim == 1:
        ref_vec = ref_feat.astype(np.float32)
    else:
        ref_flat = ref_feat.reshape(-1, ref_feat.shape[-1]).astype(np.float32)
        ref_norms = np.linalg.norm(ref_flat, axis=1)
        ref_vec = ref_flat[ref_norms >= np.percentile(ref_norms, 25)].mean(axis=0)
    ref_vec = ref_vec / (np.linalg.norm(ref_vec) + 1e-8)
    sos_voice = signal.butter(3, [80.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    sos_mid = signal.butter(3, [150.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    win, hop, nfft = int(0.030 * sr), int(0.010 * sr), 4096
    lag_lo, lag_hi, fry_lag = int(sr / 400), int(sr / 65), int(sr / 79)
    clean_durs = [len(w) / sr for _, w, stopped in candidates if stopped]
    all_durs = [len(w) / sr for _, w, _ in candidates]
    med_dur = float(np.median(clean_durs if clean_durs else all_durs))
    best_idx, best_score = 0, -1e9
    for idx, (patches_np, wav, stopped) in enumerate(candidates):
        dur = len(wav) / sr
        if len(wav) < win * 4:
            continue
        band = signal.sosfilt(sos_voice, wav).astype(np.float32)
        n_f = (len(band) - win) // hop + 1
        strides = (band.strides[0] * hop, band.strides[0])
        frames = np.lib.stride_tricks.as_strided(band, shape=(n_f, win), strides=strides)
        frms = np.sqrt(np.mean(frames * frames, axis=1))
        p90 = float(np.percentile(frms, 90)) + 1e-8
        voiced = frames[frms > max(0.012, 0.25 * p90)]
        if len(voiced) >= 4:
            v = voiced - voiced.mean(axis=1, keepdims=True)
            spec = np.fft.rfft(v, n=nfft, axis=1)
            ac = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=nfft, axis=1)
            e0 = ac[:, 0:1] + 1e-8
            r_win = ac[:, lag_lo:lag_hi] / e0
            peaks = r_win.max(axis=1)
            peak_lags = r_win.argmax(axis=1) + lag_lo
            hnr = float(np.median(peaks))
            fry_frac = float(np.mean(peak_lags > fry_lag))
        else:
            hnr, fry_frac = 0.0, 1.0
        mid = signal.sosfilt(sos_mid, wav).astype(np.float32)
        m_frames = np.lib.stride_tricks.as_strided(mid, shape=(n_f, win), strides=(mid.strides[0] * hop, mid.strides[0]))
        mrms = np.sqrt(np.mean(m_frames * m_frames, axis=1))
        inner = mrms[15:-15] if len(mrms) > 40 else mrms
        mp90 = float(np.percentile(inner, 90)) + 1e-8
        quiet = inner[inner <= np.percentile(inner, 35)]
        bleed = float(np.percentile(quiet, 75)) / mp90 if len(quiet) else 0.0
        bleed_pen = max(0.0, bleed - 0.03)
        flat = patches_np.reshape(-1, patches_np.shape[-1]).astype(np.float32)
        norms = np.linalg.norm(flat, axis=1)
        active = flat[norms >= np.percentile(norms, 25)] if len(flat) > 4 else flat
        cand_vec = active.mean(axis=0)
        sim = float(np.dot(cand_vec, ref_vec) / (np.linalg.norm(cand_vec) + 1e-8))
        dur_dev = abs(dur - med_dur) / max(med_dur, 1.0)
        stop_pen = 0.0 if stopped else 3.5
        score = 2.6 * hnr - 2.2 * fry_frac - 3.5 * bleed_pen + 1.6 * sim - 2.2 * dur_dev - stop_pen
        if score > best_score:
            best_score, best_idx = score, idx
    return best_idx


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class CaramelEngine:
    def __init__(self, weights_dir: Path = WEIGHTS, device: Optional[str] = None, dtype: str = "bfloat16"):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = getattr(torch, dtype)
        self.cfg = json.loads((weights_dir / "config.json").read_text())
        self.patch_size = int(self.cfg["patch_size"])
        self.feat_dim = int(self.cfg["feat_dim"])
        self.max_length = int(self.cfg["max_length"])
        self.tokenizer = CaramelTokenizer(weights_dir / "tokenizer.json")
        raw = load_file(str(weights_dir / "voices.safetensors"))
        dev, dt = self.device, self.dtype
        self.voices: Dict[str, dict] = {
            v: {"bk": raw[f"{v}.bk"].to(dev, dt), "bv": raw[f"{v}.bv"].to(dev, dt),
                "rk": raw[f"{v}.rk"].to(dev, dt), "rv": raw[f"{v}.rv"].to(dev, dt),
                "vec": raw[f"{v}.vec"].float().numpy()}
            for v in VOICES if f"{v}.bk" in raw
        }
        custom = weights_dir / "voices_custom.safetensors"   # made by tools/make_voice.py
        if custom.exists():
            rc = load_file(str(custom))
            for v in sorted({k.rsplit(".", 1)[0] for k in rc}):
                self.voices[v] = {"bk": rc[f"{v}.bk"].to(dev, dt), "bv": rc[f"{v}.bv"].to(dev, dt),
                                  "rk": rc[f"{v}.rk"].to(dev, dt), "rv": rc[f"{v}.rv"].to(dev, dt),
                                  "vec": rc[f"{v}.vec"].float().numpy()}
        self.model = CaramelAcousticModel(self.cfg, dev)
        self.model.load_checkpoint(weights_dir / "model.safetensors", dt)
        self.model.to(dev).eval()
        self.vocoder = CaramelVocoder(weights_dir / "vocoder.safetensors", self.cfg["vocoder_rates"], dev)
        self._sched_cache = {}
        self._graphs = {}
        self.use_graphs = self.device.type == "cuda"
        self.opus_conditioning = True   # upstream passes every take through a 48 kb/s Opus "voip" round-trip
        self.last_info = {}

    def _get_schedule(self, n_steps, schedule):
        key = (n_steps, schedule)
        if key not in self._sched_cache:
            t_span, w_np, zero = _guidance_schedule(n_steps, schedule)
            dts = [torch.tensor(float(d), dtype=torch.float32, device=self.device) for d in (t_span[:-1] - t_span[1:])]
            ws = [float(w) for w in w_np]
            t_embs = self.model.estimator.time_table(t_span, self.dtype, self.device)
            self._sched_cache[key] = (dts, ws, t_embs, zero)
        return self._sched_cache[key]

    def _flow_step(self, b, x, both_mu, t_emb, both_cond, w_s, dt_s):
        vel = self.model.estimator.velocity(x, both_mu, t_emb, both_cond)
        pos_v, neg_v = vel[:b], vel[b:]
        pf, nf = pos_v.float().reshape(b, -1), neg_v.float().reshape(b, -1)
        st = (pf * nf).sum(1, keepdim=True) / ((nf * nf).sum(1, keepdim=True) + 1e-8)
        base = neg_v * st.reshape(b, 1, 1).to(pos_v.dtype)
        guided = base + (w_s * (pos_v - base).float()).to(pos_v.dtype)
        return x - dt_s.to(x.dtype) * guided

    def _ar_step(self, lm_h, pred_feat, pos, caches, cache_len):
        m = self.model
        bk, bv, rk, rv = caches
        stop = torch.argmax(m.stop_head(F.silu(m.stop_proj(lm_h))), dim=-1)
        emb = m.enc_to_lm_proj(m.feat_encoder(pred_feat[:, None, :, :]))
        mask = (torch.arange(cache_len, device=self.device) <= pos)[None, None, None, :]  # pos: (1,) tensor
        nlm = m.base_lm.step(emb, bk, bv, pos, mask)
        nlm_q = m.fsq_layer(nlm)
        rin = m.fusion_concat_proj(torch.cat([nlm_q, emb], dim=-1))
        nres = m.residual_lm.step(rin, rk, rv, pos, mask)
        return stop, nlm_q[:, 0, :], nres[:, 0, :]

    def _patch_step(self, b, lm_h, res_h, prefix_cond, x, pos, caches, cache_len, sched):
        """One audio patch: flow-match the patch from noise x, then advance the LMs. No host syncs."""
        m = self.model
        dts, ws, t_embs, zero = sched
        mu = torch.cat([m.lm_to_dit_proj(lm_h), m.res_to_dit_proj(res_h)], dim=-1).reshape(b, 2, -1)
        both_mu = torch.cat([mu, torch.zeros_like(mu)], dim=0)
        cp = m.estimator.cond_proj(prefix_cond)
        both_cond = torch.cat([cp, cp], dim=0)
        for j in range(zero, len(ws)):
            x = self._flow_step(b, x, both_mu, t_embs[j], both_cond, ws[j], dts[j])
        stop, nlm, nres = self._ar_step(lm_h, x, pos, caches, cache_len)
        return stop, x, nlm, nres

    def _graph_runner(self, b, cache_len, sched_key, sched):
        """CUDA-graph one patch step for this (batch, cache length, schedule); static buffers reused per call."""
        key = (b, cache_len, sched_key)
        if key in self._graphs:
            return self._graphs[key]
        dev, dt, H = self.device, self.dtype, self.cfg["backbone"]["hidden_size"]
        nb, nr = len(self.model.base_lm.layers), len(self.model.residual_lm.layers)
        kv = lambda: torch.zeros(b, self.cfg["backbone"]["num_kv_heads"], cache_len,
                                 self.cfg["backbone"]["head_dim"], dtype=dt, device=dev)
        st = {"lm_h": torch.zeros(b, H, dtype=dt, device=dev), "res_h": torch.zeros(b, H, dtype=dt, device=dev),
              "cond": torch.zeros(b, self.patch_size, self.feat_dim, dtype=dt, device=dev),
              "x": torch.zeros(b, self.patch_size, self.feat_dim, dtype=dt, device=dev),
              "pos": torch.zeros(1, dtype=torch.long, device=dev),
              "caches": ([kv() for _ in range(nb)], [kv() for _ in range(nb)],
                         [kv() for _ in range(nr)], [kv() for _ in range(nr)])}
        run = lambda: self._patch_step(b, st["lm_h"], st["res_h"], st["cond"], st["x"], st["pos"],
                                       st["caches"], cache_len, sched)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                run()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            st["out"] = run()
        st["graph"] = g
        self._graphs[key] = st
        return st

    def _prepare_prefix(self, text, voice, style):
        if voice not in self.voices:
            raise ValueError(f"Unknown voice {voice!r}. Choose from: {', '.join(self.voices)}")
        if style not in STYLES:
            raise ValueError(f"Unknown tone {style!r}. Choose from: {', '.join(STYLES)}")
        prompt_text = f"({STYLES[style]}){text}" if STYLES[style] else text
        text_ids = self.tokenizer.encode(prompt_text) + [AUDIO_START_ID]
        v = self.voices[voice]
        ref_len = int(v["bk"].shape[3])
        prefix_len = ref_len + len(text_ids)
        cap = min(4096, 6 * (len(text_ids) - 1) + 10)
        cache_len = 512
        while cache_len < prefix_len + cap + 4:
            cache_len *= 2
        cache_len = min(cache_len, self.max_length)
        cap = min(cap, max(1, cache_len - prefix_len - 1))

        m = self.model
        tok = torch.tensor([text_ids], dtype=torch.long, device=self.device)
        enc_out, base_kvs = m.base_lm(m.base_lm.embed_tokens(tok), causal=True,
                                      past_kvs=(v["bk"], v["bv"]), pos_offset=ref_len)
        lm_h = enc_out[:, -1, :]
        res_in = m.fusion_concat_proj(torch.cat([enc_out, torch.zeros_like(enc_out)], dim=-1))
        res_out, res_kvs = m.residual_lm(res_in, causal=True, past_kvs=(v["rk"], v["rv"]), pos_offset=ref_len)
        res_h = res_out[:, -1, :]
        pad = cache_len - prefix_len
        P = lambda t: F.pad(t, (0, 0, 0, pad))
        caches = ([P(k) for k, _ in base_kvs], [P(v_) for _, v_ in base_kvs],
                  [P(k) for k, _ in res_kvs], [P(v_) for _, v_ in res_kvs])
        prefix_cond = torch.zeros(1, self.patch_size, self.feat_dim, dtype=self.dtype, device=self.device)
        return lm_h, res_h, prefix_cond, caches, prefix_len, cap, cache_len

    @torch.inference_mode()
    def _patches_batch(self, text, voice, seed, steps, style, schedule, batch_size):
        b = max(1, min(4, int(batch_size)))
        lm_h, res_h, prefix_cond, caches, prefix_len, cap, cache_len = self._prepare_prefix(text, voice, style)
        m = self.model
        if b > 1:
            lm_h, res_h, prefix_cond = (t.repeat_interleave(b, 0) for t in (lm_h, res_h, prefix_cond))
            caches = tuple([c.repeat_interleave(b, 0) for c in group] for group in caches)
        gens = []
        for k in range(b):
            g = torch.Generator(device=self.device).manual_seed(int(seed) + k)
            gens.append(torch.randn(cap, 1, self.patch_size, self.feat_dim, generator=g,
                                    device=self.device, dtype=torch.float32).to(self.dtype))
        noise = torch.cat(gens, dim=1)
        sched = self._get_schedule(steps, schedule)
        st = None
        if self.use_graphs:
            st = self._graph_runner(b, cache_len, (steps, schedule), sched)
            st["lm_h"].copy_(lm_h); st["res_h"].copy_(res_h); st["cond"].copy_(prefix_cond)
            for dst, src in zip(st["caches"], caches):
                for d_, s_ in zip(dst, src):
                    d_.copy_(s_)

        seqs = [[] for _ in range(b)]
        done = [False] * b
        finish_lens = []
        runaway_cap = cap
        for i in range(cap):
            if st is not None:
                st["x"].copy_(noise[i]); st["pos"].fill_(prefix_len + i)
                st["graph"].replay()
                stop, pred, nlm, nres = st["out"]
                pred = pred.clone()
                st["lm_h"].copy_(nlm); st["res_h"].copy_(nres); st["cond"].copy_(pred)
            else:
                pos = torch.tensor([prefix_len + i], dtype=torch.long, device=self.device)
                stop, pred, lm_h, res_h = self._patch_step(b, lm_h, res_h, prefix_cond, noise[i], pos,
                                                           caches, cache_len, sched)
                prefix_cond = pred
            stops = stop.tolist()
            for k in range(b):
                if not done[k]:
                    seqs[k].append(pred[k:k + 1])
                    if i > 2 and int(stops[k]) == 1:
                        done[k] = True
                        finish_lens.append(i + 1)
            if all(done):
                break
            if len(finish_lens) >= (b + 1) // 2:
                runaway_cap = min(cap, int(np.median(finish_lens) * 1.35) + 4)
            if i + 1 >= runaway_cap:
                break
        return [(torch.cat(seqs[k], dim=1), done[k]) for k in range(b)]

    def generate(self, text, voice="caramel-2-female", seed=697, steps=16, style="normal",
                 schedule="cosine125_180", output: Optional[Path] = None, best_of=4):
        if steps < 2:
            raise ValueError("steps must be at least 2.")
        if schedule not in SCHEDULES:
            raise ValueError(f"Unknown schedule {schedule!r}")
        t0 = time.perf_counter()
        raw_cands = self._patches_batch(text, voice, seed, steps, style, schedule, best_of)
        decoded = []
        with torch.inference_mode():
            for patches, stopped in raw_cands:
                wav = self.vocoder.decode(patches)
                decoded.append((patches.float().cpu().numpy(), wav, stopped))
        best_idx = _score_candidates(decoded, self.voices[voice]["vec"], SAMPLE_RATE)
        wav = _master_audio(decoded[best_idx][1], SAMPLE_RATE, opus=self.opus_conditioning)
        self.last_info = {"best_idx": best_idx, "stopped": [bool(s) for _, _, s in decoded],
                          "nan": bool(not np.isfinite(wav).all())}

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        if output is None:
            name = f"{voice}_{time.strftime('%Y%m%d_%H%M%S')}"
            out_path, take = OUT_DIR / f"{name}.wav", 2
            while out_path.exists():
                out_path, take = OUT_DIR / f"{name}_{take}.wav", take + 1
        else:
            output = Path(output)
            if output.suffix.lower() != ".wav":
                output = output.with_name(output.name + ".wav")
            out_path = output if output.is_absolute() else OUT_DIR / output.name
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), wav, SAMPLE_RATE, subtype="PCM_24")
        return out_path, len(wav) / SAMPLE_RATE, time.perf_counter() - t0


def main():
    p = argparse.ArgumentParser(description="Caramel-2 speech synthesis on PyTorch (CUDA/CPU).")
    p.add_argument("text")
    p.add_argument("-v", "--voice", default="caramel-2-female", help="built-in or a tools/make_voice.py voice")
    p.add_argument("--tone", choices=tuple(STYLES), default="normal")
    p.add_argument("--schedule", choices=tuple(SCHEDULES), default="cosine125_180")
    p.add_argument("-o", "--output", type=Path)
    p.add_argument("--seed", type=int, default=697)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--best-of", type=int, default=4, choices=(1, 2, 3, 4))
    p.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    p.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    p.add_argument("--no-graphs", action="store_true", help="plain eager PyTorch (slower; for checking)")
    a = p.parse_args()
    if not (WEIGHTS / "model.safetensors").exists():
        p.error(f"the model isn't in {WEIGHTS}. README.md has the download command.")
    eng = CaramelEngine(device=a.device, dtype=a.dtype)
    eng.use_graphs = eng.use_graphs and not a.no_graphs
    path, dur, took = eng.generate(a.text, voice=a.voice, seed=a.seed, steps=a.steps, style=a.tone,
                                   schedule=a.schedule, output=a.output, best_of=a.best_of)
    print(f"Saved {path} ({dur:.2f}s audio in {took:.2f}s) {eng.last_info}")


if __name__ == "__main__":
    main()
