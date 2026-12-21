"""Conditional Canine Codec TTS: EnCodec 24 kHz + Delay-Pattern Decoder Transformer (CFG)."""

from __future__ import annotations

import math
import random
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from canine_lang.constants import (
    AGE_GROUP_LABELS,
    AROUSAL_LABELS,
    BREED_LABELS,
    EDBU_VOCAB_SIZE,
    VALENCE_LABELS,
    ACTIVITY_LABELS,
    parse_edbu_sequence,
)

NUM_CODEBOOKS = 4
CODEBOOK_SIZE = 1024
PAD_TOKEN = 1024
BOS_TOKEN = 1025
EOS_TOKEN = 1026
AUDIO_VOCAB_SIZE = 1027


class ConditionVocab:
    """Deterministic prefix condition tokenizer for [breed, age, activity, arousal, valence, edbu...]."""

    def __init__(self, max_edbu_tokens: int = 24) -> None:
        self.max_edbu_tokens = max_edbu_tokens
        self.tokens: List[str] = ["<pad>", "<sep>"]
        self.field_names = ("breed", "age_group", "activity", "arousal", "valence")
        self.field_values: Dict[str, List[str]] = {
            "breed": BREED_LABELS,
            "age_group": AGE_GROUP_LABELS,
            "activity": ACTIVITY_LABELS,
            "arousal": AROUSAL_LABELS,
            "valence": VALENCE_LABELS,
        }
        for field_name in self.field_names:
            self.tokens.append(f"<{field_name}:any>")
            for v in self.field_values[field_name]:
                self.tokens.append(f"<{field_name}:{v}>")
        self.tokens.append("<edbu:none>")
        for i in range(EDBU_VOCAB_SIZE):
            self.tokens.append(f"<edbu:{i}>")

        self.tok2id: Dict[str, int] = {t: i for i, t in enumerate(self.tokens)}
        self.id2tok: List[str] = list(self.tokens)

    @property
    def size(self) -> int:
        return len(self.tokens)

    @property
    def pad_id(self) -> int:
        return self.tok2id["<pad>"]

    @property
    def sep_id(self) -> int:
        return self.tok2id["<sep>"]

    def _tok(self, field: str, value: Optional[object]) -> int:
        if value is None:
            return self.tok2id[f"<{field}:any>"]
        text = str(value).strip()
        key = f"<{field}:{text}>"
        return self.tok2id.get(key, self.tok2id[f"<{field}:any>"])

    def encode_condition(
        self,
        meta: Mapping[str, object],
        drop_prob: float = 0.0,
        full_uncond_prob: float = 0.0,
        rng: Optional[random.Random] = None,
    ) -> List[int]:
        """Encode conditioning metadata into fixed-length prefix token IDs (ends with <sep>)."""
        r = rng if rng is not None else random
        full_drop = full_uncond_prob > 0.0 and r.random() < full_uncond_prob

        ids: List[int] = []
        for field in self.field_names:
            if full_drop or (drop_prob > 0.0 and r.random() < drop_prob):
                ids.append(self.tok2id[f"<{field}:any>"])
            else:
                ids.append(self._tok(field, meta.get(field)))

        raw_edbu = meta.get("edbu_collapsed")
        edbu_list = raw_edbu if isinstance(raw_edbu, list) else parse_edbu_sequence(raw_edbu)
        if full_drop or not edbu_list or (drop_prob > 0.0 and r.random() < drop_prob):
            ids.append(self.tok2id["<edbu:none>"])
        else:
            for e in edbu_list[: self.max_edbu_tokens]:
                ids.append(self.tok2id.get(f"<edbu:{int(e)}>", self.tok2id["<edbu:none>"]))

        ids.append(self.sep_id)
        return ids

    def unconditional_ids(self) -> List[int]:
        return self.encode_condition({}, drop_prob=0.0, full_uncond_prob=1.0)


def apply_delay_pattern(
    codes: torch.Tensor,
    num_codebooks: int = NUM_CODEBOOKS,
    bos_token: int = BOS_TOKEN,
    eos_token: int = EOS_TOKEN,
    pad_token: int = PAD_TOKEN,
) -> torch.Tensor:
    """Apply MusicGen-style delay pattern to discrete codes `[K, T]` -> `[K, T + K + 1]`.

    Layout for codebook k (0..K-1):
      - positions [0 .. k]     : BOS_TOKEN (k+1 leading BOS slots so t=0 has BOS on all)
      - positions [k+1 .. k+T] : original codes[k, 0..T-1]
      - position  [k+T+1]      : EOS_TOKEN
      - remaining              : PAD_TOKEN
    """
    assert codes.ndim == 2 and codes.shape[0] == num_codebooks, f"Expected ({num_codebooks}, T), got {tuple(codes.shape)}"
    k_cnt, t_len = codes.shape
    total_len = t_len + k_cnt + 1
    out = torch.full((k_cnt, total_len), pad_token, dtype=torch.long, device=codes.device)
    for k in range(k_cnt):
        out[k, : k + 1] = bos_token
        out[k, k + 1 : k + 1 + t_len] = codes[k]
        out[k, k + 1 + t_len] = eos_token
    return out


def revert_delay_pattern(
    delayed: torch.Tensor,
    num_codebooks: int = NUM_CODEBOOKS,
    codebook_size: int = CODEBOOK_SIZE,
    eos_token: int = EOS_TOKEN,
) -> torch.Tensor:
    """Invert `apply_delay_pattern`: `[K, T_del]` -> `[K, T]` containing tokens in `[0, codebook_size-1]`."""
    assert delayed.ndim == 2 and delayed.shape[0] == num_codebooks
    k_cnt, t_del = delayed.shape

    # Determine valid length T from codebook 0 (first EOS after position 0)
    cb0 = delayed[0].tolist()
    valid_t = 0
    for pos in range(1, t_del):
        tok = cb0[pos]
        if tok == eos_token or tok >= codebook_size:
            break
        valid_t += 1

    if valid_t == 0:
        return torch.empty((k_cnt, 0), dtype=torch.long, device=delayed.device)

    out = torch.zeros((k_cnt, valid_t), dtype=torch.long, device=delayed.device)
    for k in range(k_cnt):
        for t in range(valid_t):
            src_pos = k + 1 + t
            if src_pos < t_del:
                tok = int(delayed[k, src_pos].item())
                out[k, t] = tok if 0 <= tok < codebook_size else 0
            else:
                out[k, t] = 0
    return out


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight


def _precompute_rope(seq_len: int, head_dim: int, base: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    pos = torch.arange(seq_len).float()
    angles = torch.outer(pos, freqs)
    return torch.cos(angles), torch.sin(angles)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, n_heads, T, head_dim)
    t_len = x.shape[2]
    cos_t = cos[:t_len].to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    sin_t = sin[:t_len].to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    rotated = torch.stack((-x2, x1), dim=-1).flatten(-2)
    return (torch.repeat_interleave(cos_t, 2, dim=-1) * x) + (torch.repeat_interleave(sin_t, 2, dim=-1) * rotated)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, t_len, dim = x.shape
        qkv = self.qkv(x).view(bsz, t_len, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        out = out.transpose(1, 2).contiguous().view(bsz, t_len, dim)
        return self.proj(out)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, ffn_mult: float = 2.667, dropout: float = 0.1) -> None:
        super().__init__()
        hidden = int(round(d_model * ffn_mult / 16.0)) * 16
        hidden = max(hidden, d_model)
        self.w12 = nn.Linear(d_model, hidden * 2, bias=False)
        self.w3 = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(F.silu(a) * b))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_mult: float = 2.667, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout=dropout)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_mult=ffn_mult, dropout=dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.ffn(self.norm2(x))
        return x


class CanineCodecLM(nn.Module):
    """Conditional Decoder-Only Transformer over delayed EnCodec discrete codes."""

    def __init__(
        self,
        cond_vocab_size: int,
        num_codebooks: int = NUM_CODEBOOKS,
        audio_vocab_size: int = AUDIO_VOCAB_SIZE,
        d_model: int = 512,
        n_layers: int = 8,
        n_heads: int = 8,
        ffn_mult: float = 2.667,
        dropout: float = 0.1,
        max_seq_len: int = 384,
    ) -> None:
        super().__init__()
        self.cond_vocab_size = cond_vocab_size
        self.num_codebooks = num_codebooks
        self.audio_vocab_size = audio_vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.max_seq_len = max_seq_len

        self.cond_emb = nn.Embedding(cond_vocab_size, d_model)
        self.codebook_embs = nn.ModuleList(
            [nn.Embedding(audio_vocab_size, d_model, padding_idx=PAD_TOKEN) for _ in range(num_codebooks)]
        )
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ffn_mult=ffn_mult, dropout=dropout) for _ in range(n_layers)]
        )
        self.final_norm = RMSNorm(d_model)
        self.lm_heads = nn.ModuleList(
            [nn.Linear(d_model, audio_vocab_size, bias=False) for _ in range(num_codebooks)]
        )

        cos, sin = _precompute_rope(max_seq_len, d_model // n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, cond_ids: torch.Tensor, audio_in: torch.Tensor) -> torch.Tensor:
        """
        Args:
            cond_ids: [B, P] prefix condition token IDs
            audio_in: [B, K, S] delayed audio tokens
        Returns:
            logits: [B, K, S, audio_vocab_size] predicting next token for each audio step
        """
        bsz, p_len = cond_ids.shape
        _, k_cnt, s_len = audio_in.shape
        assert p_len + s_len <= self.max_seq_len, f"Seq len {p_len + s_len} exceeds max_seq_len {self.max_seq_len}"

        cond_x = self.cond_emb(cond_ids)  # (B, P, D)
        audio_x = torch.zeros((bsz, s_len, self.d_model), device=audio_in.device, dtype=cond_x.dtype)
        for k in range(k_cnt):
            audio_x = audio_x + self.codebook_embs[k](audio_in[:, k, :])

        x = self.drop(torch.cat([cond_x, audio_x], dim=1))
        for block in self.blocks:
            x = block(x, self.rope_cos, self.rope_sin)
        x = self.final_norm(x)

        audio_h = x[:, p_len:, :]  # (B, S, D)
        logits = torch.stack([head(audio_h) for head in self.lm_heads], dim=1)  # (B, K, S, V)
        return logits

    def compute_loss(
        self,
        cond_ids: torch.Tensor,
        delayed_codes: torch.Tensor,
        codebook_weights: Sequence[float] = (1.5, 1.0, 0.8, 0.6),
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Teacher-forced next-token cross-entropy loss over delayed audio tokens."""
        audio_in = delayed_codes[:, :, :-1]
        targets = delayed_codes[:, :, 1:]
        logits = self.forward(cond_ids, audio_in)  # (B, K, S-1, V)

        total_loss = torch.zeros((), device=logits.device, dtype=torch.float32)
        weight_sum = 0.0
        metrics: Dict[str, float] = {}

        for k in range(self.num_codebooks):
            cb_logits = logits[:, k, :, :].reshape(-1, self.audio_vocab_size).float()
            cb_tgt = targets[:, k, :].reshape(-1)
            if (cb_tgt != PAD_TOKEN).any():
                cb_loss = F.cross_entropy(cb_logits, cb_tgt, ignore_index=PAD_TOKEN)
                w = float(codebook_weights[k]) if k < len(codebook_weights) else 1.0
                total_loss = total_loss + w * cb_loss
                weight_sum += w
                metrics[f"loss_cb{k}"] = float(cb_loss.detach().item())

        if weight_sum > 0:
            total_loss = total_loss / weight_sum
        metrics["loss_total"] = float(total_loss.detach().item())
        return total_loss, metrics

    @torch.no_grad()
    def generate(
        self,
        cond_ids: torch.Tensor,
        uncond_ids: Optional[torch.Tensor] = None,
        max_new_tokens: int = 225,
        min_new_tokens: int = 55,
        temperature: float = 0.9,
        top_p: float = 0.92,
        cfg_scale: float = 2.0,
        repetition_penalty: float = 1.05,
    ) -> torch.Tensor:
        """Autoregressively generate delayed codes with CFG, min_new_tokens, and repetition penalty."""
        self.eval()
        if cond_ids.ndim == 1:
            cond_ids = cond_ids.unsqueeze(0)
        device = cond_ids.device
        p_len = cond_ids.shape[1]
        max_steps = min(max_new_tokens, self.max_seq_len - p_len)
        if max_steps <= self.num_codebooks + 2:
            return torch.empty((self.num_codebooks, 0), dtype=torch.long, device=device)
        effective_min = min(int(min_new_tokens), max(2, max_steps - self.num_codebooks - 2))

        use_cfg = uncond_ids is not None and cfg_scale > 1.0
        if use_cfg:
            assert uncond_ids is not None
            if uncond_ids.ndim == 1:
                uncond_ids = uncond_ids.unsqueeze(0)
            if uncond_ids.shape[1] < p_len:
                pad_n = p_len - uncond_ids.shape[1]
                uncond_ids = F.pad(uncond_ids, (0, pad_n), value=0)
            elif uncond_ids.shape[1] > p_len:
                uncond_ids = uncond_ids[:, :p_len]

        # Start with single BOS token per codebook (position 0 in delayed layout)
        seq = torch.full((1, self.num_codebooks, 1), BOS_TOKEN, dtype=torch.long, device=device)
        eos_pos: Optional[int] = None
        recent_cb0: List[int] = []

        for step in range(1, max_steps):
            logits_c = self.forward(cond_ids, seq)[:, :, -1, :].float()  # (1, K, V)
            if use_cfg:
                assert uncond_ids is not None
                logits_u = self.forward(uncond_ids, seq)[:, :, -1, :].float()
                logits = logits_u + cfg_scale * (logits_c - logits_u)
            else:
                logits = logits_c

            next_tokens = torch.zeros((1, self.num_codebooks, 1), dtype=torch.long, device=device)
            for k in range(self.num_codebooks):
                if step <= k:
                    # Enforce leading BOS slots required by delay pattern
                    next_tokens[0, k, 0] = BOS_TOKEN
                    continue
                if eos_pos is not None and step > eos_pos + k:
                    next_tokens[0, k, 0] = PAD_TOKEN
                    continue
                if eos_pos is not None and step == eos_pos + k:
                    next_tokens[0, k, 0] = EOS_TOKEN
                    continue

                step_logits = logits[0, k].clone()
                # Never emit PAD or BOS during content generation
                step_logits[PAD_TOKEN] = -1e9
                step_logits[BOS_TOKEN] = -1e9
                if k > 0 or step <= effective_min:
                    step_logits[EOS_TOKEN] = -1e9

                # Light repetition penalty on recent codebook-0 tokens to avoid stuttering loops
                if k == 0 and repetition_penalty > 1.0 and recent_cb0:
                    for prev_tok in set(recent_cb0[-16:]):
                        if 0 <= prev_tok < CODEBOOK_SIZE:
                            if step_logits[prev_tok] > 0:
                                step_logits[prev_tok] = step_logits[prev_tok] / repetition_penalty
                            else:
                                step_logits[prev_tok] = step_logits[prev_tok] * repetition_penalty

                tok = _sample_top_p(step_logits, temperature=temperature, top_p=top_p)
                next_tokens[0, k, 0] = tok
                if k == 0:
                    if tok == EOS_TOKEN and eos_pos is None:
                        eos_pos = step
                    elif 0 <= tok < CODEBOOK_SIZE:
                        recent_cb0.append(tok)

            seq = torch.cat([seq, next_tokens], dim=-1)
            if eos_pos is not None and step >= eos_pos + self.num_codebooks:
                break

        return revert_delay_pattern(seq[0], num_codebooks=self.num_codebooks, codebook_size=CODEBOOK_SIZE)


def _sample_top_p(logits: torch.Tensor, temperature: float = 0.9, top_p: float = 0.92) -> int:
    if temperature <= 1e-4:
        return int(torch.argmax(logits).item())
    scaled = logits / max(temperature, 1e-4)
    probs = torch.softmax(scaled, dim=-1)
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    cumsum = torch.cumsum(sorted_probs, dim=-1)
    mask = cumsum - sorted_probs > top_p
    sorted_probs[mask] = 0.0
    total = sorted_probs.sum()
    if total <= 0:
        return int(sorted_idx[0].item())
    sorted_probs = sorted_probs / total
    choice = int(torch.multinomial(sorted_probs, num_samples=1).item())
    return int(sorted_idx[choice].item())


class CanineCodec:
    """Wrapper around `facebook/encodec_24khz` operating at 3.0 kbps (4 codebooks, 75 Hz)."""

    def __init__(
        self,
        model_name: str = "facebook/encodec_24khz",
        bandwidth: float = 3.0,
        num_codebooks: int = NUM_CODEBOOKS,
        device: str = "cpu",
    ) -> None:
        from transformers import EncodecModel

        self.model_name = model_name
        self.bandwidth = bandwidth
        self.num_codebooks = num_codebooks
        self.device = device
        self.sample_rate = 24000
        self.model = EncodecModel.from_pretrained(model_name).to(device)
        self.model.eval()

    @torch.no_grad()
    def encode_waveform(self, wav_batch: torch.Tensor) -> torch.Tensor:
        """Encode `[B, T]` 24 kHz waveform tensor -> `[B, 4, F]` integer codes."""
        if wav_batch.ndim == 1:
            wav_batch = wav_batch.unsqueeze(0)
        if wav_batch.ndim == 2:
            wav_batch = wav_batch.unsqueeze(1)  # (B, 1, T)
        wav_batch = wav_batch.to(self.device)
        enc = self.model.encode(wav_batch, bandwidth=self.bandwidth)
        codes = enc.audio_codes  # (nb_frames, B, nb_quantizers, frame_len)
        if codes.ndim == 4:
            # Concatenate chunks along time if nb_frames > 1
            codes = codes.permute(1, 2, 0, 3).reshape(codes.shape[1], codes.shape[2], -1)
        return codes[:, : self.num_codebooks, :].long().cpu()

    @torch.no_grad()
    def decode_codes(self, codes: torch.Tensor) -> np.ndarray:
        """Decode `[K, T]` or `[1, K, T]` discrete codes -> mono float32 24 kHz numpy array."""
        if codes.ndim == 2:
            codes = codes.unsqueeze(0)
        if codes.shape[-1] == 0:
            return np.zeros(int(self.sample_rate * 0.2), dtype=np.float32)
        # Expected shape by transformers EncodecModel.decode: (nb_frames, B, K, T)
        enc_codes = codes.unsqueeze(0).to(device=self.device, dtype=torch.long)
        scales = [None]
        out = self.model.decode(enc_codes, scales)
        wav = out.audio_values[0, 0].float().cpu().numpy()
        return np.clip(wav, -1.0, 1.0).astype(np.float32)
