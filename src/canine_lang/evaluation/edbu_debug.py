"""Systematic EDBU phonetic CTC diagnostics for CanineLang v3-research."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from canine_lang.constants import CTC_BLANK_ID, EDBU_VOCAB_SIZE
from canine_lang.models.stt_model import (
    CanineSTTModel,
    compute_uer,
    decode_ctc_beam,
    decode_ctc_greedy,
    fit_edbu_bigram_prior,
)


def _histogram_entropy(counts: Dict[int, int]) -> float:
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    ent = 0.0
    for c in counts.values():
        if c > 0:
            p = float(c) / float(total)
            ent -= p * math.log2(p)
    return round(ent, 4)


@torch.no_grad()
def run_edbu_diagnostics(
    model: CanineSTTModel,
    loader: DataLoader,
    device: torch.device,
    train_edbu_sequences: Optional[Sequence[Sequence[int]]] = None,
    blank_penalties: Sequence[float] = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0),
    beam_width: int = 10,
    lm_weight: float = 0.25,
    max_examples: int = 25,
    max_beam_samples: int = 1500,
    out_path: Optional[str | Path] = None,
) -> Dict[str, object]:
    """Run deep diagnostics on EDBU CTC blank collapse, token distribution, and decoding modes."""
    model.eval()
    cached_logits: List[torch.Tensor] = []
    cached_lengths: List[int] = []
    cached_refs: List[List[int]] = []
    cached_ids: List[str] = []
    cached_grans: List[str] = []

    total_frames = 0
    blank_frames = 0
    ref_counts: Counter[int] = Counter()

    for batch in loader:
        wavs = batch["waveforms"].to(device)
        mask = batch["attention_mask"].to(device)
        lens = batch["waveform_lengths"].to(device)
        outputs = model(wavs, attention_mask=mask, waveform_lengths=lens)

        logits = outputs["edbu_logits"].detach().float().cpu()
        flens = outputs["frame_lengths"].detach().cpu().tolist()
        sids = batch.get("sample_ids", [str(i) for i in range(logits.shape[0])])
        grans = batch.get("granularities", [""] * logits.shape[0])

        for i, ref in enumerate(batch["edbu_lists"]):
            if not ref:
                continue
            fl = min(int(flens[i]), int(logits.shape[1]))
            seq_logits = logits[i, :fl, :]
            preds_raw = torch.argmax(seq_logits, dim=-1).tolist()
            total_frames += len(preds_raw)
            blank_frames += sum(1 for tok in preds_raw if tok == CTC_BLANK_ID)
            ref_counts.update(int(tok) for tok in ref)

            cached_logits.append(seq_logits)
            cached_lengths.append(fl)
            cached_refs.append([int(x) for x in ref])
            cached_ids.append(str(sids[i]) if i < len(sids) else "")
            cached_grans.append(str(grans[i]) if i < len(grans) else "")

    if not cached_refs:
        report: Dict[str, object] = {
            "n_samples": 0,
            "note": "No EDBU reference sequences found in evaluation loader.",
        }
        if out_path is not None:
            p = Path(out_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return report

    max_t = max(cached_lengths)
    padded_logits = torch.full((len(cached_logits), max_t, cached_logits[0].shape[-1]), -1e4, dtype=torch.float32)
    for i, sl in enumerate(cached_logits):
        padded_logits[i, : sl.shape[0], :] = sl
    len_tensor = torch.tensor(cached_lengths, dtype=torch.long)

    # 1. Greedy blank penalty sweep
    greedy_sweep: Dict[str, Dict[str, object]] = {}
    best_bp = 0.0
    best_greedy_uer = math.inf
    best_greedy_preds: List[List[int]] = []
    for bp in blank_penalties:
        preds = decode_ctc_greedy(padded_logits, len_tensor, blank_penalty=float(bp))
        uer = compute_uer(preds, cached_refs)
        avg_pred_len = float(np.mean([len(p) for p in preds]))
        empty_rate = float(np.mean([1.0 if len(p) == 0 else 0.0 for p in preds]))
        greedy_sweep[f"bp_{float(bp):.2f}"] = {
            "blank_penalty": float(bp),
            "uer": round(uer, 4),
            "avg_pred_len": round(avg_pred_len, 3),
            "empty_rate": round(empty_rate, 4),
        }
        if uer < best_greedy_uer:
            best_greedy_uer = uer
            best_bp = float(bp)
            best_greedy_preds = preds

    # 2. Beam search (no LM vs optional empirical bigram prior) on balanced subsample for speed
    n_total = len(cached_refs)
    if max_beam_samples > 0 and n_total > max_beam_samples:
        rng = np.random.default_rng(42)
        gran_to_idxs: Dict[str, List[int]] = {}
        for i, g in enumerate(cached_grans):
            gran_to_idxs.setdefault(g or "unspecified", []).append(i)
        beam_idxs: List[int] = []
        per_g = max(1, int(max_beam_samples) // max(1, len(gran_to_idxs)))
        for g_key in sorted(gran_to_idxs.keys()):
            pool = gran_to_idxs[g_key]
            take = min(len(pool), per_g)
            chosen = rng.choice(pool, size=take, replace=False).tolist()
            beam_idxs.extend(int(x) for x in chosen)
        beam_idxs.sort()
    else:
        beam_idxs = list(range(n_total))

    beam_idx_t = torch.tensor(beam_idxs, dtype=torch.long)
    beam_logits = padded_logits[beam_idx_t]
    beam_lens = len_tensor[beam_idx_t]
    beam_refs = [cached_refs[i] for i in beam_idxs]
    beam_grans = [cached_grans[i] for i in beam_idxs]
    beam_ids = [cached_ids[i] for i in beam_idxs]
    beam_greedy_preds = [best_greedy_preds[i] for i in beam_idxs]

    beam_no_lm_preds = decode_ctc_beam(
        beam_logits,
        beam_lens,
        beam_width=beam_width,
        blank_penalty=best_bp,
    )
    beam_no_lm_uer = compute_uer(beam_no_lm_preds, beam_refs)

    beam_lm_uer: Optional[float] = None
    beam_lm_preds: Optional[List[List[int]]] = None
    if train_edbu_sequences:
        bigram = fit_edbu_bigram_prior(train_edbu_sequences, vocab_size=EDBU_VOCAB_SIZE, alpha=0.5)
        beam_lm_preds = decode_ctc_beam(
            beam_logits,
            beam_lens,
            beam_width=beam_width,
            blank_penalty=best_bp,
            bigram_log_probs=bigram,
            lm_weight=lm_weight,
        )
        beam_lm_uer = compute_uer(beam_lm_preds, beam_refs)

    # 3. Granularity breakdown (barkunit vs barkseq)
    by_granularity: Dict[str, Dict[str, object]] = {}
    unique_grans = sorted(set(g or "unspecified" for g in cached_grans))
    for g in unique_grans:
        idxs_all = [i for i, gv in enumerate(cached_grans) if (gv or "unspecified") == g]
        idxs_b = [i for i, gv in enumerate(beam_grans) if (gv or "unspecified") == g]
        sub_refs = [cached_refs[i] for i in idxs_all]
        sub_g = [best_greedy_preds[i] for i in idxs_all]
        entry: Dict[str, object] = {
            "n_samples": len(idxs_all),
            "avg_ref_len": round(float(np.mean([len(r) for r in sub_refs])), 3),
            "greedy_uer": round(compute_uer(sub_g, sub_refs), 4),
            "beam_no_lm_uer": (
                round(compute_uer([beam_no_lm_preds[i] for i in idxs_b], [beam_refs[i] for i in idxs_b]), 4)
                if idxs_b
                else None
            ),
        }
        if beam_lm_preds is not None and idxs_b:
            entry["beam_bigram_uer"] = round(
                compute_uer([beam_lm_preds[i] for i in idxs_b], [beam_refs[i] for i in idxs_b]), 4
            )
        by_granularity[g] = entry

    pred_counts: Counter[int] = Counter(tok for seq in beam_no_lm_preds for tok in seq)
    examples: List[Dict[str, object]] = []
    for i in range(min(max_examples, len(beam_refs))):
        ex: Dict[str, object] = {
            "sample_id": beam_ids[i],
            "granularity": beam_grans[i] or "unspecified",
            "t_frames": cached_lengths[beam_idxs[i]],
            "ref": beam_refs[i],
            "pred_greedy_best_bp": beam_greedy_preds[i],
            "pred_beam_no_lm": beam_no_lm_preds[i],
        }
        if beam_lm_preds is not None:
            ex["pred_beam_bigram"] = beam_lm_preds[i]
        examples.append(ex)

    report = {
        "n_samples": len(cached_refs),
        "beam_eval_n_samples": len(beam_refs),
        "raw_blank_frame_fraction": round(float(blank_frames) / max(1, total_frames), 4),
        "avg_ref_len": round(float(np.mean([len(r) for r in cached_refs])), 3),
        "ref_token_histogram": {str(k): int(v) for k, v in sorted(ref_counts.items())},
        "ref_token_entropy_bits": _histogram_entropy(dict(ref_counts)),
        "pred_token_histogram_beam": {str(k): int(v) for k, v in sorted(pred_counts.items())},
        "pred_token_entropy_bits_beam": _histogram_entropy(dict(pred_counts)),
        "greedy_blank_penalty_sweep": greedy_sweep,
        "best_greedy_blank_penalty": best_bp,
        "best_greedy_uer": round(best_greedy_uer, 4),
        "beam_no_lm_uer": round(beam_no_lm_uer, 4),
        "beam_bigram_uer": round(beam_lm_uer, 4) if beam_lm_uer is not None else None,
        "by_granularity": by_granularity,
        "examples": examples,
    }

    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
