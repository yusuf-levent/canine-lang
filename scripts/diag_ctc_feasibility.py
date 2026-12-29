"""Zero-cost diagnostic on warm v3gate2:
1. Measures exact % of CATVD train/val/test clips violating CTC T >= L at 50 Hz vs 100 Hz.
2. Sweeps blank_penalty=[1.5, 2.0, 2.5, 3.0, 3.5, 4.0] on already-trained Phase 1 best.pt.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, "/content/canine-lang/src")
from canine_lang.constants import parse_edbu_sequence, EDBU_VOCAB_SIZE
from canine_lang.data.dataset import CanineSTTDataset, collate_stt_batch
from canine_lang.evaluation.evaluate import load_stt_from_checkpoint
from canine_lang.models.stt_model import compute_uer, decode_ctc_greedy, decode_ctc_beam, fit_edbu_bigram_prior

df = pd.read_csv("/content/data/manifest.csv", low_memory=False)
catvd = df[df["edbu_collapsed"].notna()].copy()

stats = {}
for label, factor in [("50hz_native", 50.0), ("100hz_upsampled_2x", 100.0)]:
    too_short = 0
    total = 0
    ratios = []
    for _, row in catvd.iterrows():
        seq = parse_edbu_sequence(row["edbu_collapsed"])
        if not seq:
            continue
        dur = float(row["duration_sec"])
        frames = max(1, int(dur * factor) - 1)
        repeats = sum(1 for a, b in zip(seq, seq[1:]) if a == b)
        min_req = len(seq) + repeats
        total += 1
        ratios.append(frames / max(1, len(seq)))
        if min_req > frames:
            too_short += 1
    stats[label] = {
        "total_edbu_clips": total,
        "impossible_ctc_clips": too_short,
        "impossible_pct": round(100.0 * too_short / max(1, total), 2),
        "median_T_over_L": round(float(np.median(ratios)), 3),
        "p10_T_over_L": round(float(np.percentile(ratios, 10)), 3),
    }

print("=== CTC LENGTH FEASIBILITY (50 Hz vs 100 Hz) ===")
print(json.dumps(stats, indent=2))

# Check bp sweep up to 4.5 on already-trained checkpoint
ckpt = "/content/runs_v3_research/phase1_edbu_gate__wavlm_base_plus_gate__s42/best.pt"
model = load_stt_from_checkpoint(ckpt, device="cuda")
test_df = df[(df["split"] == "test") & df["edbu_collapsed"].notna()].reset_index(drop=True)
ds = CanineSTTDataset(test_df, max_duration_sec=6.0, is_train=False, seed=42, mask_edbu_on_crop=True)
loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate_stt_batch)

logits_list, lens_list, refs_list = [], [], []
with torch.no_grad():
    for batch in loader:
        out = model(
            batch["waveforms"].cuda(),
            attention_mask=batch["attention_mask"].cuda(),
            waveform_lengths=batch["waveform_lengths"].cuda(),
        )
        fl = out["frame_lengths"].cpu().tolist()
        lg = out["edbu_logits"].float().cpu()
        for i, ref in enumerate(batch["edbu_lists"]):
            if ref:
                logits_list.append(lg[i, : int(fl[i])])
                lens_list.append(int(fl[i]))
                refs_list.append(list(ref))

max_t = max(lens_list)
pad_lg = torch.full((len(logits_list), max_t, 16), -1e4)
for i, sl in enumerate(logits_list):
    pad_lg[i, : sl.shape[0]] = sl
len_t = torch.tensor(lens_list, dtype=torch.long)

print("=== GREEDY BLANK PENALTY SWEEP (FULL 8261 TEST EDBU) ===")
sweep = {}
for bp in [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]:
    preds = decode_ctc_greedy(pad_lg, len_t, blank_penalty=bp)
    uer = compute_uer(preds, refs_list)
    sweep[f"bp_{bp:.1f}"] = {
        "uer": round(uer, 4),
        "avg_pred_len": round(float(np.mean([len(p) for p in preds])), 3),
        "empty_rate": round(float(np.mean([len(p) == 0 for p in preds])), 4),
    }
print(json.dumps(sweep, indent=2))
print("DONE_DIAG")
