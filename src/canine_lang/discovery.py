"""Self-supervised acoustic discovery: K-Means clustering, NMI/Purity, Zipf's law, bigram transitions."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import normalized_mutual_info_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from canine_lang.constants import parse_edbu_sequence
from canine_lang.data.dataset import CanineSTTDataset, collate_stt_batch
from canine_lang.models.stt_model import CanineSTTModel


def cluster_purity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute cluster purity score in [0, 1]."""
    if len(y_true) == 0:
        return 0.0
    total = len(y_true)
    correct = 0
    for c in np.unique(y_pred):
        mask = y_pred == c
        counts = Counter(y_true[mask].tolist())
        correct += counts.most_common(1)[0][1]
    return float(correct) / float(total)


def fit_zipf_exponent(counts: np.ndarray) -> float:
    """Estimate Zipf slope exponent (-s where freq ~ rank^-s) via log-log OLS."""
    pos = np.sort(counts[counts > 0])[::-1]
    if len(pos) < 2:
        return 0.0
    ranks = np.arange(1, len(pos) + 1, dtype=np.float64)
    slope, _ = np.polyfit(np.log(ranks), np.log(pos.astype(np.float64)), deg=1)
    return float(-slope)


def compute_bigram_matrix(sequences: List[List[int]], vocab_size: int) -> np.ndarray:
    """Compute row-normalized bigram transition matrix over discrete acoustic units."""
    mat = np.zeros((vocab_size, vocab_size), dtype=np.float64)
    for seq in sequences:
        for a, b in zip(seq[:-1], seq[1:]):
            if 0 <= a < vocab_size and 0 <= b < vocab_size:
                mat[a, b] += 1.0
    row_sums = mat.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        prob = np.divide(mat, row_sums, out=np.zeros_like(mat), where=row_sums > 0)
    return prob.astype(np.float32)


def run_discovery(
    manifest_path: str | Path,
    out_dir: str | Path,
    backbone_name: str = "microsoft/wavlm-base-plus",
    backbone_type: str = "wavlm",
    max_samples: int = 8000,
    n_clusters: int = 64,
    batch_size: int = 16,
    max_duration_sec: float = 4.0,
    seed: int = 42,
    device: Optional[str] = None,
) -> Dict[str, object]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(manifest_path, low_memory=False)
    if len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=seed).reset_index(drop=True)

    ds = CanineSTTDataset(df, target_sr=16000, max_duration_sec=max_duration_sec, is_train=False, seed=seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_stt_batch)

    model = CanineSTTModel(
        backbone_name=backbone_name,
        backbone_type=backbone_type,
        neck_dim=256 if backbone_type == "dummy" else 512,
        neck_layers=1 if backbone_type == "dummy" else 2,
        neck_heads=4 if backbone_type == "dummy" else 8,
        unfreeze_top_k_layers=0,
    ).to(dev)
    model.eval()

    embeddings_list: List[np.ndarray] = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Extracting SSL embeddings"):
            wavs = batch["waveforms"].to(dev)  # type: ignore[union-attr]
            mask = batch["attention_mask"].to(dev)  # type: ignore[union-attr]
            lens = batch["waveform_lengths"].to(dev)  # type: ignore[union-attr]
            bb_out = model.backbone(input_values=wavs, attention_mask=mask, output_hidden_states=True)
            hs = bb_out.last_hidden_state  # (B, T, H)
            frame_lens = model.compute_frame_lengths(lens, max_frames=hs.shape[1])
            frame_mask = (torch.arange(hs.shape[1], device=dev).unsqueeze(0) < frame_lens.unsqueeze(1)).unsqueeze(-1)
            pooled = (hs * frame_mask).sum(dim=1) / frame_mask.sum(dim=1).clamp_min(1)
            embeddings_list.append(pooled.float().cpu().numpy())

    embs = np.concatenate(embeddings_list, axis=0)
    effective_k = min(n_clusters, max(2, len(embs) // 2))
    kmeans = MiniBatchKMeans(n_clusters=effective_k, random_state=seed, batch_size=min(256, max(16, len(embs))))
    cluster_ids = kmeans.fit_predict(embs)

    # Alignment metrics (NMI & Purity) against known attributes
    alignment: Dict[str, Dict[str, float]] = {}
    for col in ("activity", "environment", "arousal", "valence", "breed", "age_group"):
        if col not in df.columns:
            continue
        valid_mask = df[col].notna().to_numpy()
        if valid_mask.sum() < 10:
            continue
        y_true = df.loc[valid_mask, col].astype(str).to_numpy()
        y_pred = cluster_ids[valid_mask]
        alignment[col] = {
            "n_samples": int(valid_mask.sum()),
            "nmi": round(float(normalized_mutual_info_score(y_true, y_pred)), 4),
            "purity": round(float(cluster_purity(y_true, y_pred)), 4),
        }

    # Zipf's Law & Bigram transitions over EDBU sequences (fallback to cluster IDs if none)
    edbu_seqs = [parse_edbu_sequence(x) for x in df.get("edbu_collapsed", pd.Series(dtype="object")).tolist()]
    edbu_seqs = [s for s in edbu_seqs if len(s) > 0]
    if edbu_seqs:
        unit_counts = np.bincount([u for s in edbu_seqs for u in s], minlength=15)
        zipf_exp = fit_zipf_exponent(unit_counts)
        bigram_mat = compute_bigram_matrix(edbu_seqs, vocab_size=15)
        zipf_source = "edbu_collapsed"
    else:
        unit_counts = np.bincount(cluster_ids, minlength=effective_k)
        zipf_exp = fit_zipf_exponent(unit_counts)
        bigram_mat = compute_bigram_matrix([[int(c) for c in cluster_ids]], vocab_size=effective_k)
        zipf_source = "ssl_clusters"

    # Save PCA cluster scatter plot
    pca_dim = min(2, embs.shape[0], embs.shape[1])
    pca_coords = PCA(n_components=pca_dim, random_state=seed).fit_transform(embs)
    if pca_coords.shape[1] == 1:
        pca_coords = np.hstack([pca_coords, np.zeros_like(pca_coords)])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sc = axes[0].scatter(pca_coords[:, 0], pca_coords[:, 1], c=cluster_ids, cmap="tab20", s=14, alpha=0.75)
    axes[0].set_title(f"SSL Embedding Clusters (K={effective_k}, PCA)")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    fig.colorbar(sc, ax=axes[0], shrink=0.8)

    color_col = "activity" if df["activity"].notna().sum() >= 5 else "breed"
    if color_col in df.columns and df[color_col].notna().any():
        cats = df[color_col].fillna("unlabeled").astype(str)
        uniq = sorted(cats.unique())
        cmap = plt.get_cmap("tab10")
        for i, lbl in enumerate(uniq[:10]):
            m = (cats == lbl).to_numpy()
            axes[1].scatter(pca_coords[m, 0], pca_coords[m, 1], s=14, alpha=0.75, color=cmap(i), label=lbl)
        axes[1].set_title(f"SSL Space Colored by {color_col}")
        axes[1].legend(fontsize=7, loc="best")
    else:
        axes[1].scatter(pca_coords[:, 0], pca_coords[:, 1], s=14, alpha=0.75)
        axes[1].set_title("SSL Space")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    plt.tight_layout()
    plt.savefig(out / "cluster_map_pca.png", dpi=150)
    plt.close(fig)

    # Save Zipf & Bigram heatmap
    fig2, axes2 = plt.subplots(1, 2, figsize=(12, 4.8))
    sorted_counts = np.sort(unit_counts[unit_counts > 0])[::-1]
    ranks = np.arange(1, len(sorted_counts) + 1)
    axes2[0].loglog(ranks, sorted_counts, marker="o", linewidth=1.8)
    axes2[0].set_title(f"Zipf Distribution ({zipf_source}, exp={zipf_exp:.2f})")
    axes2[0].set_xlabel("Rank (log)")
    axes2[0].set_ylabel("Frequency (log)")
    axes2[0].grid(True, which="both", linestyle="--", alpha=0.4)

    im = axes2[1].imshow(bigram_mat[:20, :20], cmap="magma", aspect="auto")
    axes2[1].set_title(f"Bigram Transition Matrix ({zipf_source})")
    axes2[1].set_xlabel("Next Unit")
    axes2[1].set_ylabel("Current Unit")
    fig2.colorbar(im, ax=axes2[1], shrink=0.8)
    plt.tight_layout()
    plt.savefig(out / "zipf_and_transitions.png", dpi=150)
    plt.close(fig2)

    np.savez_compressed(out / "kmeans_centers.npz", centers=kmeans.cluster_centers_.astype(np.float32))

    metrics: Dict[str, object] = {
        "n_samples": int(len(embs)),
        "n_clusters": int(effective_k),
        "zipf_source": zipf_source,
        "zipf_exponent": round(zipf_exp, 4),
        "alignment": alignment,
    }
    (out / "discovery_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] Discovery report saved -> {out}")
    return metrics


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run SSL Acoustic Discovery on CanineLang manifest.")
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--backbone-name", type=str, default="microsoft/wavlm-base-plus")
    parser.add_argument("--backbone-type", type=str, default="wavlm", choices=["wavlm", "dummy"])
    parser.add_argument("--max-samples", type=int, default=8000)
    parser.add_argument("--n-clusters", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-duration-sec", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    run_discovery(
        manifest_path=args.manifest,
        out_dir=args.out_dir,
        backbone_name=args.backbone_name,
        backbone_type=args.backbone_type,
        max_samples=args.max_samples,
        n_clusters=args.n_clusters,
        batch_size=args.batch_size,
        max_duration_sec=args.max_duration_sec,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
