from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from canine_lang.audio_utils import save_audio
from canine_lang.discovery import cluster_purity, compute_bigram_matrix, fit_zipf_exponent, run_discovery
from canine_lang.multimodal import compute_motion_energy_series, fuse_audio_and_motion


def test_discovery_math_helpers():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_pred = np.array([5, 5, 5, 9, 9, 9])
    assert cluster_purity(y_true, y_pred) == 1.0

    # Synthetic Zipf counts (rank^-1)
    ranks = np.arange(1, 20)
    counts = np.round(1000.0 / ranks)
    exp = fit_zipf_exponent(counts)
    assert 0.85 <= exp <= 1.15

    mat = compute_bigram_matrix([[0, 1, 2, 0, 1]], vocab_size=4)
    assert mat.shape == (4, 4)
    assert abs(float(mat[0, 1]) - 1.0) < 1e-5


def test_run_discovery_smoke(tmp_path: Path):
    rows = []
    for i in range(8):
        p = tmp_path / f"d_{i}.wav"
        t = np.linspace(0, 0.4, 6400, endpoint=False, dtype=np.float32)
        save_audio(p, 0.2 * np.sin(2 * np.pi * (250 + 50 * i) * t), sr=16000)
        rows.append(
            {
                "sample_id": f"s_{i}",
                "dataset": "catvd",
                "split": "train",
                "audio_path": str(p),
                "dog_id": f"d_{i}",
                "duration_sec": 0.4,
                "breed": "husky" if i < 4 else "pitbull",
                "age_group": "adult",
                "activity": "playing with human" if i < 4 else "rest",
                "environment": "indoor (general)",
                "arousal": "high" if i < 4 else "low",
                "valence": "positive" if i < 4 else "neutral",
                "edbu_collapsed": "0 1 3 1",
                "edbu_full": "0 0 1 3 1",
            }
        )
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)

    out_dir = tmp_path / "disc_out"
    metrics = run_discovery(manifest, out_dir, backbone_type="dummy", max_samples=8, n_clusters=3, batch_size=4)
    assert (out_dir / "discovery_metrics.json").exists()
    assert (out_dir / "cluster_map_pca.png").exists()
    assert (out_dir / "zipf_and_transitions.png").exists()
    assert (out_dir / "kmeans_centers.npz").exists()
    assert metrics["n_samples"] == 8


def test_motion_energy_and_fusion(tmp_path: Path):
    vid_path = tmp_path / "synth.avi"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 90))
    for i in range(15):
        frame = np.zeros((90, 160, 3), dtype=np.uint8)
        x = (i * 8) % 130
        cv2.rectangle(frame, (x, 20), (x + 25, 65), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()

    times, energies = compute_motion_energy_series(vid_path, sample_fps=5.0)
    assert times.size > 0 and energies.size == times.size
    assert float(np.max(energies)) > 0.0

    note = fuse_audio_and_motion(
        {"arousal": {"label": "high"}, "activity": {"label": "playing with human"}},
        mean_motion=0.45,
        peak_motion=0.90,
    )
    assert "Hareket Seviyesi" in note
