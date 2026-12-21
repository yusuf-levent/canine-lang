"""Headless stage runner for executing CanineLang v2 XL on Google Colab via WSL `colab exec`."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_DIR = Path("/content/canine-lang")
DATA_DIR = Path("/content/data")
RUNS_DIR = Path("/content/runs_v2")


def _run(cmd: list[str]) -> None:
    print(f"[stage] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")


def _detect_xl_profile() -> str:
    import torch

    if not torch.cuda.is_available():
        return "cpu"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"[gpu] {torch.cuda.get_device_name(0)} | VRAM={vram_gb:.1f} GB", flush=True)
    if vram_gb >= 70.0:
        return "h100_xl"
    if vram_gb >= 35.0:
        return "a100_xl"
    if vram_gb >= 20.0:
        return "l4_xl"
    return "t4"


def main() -> None:
    stage = os.environ.get("STAGE", "setup").strip().lower()
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if stage == "setup":
        if not REPO_DIR.exists():
            _run(["git", "clone", "https://github.com/yusuf-levent/canine-lang.git", str(REPO_DIR)])
        else:
            _run(["git", "-C", str(REPO_DIR), "pull", "--ff-only"])
        _run(["pip", "install", "-q", "-r", str(REPO_DIR / "requirements-colab.txt")])
        _run(["pip", "install", "-q", "-e", str(REPO_DIR), "--no-deps"])
        print("[done] setup complete", flush=True)
        return

    if str(REPO_DIR / "src") not in sys.path:
        sys.path.insert(0, str(REPO_DIR / "src"))

    profile = os.environ.get("PROFILE") or _detect_xl_profile()
    print(f"[stage={stage}] profile={profile}", flush=True)

    if stage == "prepare_audio":
        if not (DATA_DIR / "manifest.csv").exists():
            _run(["canine-prepare", "--data-dir", str(DATA_DIR), "--include-both-catvd"])
        else:
            print("[skip] manifest.csv already exists", flush=True)

    elif stage == "train_stt":
        epochs = os.environ.get("STT_EPOCHS")
        max_epoch_samples = os.environ.get("MAX_EPOCH_SAMPLES")
        cmd = [
            "canine-train-stt",
            "--manifest", str(DATA_DIR / "manifest.csv"),
            "--out-dir", str(RUNS_DIR / "stt"),
            "--profile", profile,
            "--resume",
        ]
        if epochs:
            cmd += ["--epochs", epochs]
        if max_epoch_samples:
            cmd += ["--max-epoch-samples", max_epoch_samples]
        _run(cmd)

    elif stage == "prepare_interpet":
        if not (DATA_DIR / "interpet_manifest.csv").exists():
            _run(["canine-prepare-interpet", "--data-dir", str(DATA_DIR)])
        if not (RUNS_DIR / "mm_features" / "mm_features_train.pt").exists():
            cmd = [
                "canine-extract-mm",
                "--manifest", str(DATA_DIR / "interpet_manifest.csv"),
                "--out-dir", str(RUNS_DIR / "mm_features"),
                "--vision-type", "siglip",
                "--clip-model-name", "google/siglip-base-patch16-224",
            ]
            stt_best = RUNS_DIR / "stt" / "best.pt"
            if stt_best.exists():
                cmd += ["--stt-ckpt", str(stt_best)]
            _run(cmd)

    elif stage == "train_mm":
        _run([
            "canine-train-mm",
            "--features-dir", str(RUNS_DIR / "mm_features"),
            "--out-dir", str(RUNS_DIR / "mm"),
            "--profile", profile,
            "--resume",
        ])

    elif stage == "extract_tts":
        if not (RUNS_DIR / "tts_tokens" / "tts_tokens_train.pt").exists():
            _run([
                "canine-extract-tokens",
                "--manifest", str(DATA_DIR / "manifest.csv"),
                "--out-dir", str(RUNS_DIR / "tts_tokens"),
                "--max-duration", "4.0",
                "--batch-size", "24",
            ])

    elif stage == "train_tts":
        epochs = os.environ.get("TTS_EPOCHS")
        cmd = [
            "canine-train-tts",
            "--tokens-dir", str(RUNS_DIR / "tts_tokens"),
            "--out-dir", str(RUNS_DIR / "tts"),
            "--profile", profile,
            "--resume",
        ]
        if epochs:
            cmd += ["--epochs", epochs]
        _run(cmd)

    elif stage == "discover":
        if not (RUNS_DIR / "discovery" / "discovery_metrics.json").exists():
            _run([
                "canine-discover",
                "--manifest", str(DATA_DIR / "manifest.csv"),
                "--out-dir", str(RUNS_DIR / "discovery"),
                "--max-samples", "3000",
                "--batch-size", "32",
            ])

    elif stage == "eval":
        cmd = [
            "canine-eval",
            "--manifest", str(DATA_DIR / "manifest.csv"),
            "--stt-ckpt", str(RUNS_DIR / "stt" / "best.pt"),
            "--out-dir", str(RUNS_DIR / "eval"),
        ]
        tts_best = RUNS_DIR / "tts" / "best.pt"
        if tts_best.exists():
            cmd += ["--tts-ckpt", str(tts_best)]
        _run(cmd)

    elif stage == "serve":
        cmd = [
            "canine-app",
            "--stt-ckpt", str(RUNS_DIR / "stt" / "best.pt"),
            "--share",
        ]
        mm_best = RUNS_DIR / "mm" / "best.pt"
        tts_best = RUNS_DIR / "tts" / "best.pt"
        disc_dir = RUNS_DIR / "discovery"
        if mm_best.exists():
            cmd += ["--mm-ckpt", str(mm_best)]
        if tts_best.exists():
            cmd += ["--tts-ckpt", str(tts_best)]
        if disc_dir.exists():
            cmd += ["--discovery-dir", str(disc_dir)]
        _run(cmd)

    else:
        raise ValueError(f"Unknown STAGE: {stage}")

    print(f"[done] stage={stage}", flush=True)


if __name__ == "__main__":
    main()
