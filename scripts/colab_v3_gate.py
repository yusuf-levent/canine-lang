"""Headless Colab L4 runner for CanineLang v3-research Phase 0 + Phase 1 EDBU Gate.

Executed via:
    wsl bash -lc "colab exec -s v3gate -f /mnt/c/Users/Yusuf/Desktop/animal_translator/scripts/colab_v3_gate.py --timeout 0"
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/yusuf-levent/canine-lang.git"
BRANCH = "v3-research"
REPO_DIR = Path("/content/canine-lang")
DATA_DIR = Path("/content/data")
RUNS_DIR = Path("/content/runs_v3_research")
PAPER_DIR = Path("/content/paper")


def _run(cmd: list[str]) -> None:
    print(f"[gate] $ {' '.join(cmd)}", flush=True)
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


def main() -> None:
    import torch

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024**3)
        print(f"[gpu] {torch.cuda.get_device_name(0)} | VRAM={vram_gb:.1f} GB", flush=True)
        if vram_gb >= 35.0:
            profile = "v3_a100_wavlm_base"
        elif vram_gb >= 20.0:
            profile = "v3_l4_wavlm_base"
        else:
            profile = "v3_t4_wavlm_base"
    else:
        print("[gpu] WARNING: CUDA not available!", flush=True)
        profile = "cpu"
    print(f"[gate] selected profile={profile}", flush=True)

    if not REPO_DIR.exists():
        _run(["git", "clone", "-b", BRANCH, "--single-branch", REPO_URL, str(REPO_DIR)])
    else:
        _run(["git", "-C", str(REPO_DIR), "fetch", "origin", BRANCH])
        _run(["git", "-C", str(REPO_DIR), "checkout", BRANCH])
        _run(["git", "-C", str(REPO_DIR), "pull", "--ff-only", "origin", BRANCH])

    _run(["pip", "install", "-q", "-r", str(REPO_DIR / "requirements-colab.txt")])
    _run(["pip", "install", "-q", "-e", str(REPO_DIR), "--no-deps"])

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    _run([
        sys.executable,
        str(REPO_DIR / "scripts" / "run_v3_research.py"),
        "--matrix", str(REPO_DIR / "experiments" / "v3_matrix.yaml"),
        "--data-dir", str(DATA_DIR),
        "--runs-dir", str(RUNS_DIR),
        "--paper-dir", str(PAPER_DIR),
        "--phase", "phase0_data,phase1_edbu_gate",
        "--profile", profile,
        "--resume",
        "--budget-minutes", "60",
        "--stop-on-fail",
    ])

    print("\n===== PHASE 0 DATA AUDIT SUMMARY =====", flush=True)
    audit_path = DATA_DIR / "data_audit.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        print(json.dumps({
            "total_samples": audit.get("total_samples"),
            "all_overlaps_zero": audit.get("all_overlaps_zero"),
            "group_overlap": audit.get("group_overlap"),
            "quality_summary": audit.get("quality_summary"),
        }, indent=2, ensure_ascii=False), flush=True)

    exp_dir = RUNS_DIR / "phase1_edbu_gate__wavlm_base_plus_gate__s42"
    print("\n===== PHASE 1 EVAL REPORT =====", flush=True)
    eval_path = exp_dir / "eval_report.json"
    if eval_path.exists():
        print(eval_path.read_text(encoding="utf-8"), flush=True)

    print("\n===== PHASE 1 EDBU DEBUG SUMMARY =====", flush=True)
    dbg_path = exp_dir / "edbu_debug_report.json"
    if dbg_path.exists():
        dbg = json.loads(dbg_path.read_text(encoding="utf-8"))
        print(json.dumps({
            k: dbg.get(k)
            for k in (
                "n_samples",
                "beam_eval_n_samples",
                "raw_blank_frame_fraction",
                "avg_ref_len",
                "ref_token_entropy_bits",
                "pred_token_entropy_bits_beam",
                "greedy_blank_penalty_sweep",
                "best_greedy_blank_penalty",
                "best_greedy_uer",
                "beam_no_lm_uer",
                "beam_bigram_uer",
                "by_granularity",
            )
        }, indent=2, ensure_ascii=False), flush=True)

    print("\n[gate] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
