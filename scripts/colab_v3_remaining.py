"""Self-contained Colab runner for remaining CanineLang v3-research batches.

Batches:
  p1: breed_only, age_only, edbu_only (completes Table 2 Single-Task vs Multi-Task)
  p2: aves_bio (s42), wavlm_base_plus (s1337), wavlm_base_plus (s2025) (Table 1 + 3-seed stats)
  p3: no_clean, barkseq_only, no_ema_ls (Table 3 controlled ablations)
  p4: aves_bio (s1337, s2025) (completes 3-seed Table 1 comparison)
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
    print(f"[rem] $ {' '.join(cmd)}", flush=True)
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
    batch = os.environ.get("BATCH", "p1").strip().lower()
    if not REPO_DIR.exists():
        _run(["git", "clone", "-b", BRANCH, "--single-branch", REPO_URL, str(REPO_DIR)])
        _run(["pip", "install", "-q", "-r", str(REPO_DIR / "requirements-colab.txt")])
        _run(["pip", "install", "-q", "-e", str(REPO_DIR), "--no-deps"])
    else:
        _run(["git", "-C", str(REPO_DIR), "fetch", "origin", BRANCH])
        _run(["git", "-C", str(REPO_DIR), "pull", "--ff-only", "origin", BRANCH])

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    if batch == "p1":
        exp_ids = [
            "phase2_table2_singletask__breed_only__s42",
            "phase2_table2_singletask__age_only__s42",
            "phase2_table2_singletask__edbu_only__s42",
        ]
        phases = "phase0_data,phase2_table2_singletask"
    elif batch == "p2":
        exp_ids = [
            "phase2_table1_backbones__aves_bio__s42",
            "phase2_table1_backbones__wavlm_base_plus__s1337",
            "phase2_table1_backbones__wavlm_base_plus__s2025",
        ]
        phases = "phase0_data,phase2_table1_backbones"
    elif batch == "p3":
        exp_ids = [
            "phase2_table3_ablations__no_clean__s42",
            "phase2_table3_ablations__barkseq_only__s42",
            "phase2_table3_ablations__no_ema_ls__s42",
        ]
        phases = "phase0_data,phase2_table3_ablations"
    elif batch == "p4":
        exp_ids = [
            "phase2_table1_backbones__aves_bio__s1337",
            "phase2_table1_backbones__aves_bio__s2025",
        ]
        phases = "phase0_data,phase2_table1_backbones"
    else:
        raise ValueError(f"Unknown BATCH={batch}")

    # Run each experiment individually so progress prints cleanly after every single run
    for eid in exp_ids:
        print(f"\n========== START {eid} ==========", flush=True)
        _run([
            sys.executable,
            str(REPO_DIR / "scripts" / "run_v3_research.py"),
            "--matrix", str(REPO_DIR / "experiments" / "v3_matrix.yaml"),
            "--data-dir", str(DATA_DIR),
            "--runs-dir", str(RUNS_DIR),
            "--paper-dir", str(PAPER_DIR),
            "--phase", phases,
            "--exp-ids", eid,
            "--resume",
        ])
        ev = RUNS_DIR / eid / "eval_report.json"
        if ev.exists():
            print(f"----- EVAL {eid} -----", flush=True)
            print(ev.read_text(encoding="utf-8"), flush=True)
        dbg = RUNS_DIR / eid / "edbu_debug_report.json"
        if dbg.exists():
            d = json.loads(dbg.read_text(encoding="utf-8"))
            print(f"----- EDBU_DEBUG {eid} -----", flush=True)
            print(json.dumps({
                k: d.get(k)
                for k in (
                    "n_samples",
                    "raw_blank_frame_fraction",
                    "ref_token_entropy_bits",
                    "pred_token_entropy_bits_beam",
                    "best_greedy_blank_penalty",
                    "best_greedy_uer",
                    "beam_no_lm_uer",
                    "beam_bigram_uer",
                    "by_granularity",
                )
            }, indent=2, ensure_ascii=False), flush=True)

    print(f"\n[rem] BATCH={batch} ALL DONE", flush=True)


if __name__ == "__main__":
    main()
