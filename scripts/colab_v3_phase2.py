"""Headless Colab runner for CanineLang v3-research Phase 2 waves.

Reads WAVE env var ("2a" = all 5 Single-Task baselines; "2b" = AVES-Bio + 3-seed WavLM-Base+ + ablations).
Automatically generates paper tables & figures after each wave.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_DIR = Path("/content/canine-lang")
DATA_DIR = Path("/content/data")
RUNS_DIR = Path("/content/runs_v3_research")
PAPER_DIR = Path("/content/paper")


def _run(cmd: list[str]) -> None:
    print(f"[phase2] $ {' '.join(cmd)}", flush=True)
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
    wave = os.environ.get("WAVE", "2a").strip().lower()
    _run(["git", "-C", str(REPO_DIR), "fetch", "origin", "v3-research"])
    _run(["git", "-C", str(REPO_DIR), "pull", "--ff-only", "origin", "v3-research"])

    if wave == "2a":
        # All 5 Single-Task baselines (Table 2)
        exp_ids = ",".join([
            "phase2_table2_singletask__emotion_only__s42",
            "phase2_table2_singletask__activity_only__s42",
            "phase2_table2_singletask__breed_only__s42",
            "phase2_table2_singletask__age_only__s42",
            "phase2_table2_singletask__edbu_only__s42",
        ])
        phases = "phase2_table2_singletask,paper_tables"
    elif wave == "2b":
        # 3-seed WavLM-Base+ + bioacoustic AVES + controlled ablations (Tables 1 & 3)
        exp_ids = ",".join([
            "phase2_table1_backbones__wavlm_base_plus__s42",
            "phase2_table1_backbones__wavlm_base_plus__s1337",
            "phase2_table1_backbones__wavlm_base_plus__s2025",
            "phase2_table1_backbones__aves_bio__s42",
            "phase2_table3_ablations__no_clean__s42",
            "phase2_table3_ablations__barkseq_only__s42",
            "phase2_table3_ablations__no_ema_ls__s42",
        ])
        phases = "phase2_table1_backbones,phase2_table3_ablations,paper_tables"
    else:
        raise ValueError(f"Unknown WAVE={wave}")

    _run([
        sys.executable,
        str(REPO_DIR / "scripts" / "run_v3_research.py"),
        "--matrix", str(REPO_DIR / "experiments" / "v3_matrix.yaml"),
        "--data-dir", str(DATA_DIR),
        "--runs-dir", str(RUNS_DIR),
        "--paper-dir", str(PAPER_DIR),
        "--phase", phases,
        "--exp-ids", exp_ids,
        "--resume",
    ])

    state_path = RUNS_DIR / "experiment_state.json"
    print(f"\n===== WAVE {wave.upper()} SUMMARY =====", flush=True)
    if state_path.exists():
        st = json.loads(state_path.read_text(encoding="utf-8"))
        for eid, rec in sorted(st.get("experiments", {}).items()):
            print(
                f"  {eid}: status={rec.get('status')} | best_val={rec.get('best_val_score')} | "
                f"test_F1={rec.get('test_mean_macro_f1')} | test_UER={rec.get('test_edbu_uer')} | "
                f"elapsed={rec.get('elapsed_sec')}s",
                flush=True,
            )
    print(f"[phase2] WAVE {wave.upper()} DONE", flush=True)


if __name__ == "__main__":
    main()
