"""Runs the controlled 100Hz CTC upsampling experiment + downloads report on warm v3gate2."""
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
    print(f"[100hz] $ {' '.join(cmd)}", flush=True)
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
    _run(["git", "-C", str(REPO_DIR), "fetch", "origin", "v3-research"])
    _run(["git", "-C", str(REPO_DIR), "pull", "--ff-only", "origin", "v3-research"])

    exp_id = "phase1_edbu_gate__wavlm_base_plus_100hz__s42"
    _run([
        sys.executable,
        str(REPO_DIR / "scripts" / "run_v3_research.py"),
        "--matrix", str(REPO_DIR / "experiments" / "v3_matrix.yaml"),
        "--data-dir", str(DATA_DIR),
        "--runs-dir", str(RUNS_DIR),
        "--paper-dir", str(PAPER_DIR),
        "--phase", "phase1_edbu_gate",
        "--exp-ids", exp_id,
        "--profile", "v3_t4_wavlm_base",
        "--resume",
        "--stop-on-fail",
    ])

    exp_dir = RUNS_DIR / exp_id
    print("\n===== 100HZ EVAL REPORT =====", flush=True)
    ev = exp_dir / "eval_report.json"
    if ev.exists():
        print(ev.read_text(encoding="utf-8"), flush=True)

    print("\n===== 100HZ EDBU DEBUG SUMMARY =====", flush=True)
    dbg = exp_dir / "edbu_debug_report.json"
    if dbg.exists():
        d = json.loads(dbg.read_text(encoding="utf-8"))
        print(json.dumps({
            k: d.get(k)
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
    print("[100hz] DONE", flush=True)


if __name__ == "__main__":
    main()
