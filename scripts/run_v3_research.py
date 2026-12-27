"""Single-command fault-tolerant autonomous runner for CanineLang v3-research.

Features:
- Expands `experiments/v3_matrix.yaml` across requested phases & seeds
- Maintains atomic `runs_v3_research/experiment_state.json` (`pending | running | done | failed`)
- Resumes interrupted runs from `latest.pt` without re-running completed experiments (`--resume`)
- Supports `--budget-minutes` wall-clock cap so Colab GPU quota is never burned accidentally
- Automatically writes `eval_report.json`, `test_predictions.jsonl`, and `edbu_debug_report.json`
- Zero polling: designed to run once from start to completion or budget stop
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

# Ensure local src/ is importable when invoked as a standalone script
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from canine_lang.config import STTConfig, get_stt_config
from canine_lang.constants import parse_edbu_sequence
from canine_lang.data.dataset import CanineSTTDataset, collate_stt_batch
from canine_lang.evaluation.edbu_debug import run_edbu_diagnostics
from canine_lang.evaluation.evaluate import load_stt_from_checkpoint
from canine_lang.evaluation.paper_tables import generate_all_paper_artifacts
from canine_lang.training.train_stt import evaluate_stt, train_stt

VALID_PHASES = [
    "phase0_data",
    "phase1_edbu_gate",
    "phase2_table1_backbones",
    "phase2_table2_singletask",
    "phase2_table3_ablations",
    "paper_tables",
    "all",
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def load_state(state_path: Path) -> Dict[str, Any]:
    if state_path.exists():
        return json.loads(state_path.read_text(encoding="utf-8"))
    return {"created_at": _utc_now(), "updated_at": _utc_now(), "experiments": {}}


def expand_matrix(
    matrix: Dict[str, Any],
    phases: Sequence[str],
    exp_ids_filter: Optional[Sequence[str]] = None,
    profile_override: Optional[str] = None,
) -> List[Dict[str, Any]]:
    groups = matrix.get("groups", {})
    defaults = matrix.get("defaults", {})
    selected_groups = list(groups.keys()) if "all" in phases else [p for p in phases if p in groups]

    jobs: List[Dict[str, Any]] = []
    id_set = set(exp_ids_filter) if exp_ids_filter else None

    for group_name in selected_groups:
        for spec in groups.get(group_name, []):
            model_key = str(spec["model_key"])
            seeds = spec.get("seeds", defaults.get("seeds", [42]))
            epochs = int(spec.get("epochs", defaults.get("epochs", 12)))
            profile = profile_override or str(spec.get("profile", defaults.get("profile", "v3_a100_wavlm_base")))
            overrides = dict(spec.get("overrides") or {})
            if defaults.get("max_epoch_samples") is not None and "max_epoch_samples" not in overrides:
                overrides["max_epoch_samples"] = defaults["max_epoch_samples"]

            for seed in seeds:
                exp_id = f"{group_name}__{model_key}__s{seed}"
                if id_set is not None and exp_id not in id_set:
                    continue
                jobs.append(
                    {
                        "exp_id": exp_id,
                        "group": group_name,
                        "model_key": model_key,
                        "table_label": str(spec.get("table_label", model_key)),
                        "profile": profile,
                        "epochs": epochs,
                        "seed": int(seed),
                        "overrides": overrides,
                    }
                )
    return jobs


def _build_stt_config(job: Dict[str, Any]) -> STTConfig:
    cfg = get_stt_config(job["profile"])
    cfg.epochs = int(job["epochs"])
    cfg.seed = int(job["seed"])
    for k, v in job.get("overrides", {}).items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg


def _run_post_eval(
    manifest_path: Path,
    run_dir: Path,
    cfg: STTConfig,
) -> Dict[str, Any]:
    best_ckpt = run_dir / "best.pt"
    if not best_ckpt.exists():
        return {}
    device_str = "cuda" if torch.cuda.is_available() and cfg.profile not in ("smoke", "v3_smoke", "cpu") else "cpu"
    device = torch.device(device_str)
    model = load_stt_from_checkpoint(best_ckpt, device=device_str)
    df = pd.read_csv(manifest_path, low_memory=False)

    eval_report: Dict[str, Any] = {}
    for split in ("val", "test"):
        split_df = df[df["split"] == split].reset_index(drop=True)
        if split_df.empty:
            continue
        ds = CanineSTTDataset(
            split_df,
            max_duration_sec=cfg.max_duration_sec,
            is_train=False,
            seed=cfg.seed,
            mask_edbu_on_crop=cfg.mask_edbu_on_crop,
        )
        loader = DataLoader(ds, batch_size=max(1, cfg.batch_size), shuffle=False, collate_fn=collate_stt_batch)
        res = evaluate_stt(
            model,
            loader,
            device,
            decode_mode="greedy",
            beam_width=cfg.ctc_beam_width,
            blank_penalty=cfg.blank_penalty,
            return_predictions=(split == "test"),
        )
        if split == "test" and isinstance(res, dict) and "metrics" in res:
            eval_report[split] = res["metrics"]
            preds_path = run_dir / "test_predictions.jsonl"
            with preds_path.open("w", encoding="utf-8") as fh:
                for rec in res["predictions"]:  # type: ignore[union-attr]
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        else:
            eval_report[split] = res

    _atomic_write_json(run_dir / "eval_report.json", eval_report)

    # EDBU diagnostics on held-out test (or val fallback) if EDBU is enabled
    if cfg.enable_edbu_ctc:
        diag_split = "test" if not df[df["split"] == "test"].empty else "val"
        diag_df = df[df["split"] == diag_split].reset_index(drop=True)
        if not diag_df.empty:
            train_seqs: List[List[int]] = []
            if "edbu_collapsed" in df.columns:
                for raw in df.loc[df["split"] == "train", "edbu_collapsed"].dropna().tolist():
                    parsed = parse_edbu_sequence(raw)
                    if parsed:
                        train_seqs.append(parsed)
            diag_ds = CanineSTTDataset(
                diag_df,
                max_duration_sec=cfg.max_duration_sec,
                is_train=False,
                seed=cfg.seed,
                mask_edbu_on_crop=cfg.mask_edbu_on_crop,
            )
            diag_loader = DataLoader(diag_ds, batch_size=max(1, cfg.batch_size), shuffle=False, collate_fn=collate_stt_batch)
            run_edbu_diagnostics(
                model=model,
                loader=diag_loader,
                device=device,
                train_edbu_sequences=train_seqs if train_seqs else None,
                beam_width=cfg.ctc_beam_width,
                out_path=run_dir / "edbu_debug_report.json",
            )
    return eval_report


def run_queue(
    matrix_path: Path,
    data_dir: Path,
    runs_dir: Path,
    paper_dir: Path,
    phases: Sequence[str],
    exp_ids: Optional[Sequence[str]] = None,
    profile_override: Optional[str] = None,
    resume: bool = False,
    dry_run: bool = False,
    budget_minutes: Optional[float] = None,
    stop_on_fail: bool = False,
) -> Dict[str, Any]:
    matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
    jobs = expand_matrix(matrix, phases=phases, exp_ids_filter=exp_ids, profile_override=profile_override)
    runs_dir.mkdir(parents=True, exist_ok=True)
    state_path = runs_dir / "experiment_state.json"
    state = load_state(state_path)

    if dry_run:
        print(f"[dry-run] {len(jobs)} experiment(s) selected for phases={list(phases)}:", flush=True)
        for j in jobs:
            print(
                f"  - {j['exp_id']} | profile={j['profile']} | epochs={j['epochs']} | "
                f"seed={j['seed']} | overrides={j['overrides']}",
                flush=True,
            )
        return {"dry_run": True, "n_jobs": len(jobs), "jobs": jobs}

    start_wall = time.monotonic()
    manifest_path = data_dir / "manifest.csv"

    if "phase0_data" in phases or "all" in phases:
        if not manifest_path.exists():
            print(f"[phase0_data] manifest.csv missing — running canine-prepare --v3-research -> {data_dir}", flush=True)
            from canine_lang.data.prepare import main as prepare_main

            prepare_main(["--data-dir", str(data_dir), "--v3-research"])
            if not manifest_path.exists() and stop_on_fail:
                raise FileNotFoundError(f"Missing manifest after prepare: {manifest_path}")

    for job in jobs:
        exp_id = job["exp_id"]
        existing = state["experiments"].get(exp_id, {})
        if resume and existing.get("status") == "done":
            print(f"[skip] {exp_id} already done", flush=True)
            continue

        if budget_minutes is not None:
            elapsed_min = (time.monotonic() - start_wall) / 60.0
            if elapsed_min >= float(budget_minutes):
                print(
                    f"[budget] Stopping cleanly after {elapsed_min:.2f} min (budget={budget_minutes} min). "
                    f"Run with --resume to continue remaining experiments.",
                    flush=True,
                )
                break

        run_dir = runs_dir / exp_id
        cfg = _build_stt_config(job)
        state["experiments"][exp_id] = {
            **existing,
            "exp_id": exp_id,
            "group": job["group"],
            "model_key": job["model_key"],
            "table_label": job["table_label"],
            "profile": cfg.profile,
            "seed": cfg.seed,
            "run_dir": str(run_dir),
            "status": "running",
            "started_at": _utc_now(),
            "error": None,
        }
        state["updated_at"] = _utc_now()
        _atomic_write_json(state_path, state)

        t0 = time.monotonic()
        print(f"[start] {exp_id} (profile={cfg.profile}, epochs={cfg.epochs}, seed={cfg.seed})", flush=True)
        try:
            train_res = train_stt(
                manifest_path=manifest_path,
                out_dir=run_dir,
                cfg=cfg,
                resume=(resume and (run_dir / "latest.pt").exists()),
            )
            eval_report = _run_post_eval(manifest_path=manifest_path, run_dir=run_dir, cfg=cfg)
            elapsed = round(time.monotonic() - t0, 2)
            test_m = eval_report.get("test") or eval_report.get("val") or {}

            state["experiments"][exp_id].update(
                {
                    "status": "done",
                    "finished_at": _utc_now(),
                    "elapsed_sec": elapsed,
                    "best_val_score": round(float(train_res.get("best_score", 0.0)), 4),
                    "test_mean_macro_f1": test_m.get("mean_macro_f1"),
                    "test_edbu_uer": test_m.get("edbu_uer"),
                    "error": None,
                }
            )
            state["updated_at"] = _utc_now()
            _atomic_write_json(state_path, state)
            print(
                f"[done] {exp_id} ({elapsed}s) | best_val={train_res.get('best_score', 0.0):.4f} | "
                f"test_F1={test_m.get('mean_macro_f1')} | test_UER={test_m.get('edbu_uer')}",
                flush=True,
            )
        except Exception as exc:
            elapsed = round(time.monotonic() - t0, 2)
            tb = traceback.format_exc(limit=8)
            state["experiments"][exp_id].update(
                {
                    "status": "failed",
                    "finished_at": _utc_now(),
                    "elapsed_sec": elapsed,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            state["updated_at"] = _utc_now()
            _atomic_write_json(state_path, state)
            print(f"[failed] {exp_id} ({elapsed}s): {exc}\n{tb}", flush=True)
            if stop_on_fail:
                raise

    if "paper_tables" in phases or "all" in phases:
        print(f"[paper_tables] Generating tables & figures -> {paper_dir}", flush=True)
        generate_all_paper_artifacts(runs_dir=runs_dir, out_dir=paper_dir)

    return state


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Autonomous fault-tolerant runner for CanineLang v3-research.")
    parser.add_argument("--matrix", type=str, default="experiments/v3_matrix.yaml")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--runs-dir", type=str, default="runs_v3_research")
    parser.add_argument("--paper-dir", type=str, default="paper")
    parser.add_argument("--phase", type=str, default="phase1_edbu_gate", help="Comma-separated phases or 'all'.")
    parser.add_argument("--exp-ids", type=str, default=None, help="Optional comma-separated experiment IDs.")
    parser.add_argument("--profile", type=str, default=None, help="Optional STTConfig profile override.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--budget-minutes", type=float, default=None)
    parser.add_argument("--stop-on-fail", action="store_true")
    args = parser.parse_args(argv)

    phases = [p.strip() for p in args.phase.split(",") if p.strip()]
    exp_ids = [x.strip() for x in args.exp_ids.split(",") if x.strip()] if args.exp_ids else None
    run_queue(
        matrix_path=Path(args.matrix),
        data_dir=Path(args.data_dir),
        runs_dir=Path(args.runs_dir),
        paper_dir=Path(args.paper_dir),
        phases=phases,
        exp_ids=exp_ids,
        profile_override=args.profile,
        resume=args.resume,
        dry_run=args.dry_run,
        budget_minutes=args.budget_minutes,
        stop_on_fail=args.stop_on_fail,
    )


if __name__ == "__main__":
    main()
