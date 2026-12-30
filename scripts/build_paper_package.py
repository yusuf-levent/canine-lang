"""Assemble unified local `runs_v3_research/experiment_state.json`, print exact stats, and build paper artifacts."""
from __future__ import annotations

import json
from pathlib import Path

from canine_lang.evaluation.paper_tables import generate_all_paper_artifacts
from canine_lang.evaluation.stats import aggregate_seed_metrics, paired_seed_ttest

ENTRIES = {
    "phase2_table1_backbones__wavlm_base_plus__s42": ("phase2_table1_backbones", "wavlm_base_plus", "WavLM-Base+ (95M)", 42, "runs_v3_research/phase1_gate"),
    "phase2_table1_backbones__wavlm_base_plus__s1337": ("phase2_table1_backbones", "wavlm_base_plus", "WavLM-Base+ (95M)", 1337, "runs_v3_research/wave2b/wavlm_s1337"),
    "phase2_table1_backbones__wavlm_base_plus__s2025": ("phase2_table1_backbones", "wavlm_base_plus", "WavLM-Base+ (95M)", 2025, "runs_v3_research/wave2b/wavlm_s2025"),
    "phase2_table1_backbones__aves_bio__s42": ("phase2_table1_backbones", "aves_bio", "AVES-Bio (Bioacoustic)", 42, "runs_v3_research/wave2b/aves_bio"),
    "phase2_table1_backbones__aves_bio__s1337": ("phase2_table1_backbones", "aves_bio", "AVES-Bio (Bioacoustic)", 1337, "runs_v3_research/wave2b/aves_s1337"),
    "phase2_table1_backbones__aves_bio__s2025": ("phase2_table1_backbones", "aves_bio", "AVES-Bio (Bioacoustic)", 2025, "runs_v3_research/wave2b/aves_s2025"),
    "phase2_table2_singletask__activity_only__s42": ("phase2_table2_singletask", "activity_only", "Single: Activity", 42, "runs_v3_research/wave2a/activity_only"),
    "phase2_table2_singletask__emotion_only__s42": ("phase2_table2_singletask", "emotion_only", "Single: Emotion", 42, "runs_v3_research/wave2a/emotion_only"),
    "phase2_table2_singletask__breed_only__s42": ("phase2_table2_singletask", "breed_only", "Single: Breed", 42, "runs_v3_research/wave2a/breed_only"),
    "phase2_table2_singletask__age_only__s42": ("phase2_table2_singletask", "age_only", "Single: Age", 42, "runs_v3_research/wave2a/age_only"),
    "phase2_table2_singletask__edbu_only__s42": ("phase2_table2_singletask", "edbu_only", "Single: EDBU CTC", 42, "runs_v3_research/wave2a/edbu_only"),
    "phase2_table3_ablations__barkseq_only__s42": ("phase2_table3_ablations", "barkseq_only", "Ablation: BarkSeq only", 42, "runs_v3_research/wave3/barkseq_only"),
    "phase2_table3_ablations__no_clean__s42": ("phase2_table3_ablations", "no_clean", "Ablation: No clean.py", 42, "runs_v3_research/wave3/no_clean"),
    "phase2_table3_ablations__no_ema_ls__s42": ("phase2_table3_ablations", "no_ema_ls", "Ablation: No EMA / LS", 42, "runs_v3_research/wave3/no_ema_ls"),
    "phase1_edbu_gate__wavlm_base_plus_100hz__s42": ("phase2_table3_ablations", "wavlm_base_plus_100hz", "Ablation: 100Hz CTC", 42, "runs_v3_research/phase1_100hz"),
}


def _recompute_composite(metrics: dict, mkey: str) -> None:
    if "edbu_uer" not in metrics or metrics["edbu_uer"] is None:
        return
    uer = float(metrics["edbu_uer"])
    edbu_bonus = max(0.0, 1.0 - min(uer, 1.0))
    if mkey == "edbu_only":
        metrics["composite_score"] = round(edbu_bonus, 4)
    elif isinstance(metrics.get("mean_macro_f1"), (int, float)):
        metrics["composite_score"] = round(0.75 * float(metrics["mean_macro_f1"]) + 0.25 * edbu_bonus, 4)


def main() -> None:
    root = Path("runs_v3_research")
    state = {"experiments": {}}
    wavlm_by_seed = {}
    aves_by_seed = {}

    for eid, (grp, mkey, lbl, seed, rdir) in ENTRIES.items():
        ev_path = Path(rdir) / "eval_report.json"
        if not ev_path.exists():
            raise FileNotFoundError(f"Missing {ev_path}")
        ev = json.loads(ev_path.read_text(encoding="utf-8"))
        tm = dict(ev.get("test") or {})
        # Harmonize EDBU UER apples-to-apples at blank_penalty=2.0 (greedy) from edbu_debug_report.json
        dp = Path(rdir) / "edbu_debug_report.json"
        matched_bp20 = None
        if dp.exists():
            d = json.loads(dp.read_text(encoding="utf-8"))
            matched_bp20 = d.get("greedy_blank_penalty_sweep", {}).get("bp_2.00", {}).get("uer")
            if matched_bp20 is not None:
                tm["edbu_uer_raw_eval"] = tm.get("edbu_uer")
                tm["edbu_uer"] = float(matched_bp20)
                _recompute_composite(tm, mkey)
            if d.get("beam_bigram_uer") is not None:
                tm["edbu_beam_bigram_uer"] = float(d["beam_bigram_uer"])
        if mkey == "wavlm_base_plus":
            wavlm_by_seed[seed] = tm
        elif mkey == "aves_bio":
            aves_by_seed[seed] = tm
        state["experiments"][eid] = {
            "exp_id": eid,
            "group": grp,
            "model_key": mkey,
            "table_label": lbl,
            "seed": seed,
            "run_dir": rdir,
            "status": "done",
            "test_mean_macro_f1": tm.get("mean_macro_f1"),
            "test_edbu_uer": tm.get("edbu_uer"),
            "test_edbu_uer_bp20": matched_bp20,
        }

    # Save harmonized copies ONLY in a dedicated table_runs_dir so raw eval_report.json stays untouched
    harmonized_dir = root / "_harmonized_bp20"
    harmonized_state = {"experiments": {}}
    for eid, rec in state["experiments"].items():
        rdir = Path(rec["run_dir"])
        ev = json.loads((rdir / "eval_report.json").read_text(encoding="utf-8"))
        dp = rdir / "edbu_debug_report.json"
        if dp.exists() and "test" in ev:
            d = json.loads(dp.read_text(encoding="utf-8"))
            bp20 = d.get("greedy_blank_penalty_sweep", {}).get("bp_2.00", {}).get("uer")
            if bp20 is not None:
                ev["test"]["edbu_uer"] = float(bp20)
                _recompute_composite(ev["test"], rec["model_key"])
            if d.get("beam_bigram_uer") is not None:
                ev["test"]["edbu_beam_bigram_uer"] = float(d["beam_bigram_uer"])
        h_run = harmonized_dir / eid
        h_run.mkdir(parents=True, exist_ok=True)
        (h_run / "eval_report.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
        hist = rdir / "history.jsonl"
        if hist.exists():
            (h_run / "history.jsonl").write_text(hist.read_text(encoding="utf-8"), encoding="utf-8")
        tp = rdir / "test_predictions.jsonl"
        if tp.exists():
            (h_run / "test_predictions.jsonl").write_text(tp.read_text(encoding="utf-8"), encoding="utf-8")
        harmonized_state["experiments"][eid] = {**rec, "run_dir": str(h_run)}
    (harmonized_dir / "experiment_state.json").write_text(json.dumps(harmonized_state, indent=2), encoding="utf-8")

    (root / "experiment_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    print(f"Wrote unified experiment_state.json with {len(state['experiments'])} verified runs.")

    metric_keys = (
        "mean_macro_f1",
        "activity_macro_f1",
        "environment_macro_f1",
        "arousal_macro_f1",
        "valence_macro_f1",
        "breed_macro_f1",
        "age_group_macro_f1",
        "edbu_uer",
        "edbu_beam_bigram_uer",
        "composite_score",
    )
    matched_seeds = [s for s in (42, 1337, 2025) if s in wavlm_by_seed and s in aves_by_seed]
    wavlm_agg = aggregate_seed_metrics([wavlm_by_seed[s] for s in sorted(wavlm_by_seed)])
    aves_agg = aggregate_seed_metrics([aves_by_seed[s] for s in sorted(aves_by_seed)])

    print("\n=== WAVLM-BASE+ 3-SEED TEST STATS (mean +/- std, harmonized bp=2.0) ===")
    for k in metric_keys:
        if k in wavlm_agg:
            print(f"  {k}: {wavlm_agg[k]['mean']:.4f} +/- {wavlm_agg[k]['std']:.4f} (n={int(wavlm_agg[k]['n'])})")

    print("\n=== AVES-BIO 3-SEED TEST STATS (mean +/- std, harmonized bp=2.0) ===")
    for k in metric_keys:
        if k in aves_agg:
            print(f"  {k}: {aves_agg[k]['mean']:.4f} +/- {aves_agg[k]['std']:.4f} (n={int(aves_agg[k]['n'])})")

    paired_tests = {}
    print(f"\n=== PAIRED SEED T-TEST (WavLM-Base+ - AVES-Bio, seeds={matched_seeds}) ===")
    for k in metric_keys:
        vals_aves = [aves_by_seed[s].get(k) for s in matched_seeds]
        vals_wavlm = [wavlm_by_seed[s].get(k) for s in matched_seeds]
        if all(isinstance(v, (int, float)) for v in vals_aves) and all(isinstance(v, (int, float)) for v in vals_wavlm):
            tt = paired_seed_ttest([float(v) for v in vals_aves], [float(v) for v in vals_wavlm])
            paired_tests[k] = tt
            print(
                f"  {k}: diff(WavLM-AVES)={tt['diff_mean']:+.5f} | "
                f"t={tt['t_stat']:+.4f} | p={tt['p_value']:.5f}"
            )

    sig_payload = {
        "matched_seeds": matched_seeds,
        "wavlm_base_plus": wavlm_agg,
        "aves_bio": aves_agg,
        "paired_ttest_wavlm_minus_aves": paired_tests,
    }
    sig_path = root / "backbone_significance.json"
    sig_path.write_text(json.dumps(sig_payload, indent=2), encoding="utf-8")
    print(f"Wrote {sig_path}")

    print("\n=== EDBU APPLES-TO-APPLES (from edbu_debug_report.json) ===")
    for eid, (_, mkey, _, seed, rdir) in ENTRIES.items():
        dp = Path(rdir) / "edbu_debug_report.json"
        if dp.exists():
            d = json.loads(dp.read_text(encoding="utf-8"))
            sw = d.get("greedy_blank_penalty_sweep", {})
            bp20 = sw.get("bp_2.00", {}).get("uer")
            bu_bg = d.get("by_granularity", {}).get("barkunit", {}).get("beam_bigram_uer")
            bs_bg = d.get("by_granularity", {}).get("barkseq", {}).get("beam_bigram_uer")
            print(
                f"  {mkey}_s{seed}: blank={d['raw_blank_frame_fraction']:.4f} | "
                f"ent={d['pred_token_entropy_bits_beam']:.4f} | bp2.0={bp20} | "
                f"best_g={d['best_greedy_uer']}(bp={d['best_greedy_blank_penalty']}) | "
                f"beam_bg={d['beam_bigram_uer']} (bu={bu_bg}, bs={bs_bg})"
            )

    # Generate all LaTeX tables and publication figures from harmonized bp=2.0 view
    res = generate_all_paper_artifacts(runs_dir="runs_v3_research/_harmonized_bp20", out_dir="paper")
    print("\n=== GENERATED PAPER ARTIFACTS ===")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
