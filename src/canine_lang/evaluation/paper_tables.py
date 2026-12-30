"""Automated publication-ready LaTeX tables and figures from real experiment outputs.

Reads strictly from disk JSON/JSONL files inside `runs_v3_research/` and never fabricates numbers.
Missing runs render cleanly as `--`.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

from canine_lang.constants import HEAD_LABELS
from canine_lang.evaluation.stats import aggregate_seed_metrics, paired_seed_ttest

_TABLE_HEADS = ["activity", "environment", "arousal", "valence", "breed", "age_group"]
_DISPLAY_NAMES = {
    "wavlm_base_plus": "WavLM-Base+",
    "aves_bio": "AVES-Bio",
    "barkseq_only": "BarkSeq-only",
    "no_clean": "No Acoustic Filter",
    "no_ema_ls": "No EMA / Label Smoothing",
    "wavlm_base_plus_100hz": "100 Hz CTC Upsampling",
}


def _fmt_mean_std(stats_map: Mapping[str, Mapping[str, float]], key: str) -> str:
    entry = stats_map.get(key)
    if not entry:
        return "--"
    mean = entry["mean"]
    std = entry["std"]
    n = int(entry.get("n", 1))
    if n <= 1:
        return f"{mean:.4f}"
    return f"{mean:.4f} $\\pm$ {std:.4f}"


def _load_runs_from_dir(runs_dir: Path) -> List[Dict[str, object]]:
    """Load completed run records from `experiment_state.json` and per-run `eval_report.json`."""
    state_path = runs_dir / "experiment_state.json"
    runs: List[Dict[str, object]] = []
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        for exp_id, rec in state.get("experiments", {}).items():
            run_dir = Path(rec.get("run_dir", runs_dir / exp_id))
            if not run_dir.exists():
                run_dir = runs_dir / exp_id
            eval_path = run_dir / "eval_report.json"
            if not eval_path.exists():
                continue
            ev = json.loads(eval_path.read_text(encoding="utf-8"))
            split_metrics = ev.get("test") or ev.get("val") or {}
            runs.append(
                {
                    "exp_id": exp_id,
                    "group": rec.get("group", ""),
                    "table_label": rec.get("table_label", rec.get("model_key", exp_id)),
                    "model_key": rec.get("model_key", exp_id),
                    "seed": rec.get("seed", 42),
                    "run_dir": run_dir,
                    "eval_split": "test" if ev.get("test") else "val",
                    "metrics": split_metrics,
                }
            )
    else:
        for eval_path in sorted(runs_dir.glob("*/eval_report.json")):
            run_dir = eval_path.parent
            ev = json.loads(eval_path.read_text(encoding="utf-8"))
            split_metrics = ev.get("test") or ev.get("val") or {}
            runs.append(
                {
                    "exp_id": run_dir.name,
                    "group": "",
                    "table_label": run_dir.name,
                    "model_key": run_dir.name,
                    "seed": 42,
                    "run_dir": run_dir,
                    "eval_split": "test" if ev.get("test") else "val",
                    "metrics": split_metrics,
                }
            )
    return runs


def _display_name(key: str) -> str:
    if key in _DISPLAY_NAMES:
        return _DISPLAY_NAMES[key]
    return _latex_escape(key)


def _write_booktabs_table(
    path: Path,
    caption: str,
    label: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    wide: bool = False,
    midrule_after_indices: Sequence[int] = (),
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    col_spec = "l" + "c" * (len(headers) - 1)
    env = "table*" if wide else "table"
    width_cmd = "\\textwidth" if wide else "\\columnwidth"
    midrule_set = set(midrule_after_indices)
    lines = [
        f"\\begin{{{env}}}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\resizebox{{{width_cmd}}}{{!}}{{%",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        " & ".join(headers) + " \\\\",
        "\\midrule",
    ]
    for idx, r in enumerate(rows):
        lines.append(" & ".join(r) + " \\\\")
        if idx in midrule_set and idx < len(rows) - 1:
            lines.append("\\midrule")
    lines += [
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        f"\\end{{{env}}}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _latex_escape(text: str) -> str:
    return text.replace("_", "\\_")


def generate_table1_backbones(runs: Sequence[Mapping[str, object]], out_path: Path) -> None:
    grouped: Dict[str, List[Mapping[str, float]]] = defaultdict(list)
    grouped_by_seed: Dict[str, Dict[int, Mapping[str, float]]] = defaultdict(dict)
    for r in runs:
        if r.get("group") in ("phase2_table1_backbones", "phase1_edbu_gate", ""):
            mkey = str(r["model_key"])
            metrics = r["metrics"]  # type: ignore[assignment]
            grouped[mkey].append(metrics)
            try:
                grouped_by_seed[mkey][int(r.get("seed", 42))] = metrics  # type: ignore[arg-type]
            except (TypeError, ValueError):
                pass

    metric_specs = [
        ("mean_macro_f1", True),
        ("edbu_uer", False),
        ("edbu_beam_bigram_uer", False),
        ("activity_macro_f1", True),
        ("environment_macro_f1", True),
        ("arousal_macro_f1", True),
        ("valence_macro_f1", True),
        ("breed_macro_f1", True),
    ]
    headers = [
        "Backbone",
        "Seeds",
        "Mean F1 $\\uparrow$",
        "Greedy UER $\\downarrow$",
        "Beam+BG UER $\\downarrow$",
        "Act F1",
        "Env F1",
        "Aro F1",
        "Val F1",
        "Breed F1",
    ]

    priority = {"wavlm_base_plus": 0, "aves_bio": 1}
    ordered_keys = sorted(grouped.keys(), key=lambda k: (priority.get(k, 99), k))
    aggs = {k: aggregate_seed_metrics(grouped[k]) for k in ordered_keys}

    # Paired two-sided t-test when comparing exactly two backbones across >= 2 matched seeds
    sig_stars: Dict[str, str] = {}
    if len(ordered_keys) == 2:
        k_a, k_b = ordered_keys[0], ordered_keys[1]
        shared_seeds = sorted(set(grouped_by_seed[k_a]) & set(grouped_by_seed[k_b]))
        if len(shared_seeds) >= 2:
            for m_key, _ in metric_specs:
                va = [grouped_by_seed[k_a][s].get(m_key) for s in shared_seeds]
                vb = [grouped_by_seed[k_b][s].get(m_key) for s in shared_seeds]
                if all(isinstance(v, (int, float)) for v in va) and all(isinstance(v, (int, float)) for v in vb):
                    tt = paired_seed_ttest([float(v) for v in vb], [float(v) for v in va])
                    p_val = tt["p_value"]
                    if p_val < 0.01:
                        sig_stars[m_key] = "$^{**}$"
                    elif p_val < 0.05:
                        sig_stars[m_key] = "$^{*}$"

    best_by_metric: Dict[str, str] = {}
    if len(ordered_keys) >= 2:
        for m_key, higher_is_better in metric_specs:
            candidates = [
                (aggs[k][m_key]["mean"], k)
                for k in ordered_keys
                if m_key in aggs[k]
            ]
            if len(candidates) >= 2:
                best_val, best_k = (max if higher_is_better else min)(candidates, key=lambda pair: pair[0])
                # Only mark a unique winner
                if sum(1 for v, _ in candidates if abs(v - best_val) < 1e-12) == 1:
                    best_by_metric[m_key] = best_k

    rows: List[List[str]] = []
    if not ordered_keys:
        rows.append(["(no completed runs)"] + ["--"] * (len(headers) - 1))
    else:
        for model_key in ordered_keys:
            agg = aggs[model_key]
            row = [_display_name(model_key), str(len(grouped[model_key]))]
            for m_key, _ in metric_specs:
                cell = _fmt_mean_std(agg, m_key)
                if best_by_metric.get(m_key) == model_key and cell != "--":
                    cell = f"\\textbf{{{cell}}}{sig_stars.get(m_key, '')}"
                row.append(cell)
            rows.append(row)
    _write_booktabs_table(
        out_path,
        caption=(
            "Backbone comparison on held-out speaker- and group-disjoint test splits "
            "(mean $\\pm$ std across matched seeds 42, 1337, 2025; greedy EDBU UER harmonized at blank penalty 2.0). "
            "Bold denotes best mean per column; paired two-sided $t$-test: $^{*}p<0.05$, $^{**}p<0.01$."
        ),
        label="tab:backbones",
        headers=headers,
        rows=rows,
        wide=True,
    )


def generate_table2_multitask(runs: Sequence[Mapping[str, object]], out_path: Path) -> None:
    # Match specifically against WavLM-Base+ Multi-Task (never average with AVES-Bio or 100Hz!)
    mt_metrics = [
        r["metrics"]
        for r in runs
        if r.get("group") == "phase2_table1_backbones" and r.get("model_key") == "wavlm_base_plus"
    ]
    if not mt_metrics:
        mt_metrics = [
            r["metrics"]
            for r in runs
            if r.get("model_key") == "wavlm_base_plus_gate"
        ]
    st_by_key: Dict[str, List[Mapping[str, float]]] = defaultdict(list)
    for r in runs:
        if r.get("group") == "phase2_table2_singletask":
            st_by_key[str(r["model_key"])].append(r["metrics"])  # type: ignore[arg-type]

    mt_agg = aggregate_seed_metrics(mt_metrics) if mt_metrics else {}  # type: ignore[arg-type]
    task_specs = [
        ("activity_only", "activity_macro_f1", "Activity (F1 $\\uparrow$)", True),
        ("environment_only", "environment_macro_f1", "Environment (F1 $\\uparrow$)", True),
        ("emotion_only", "arousal_macro_f1", "Arousal (F1 $\\uparrow$)", True),
        ("emotion_only", "valence_macro_f1", "Valence (F1 $\\uparrow$)", True),
        ("breed_only", "breed_macro_f1", "Breed (F1 $\\uparrow$)", True),
        ("age_only", "age_group_macro_f1", "Age (F1 $\\uparrow$)", True),
        ("edbu_only", "edbu_uer", "EDBU Greedy (UER, bp=2.0 $\\downarrow$)", False),
        ("edbu_only", "edbu_beam_bigram_uer", "EDBU Beam+Bigram (UER $\\downarrow$)", False),
    ]
    rows: List[List[str]] = []
    for st_key, metric_key, disp, higher_is_better in task_specs:
        st_agg = aggregate_seed_metrics(st_by_key.get(st_key, []))
        st_str = _fmt_mean_std(st_agg, metric_key)
        mt_str = _fmt_mean_std(mt_agg, metric_key)
        if st_key == "environment_only" and not st_agg and metric_key not in mt_agg:
            continue
        if metric_key == "edbu_beam_bigram_uer" and metric_key not in st_agg and metric_key not in mt_agg:
            continue
        if metric_key in st_agg and metric_key in mt_agg:
            mt_val = mt_agg[metric_key]["mean"]
            st_val = st_agg[metric_key]["mean"]
            delta = mt_val - st_val
            delta_str = f"{delta:+.4f}"
            if (higher_is_better and mt_val > st_val) or ((not higher_is_better) and mt_val < st_val):
                mt_str = f"\\textbf{{{mt_str}}}"
            elif (higher_is_better and st_val > mt_val) or ((not higher_is_better) and st_val < mt_val):
                st_str = f"\\textbf{{{st_str}}}"
        else:
            delta_str = "--"
        rows.append([disp, st_str, mt_str, delta_str])

    _write_booktabs_table(
        out_path,
        caption=(
            "Single-task vs.\\ unified multi-task transfer on held-out test splits "
            "(WavLM-Base+, 50 Hz CTC; bold marks the better score per row)."
        ),
        label="tab:multitask",
        headers=["Task (Metric)", "Single-Task", "Multi-Task (Ours)", "$\\Delta$ (MT$-$ST)"],
        rows=rows,
    )


def generate_table3_ablations(runs: Sequence[Mapping[str, object]], out_path: Path) -> None:
    grouped: Dict[str, List[Mapping[str, float]]] = defaultdict(list)
    ref_3seed: List[Mapping[str, float]] = []
    ref_s42: List[Mapping[str, float]] = []
    for r in runs:
        mkey = str(r.get("model_key", ""))
        if r.get("group") == "phase2_table1_backbones" and mkey == "wavlm_base_plus":
            ref_3seed.append(r["metrics"])  # type: ignore[arg-type]
            if str(r.get("seed", "")) == "42":
                ref_s42.append(r["metrics"])  # type: ignore[arg-type]
        if r.get("group") == "phase2_table3_ablations" or mkey in (
            "wavlm_base_plus_gate",
            "wavlm_base_plus_100hz",
        ):
            grouped[mkey].append(r["metrics"])  # type: ignore[arg-type]

    entries: List[tuple[str, Dict[str, Dict[str, float]]]] = []
    midrule_after: List[int] = []
    if ref_3seed:
        entries.append(("Full Multi-Task (WavLM-Base+, 3-seed)", aggregate_seed_metrics(ref_3seed)))
    if ref_s42:
        entries.append(("Full Multi-Task (WavLM-Base+, s42)", aggregate_seed_metrics(ref_s42)))
    if entries and grouped:
        midrule_after.append(len(entries) - 1)

    ablation_order = {
        "barkseq_only": 0,
        "no_clean": 1,
        "no_ema_ls": 2,
        "wavlm_base_plus_100hz": 3,
    }
    for key in sorted(grouped.keys(), key=lambda k: (ablation_order.get(k, 99), k)):
        entries.append((_display_name(key), aggregate_seed_metrics(grouped[key])))

    metric_specs = [
        ("mean_macro_f1", True),
        ("edbu_uer", False),
        ("composite_score", True),
    ]
    best_by_metric: Dict[str, int] = {}
    if len(entries) >= 2:
        for m_key, higher_is_better in metric_specs:
            cands = [(agg[m_key]["mean"], idx) for idx, (_, agg) in enumerate(entries) if m_key in agg]
            if len(cands) >= 2:
                best_val, best_idx = (max if higher_is_better else min)(cands, key=lambda pair: pair[0])
                if sum(1 for v, _ in cands if abs(v - best_val) < 1e-12) == 1:
                    best_by_metric[m_key] = best_idx

    rows: List[List[str]] = []
    if not entries:
        rows.append(["(no completed ablation runs)", "--", "--", "--"])
    else:
        for idx, (label_str, agg) in enumerate(entries):
            row = [label_str]
            for m_key, _ in metric_specs:
                cell = _fmt_mean_std(agg, m_key)
                if best_by_metric.get(m_key) == idx and cell != "--":
                    cell = f"\\textbf{{{cell}}}"
                row.append(cell)
            rows.append(row)
    _write_booktabs_table(
        out_path,
        caption=(
            "Ablation study isolating data granularity, acoustic cleaning, regularization, and CTC frame rate "
            "(all single-seed ablations use seed 42; greedy EDBU UER harmonized at bp=2.0)."
        ),
        label="tab:ablations",
        headers=["Configuration", "Mean F1 $\\uparrow$", "EDBU UER $\\downarrow$", "Composite $\\uparrow$"],
        rows=rows,
        midrule_after_indices=midrule_after,
    )


def generate_table4_tts(runs_dir: Path, out_path: Path) -> None:
    tts_report_path = runs_dir / "tts" / "tts_eval_report.json"
    if not tts_report_path.exists():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            "% Table 4 (TTS Go/No-Go) pending: no runs_v3_research/tts/tts_eval_report.json found yet.\n",
            encoding="utf-8",
        )
        return
    data = json.loads(tts_report_path.read_text(encoding="utf-8"))
    go = bool(data.get("go_decision", False))
    if not go:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            "% Table 4 omitted from main paper: TTS failed Go/No-Go listening gate (report honestly in Limitations).\n",
            encoding="utf-8",
        )
        return
    rows = [
        [
            _latex_escape(str(data.get("model_name", "TTS"))),
            f"{float(data.get('fad', 0.0)):.3f}",
            f"{float(data.get('mos_mean', 0.0)):.2f}",
            f"{float(data.get('roundtrip_mean', 0.0)):.3f}",
        ]
    ]
    _write_booktabs_table(
        out_path,
        caption="Conditional canine vocalization synthesis (passed Go/No-Go gate).",
        label="tab:tts",
        headers=["Model", "FAD $\\downarrow$", "MOS (1--5) $\\uparrow$", "Round-Trip $\\uparrow$"],
        rows=rows,
    )


def _short_label(exp_id: str, model_key: str, seed: object) -> str:
    return f"{model_key}_s{seed}"


def _plot_edbu_curves(runs: Sequence[Mapping[str, object]], fig_dir: Path) -> Optional[Path]:
    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    plotted = False
    for r in runs:
        hist_path = Path(r["run_dir"]) / "history.jsonl"  # type: ignore[arg-type]
        if not hist_path.exists():
            continue
        epochs, uers = [], []
        for line in hist_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if "edbu_uer" in rec:
                epochs.append(int(rec["epoch"]))
                uers.append(float(rec["edbu_uer"]))
        if epochs:
            lbl = _short_label(str(r["exp_id"]), str(r["model_key"]), r.get("seed", ""))
            is_100 = "100hz" in str(r["model_key"])
            ax.plot(
                epochs,
                uers,
                marker="o",
                markersize=4,
                linewidth=1.8 if is_100 else 1.4,
                linestyle="--" if is_100 else "-",
                label=lbl,
            )
            plotted = True
    if not plotted:
        plt.close(fig)
        return None
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation EDBU UER (lower is better)")
    ax.set_title("EDBU CTC Validation UER Curves Across Runs")
    ax.grid(True, alpha=0.3)
    ax.legend(
        fontsize=6.5,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=3,
        frameon=True,
    )
    fig.subplots_adjust(bottom=0.28)
    fig.tight_layout()
    out_pdf = fig_dir / "edbu_uer_curve.pdf"
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "edbu_uer_curve.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_pdf


def _plot_ablation_bar(runs: Sequence[Mapping[str, object]], fig_dir: Path) -> Optional[Path]:
    grouped: Dict[str, List[float]] = defaultdict(list)
    for r in runs:
        # Exclude single-task heads (which average over 1-2 heads) from the 6-head F1 comparison chart
        if r.get("group") == "phase2_table2_singletask":
            continue
        val = r["metrics"].get("mean_macro_f1")  # type: ignore[union-attr]
        if isinstance(val, (int, float)):
            grouped[str(r["model_key"])].append(float(val))
    if not grouped:
        return None
    # Sort descending by mean F1 for clear visual ranking
    labels = sorted(grouped.keys(), key=lambda k: float(np.mean(grouped[k])), reverse=True)
    means = [float(np.mean(grouped[k])) for k in labels]
    stds = [float(np.std(grouped[k], ddof=1)) if len(grouped[k]) >= 2 else 0.0 for k in labels]
    colors = ["#2563eb" if "wavlm_base_plus" == k else ("#dc2626" if "100hz" in k else "#475569") for k in labels]

    fig, ax = plt.subplots(figsize=(max(5.8, 0.95 * len(labels)), 3.7))
    x = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.92)
    for i, (m, s) in enumerate(zip(means, stds)):
        txt = f"{m:.3f}" if s == 0 else f"{m:.3f}\n±{s:.3f}"
        ax.text(i, m + s + 0.008, txt, ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([_DISPLAY_NAMES.get(k, k) for k in labels], rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("Held-Out Test Mean Macro-F1 (6 heads)")
    ax.set_ylim(0, max(m + s for m, s in zip(means, stds)) + 0.055)
    ax.set_title("Multi-Task Backbones & Controlled Ablations (Mean Macro-F1)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out_pdf = fig_dir / "ablation_comparison.pdf"
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "ablation_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_pdf


def _plot_confusion_matrices(runs: Sequence[Mapping[str, object]], fig_dir: Path) -> List[Path]:
    created: List[Path] = []
    if not runs:
        return created
    # Pick highest composite_score run with test_predictions.jsonl
    candidates = [r for r in runs if (Path(r["run_dir"]) / "test_predictions.jsonl").exists()]  # type: ignore[arg-type]
    if not candidates:
        return created
    best_run = max(candidates, key=lambda r: float(r["metrics"].get("composite_score", 0.0)))  # type: ignore[union-attr]
    pred_path = Path(best_run["run_dir"]) / "test_predictions.jsonl"  # type: ignore[arg-type]
    short_name = _short_label(str(best_run["exp_id"]), str(best_run["model_key"]), best_run.get("seed", ""))

    trues: Dict[str, List[int]] = defaultdict(list)
    preds: Dict[str, List[int]] = defaultdict(list)
    for line in pred_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        t_map = rec.get("true", {})
        p_map = rec.get("pred", {})
        for h, t_val in t_map.items():
            if h in p_map:
                trues[h].append(int(t_val))
                preds[h].append(int(p_map[h]))

    for head in _TABLE_HEADS:
        if not trues.get(head):
            continue
        labels = HEAD_LABELS[head]
        cm = confusion_matrix(trues[head], preds[head], labels=list(range(len(labels))))
        fig, ax = plt.subplots(figsize=(5.2, 4.3))
        im = ax.imshow(cm, cmap="Blues")
        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.0
        for r_idx in range(cm.shape[0]):
            for c_idx in range(cm.shape[1]):
                val = int(cm[r_idx, c_idx])
                ax.text(
                    c_idx,
                    r_idx,
                    str(val),
                    ha="center",
                    va="center",
                    fontsize=7 if len(labels) <= 6 else 5.5,
                    color="white" if val > thresh else "black",
                )
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=7.5)
        ax.set_yticklabels(labels, fontsize=7.5)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"Confusion Matrix: {head.replace('_', ' ').title()} ({short_name})", fontsize=9.5)
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        out_pdf = fig_dir / f"confusion_matrix_{head}.pdf"
        fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
        fig.savefig(fig_dir / f"confusion_matrix_{head}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
        created.append(out_pdf)
    return created


def generate_all_paper_artifacts(
    runs_dir: str | Path,
    out_dir: str | Path = "paper",
) -> Dict[str, List[str]]:
    """Generate all LaTeX tables and publication figures strictly from disk outputs."""
    rdir = Path(runs_dir)
    odir = Path(out_dir)
    tables_dir = odir / "tables"
    figures_dir = odir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    runs = _load_runs_from_dir(rdir)
    t1 = tables_dir / "table1_backbones.tex"
    t2 = tables_dir / "table2_multitask_vs_singletask.tex"
    t3 = tables_dir / "table3_ablations.tex"
    t4 = tables_dir / "table4_tts_eval.tex"

    generate_table1_backbones(runs, t1)
    generate_table2_multitask(runs, t2)
    generate_table3_ablations(runs, t3)
    generate_table4_tts(rdir, t4)

    figs: List[str] = []
    p_uer = _plot_edbu_curves(runs, figures_dir)
    if p_uer is not None:
        figs.append(str(p_uer))
    p_bar = _plot_ablation_bar(runs, figures_dir)
    if p_bar is not None:
        figs.append(str(p_bar))
    figs.extend(str(p) for p in _plot_confusion_matrices(runs, figures_dir))

    return {
        "tables": [str(t1), str(t2), str(t3), str(t4)],
        "figures": figs,
        "n_runs_loaded": [str(len(runs))],
    }


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Generate LaTeX tables and figures from v3-research runs.")
    parser.add_argument("--runs-dir", type=str, default="runs_v3_research")
    parser.add_argument("--out-dir", type=str, default="paper")
    args = parser.parse_args(argv)
    res = generate_all_paper_artifacts(args.runs_dir, args.out_dir)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
