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
from canine_lang.evaluation.stats import aggregate_seed_metrics

_TABLE_HEADS = ["activity", "environment", "arousal", "valence", "breed", "age_group"]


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


def _write_booktabs_table(
    path: Path,
    caption: str,
    label: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    wide: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    col_spec = "l" + "c" * (len(headers) - 1)
    env = "table*" if wide else "table"
    width_cmd = "\\textwidth" if wide else "\\columnwidth"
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
    for r in rows:
        lines.append(" & ".join(r) + " \\\\")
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
    for r in runs:
        if r.get("group") in ("phase2_table1_backbones", "phase1_edbu_gate", ""):
            grouped[str(r["model_key"])].append(r["metrics"])  # type: ignore[arg-type]

    rows: List[List[str]] = []
    if not grouped:
        rows.append(["(no completed runs)", "--", "--", "--", "--", "--", "--", "--"])
    else:
        for model_key, mlist in sorted(grouped.items()):
            agg = aggregate_seed_metrics(mlist)
            rows.append(
                [
                    _latex_escape(model_key),
                    str(len(mlist)),
                    _fmt_mean_std(agg, "mean_macro_f1"),
                    _fmt_mean_std(agg, "edbu_uer"),
                    _fmt_mean_std(agg, "activity_macro_f1"),
                    _fmt_mean_std(agg, "arousal_macro_f1"),
                    _fmt_mean_std(agg, "valence_macro_f1"),
                    _fmt_mean_std(agg, "breed_macro_f1"),
                ]
            )
    _write_booktabs_table(
        out_path,
        caption="Backbone comparison on held-out speaker/group-disjoint evaluation splits (mean $\\pm$ std across seeds).",
        label="tab:backbones",
        headers=["Backbone", "Seeds", "Mean F1 $\\uparrow$", "EDBU UER $\\downarrow$", "Act F1", "Aro F1", "Val F1", "Breed F1"],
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
        ("activity_only", "activity_macro_f1", "Activity (F1 $\\uparrow$)"),
        ("environment_only", "environment_macro_f1", "Environment (F1 $\\uparrow$)"),
        ("emotion_only", "arousal_macro_f1", "Arousal (F1 $\\uparrow$)"),
        ("emotion_only", "valence_macro_f1", "Valence (F1 $\\uparrow$)"),
        ("breed_only", "breed_macro_f1", "Breed (F1 $\\uparrow$)"),
        ("age_only", "age_group_macro_f1", "Age (F1 $\\uparrow$)"),
        ("edbu_only", "edbu_uer", "EDBU (UER $\\downarrow$)"),
    ]
    rows: List[List[str]] = []
    for st_key, metric_key, disp in task_specs:
        st_agg = aggregate_seed_metrics(st_by_key.get(st_key, []))
        st_str = _fmt_mean_std(st_agg, metric_key)
        mt_str = _fmt_mean_std(mt_agg, metric_key)
        if st_key == "environment_only" and not st_agg and metric_key not in mt_agg:
            continue
        if metric_key in st_agg and metric_key in mt_agg:
            delta = mt_agg[metric_key]["mean"] - st_agg[metric_key]["mean"]
            delta_str = f"{delta:+.4f}"
        else:
            delta_str = "--"
        rows.append([disp, st_str, mt_str, delta_str])

    _write_booktabs_table(
        out_path,
        caption="Single-task vs. unified multi-task transfer on held-out test splits (WavLM-Base+, 50 Hz CTC).",
        label="tab:multitask",
        headers=["Task (Metric)", "Single-Task", "Multi-Task (Ours)", "$\\Delta$ (MT$-$ST)"],
        rows=rows,
    )


def generate_table3_ablations(runs: Sequence[Mapping[str, object]], out_path: Path) -> None:
    grouped: Dict[str, List[Mapping[str, float]]] = defaultdict(list)
    for r in runs:
        if r.get("group") == "phase2_table3_ablations" or r.get("model_key") in (
            "wavlm_base_plus_gate",
            "wavlm_base_plus_100hz",
        ):
            grouped[str(r["model_key"])].append(r["metrics"])  # type: ignore[arg-type]

    rows: List[List[str]] = []
    if not grouped:
        rows.append(["(no completed ablation runs)", "--", "--", "--"])
    else:
        for key, mlist in sorted(grouped.items()):
            agg = aggregate_seed_metrics(mlist)
            rows.append(
                [
                    _latex_escape(key),
                    _fmt_mean_std(agg, "mean_macro_f1"),
                    _fmt_mean_std(agg, "edbu_uer"),
                    _fmt_mean_std(agg, "composite_score"),
                ]
            )
    _write_booktabs_table(
        out_path,
        caption="Ablation study isolating data granularity, acoustic cleaning, regularization, and CTC decoding.",
        label="tab:ablations",
        headers=["Configuration", "Mean F1 $\\uparrow$", "EDBU UER $\\downarrow$", "Composite $\\uparrow$"],
        rows=rows,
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
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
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
