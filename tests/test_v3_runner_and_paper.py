import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score

from canine_lang.audio_utils import save_audio
from canine_lang.evaluation.paper_tables import generate_all_paper_artifacts
from canine_lang.evaluation.stats import (
    aggregate_seed_metrics,
    paired_bootstrap_test,
    paired_seed_ttest,
)

# Import standalone runner script
_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
import run_v3_research


def _make_smoke_data(data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(9):
        p = data_dir / f"clip_{i}.wav"
        t = np.linspace(0, 0.5, 8000, endpoint=False, dtype=np.float32)
        save_audio(p, 0.25 * np.sin(2 * np.pi * (350 + 30 * i) * t), sr=16000)
        split = "train" if i < 5 else ("val" if i < 7 else "test")
        rows.append(
            {
                "sample_id": f"s_{i}",
                "dataset": "catvd" if i % 2 == 0 else "bpae",
                "catvd_granularity": "barkunit" if i % 2 == 0 else None,
                "split": split,
                "audio_path": str(p),
                "dog_id": f"d_{i}",
                "group_id": f"g_{i}",
                "duration_sec": 0.5,
                "breed": "husky" if i % 2 == 0 else "pitbull",
                "age_group": "adult",
                "activity": "rest" if i % 2 == 1 else None,
                "environment": "indoor (general)" if i % 2 == 1 else None,
                "arousal": "high" if i % 3 == 0 else "low",
                "valence": "positive",
                "edbu_collapsed": "0 1 2",
                "is_valid_stt": True,
            }
        )
    manifest = data_dir / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    return manifest


def test_stats_helpers():
    agg = aggregate_seed_metrics(
        [
            {"mean_macro_f1": 0.40, "edbu_uer": 0.60},
            {"mean_macro_f1": 0.44, "edbu_uer": 0.56},
            {"mean_macro_f1": 0.42, "edbu_uer": 0.58},
        ]
    )
    assert abs(agg["mean_macro_f1"]["mean"] - 0.42) < 1e-4
    assert agg["mean_macro_f1"]["std"] > 0.0
    assert int(agg["mean_macro_f1"]["n"]) == 3

    yt = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    pa = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    pb = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    boot = paired_bootstrap_test(
        yt,
        pa,
        pb,
        lambda y, p: float(f1_score(y, p, average="macro", zero_division=0)),
        n_boot=300,
        seed=42,
    )
    assert boot["diff_mean"] > 0.2
    assert boot["ci_low"] <= boot["diff_mean"] <= boot["ci_high"]

    tt = paired_seed_ttest([0.30, 0.31, 0.32], [0.40, 0.42, 0.41])
    assert tt["diff_mean"] > 0.09
    assert tt["p_value"] < 0.05


def test_runner_dry_run_exec_resume_and_paper_tables(tmp_path: Path):
    data_dir = tmp_path / "data"
    runs_dir = tmp_path / "runs_v3_research"
    paper_dir = tmp_path / "paper"
    _make_smoke_data(data_dir)

    matrix_path = tmp_path / "smoke_matrix.yaml"
    matrix = {
        "defaults": {"profile": "v3_smoke", "epochs": 1, "seeds": [42]},
        "groups": {
            "phase2_table1_backbones": [
                {"model_key": "dummy_mt", "table_label": "Dummy MT", "profile": "v3_smoke", "epochs": 1, "seeds": [42]},
            ],
            "phase2_table2_singletask": [
                {
                    "model_key": "activity_only",
                    "table_label": "Single Activity",
                    "profile": "v3_smoke",
                    "epochs": 1,
                    "seeds": [42],
                    "overrides": {"active_heads": ["activity"], "enable_edbu_ctc": False},
                }
            ],
            "phase2_table3_ablations": [
                {
                    "model_key": "greedy_no_penalty",
                    "table_label": "Greedy",
                    "profile": "v3_smoke",
                    "epochs": 1,
                    "seeds": [42],
                    "overrides": {"ctc_decode_mode": "greedy", "blank_penalty": 0.0},
                }
            ],
        },
    }
    matrix_path.write_text(yaml.safe_dump(matrix), encoding="utf-8")

    # 1. Dry-run
    dry = run_v3_research.run_queue(
        matrix_path=matrix_path,
        data_dir=data_dir,
        runs_dir=runs_dir,
        paper_dir=paper_dir,
        phases=["all"],
        dry_run=True,
    )
    assert dry["n_jobs"] == 3

    # 2. Run full queue end-to-end
    state = run_v3_research.run_queue(
        matrix_path=matrix_path,
        data_dir=data_dir,
        runs_dir=runs_dir,
        paper_dir=paper_dir,
        phases=["all"],
        resume=False,
        stop_on_fail=True,
    )
    assert len(state["experiments"]) == 3
    for exp_id, rec in state["experiments"].items():
        assert rec["status"] == "done", f"{exp_id} failed: {rec.get('error')}"
        rdir = Path(rec["run_dir"])
        assert (rdir / "eval_report.json").exists()
        assert (rdir / "test_predictions.jsonl").exists()

    # 3. Verify --resume skips completed runs cleanly
    first_mt_ts = state["experiments"]["phase2_table1_backbones__dummy_mt__s42"]["finished_at"]
    state2 = run_v3_research.run_queue(
        matrix_path=matrix_path,
        data_dir=data_dir,
        runs_dir=runs_dir,
        paper_dir=paper_dir,
        phases=["all"],
        resume=True,
    )
    assert state2["experiments"]["phase2_table1_backbones__dummy_mt__s42"]["finished_at"] == first_mt_ts

    # 4. Verify generated LaTeX tables & figures
    out = generate_all_paper_artifacts(runs_dir=runs_dir, out_dir=paper_dir)
    for t_path in out["tables"]:
        assert Path(t_path).exists()
    t1 = (paper_dir / "tables" / "table1_backbones.tex").read_text(encoding="utf-8")
    t2 = (paper_dir / "tables" / "table2_multitask_vs_singletask.tex").read_text(encoding="utf-8")
    t3 = (paper_dir / "tables" / "table3_ablations.tex").read_text(encoding="utf-8")
    assert "dummy\\_mt" in t1
    assert "Activity" in t2
    assert "greedy\\_no\\_penalty" in t3
    assert (paper_dir / "figures" / "edbu_uer_curve.pdf").exists()
    assert (paper_dir / "figures" / "ablation_comparison.pdf").exists()

    # Check state JSON on disk is valid
    disk_state = json.loads((runs_dir / "experiment_state.json").read_text(encoding="utf-8"))
    assert disk_state["experiments"]["phase2_table1_backbones__dummy_mt__s42"]["status"] == "done"
