"""Generate publication-grade 300 DPI Matplotlib figures from benchmark CSV outputs.

Charts:
1. `f1_drift_comparison.png` — Standard vs. Concept-Drift F1-Score (+ Std error bars) & FPR panel.
2. `latency_cost_tradeoff.png` — Pure ADK vs. Proposed Hybrid latency & LLM call reduction.
3. `pareto_threshold_sweep.png` — Threshold sensitivity Pareto frontier (if sweep CSV exists).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DISPLAY_NAMES = {
    "static_regex": "Static Regex",
    "ml_logreg": "LogReg",
    "ml_random_forest": "Random Forest",
    "ml_xgboost": "XGBoost",
    "ml_isolation_forest": "IsoForest",
    "pure_adk": "Pure ADK",
    "hybrid_ml_adk": "Hybrid ML+ADK",
}

plt.rcParams.update(
    {
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)


def plot_f1_and_fpr(df: pd.DataFrame, out_path: Path, watermark: str = "") -> None:
    std_df = df[df["split"] == "test_standard"].set_index("system")
    drift_df = df[df["split"] == "test_drift"].set_index("system")
    order = [s for s in DISPLAY_NAMES if s in std_df.index and s in drift_df.index]
    if not order:
        raise ValueError("No overlapping systems between test_standard and test_drift.")

    x = np.arange(len(order))
    w = 0.36
    labels = [DISPLAY_NAMES[s] for s in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ax1.bar(
        x - w / 2,
        [std_df.loc[s, "f1_mean"] for s in order],
        w,
        yerr=[std_df.loc[s, "f1_std"] or 0.0 for s in order],
        capsize=3,
        color="#0072B2",
        label="Standard Test",
    )
    ax1.bar(
        x + w / 2,
        [drift_df.loc[s, "f1_mean"] for s in order],
        w,
        yerr=[drift_df.loc[s, "f1_std"] or 0.0 for s in order],
        capsize=3,
        color="#D55E00",
        label="Concept-Drift Test",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=22, ha="right")
    ax1.set_ylim(0, 1.08)
    ax1.set_ylabel("F1-Score (Mean ± Std)")
    ax1.set_title("(a) Detection F1 under Standard vs. Drift Telemetry")
    ax1.legend(frameon=False, loc="lower left")

    ax2.bar(
        x - w / 2,
        [float(std_df.loc[s, "fpr_mean"]) * 100.0 for s in order],
        w,
        yerr=[float(std_df.loc[s, "fpr_std"] or 0.0) * 100.0 for s in order],
        capsize=3,
        color="#56B4E9",
        label="Standard Test",
    )
    ax2.bar(
        x + w / 2,
        [float(drift_df.loc[s, "fpr_mean"]) * 100.0 for s in order],
        w,
        yerr=[float(drift_df.loc[s, "fpr_std"] or 0.0) * 100.0 for s in order],
        capsize=3,
        color="#E69F00",
        label="Concept-Drift Test",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=22, ha="right")
    ax2.set_ylabel("False Positive Rate (%)")
    ax2.set_title("(b) Alert Fatigue (Lower FPR is Better)")
    ax2.legend(frameon=False)

    if watermark:
        fig.suptitle(watermark, fontsize=9, color="#B22222", y=0.99)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_latency_cost_tradeoff(df: pd.DataFrame, out_path: Path, watermark: str = "") -> None:
    targets = ["pure_adk", "hybrid_ml_adk"]
    sub = df[df["system"].isin(targets)]
    if sub.empty:
        print("Skipping latency_cost_tradeoff.png (pure_adk/hybrid_ml_adk not present in CSV).")
        return

    splits = [sp for sp in ("test_standard", "test_drift") if sp in set(sub["split"])]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2))
    x = np.arange(len(splits))
    w = 0.34

    for idx, (sys_name, color) in enumerate([("pure_adk", "#CC79A7"), ("hybrid_ml_adk", "#009E73")]):
        s_df = sub[sub["system"] == sys_name].set_index("split")
        lat_vals = [float(s_df.loc[sp, "mean_latency_ms_mean"]) / 1000.0 if sp in s_df.index else 0.0 for sp in splits]
        lat_errs = [float(s_df.loc[sp, "mean_latency_ms_std"] or 0.0) / 1000.0 if sp in s_df.index else 0.0 for sp in splits]
        red_vals = [float(s_df.loc[sp, "llm_call_reduction_pct_mean"]) if sp in s_df.index else 0.0 for sp in splits]
        offset = (idx - 0.5) * w
        ax1.bar(x + offset, lat_vals, w, yerr=lat_errs, capsize=3, color=color, label=DISPLAY_NAMES[sys_name])
        ax2.bar(x + offset, red_vals, w, color=color, label=DISPLAY_NAMES[sys_name])

    ax1.set_xticks(x)
    ax1.set_xticklabels([sp.replace("test_", "").title() for sp in splits])
    ax1.set_ylabel("Mean Latency (sec / event)")
    ax1.set_title("(a) End-to-End Mean Latency")
    ax1.legend(frameon=False)

    ax2.set_xticks(x)
    ax2.set_xticklabels([sp.replace("test_", "").title() for sp in splits])
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("LLM API Call Reduction (%)")
    ax2.set_title("(b) Tier-1 Confidence Gating Savings")
    ax2.legend(frameon=False)

    if watermark:
        fig.suptitle(watermark, fontsize=9, color="#B22222", y=0.99)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_pareto_sweep(sweep_path: Path, out_path: Path, watermark: str = "") -> None:
    if not sweep_path.exists():
        return
    sdf = pd.read_csv(sweep_path)
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for split, color in [("test_standard", "#0072B2"), ("test_drift", "#D55E00")]:
        g = sdf[sdf["split"] == split].sort_values("llm_call_reduction_pct_mean")
        if g.empty:
            continue
        ax.plot(
            g["llm_call_reduction_pct_mean"],
            g["f1_mean"],
            marker="o",
            linewidth=2,
            color=color,
            label=split.replace("test_", "").title(),
        )
        for _, row in g.iterrows():
            if row["threshold"] in (0.5, 0.7, 0.85, 0.95):
                ax.annotate(
                    f"τ={row['threshold']:.2f}",
                    (row["llm_call_reduction_pct_mean"], row["f1_mean"]),
                    textcoords="offset points",
                    xytext=(4, 5),
                    fontsize=7.5,
                )
    ax.set_xlabel("LLM API Call Reduction (%)")
    ax.set_ylabel("F1-Score (Mean across trials)")
    min_f1 = float(sdf["f1_mean"].min()) if not sdf.empty else 0.0
    ax.set_ylim(max(0.0, min(0.45, min_f1 - 0.08)), 1.04)
    ax.set_title("Pareto Frontier: Efficiency vs. Detection F1")
    ax.legend(frameon=False)
    if watermark:
        fig.suptitle(watermark, fontsize=9, color="#B22222", y=0.99)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_calibration_and_ablation(
    per_event_path: Path, ablation_path: Path, out_path: Path, watermark: str = ""
) -> None:
    if not per_event_path.exists() and not ablation_path.exists():
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.2))

    if per_event_path.exists():
        recs = [json.loads(line) for line in per_event_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        rdf = pd.DataFrame(recs)
        ax1.plot([0, 1], [0, 1], linestyle="--", color="#666666", linewidth=1, label="Perfect Calibration")
        for split, color in [("test_standard", "#0072B2"), ("test_drift", "#D55E00")]:
            g = rdf[rdf["split"] == split]
            if g.empty:
                continue
            bins = np.linspace(0.0, 1.0, 6)
            mids, accs = [], []
            for i in range(len(bins) - 1):
                lo, hi = bins[i], bins[i + 1]
                mask = (g["tier1_p_anomaly"] >= lo) & (
                    g["tier1_p_anomaly"] <= hi if i == len(bins) - 2 else g["tier1_p_anomaly"] < hi
                )
                if mask.any():
                    mids.append(float(g.loc[mask, "tier1_p_anomaly"].mean()))
                    accs.append(float(g.loc[mask, "is_anomaly_true"].astype(float).mean()))
            ax1.plot(mids, accs, marker="o", linewidth=2, color=color, label=split.replace("test_", "").title())
        ax1.set_xlabel("Tier-1 Predicted P(anomaly)")
        ax1.set_ylabel("Empirical Positive Rate")
        ax1.set_title("(a) Reliability Diagram (XGBoost Router)")
        ax1.legend(frameon=False, loc="upper left")

    if ablation_path.exists():
        adf = pd.read_csv(ablation_path)
        order = [f for f in ("tfidf_only", "structured_only", "combined") if f in set(adf["feature_set"])]
        x = np.arange(len(order))
        w = 0.34
        for idx, (split, color) in enumerate([("test_standard", "#0072B2"), ("test_drift", "#D55E00")]):
            s = adf[adf["split"] == split].set_index("feature_set")
            vals = [float(s.loc[f, "f1_mean"]) if f in s.index else 0.0 for f in order]
            errs = [float(s.loc[f, "f1_std"] or 0.0) if f in s.index else 0.0 for f in order]
            ax2.bar(x + (idx - 0.5) * w, vals, w, yerr=errs, capsize=3, color=color, label=split.replace("test_", "").title())
        ax2.set_xticks(x)
        ax2.set_xticklabels([f.replace("_", " ").title() for f in order])
        ax2.set_ylim(0, 1.08)
        ax2.set_ylabel("F1-Score (Mean ± Std)")
        ax2.set_title("(b) Feature-Group Ablation (XGBoost)")
        ax2.legend(frameon=False, loc="lower left")

    if watermark:
        fig.suptitle(watermark, fontsize=9, color="#B22222", y=0.99)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot 300 DPI SecOps benchmark charts.")
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("evaluation/results/benchmark_summary.csv"),
    )
    parser.add_argument(
        "--sweep",
        type=Path,
        default=Path("evaluation/results/threshold_sweep.csv"),
    )
    parser.add_argument(
        "--per-event",
        type=Path,
        default=Path("evaluation/results/per_event_predictions.jsonl"),
    )
    parser.add_argument(
        "--ablation",
        type=Path,
        default=Path("evaluation/results/ablation_summary.csv"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("evaluation/results"))
    parser.add_argument("--watermark", type=str, default="")
    args = parser.parse_args()

    if not args.summary.exists():
        raise FileNotFoundError(
            f"Missing summary CSV: {args.summary}. Run `make benchmark` (live) first."
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.summary)
    plot_f1_and_fpr(df, args.out_dir / "f1_drift_comparison.png", args.watermark)
    plot_latency_cost_tradeoff(df, args.out_dir / "latency_cost_tradeoff.png", args.watermark)
    plot_pareto_sweep(args.sweep, args.out_dir / "pareto_threshold_sweep.png", args.watermark)
    plot_calibration_and_ablation(
        args.per_event, args.ablation, args.out_dir / "calibration_and_ablation.png", args.watermark
    )
    print(f"Saved publication-grade charts to {args.out_dir}")


if __name__ == "__main__":
    main()
