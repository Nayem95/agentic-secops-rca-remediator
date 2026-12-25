"""Tier-1 Confidence Threshold Pareto Sweep (Cost/Latency vs. F1/Recall).

Sweeps threshold tau across [0.50, 0.99] using recorded per-event predictions from
`run_benchmark.py`, requiring ZERO additional LLM API calls.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.metrics import binary_classification_metrics  # noqa: E402

DEFAULT_THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99]


def run_sweep(records: list[dict], thresholds: list[float] | None = None) -> pd.DataFrame:
    taus = thresholds or DEFAULT_THRESHOLDS
    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError("No per-event prediction records found for sweep.")

    rows: list[dict[str, object]] = []
    for split, split_df in df.groupby("split"):
        for tau in taus:
            trial_metrics: list[dict[str, float]] = []
            for _, t_df in split_df.groupby("trial"):
                escalate = t_df["tier1_is_anomaly"] | (t_df["tier1_p_benign"] < tau)
                y_pred = [
                    bool(t2) if esc else False
                    for esc, t2 in zip(escalate.tolist(), t_df["tier2_is_anomaly"].tolist())
                ]
                y_true = [bool(v) for v in t_df["is_anomaly_true"].tolist()]
                m = binary_classification_metrics(y_true, y_pred)
                call_rate = float(escalate.mean())
                mean_lat_ms = float(
                    (
                        t_df["tier1_latency_ms"]
                        + escalate.astype(float) * t_df["tier2_latency_ms"]
                    ).mean()
                )
                total_cost = float((escalate.astype(float) * t_df["tier2_cost_usd"]).sum())
                trial_metrics.append(
                    {
                        "f1": m["f1"],
                        "recall": m["recall"],
                        "fpr": m["fpr"],
                        "llm_call_reduction_pct": (1.0 - call_rate) * 100.0,
                        "mean_latency_ms": mean_lat_ms,
                        "total_cost_usd": total_cost,
                    }
                )
            mdf = pd.DataFrame(trial_metrics)
            rows.append(
                {
                    "split": split,
                    "threshold": tau,
                    "f1_mean": round(float(mdf["f1"].mean()), 5),
                    "f1_std": round(float(mdf["f1"].std(ddof=1)) if len(mdf) > 1 else 0.0, 5),
                    "recall_mean": round(float(mdf["recall"].mean()), 5),
                    "fpr_mean": round(float(mdf["fpr"].mean()), 5),
                    "llm_call_reduction_pct_mean": round(float(mdf["llm_call_reduction_pct"].mean()), 3),
                    "mean_latency_ms_mean": round(float(mdf["mean_latency_ms"].mean()), 3),
                    "total_cost_usd_mean": round(float(mdf["total_cost_usd"].mean()), 6),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tier-1 threshold sensitivity Pareto sweep.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("evaluation/results/per_event_predictions.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("evaluation/results/threshold_sweep.csv"),
    )
    args = parser.parse_args()

    records = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    sweep_df = run_sweep(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sweep_df.to_csv(args.output, index=False)
    print(f"Saved threshold Pareto sweep -> {args.output}")
    print(sweep_df.to_string(index=False))


if __name__ == "__main__":
    main()
