"""Multi-trial thesis-grade benchmark runner for the Hybrid SecOps RCA & Remediation study.

Modes:
- `live`: Runs ALL systems (Regex, ML suite, Feature Ablation, Pure ADK, Proposed Hybrid)
          with live Gemini API.
- `offline`: Runs Regex + ML suite + Feature Ablation only (no LLM API key required).
- `mock`: Smoke-test plumbing with deterministic offline agent double (writes to isolated
          `mock_smoke_summary.csv` so mock numbers never overwrite live results).

Outputs:
- `benchmark_summary.csv` (Mean ± Std across trials)
- `per_trial_metrics.csv` (raw trial data)
- `ablation_summary.csv` (XGBoost feature-group ablation: tfidf_only vs structured_only vs combined)
- `prevalence_projection.csv` (SOC-realistic LLM savings at 1%, 5%, 10%, 40% attack base rates)
- `per_event_predictions.jsonl` (for zero-API-cost Pareto sweep & reliability diagrams)
- `statistical_tests.json` (paired exact McNemar p-values + paired bootstrap 95% F1 CI)
- `run_metadata.json` (hardware, OS, Python, Ansible, model, seeds)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.baseline_ml import FeatureSet, Tier1MLRouter, build_model_pipeline  # noqa: E402
from agents.baseline_regex import predict_event as regex_predict  # noqa: E402
from agents.hybrid_pipeline import HybridSecOpsPipeline  # noqa: E402
from agents.secops_agent import SecOpsRCAAgent  # noqa: E402
from data.generate_logs import generate_split, load_jsonl  # noqa: E402
from data.schema import TelemetryEvent  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    binary_classification_metrics,
    latency_stats,
    mcnemar_exact_test,
    mitre_exact_match_accuracy,
    multiclass_macro_f1,
    paired_bootstrap_f1_ci,
    prevalence_weighted_call_reduction,
    ranking_and_calibration_metrics,
)


def _collect_environment_metadata(
    mode: str, trials: int, seed: int, threshold: float, resample: bool
) -> dict[str, object]:
    ansible_version = "not_installed"
    if shutil.which("ansible-playbook"):
        proc = subprocess.run(
            ["ansible-playbook", "--version"], capture_output=True, text=True, check=False
        )
        if proc.returncode == 0 and proc.stdout:
            ansible_version = proc.stdout.splitlines()[0].strip()

    ram_gb: float | None = None
    try:
        if Path("/proc/meminfo").exists():
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    ram_gb = round(kb / (1024 * 1024), 2)
                    break
    except Exception:
        pass

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "trials": trials,
        "base_seed": seed,
        "resample_dataset_per_trial": resample,
        "confidence_threshold": threshold,
        "model_name": os.getenv("GEMINI_MODEL", "gemini-2.5-flash") if mode == "live" else mode,
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "vcpu_count": os.cpu_count(),
        "ram_gb": ram_gb,
        "ansible_playbook": ansible_version,
    }


def _aggregate_summary(trial_df: pd.DataFrame, group_cols: list[str] | None = None) -> pd.DataFrame:
    cols = group_cols or ["split", "system"]
    metric_cols = [
        "precision",
        "recall",
        "f1",
        "macro_f1",
        "fpr",
        "accuracy",
        "roc_auc",
        "pr_auc",
        "ece",
        "mitre_exact_acc",
        "mean_latency_ms",
        "p50_latency_ms",
        "p95_latency_ms",
        "llm_call_rate",
        "llm_call_reduction_pct",
        "first_pass_syntax_rate",
        "first_pass_policy_rate",
        "first_pass_actionable_rate",
        "grounding_score_mean",
        "post_retry_pass_rate",
        "total_cost_usd",
    ]
    present_cols = [c for c in metric_cols if c in trial_df.columns]
    rows: list[dict[str, object]] = []
    for key, grp in trial_df.groupby(cols, sort=False):
        keys = key if isinstance(key, tuple) else (key,)
        row: dict[str, object] = {c: v for c, v in zip(cols, keys)}
        row["n_trials"] = int(len(grp))
        row["n_events"] = int(grp["n_events"].iloc[0])
        for col in present_cols:
            vals = pd.to_numeric(grp[col], errors="coerce").dropna()
            if vals.empty:
                row[f"{col}_mean"] = None
                row[f"{col}_std"] = None
            else:
                row[f"{col}_mean"] = round(float(vals.mean()), 6)
                row[f"{col}_std"] = round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 6)
        rows.append(row)
    return pd.DataFrame(rows)


def _run_feature_ablation(
    split_name: str,
    events: list[TelemetryEvent],
    train_events: list[TelemetryEvent],
    trial_id: int,
    seed: int,
) -> list[dict[str, object]]:
    """Measure how much detection signal comes from text vs. structured metadata."""
    y_true = [e.is_anomaly for e in events]
    rows: list[dict[str, object]] = []
    feature_sets: tuple[FeatureSet, ...] = ("tfidf_only", "structured_only", "combined")
    for fs in feature_sets:
        router = Tier1MLRouter("xgboost", build_model_pipeline("xgboost", seed=seed, feature_set=fs))
        router.fit(train_events)
        preds = router.predict_batch(events)
        p_bool = [p.is_anomaly for p in preds]
        p_prob = [p.p_anomaly for p in preds]
        m = binary_classification_metrics(y_true, p_bool)
        cal = ranking_and_calibration_metrics(y_true, p_prob)
        rows.append(
            {
                "trial": trial_id,
                "seed": seed,
                "split": split_name,
                "feature_set": fs,
                "n_events": len(events),
                **m,
                **cal,
            }
        )
    return rows


def _eval_split(
    split_name: str,
    events: list[TelemetryEvent],
    trial_id: int,
    seed: int,
    train_events: list[TelemetryEvent],
    mode: Literal["live", "offline", "mock"],
    threshold: float,
    save_playbooks_dir: Path | None,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, list[bool]], list[dict[str, object]]]:
    y_true = [e.is_anomaly for e in events]
    y_cat_true = [e.attack_category for e in events]
    y_mitre_true = [e.mitre_technique for e in events]

    trial_rows: list[dict[str, object]] = []
    event_logs: list[dict[str, object]] = []
    pred_store: dict[str, list[bool]] = {}
    prev_rows: list[dict[str, object]] = []

    # 1. Baseline 1: Static Regex
    regex_preds = [regex_predict(e) for e in events]
    r_bool = [p.is_anomaly for p in regex_preds]
    r_cat = [p.attack_category for p in regex_preds]
    r_lat = [p.latency_ms for p in regex_preds]
    r_m = binary_classification_metrics(y_true, r_bool)
    r_l = latency_stats(r_lat)
    pred_store["static_regex"] = r_bool
    trial_rows.append(
        {
            "trial": trial_id,
            "seed": seed,
            "split": split_name,
            "system": "static_regex",
            "n_events": len(events),
            **r_m,
            "macro_f1": multiclass_macro_f1(y_cat_true, r_cat),
            "roc_auc": None,
            "pr_auc": None,
            "ece": None,
            "mitre_exact_acc": None,
            "mean_latency_ms": r_l["mean_ms"],
            "p50_latency_ms": r_l["p50_ms"],
            "p95_latency_ms": r_l["p95_ms"],
            "llm_call_rate": 0.0,
            "llm_call_reduction_pct": 100.0,
            "first_pass_syntax_rate": None,
            "first_pass_policy_rate": None,
            "first_pass_actionable_rate": None,
            "grounding_score_mean": None,
            "post_retry_pass_rate": None,
            "total_cost_usd": 0.0,
        }
    )

    # 2. Baseline 2: Multi-model ML suite
    xgb_router: Tier1MLRouter | None = None
    xgb_preds_cache = {}
    for model_name in ("logreg", "random_forest", "xgboost", "isolation_forest"):
        router = Tier1MLRouter(model_name, build_model_pipeline(model_name, seed=seed))  # type: ignore[arg-type]
        router.fit(train_events)
        preds = router.predict_batch(events)
        p_bool = [p.is_anomaly for p in preds]
        p_prob = [p.p_anomaly for p in preds]
        p_lat = [p.latency_ms for p in preds]
        m = binary_classification_metrics(y_true, p_bool)
        cal = ranking_and_calibration_metrics(y_true, p_prob)
        lat = latency_stats(p_lat)
        sys_label = f"ml_{model_name}"
        pred_store[sys_label] = p_bool
        if model_name == "xgboost":
            xgb_router = router
            xgb_preds_cache = {ev.event_id: pr for ev, pr in zip(events, preds)}
        trial_rows.append(
            {
                "trial": trial_id,
                "seed": seed,
                "split": split_name,
                "system": sys_label,
                "n_events": len(events),
                **m,
                "macro_f1": None,
                **cal,
                "mitre_exact_acc": None,
                "mean_latency_ms": lat["mean_ms"],
                "p50_latency_ms": lat["p50_ms"],
                "p95_latency_ms": lat["p95_ms"],
                "llm_call_rate": 0.0,
                "llm_call_reduction_pct": 100.0,
                "first_pass_syntax_rate": None,
                "first_pass_policy_rate": None,
                "first_pass_actionable_rate": None,
                "grounding_score_mean": None,
                "post_retry_pass_rate": None,
                "total_cost_usd": 0.0,
            }
        )

    if mode == "offline" or xgb_router is None:
        return trial_rows, event_logs, pred_store, prev_rows

    # 3. Baseline 3: Pure Agent (every event sent to LLM)
    agent = SecOpsRCAAgent(
        mode="live" if mode == "live" else "mock",
        save_playbooks_dir=save_playbooks_dir,
    )
    pure_outcomes = [agent.analyze(e) for e in events]
    pure_bool = [o.response.is_anomaly for o in pure_outcomes]
    pure_cat = [o.response.attack_category for o in pure_outcomes]
    pure_mitre = [o.response.mitre_technique for o in pure_outcomes]
    pure_lat = [o.latency_ms for o in pure_outcomes]
    pure_m = binary_classification_metrics(y_true, pure_bool)
    pure_l = latency_stats(pure_lat)
    pure_syn = [o.first_pass_syntax for o in pure_outcomes if o.first_pass_syntax is not None]
    pure_pol = [o.first_pass_policy for o in pure_outcomes if o.first_pass_policy is not None]
    pure_act = [o.first_pass_actionable for o in pure_outcomes if o.first_pass_actionable is not None]
    pure_gnd = [o.grounding_score for o in pure_outcomes if o.grounding_score is not None]
    pure_post = [o.post_retry_passed for o in pure_outcomes if o.post_retry_passed is not None]
    pred_store["pure_adk"] = pure_bool
    trial_rows.append(
        {
            "trial": trial_id,
            "seed": seed,
            "split": split_name,
            "system": "pure_adk",
            "n_events": len(events),
            **pure_m,
            "macro_f1": multiclass_macro_f1(y_cat_true, pure_cat),
            "roc_auc": None,
            "pr_auc": None,
            "ece": None,
            "mitre_exact_acc": mitre_exact_match_accuracy(y_true, y_mitre_true, pure_mitre),
            "mean_latency_ms": pure_l["mean_ms"],
            "p50_latency_ms": pure_l["p50_ms"],
            "p95_latency_ms": pure_l["p95_ms"],
            "llm_call_rate": 1.0,
            "llm_call_reduction_pct": 0.0,
            "first_pass_syntax_rate": (sum(pure_syn) / len(pure_syn)) if pure_syn else None,
            "first_pass_policy_rate": (sum(pure_pol) / len(pure_pol)) if pure_pol else None,
            "first_pass_actionable_rate": (sum(pure_act) / len(pure_act)) if pure_act else None,
            "grounding_score_mean": (sum(pure_gnd) / len(pure_gnd)) if pure_gnd else None,
            "post_retry_pass_rate": (sum(pure_post) / len(pure_post)) if pure_post else None,
            "total_cost_usd": sum(o.estimated_cost_usd for o in pure_outcomes),
        }
    )

    # 4. Proposed System: Two-Tier Hybrid (XGBoost Gate -> ADK Agent)
    # Reuse pure_adk outcome per event for exact paired testing, cost parity, & offline sweep.
    pipeline = HybridSecOpsPipeline(xgb_router, agent, confidence_threshold=threshold)
    h_bool: list[bool] = []
    h_cat: list[str] = []
    h_mitre: list[str] = []
    h_esc: list[bool] = []
    h_lat: list[float] = []
    h_cost = 0.0
    h_syn: list[bool] = []
    h_pol: list[bool] = []
    h_act: list[bool] = []
    h_gnd: list[float] = []
    h_post: list[bool] = []

    for ev, pure_out in zip(events, pure_outcomes):
        t1 = xgb_preds_cache[ev.event_id]
        escalate = pipeline.should_escalate(t1)
        h_esc.append(escalate)
        if escalate:
            pred = pure_out.response.is_anomaly
            cat = pure_out.response.attack_category
            mitre = pure_out.response.mitre_technique
            lat_ms = t1.latency_ms + pure_out.latency_ms
            cost = pure_out.estimated_cost_usd
            if pure_out.first_pass_syntax is not None:
                h_syn.append(pure_out.first_pass_syntax)
            if pure_out.first_pass_policy is not None:
                h_pol.append(pure_out.first_pass_policy)
            if pure_out.first_pass_actionable is not None:
                h_act.append(pure_out.first_pass_actionable)
            if pure_out.grounding_score is not None:
                h_gnd.append(pure_out.grounding_score)
            if pure_out.post_retry_passed is not None:
                h_post.append(pure_out.post_retry_passed)
        else:
            pred = False
            cat = "benign"
            mitre = "NONE"
            lat_ms = t1.latency_ms
            cost = 0.0

        h_bool.append(pred)
        h_cat.append(cat)
        h_mitre.append(mitre)
        h_lat.append(lat_ms)
        h_cost += cost

        event_logs.append(
            {
                "trial": trial_id,
                "split": split_name,
                "event_id": ev.event_id,
                "is_anomaly_true": ev.is_anomaly,
                "attack_category_true": ev.attack_category,
                "mitre_true": ev.mitre_technique,
                "tier1_is_anomaly": t1.is_anomaly,
                "tier1_p_benign": round(t1.p_benign, 6),
                "tier1_p_anomaly": round(t1.p_anomaly, 6),
                "tier1_latency_ms": round(t1.latency_ms, 4),
                "tier2_is_anomaly": pure_out.response.is_anomaly,
                "tier2_attack_category": pure_out.response.attack_category,
                "tier2_mitre": pure_out.response.mitre_technique,
                "tier2_latency_ms": round(pure_out.latency_ms, 4),
                "tier2_cost_usd": round(pure_out.estimated_cost_usd, 8),
                "escalated_at_default_threshold": escalate,
                "provider": pure_out.provider,
            }
        )

    h_m = binary_classification_metrics(y_true, h_bool)
    h_l = latency_stats(h_lat)
    call_rate = sum(h_esc) / len(events)
    pred_store["hybrid_ml_adk"] = h_bool
    trial_rows.append(
        {
            "trial": trial_id,
            "seed": seed,
            "split": split_name,
            "system": "hybrid_ml_adk",
            "n_events": len(events),
            **h_m,
            "macro_f1": multiclass_macro_f1(y_cat_true, h_cat),
            "roc_auc": None,
            "pr_auc": None,
            "ece": None,
            "mitre_exact_acc": mitre_exact_match_accuracy(y_true, y_mitre_true, h_mitre),
            "mean_latency_ms": h_l["mean_ms"],
            "p50_latency_ms": h_l["p50_ms"],
            "p95_latency_ms": h_l["p95_ms"],
            "llm_call_rate": call_rate,
            "llm_call_reduction_pct": (1.0 - call_rate) * 100.0,
            "first_pass_syntax_rate": (sum(h_syn) / len(h_syn)) if h_syn else None,
            "first_pass_policy_rate": (sum(h_pol) / len(h_pol)) if h_pol else None,
            "first_pass_actionable_rate": (sum(h_act) / len(h_act)) if h_act else None,
            "grounding_score_mean": (sum(h_gnd) / len(h_gnd)) if h_gnd else None,
            "post_retry_pass_rate": (sum(h_post) / len(h_post)) if h_post else None,
            "total_cost_usd": h_cost,
        }
    )

    for prow in prevalence_weighted_call_reduction(y_true, h_esc):
        prev_rows.append({"trial": trial_id, "split": split_name, **prow})

    return trial_rows, event_logs, pred_store, prev_rows


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run SecOps multi-trial thesis benchmark.")
    parser.add_argument("--mode", choices=["live", "offline", "mock"], default="offline")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resample-per-trial",
        action="store_true",
        help="Generate fresh synthetic train/std/drift splits per trial seed.",
    )
    parser.add_argument("--threshold", type=float, default=float(os.getenv("HYBRID_CONFIDENCE_THRESHOLD", "0.85")))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("evaluation/results"))
    parser.add_argument("--output", type=Path, default=None, help="Optional override for summary CSV path.")
    parser.add_argument("--external-jsonl", type=Path, default=None, help="Optional converted LogHub/CIC-IDS2017 JSONL.")
    parser.add_argument(
        "--dataset",
        choices=["loghub", "cicids"],
        default=None,
        help="Optional public dataset shortcut (expects data/external_loghub_linux.jsonl or data/external_cicids2017.jsonl).",
    )
    parser.add_argument("--max-events", type=int, default=None, help="Optional cap per split for quick checks.")
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    base_train = load_jsonl(args.data_dir / "train_logs.jsonl")
    base_std = load_jsonl(args.data_dir / "test_standard.jsonl")
    base_drift = load_jsonl(args.data_dir / "test_drift.jsonl")

    dataset_map = {
        "loghub": args.data_dir / "external_loghub_linux.jsonl",
        "cicids": args.data_dir / "external_cicids2017.jsonl",
    }
    ext_path = args.external_jsonl or (dataset_map[args.dataset] if args.dataset else None)
    ext_events = load_jsonl(ext_path) if ext_path and ext_path.exists() else None
    if args.dataset and ext_events is None:
        raise FileNotFoundError(
            f"Public dataset JSONL not found: {ext_path}. Convert raw data first using data/loaders/public_loaders.py."
        )

    save_pb = Path("playbooks/generated") if args.mode == "live" else None
    all_rows: list[dict[str, object]] = []
    all_events: list[dict[str, object]] = []
    all_ablation: list[dict[str, object]] = []
    all_prevalence: list[dict[str, object]] = []
    stat_tests: dict[str, object] = {}

    for t in range(args.trials):
        t_seed = args.seed + t
        if args.resample_per_trial:
            rng = random.Random(t_seed)
            base_ts = datetime(2026, 12, 1, tzinfo=timezone.utc)
            train_events = generate_split(rng, "train", 450, 90, 360, base_ts)
            splits: dict[str, list[TelemetryEvent]] = {
                "test_standard": generate_split(rng, "test_standard", 140, 40, 120, base_ts),
                "test_drift": generate_split(rng, "test_drift", 40, 40, 100, base_ts),
            }
        else:
            train_events = base_train
            splits = {
                "test_standard": list(base_std),
                "test_drift": list(base_drift),
            }
        if ext_events is not None and ext_path is not None:
            splits[ext_path.stem] = list(ext_events)
        if args.max_events:
            splits = {k: v[: args.max_events] for k, v in splits.items()}

        for split_name, evs in splits.items():
            rows, ev_logs, preds, prev_rows = _eval_split(
                split_name, evs, t + 1, t_seed, train_events, args.mode, args.threshold, save_pb
            )
            all_rows.extend(rows)
            all_events.extend(ev_logs)
            all_prevalence.extend(prev_rows)
            all_ablation.extend(_run_feature_ablation(split_name, evs, train_events, t + 1, t_seed))

            if t == 0:
                yt = [e.is_anomaly for e in evs]
                split_stats: dict[str, object] = {}
                for label, a, b in [
                    ("hybrid_vs_regex", "hybrid_ml_adk", "static_regex"),
                    ("hybrid_vs_xgboost", "hybrid_ml_adk", "ml_xgboost"),
                    ("xgboost_vs_regex", "ml_xgboost", "static_regex"),
                ]:
                    if a in preds and b in preds:
                        split_stats[label] = {
                            "mcnemar": mcnemar_exact_test(yt, preds[a], preds[b]),
                            "bootstrap_delta_f1": paired_bootstrap_f1_ci(yt, preds[a], preds[b], seed=t_seed),
                        }
                stat_tests[split_name] = split_stats

    trial_df = pd.DataFrame(all_rows)
    summary_df = _aggregate_summary(trial_df)
    ablation_df = _aggregate_summary(pd.DataFrame(all_ablation), group_cols=["split", "feature_set"])

    if args.output is not None:
        summary_path = args.output
    elif args.dataset is not None:
        summary_path = args.results_dir / "public_benchmark_summary.csv"
    elif args.mode == "mock":
        summary_path = args.results_dir / "mock_smoke_summary.csv"
    elif args.mode == "offline":
        summary_path = args.results_dir / "offline_baseline_summary.csv"
    else:
        summary_path = args.results_dir / "benchmark_summary.csv"

    prefix = "" if args.mode == "live" else f"{args.mode}_"
    summary_df.to_csv(summary_path, index=False)
    trial_df.to_csv(args.results_dir / f"{prefix}per_trial_metrics.csv", index=False)
    ablation_df.to_csv(args.results_dir / f"{prefix}ablation_summary.csv", index=False)

    if all_prevalence:
        prev_df = (
            pd.DataFrame(all_prevalence)
            .groupby(["split", "attack_prevalence_pct"], as_index=False)
            .mean(numeric_only=True)
        )
        prev_df.to_csv(args.results_dir / f"{prefix}prevalence_projection.csv", index=False)

    if all_events:
        per_event_path = args.results_dir / f"{prefix}per_event_predictions.jsonl"
        with per_event_path.open("w", encoding="utf-8") as fh:
            for item in all_events:
                fh.write(json.dumps(item) + "\n")

    (args.results_dir / f"{prefix}statistical_tests.json").write_text(
        json.dumps(stat_tests, indent=2), encoding="utf-8"
    )
    (args.results_dir / f"{prefix}run_metadata.json").write_text(
        json.dumps(
            _collect_environment_metadata(
                args.mode, args.trials, args.seed, args.threshold, args.resample_per_trial
            ),
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nBenchmark complete (mode={args.mode}, trials={args.trials}). Saved -> {summary_path}")
    cols = ["split", "system", "f1_mean", "f1_std", "macro_f1_mean", "fpr_mean", "ece_mean", "llm_call_reduction_pct_mean"]
    print(summary_df[[c for c in cols if c in summary_df.columns]].to_string(index=False))


if __name__ == "__main__":
    main()
