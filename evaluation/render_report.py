"""Auto-update README.md experimental results strictly from live generated outputs.

Reads real benchmark artifacts from `evaluation/results/`:
- `benchmark_summary.csv`
- `ablation_summary.csv` (optional)
- `prevalence_projection.csv` (optional)
- `public_benchmark_summary.csv` (optional)
- `statistical_tests.json` (optional)
- `run_metadata.json` (optional)

If `benchmark_summary.csv` does not exist yet, exits cleanly with status 0 without
modifying README.md or fabricating any numbers.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

START_MARKER = "<!-- RESULTS_START -->"
END_MARKER = "<!-- RESULTS_END -->"

PLOT_FILES = (
    ("F1 and FPR under Standard vs. Concept-Drift Telemetry", "evaluation/results/f1_drift_comparison.png"),
    ("Latency and LLM Call Reduction Trade-off", "evaluation/results/latency_cost_tradeoff.png"),
    ("Pareto Threshold Sweep", "evaluation/results/pareto_threshold_sweep.png"),
    ("Calibration Reliability & Feature Ablation", "evaluation/results/calibration_and_ablation.png"),
)


def _fmt_mean_std(row: pd.Series, mean_col: str, std_col: str, pct: bool = False, digits: int = 3) -> str:
    mean_val = row.get(mean_col)
    if mean_val is None or pd.isna(mean_val):
        return "N/A"
    m = float(mean_val) * (100.0 if pct else 1.0)
    std_val = row.get(std_col)
    if std_val is None or pd.isna(std_val):
        return f"{m:.{digits}f}%" if pct else f"{m:.{digits}f}"
    s = float(std_val) * (100.0 if pct else 1.0)
    suffix = "%" if pct else ""
    return f"{m:.{digits}f}{suffix} ± {s:.{digits}f}{suffix}"


def _build_metadata_block(meta: dict[str, object]) -> list[str]:
    ram = meta.get("ram_gb")
    ram_str = f"{ram} GiB RAM" if ram is not None else "RAM unknown"
    return [
        "### Reproducibility Spec",
        f"- **Hardware / OS:** `{meta.get('os', 'unknown')}` ({meta.get('vcpu_count', '?')} vCPU, {ram_str})",
        f"- **Python / Model / Ansible:** Python `{meta.get('python_version', '?')}` | Model `{meta.get('model_name', '?')}` | `{meta.get('ansible_playbook', 'unknown')}`",
        f"- **Protocol:** `{meta.get('trials', '?')} trials`, base seed `{meta.get('base_seed', '?')}`, confidence threshold `tau = {meta.get('confidence_threshold', '?')}`, mode `{meta.get('mode', '?')}`",
        "",
    ]


def _build_results_table(df: pd.DataFrame) -> list[str]:
    lines = [
        "### Benchmark Summary (Mean ± Std)",
        "",
        "| Split | System | n | F1 | Macro-F1 | FPR | LLM Red. | Mean Latency (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in df.iterrows():
        lines.append(
            f"| `{row['split']}` | `{row['system']}` | {int(row['n_events'])} | "
            f"{_fmt_mean_std(row, 'f1_mean', 'f1_std')} | "
            f"{_fmt_mean_std(row, 'macro_f1_mean', 'macro_f1_std')} | "
            f"{_fmt_mean_std(row, 'fpr_mean', 'fpr_std', pct=True, digits=1)} | "
            f"{_fmt_mean_std(row, 'llm_call_reduction_pct_mean', 'llm_call_reduction_pct_std', digits=1)}% | "
            f"{_fmt_mean_std(row, 'mean_latency_ms_mean', 'mean_latency_ms_std', digits=2)} |"
        )
    lines.append("")
    return lines


def _build_stats_block(stats: dict[str, object]) -> list[str]:
    if not stats:
        return []
    lines = [
        "### Statistical Significance (Exact McNemar & Paired Bootstrap 95% F1 CI)",
        "",
        "| Split | Comparison | McNemar p-value | ΔF1 Mean | 95% Bootstrap CI |",
        "|---|---|---:|---:|---:|",
    ]
    for split, comps in stats.items():
        if not isinstance(comps, dict):
            continue
        for label, payload in comps.items():
            if not isinstance(payload, dict):
                continue
            mc = payload.get("mcnemar", {})
            bt = payload.get("bootstrap_delta_f1", {})
            p_val = mc.get("p_value")
            p_str = f"{float(p_val):.4g}" if p_val is not None else "N/A"
            d_mean = bt.get("delta_f1_mean")
            lo, hi = bt.get("ci_95_low"), bt.get("ci_95_high")
            d_str = f"{float(d_mean):+.4f}" if d_mean is not None else "N/A"
            ci_str = f"[{float(lo):+.4f}, {float(hi):+.4f}]" if (lo is not None and hi is not None) else "N/A"
            lines.append(f"| `{split}` | `{label}` | {p_str} | {d_str} | {ci_str} |")
    lines.append("")
    return lines


def _build_public_table(pub_df: pd.DataFrame) -> list[str]:
    lines = [
        "### Public Dataset Cross-Domain Evaluation",
        "",
        "| Dataset Split | System | n | F1 | FPR | ROC-AUC |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for _, row in pub_df.iterrows():
        lines.append(
            f"| `{row['split']}` | `{row['system']}` | {int(row['n_events'])} | "
            f"{_fmt_mean_std(row, 'f1_mean', 'f1_std')} | "
            f"{_fmt_mean_std(row, 'fpr_mean', 'fpr_std', pct=True, digits=1)} | "
            f"{_fmt_mean_std(row, 'roc_auc_mean', 'roc_auc_std')} |"
        )
    lines.append("")
    return lines


def _build_key_findings(df: pd.DataFrame) -> list[str]:
    findings: list[str] = []
    drift_df = df[df["split"] == "test_drift"].set_index("system")
    std_df = df[df["split"] == "test_standard"].set_index("system")

    if "hybrid_ml_adk" in drift_df.index and "static_regex" in drift_df.index:
        h_f1 = float(drift_df.loc["hybrid_ml_adk", "f1_mean"])
        r_f1 = float(drift_df.loc["static_regex", "f1_mean"])
        findings.append(
            f"**Concept-Drift Robustness:** On `test_drift`, `hybrid_ml_adk` achieved F1 `{h_f1:.3f}` compared with `{r_f1:.3f}` for `static_regex` (ΔF1 = `{h_f1 - r_f1:+.3f}`)."
        )
    if "hybrid_ml_adk" in std_df.index:
        red = float(std_df.loc["hybrid_ml_adk", "llm_call_reduction_pct_mean"])
        lat = float(std_df.loc["hybrid_ml_adk", "mean_latency_ms_mean"])
        findings.append(
            f"**Tier-1 Gating Efficiency:** On `test_standard`, `hybrid_ml_adk` reduced LLM calls by `{red:.1f}%` with mean latency `{lat:.2f} ms/event`."
        )
    if "hybrid_ml_adk" in std_df.index and "static_regex" in std_df.index:
        h_fpr = float(std_df.loc["hybrid_ml_adk", "fpr_mean"]) * 100.0
        r_fpr = float(std_df.loc["static_regex", "fpr_mean"]) * 100.0
        findings.append(
            f"**Alert Fatigue Reduction:** On `test_standard`, FPR moved from `{r_fpr:.1f}%` (`static_regex`) to `{h_fpr:.1f}%` (`hybrid_ml_adk`)."
        )

    if not findings:
        best_idx = df["f1_mean"].astype(float).idxmax()
        best = df.loc[best_idx]
        findings.append(
            f"**Top Recorded F1:** `{best['system']}` achieved F1 `{float(best['f1_mean']):.3f}` on `{best['split']}`."
        )
    return ["### Key Empirical Findings", *[f"- {item}" for item in findings[:3]], ""]


def render_results_markdown(results_dir: Path) -> str:
    summary_path = results_dir / "benchmark_summary.csv"
    df = pd.read_csv(summary_path)

    lines: list[str] = []
    meta_path = results_dir / "run_metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        lines.extend(_build_metadata_block(meta))

    lines.extend(_build_key_findings(df))
    lines.extend(_build_results_table(df))

    stats_path = results_dir / "statistical_tests.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        lines.extend(_build_stats_block(stats))

    pub_path = results_dir / "public_benchmark_summary.csv"
    if pub_path.exists():
        lines.extend(_build_public_table(pd.read_csv(pub_path)))

    existing_plots = [
        (title, rel_path)
        for title, rel_path in PLOT_FILES
        if (results_dir / Path(rel_path).name).exists()
    ]
    if existing_plots:
        lines.append("### Publication-Grade Figures (300 DPI)")
        lines.append("")
        for title, rel_path in existing_plots:
            lines.append(f"![{title}]({rel_path})")
            lines.append("")

    return "\n".join(lines).strip()


def update_readme(readme_path: Path, results_dir: Path) -> bool:
    summary_path = results_dir / "benchmark_summary.csv"
    if not summary_path.exists():
        print(
            f"No live benchmark CSV found at {summary_path}. README.md left unchanged (no fake numbers written)."
        )
        return False

    content = readme_path.read_text(encoding="utf-8")
    if START_MARKER not in content or END_MARKER not in content:
        raise ValueError(f"README.md is missing {START_MARKER} / {END_MARKER} markers.")

    rendered = render_results_markdown(results_dir)
    before, rest = content.split(START_MARKER, 1)
    _, after = rest.split(END_MARKER, 1)
    updated = f"{before}{START_MARKER}\n{rendered}\n{END_MARKER}{after}"
    readme_path.write_text(updated, encoding="utf-8")
    print(f"Updated {readme_path} from real benchmark artifacts in {results_dir}.")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Render live benchmark results into README.md.")
    parser.add_argument("--results-dir", type=Path, default=Path("evaluation/results"))
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    args = parser.parse_args()
    update_readme(args.readme, args.results_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
