"""Thesis-grade evaluation metrics: classification, multi-class, MITRE, calibration, CI, and SOC prevalence projection."""

from __future__ import annotations

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def binary_classification_metrics(y_true: list[bool], y_pred: list[bool]) -> dict[str, float]:
    """Compute Precision, Recall, F1, FPR, Accuracy, and raw confusion matrix counts."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty and equal length.")

    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt and yp)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if (not yt) and yp)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if (not yt) and (not yp))
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt and (not yp))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    accuracy = (tp + tn) / len(y_true)

    return {
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "accuracy": accuracy,
    }


def multiclass_macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    """Compute macro-averaged F1 across all attack categories present in y_true."""
    labels = sorted(set(y_true))
    if not labels:
        return 0.0
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def mitre_exact_match_accuracy(
    y_true_anom: list[bool], mitre_true: list[str], mitre_pred: list[str]
) -> float | None:
    """Exact-match MITRE ATT&CK technique accuracy evaluated on true anomaly events."""
    pairs = [(t, p) for anom, t, p in zip(y_true_anom, mitre_true, mitre_pred) if anom and t != "NONE"]
    if not pairs:
        return None
    hits = sum(1 for t, p in pairs if t.strip().upper() == p.strip().upper())
    return float(hits / len(pairs))


def expected_calibration_error(y_true: list[bool], p_pos: list[float], n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width probability bins."""
    yt = np.asarray(y_true, dtype=float)
    pp = np.clip(np.asarray(p_pos, dtype=float), 0.0, 1.0)
    if yt.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for idx in range(n_bins):
        lo, hi = edges[idx], edges[idx + 1]
        if idx == n_bins - 1:
            mask = (pp >= lo) & (pp <= hi)
        else:
            mask = (pp >= lo) & (pp < hi)
        if not np.any(mask):
            continue
        bin_acc = float(np.mean(yt[mask]))
        bin_conf = float(np.mean(pp[mask]))
        ece += (float(np.sum(mask)) / float(yt.size)) * abs(bin_acc - bin_conf)
    return float(ece)


def ranking_and_calibration_metrics(y_true: list[bool], p_anomaly: list[float]) -> dict[str, float | None]:
    """Compute ROC-AUC, PR-AUC (Average Precision), and ECE for probabilistic routers."""
    if len(set(y_true)) < 2:
        return {"roc_auc": None, "pr_auc": None, "ece": expected_calibration_error(y_true, p_anomaly)}
    yt = [1 if y else 0 for y in y_true]
    return {
        "roc_auc": float(roc_auc_score(yt, p_anomaly)),
        "pr_auc": float(average_precision_score(yt, p_anomaly)),
        "ece": expected_calibration_error(y_true, p_anomaly),
    }


def latency_stats(latencies_ms: list[float]) -> dict[str, float]:
    """Compute mean, p50, and p95 latency in milliseconds."""
    arr = np.asarray(latencies_ms, dtype=float)
    if arr.size == 0:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    return {
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def mcnemar_exact_test(
    y_true: list[bool], pred_a: list[bool], pred_b: list[bool]
) -> dict[str, float]:
    """Exact two-sided McNemar test comparing two binary classifiers on identical events."""
    b = sum(1 for yt, pa, pb in zip(y_true, pred_a, pred_b) if (pa == yt) and (pb != yt))
    c = sum(1 for yt, pa, pb in zip(y_true, pred_a, pred_b) if (pa != yt) and (pb == yt))
    n = b + c
    p_value = 1.0 if n == 0 else float(binomtest(min(b, c), n=n, p=0.5, alternative="two-sided").pvalue)
    return {"a_only_correct": float(b), "b_only_correct": float(c), "p_value": p_value}


def paired_bootstrap_f1_ci(
    y_true: list[bool],
    pred_a: list[bool],
    pred_b: list[bool],
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap 95% confidence interval for F1(A) - F1(B)."""
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true, dtype=bool)
    pa = np.asarray(pred_a, dtype=bool)
    pb = np.asarray(pred_b, dtype=bool)
    n = yt.size
    diffs = np.empty(n_resamples, dtype=float)

    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt_s, pa_s, pb_s = yt[idx], pa[idx], pb[idx]
        tp_a = float(np.sum(yt_s & pa_s))
        fp_a = float(np.sum((~yt_s) & pa_s))
        fn_a = float(np.sum(yt_s & (~pa_s)))
        f1_a = (2 * tp_a) / (2 * tp_a + fp_a + fn_a) if (2 * tp_a + fp_a + fn_a) > 0 else 0.0

        tp_b = float(np.sum(yt_s & pb_s))
        fp_b = float(np.sum((~yt_s) & pb_s))
        fn_b = float(np.sum(yt_s & (~pb_s)))
        f1_b = (2 * tp_b) / (2 * tp_b + fp_b + fn_b) if (2 * tp_b + fp_b + fn_b) > 0 else 0.0
        diffs[i] = f1_a - f1_b

    return {
        "delta_f1_mean": float(np.mean(diffs)),
        "ci_95_low": float(np.percentile(diffs, 2.5)),
        "ci_95_high": float(np.percentile(diffs, 97.5)),
    }


def prevalence_weighted_call_reduction(
    y_true: list[bool],
    escalated: list[bool],
    prevalences: tuple[float, ...] = (0.01, 0.05, 0.10, 0.40),
) -> list[dict[str, float]]:
    """Project expected LLM API call reduction at realistic SOC attack base rates.

    Uses measured class-conditional escalation rates:
      E[escalate | pi] = pi * P(esc | attack) + (1 - pi) * P(esc | benign)
    """
    benign_esc = [e for y, e in zip(y_true, escalated) if not y]
    attack_esc = [e for y, e in zip(y_true, escalated) if y]
    p_esc_benign = (sum(benign_esc) / len(benign_esc)) if benign_esc else 0.0
    p_esc_attack = (sum(attack_esc) / len(attack_esc)) if attack_esc else 1.0

    rows: list[dict[str, float]] = []
    for pi in prevalences:
        expected_call_rate = pi * p_esc_attack + (1.0 - pi) * p_esc_benign
        rows.append(
            {
                "attack_prevalence_pct": round(pi * 100.0, 2),
                "p_escalate_benign": round(p_esc_benign, 4),
                "p_escalate_attack": round(p_esc_attack, 4),
                "expected_llm_call_rate": round(expected_call_rate, 4),
                "expected_llm_reduction_pct": round((1.0 - expected_call_rate) * 100.0, 2),
            }
        )
    return rows
