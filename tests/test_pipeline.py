"""Unit and integration tests for the v2 thesis-hardened SecOps benchmark.

Runs completely offline (no GOOGLE_API_KEY required). Uses `mode='mock'` strictly for
end-to-end plumbing verification.
"""

from __future__ import annotations

from pathlib import Path

from agents.baseline_ml import Tier1MLRouter, build_model_pipeline
from agents.baseline_regex import predict_event as regex_predict
from agents.hybrid_pipeline import HybridSecOpsPipeline
from agents.secops_agent import SecOpsRCAAgent
from agents.tools import validate_ansible_playbook
from data.generate_logs import generate_split, load_jsonl, validate_datasets, write_jsonl
from data.loaders.public_loaders import load_cicids2017_csv, load_loghub_linux
from data.schema import TelemetryEvent
from evaluation.metrics import (
    binary_classification_metrics,
    expected_calibration_error,
    mcnemar_exact_test,
    mitre_exact_match_accuracy,
    multiclass_macro_f1,
    paired_bootstrap_f1_ci,
    prevalence_weighted_call_reduction,
    ranking_and_calibration_metrics,
)
from evaluation.render_report import END_MARKER, START_MARKER, update_readme
from evaluation.threshold_sweep import run_sweep


def _make_datasets(tmp_path: Path) -> Path:
    import random
    from datetime import datetime, timezone

    rng = random.Random(42)
    base = datetime(2026, 12, 1, tzinfo=timezone.utc)
    write_jsonl(tmp_path / "train_logs.jsonl", generate_split(rng, "train", 40, 15, 30, base))
    write_jsonl(tmp_path / "test_standard.jsonl", generate_split(rng, "test_standard", 20, 10, 15, base))
    write_jsonl(tmp_path / "test_drift.jsonl", generate_split(rng, "test_drift", 15, 15, 20, base))
    return tmp_path


def test_dataset_generation_zero_leakage_and_shortcut_audit(tmp_path: Path) -> None:
    d = _make_datasets(tmp_path)
    summary = validate_datasets(d)
    assert summary["train"]["count"] == 85
    assert summary["test_standard"]["count"] == 45
    assert summary["test_drift"]["count"] == 50
    audit = summary["shortcut_audit"]
    assert audit["status"] == "passed"
    assert 0.20 <= float(audit["test_drift_rule_level_auc"]) <= 0.80


def test_regex_baseline_detects_standard_and_trips_hard_negative() -> None:
    atk = TelemetryEvent(
        event_id="e1",
        timestamp="2026-12-01T00:00:00+00:00",
        source="auth",
        host="mock-h1",
        src_ip="198.51.100.10",
        dst_port=22,
        status_code=401,
        latency_ms=50.0,
        rule_level=10,
        raw_log="mock-h1 sshd: Failed password for invalid user root from 198.51.100.10 port 22 ssh2",
        is_anomaly=True,
        attack_category="ssh_bruteforce",
    )
    assert regex_predict(atk).is_anomaly is True

    hn = atk.model_copy(
        update={
            "event_id": "e2",
            "is_anomaly": False,
            "attack_category": "benign",
            "raw_log": "mock-h1 sudo: svc_deployer : USER=root ; COMMAND=/usr/bin/systemctl reload nginx (approved=true)",
        }
    )
    assert regex_predict(hn).is_anomaly is True  # expected alert-fatigue false positive


def test_ansible_verifier_rejects_debug_noop_and_accepts_grounded_rule() -> None:
    noop_yaml = """---
- name: Trivial debug no-op
  hosts: localhost
  connection: local
  gather_facts: false
  tasks:
    - name: Print message only
      ansible.builtin.debug:
        msg: "Pretend remediation"
"""
    noop_res = validate_ansible_playbook(noop_yaml, expected_src_ip="198.51.100.9", expected_category="ssh_bruteforce")
    assert noop_res.actionable_passed is False
    assert noop_res.passed is False

    safe_yaml = """---
- name: Grounded SSH containment rule
  hosts: localhost
  connection: local
  gather_facts: false
  tasks:
    - name: Append SSH deny rule for offending source
      ansible.builtin.lineinfile:
        path: /tmp/secops_remediation/ssh_blocklist.conf
        line: "deny 198.51.100.9 # ssh_bruteforce block"
        create: true
        mode: '0640'
"""
    res = validate_ansible_playbook(safe_yaml, expected_src_ip="198.51.100.9", expected_category="ssh_bruteforce")
    assert res.passed is True
    assert res.policy_passed is True
    assert res.actionable_passed is True
    assert res.syntax_passed is True
    assert res.grounding_passed is True
    assert res.grounding_score == 1.0

    unsafe_host = safe_yaml.replace("hosts: localhost", "hosts: all")
    assert validate_ansible_playbook(unsafe_host).policy_passed is False

    unsafe_cmd = safe_yaml.replace(
        'line: "deny 198.51.100.9 # ssh_bruteforce block"',
        'line: "rm -rf / && chmod 777 /etc/shadow"',
    )
    assert validate_ansible_playbook(unsafe_cmd).policy_passed is False


def test_ml_ablation_and_hybrid_pipeline_mock(tmp_path: Path) -> None:
    d = _make_datasets(tmp_path)
    train = load_jsonl(d / "train_logs.jsonl")
    test_std = load_jsonl(d / "test_standard.jsonl")

    for fs in ("tfidf_only", "structured_only", "combined"):
        r = Tier1MLRouter("xgboost", build_model_pipeline("xgboost", seed=42, feature_set=fs)).fit(train)
        pred = r.predict_event(test_std[0])
        assert 0.0 <= pred.p_benign <= 1.0

    router = Tier1MLRouter("xgboost", build_model_pipeline("xgboost", seed=42)).fit(train)
    agent = SecOpsRCAAgent(mode="mock")
    pipeline = HybridSecOpsPipeline(router, agent, confidence_threshold=0.85)

    decisions = [pipeline.process(ev) for ev in test_std]
    assert len(decisions) == len(test_std)
    assert any(not dec.escalated_to_llm for dec in decisions)
    escalated_attacks = [d for d in decisions if d.escalated_to_llm and d.is_anomaly]
    assert escalated_attacks
    assert all(
        d.tier2_outcome is not None
        and d.tier2_outcome.verification is not None
        and d.tier2_outcome.verification.passed
        and d.tier2_outcome.verification.actionable_passed
        for d in escalated_attacks
    )


def test_thesis_metrics_calibration_bootstrap_and_prevalence() -> None:
    y_true = [True, True, False, False, True, False]
    pred_a = [True, True, False, False, True, False]
    pred_b = [True, False, True, False, False, False]
    probs_a = [0.95, 0.90, 0.05, 0.10, 0.85, 0.15]

    m = binary_classification_metrics(y_true, pred_a)
    assert m["f1"] == 1.0
    assert m["fpr"] == 0.0

    assert multiclass_macro_f1(["benign", "sqli_probe"], ["benign", "sqli_probe"]) == 1.0
    assert mitre_exact_match_accuracy([True, False], ["T1190", "NONE"], ["T1190", "NONE"]) == 1.0

    cal = ranking_and_calibration_metrics(y_true, probs_a)
    assert cal["roc_auc"] == 1.0
    assert cal["pr_auc"] == 1.0
    assert expected_calibration_error(y_true, probs_a) < 0.2

    mc = mcnemar_exact_test(y_true, pred_a, pred_b)
    assert mc["a_only_correct"] == 3.0
    assert mc["b_only_correct"] == 0.0

    boot = paired_bootstrap_f1_ci(y_true, pred_a, pred_b, n_resamples=200, seed=42)
    assert boot["delta_f1_mean"] > 0.0

    prev = prevalence_weighted_call_reduction(y_true, [True, True, False, False, True, False], (0.05,))
    assert prev[0]["expected_llm_reduction_pct"] == 95.0

    recs = [
        {
            "trial": 1,
            "split": "test_drift",
            "is_anomaly_true": True,
            "tier1_is_anomaly": False,
            "tier1_p_benign": 0.72,
            "tier2_is_anomaly": True,
            "tier1_latency_ms": 2.0,
            "tier2_latency_ms": 300.0,
            "tier2_cost_usd": 0.0001,
        },
        {
            "trial": 1,
            "split": "test_drift",
            "is_anomaly_true": False,
            "tier1_is_anomaly": False,
            "tier1_p_benign": 0.96,
            "tier2_is_anomaly": False,
            "tier1_latency_ms": 2.0,
            "tier2_latency_ms": 300.0,
            "tier2_cost_usd": 0.0001,
        },
    ]
    sweep = run_sweep(recs, thresholds=[0.60, 0.85, 0.98])
    assert len(sweep) == 3
    assert sweep.loc[sweep["threshold"] == 0.85, "f1_mean"].iloc[0] == 1.0
    assert sweep.loc[sweep["threshold"] == 0.85, "llm_call_reduction_pct_mean"].iloc[0] == 50.0


def test_public_dataset_loaders(tmp_path: Path) -> None:
    log_file = tmp_path / "Linux_sample.log"
    log_file.write_text(
        "Jun 14 15:16:01 combo sshd(pam_unix)[19939]: authentication failure; rhost=198.51.100.77 user=root\n"
        "Jun 14 15:16:05 combo kernel: normal boot message\n",
        encoding="utf-8",
    )
    ev_lh = load_loghub_linux(log_file, max_events=10)
    assert len(ev_lh) == 2
    assert ev_lh[0].is_anomaly is True
    assert ev_lh[1].is_anomaly is False

    csv_file = tmp_path / "cicids_sample.csv"
    csv_file.write_text(
        "Destination Port,Flow Duration,Total Fwd Packets,Total Backward Packets,Flow Bytes/s,Label\n"
        "443,120000,10,8,500.0,BENIGN\n"
        "80,4500000,120,0,9000.0,DoS Hulk\n",
        encoding="utf-8",
    )
    ev_cic = load_cicids2017_csv(csv_file, max_events=10)
    assert len(ev_cic) == 2
    assert ev_cic[0].is_anomaly is False
    assert ev_cic[1].attack_category == "api_dos_latency"
    assert "label=" not in ev_cic[1].raw_log.lower()
    assert ev_lh[0].rule_level == 0
    assert ev_cic[1].rule_level == 0


def test_readme_katex_and_mermaid_integrity() -> None:
    readme = Path("README.md").read_text(encoding="utf-8")
    # Ensure no unescaped braces inside \pi \in {...} KaTeX expressions
    assert r"\pi \in {" not in readme
    assert r"\pi \in \{" in readme
    assert "```mermaid" in readme
    assert readme.count("```mermaid") == 1
    assert START_MARKER in readme and END_MARKER in readme


def test_render_report_safe_noop_and_temp_csv(tmp_path: Path) -> None:
    import json

    readme_copy = tmp_path / "README.md"
    initial = f"# Demo\n\n{START_MARKER}\nPending\n{END_MARKER}\n"
    readme_copy.write_text(initial, encoding="utf-8")

    # Safe no-op when live CSV is absent
    empty_results = tmp_path / "empty_results"
    empty_results.mkdir()
    assert update_readme(readme_copy, empty_results) is False
    assert readme_copy.read_text(encoding="utf-8") == initial

    # Accurate formatting when given a temporary test CSV + metadata
    res_dir = tmp_path / "results"
    res_dir.mkdir()
    (res_dir / "benchmark_summary.csv").write_text(
        "split,system,n_trials,n_events,f1_mean,f1_std,macro_f1_mean,macro_f1_std,fpr_mean,fpr_std,llm_call_reduction_pct_mean,llm_call_reduction_pct_std,mean_latency_ms_mean,mean_latency_ms_std\n"
        "test_standard,static_regex,3,100,0.80,0.01,0.75,0.01,0.12,0.01,100.0,0.0,0.5,0.05\n"
        "test_standard,hybrid_ml_adk,3,100,0.95,0.01,0.93,0.01,0.02,0.005,72.0,1.5,120.0,8.0\n"
        "test_drift,static_regex,3,100,0.40,0.02,0.35,0.02,0.15,0.01,100.0,0.0,0.5,0.05\n"
        "test_drift,hybrid_ml_adk,3,100,0.90,0.01,0.88,0.01,0.03,0.005,40.0,1.2,240.0,10.0\n",
        encoding="utf-8",
    )
    (res_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "os": "Linux-test",
                "vcpu_count": 2,
                "ram_gb": 4.0,
                "python_version": "3.11.9",
                "model_name": "gemini-2.5-flash",
                "ansible_playbook": "ansible-playbook 2.17",
                "trials": 3,
                "base_seed": 42,
                "confidence_threshold": 0.85,
                "mode": "test",
            }
        ),
        encoding="utf-8",
    )
    assert update_readme(readme_copy, res_dir) is True
    updated = readme_copy.read_text(encoding="utf-8")
    assert "0.900 ± 0.010" in updated
    assert "72.0%" in updated
    assert "gemini-2.5-flash" in updated
    assert "Key Empirical Findings" in updated
