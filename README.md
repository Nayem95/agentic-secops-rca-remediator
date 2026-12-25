# Agentic SecOps RCA & Verified Auto-Remediation Benchmark

[![CI](https://github.com/Nayem95/agentic-secops-rca-remediator/actions/workflows/ci.yml/badge.svg)](https://github.com/Nayem95/agentic-secops-rca-remediator/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![Google ADK](https://img.shields.io/badge/Google%20ADK-Gemini%202.5%20Flash-4285F4.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)

**Author:** Md. Julker Nine | **Repository:** [github.com/Nayem95/agentic-secops-rca-remediator](https://github.com/Nayem95/agentic-secops-rca-remediator)

A reproducible, clean-room empirical benchmark comparing **Static Regex SIEM rules**, **Classical/Unsupervised ML baselines**, **Pure LLM Agents (Google ADK / Gemini 2.5 Flash)**, and a **Two-Tier Hybrid ML-Gated Agentic SecOps Pipeline** across alert fatigue, concept-drift resilience, cost-latency efficiency, and policy-verified Ansible remediation.

> **Research Integrity Notice:** This repository strictly prohibits placeholder, projected, or fabricated benchmark figures. Live experimental CSVs, 300 DPI plots, and the compiled 2-page IEEE PDF are generated **only** after running the live multi-trial harness on AWS EC2 with a valid `GOOGLE_API_KEY` (see [`docs/EC2_RUNBOOK.md`](docs/EC2_RUNBOOK.md)). CI runs offline unit tests and a clearly isolated `mock` smoke check.

---

## System Architecture

```mermaid
flowchart LR
    A["Telemetry<br/>(Wazuh / LogHub / CIC-IDS2017)"] --> B["Tier-1 XGBoost Gate<br/>(p(benign) >= tau)"]
    B -- "Yes (Fast Path)" --> C["Local Benign Exit<br/>(Zero LLM Cost)"]
    B -- "No (Attack or Uncertain)" --> D["Escalate to Tier-2 Google ADK<br/>(Gemini 2.5 Flash)"]
    D --> E["RCA + MITRE ATT&CK<br/>+ Ansible YAML"]
    E --> F["Multi-Stage Verifier<br/>(Policy + Grounding + ansible --syntax-check)"]
    F -- "Fail" --> G["1-Shot Self-Correction Retry"]
    G --> D
    F -- "Pass" --> H["Verified Playbook<br/>(hosts: localhost)"]
```

---

## Research Questions

- **RQ1 (Detection & Alert Fatigue):** Compared with static SIEM regex rules and pure ML baselines, how does a Two-Tier Hybrid ML + Google ADK pipeline improve Precision, Recall, F1-Score, and False Positive Rate (FPR) on telemetry containing realistic benign hard negatives?
- **RQ2 (Concept-Drift Resilience):** Under unseen obfuscated and low-and-slow attack mutations (`test_drift.jsonl`), how sharply do static regex and bag-of-words ML degrade compared with the semantic Tier-2 Agentic tier?
- **RQ3 (Remediation Reliability & Cost-Latency Trade-off):** What fraction of agent-generated Ansible playbooks pass **security policy assertions**, **non-trivial actionability & grounding checks** (rejecting `debug`-only no-ops), and **`ansible-playbook --syntax-check`** on first pass vs. after a 1-shot retry? How does sweeping $\tau \in [0.50, 0.99]$ shape the Pareto frontier, and what are the **prevalence-weighted LLM savings** at $\pi \in \{1\%, 5\%, 10\%\}$?

*(Note: `40%` represents the balanced benchmark split for detection evaluation, while `1%`, `5%`, and `10%` represent realistic enterprise SOC attack base rates.)*

---

## Evaluated Systems (4-Way Benchmark)

| System | Mechanism | Primary Trade-off |
|---|---|---|
| **Baseline 1 — Static Regex** | Fixed Wazuh/SIEM keyword rules | Ultra-low latency; alert fatigue on hard negatives & brittle under drift |
| **Baseline 2 — ML Suite** | TF-IDF + structured features with `LogisticRegression`, `RandomForest`, `XGBoost`, and unsupervised `IsolationForest` | Strong in-distribution F1; degrades on unseen obfuscations; no RCA/remediation |
| **Baseline 3 — Pure ADK** | Every raw event sent directly to Gemini 2.5 Flash via Google ADK | Highest semantic drift robustness; prohibitive token cost & latency |
| **Proposed — Two-Tier Hybrid** | Tier-1 XGBoost routes `benign` with $p(\text{benign}) \ge \tau$ locally; suspected or uncertain events escalate to Tier-2 ADK + multi-stage verifier | Combines ML throughput savings with semantic RCA, MITRE mapping, and verified playbooks |

---

## Repository Layout

```text
agentic-secops-rca-remediator/
├── .github/workflows/ci.yml        # Offline lint, dataset audit, pytest + ansible-core CI
├── agents/
│   ├── baseline_regex.py           # Baseline 1: Static SIEM regex rules
│   ├── baseline_ml.py              # Baseline 2: LogReg, RF, XGBoost, IsolationForest
│   ├── tools.py                    # Multi-stage YAML + policy + actionability + grounding + ansible verifier
│   ├── secops_agent.py             # Tier-2 Google ADK agent + 1-shot self-correction loop
│   └── hybrid_pipeline.py          # Explicit Tier-1 -> confidence gate -> Tier-2 router
├── data/
│   ├── schema.py                   # Pydantic schemas & RFC 5737 clean-room IP checks
│   ├── generate_logs.py            # Synthetic Wazuh FinTech generator + leakage validator
│   └── loaders/public_loaders.py   # LogHub Linux & CIC-IDS2017 CSV adapters
├── evaluation/
│   ├── metrics.py                  # Classification, Macro-F1, MITRE, ECE, bootstrap CI, McNemar
│   ├── run_benchmark.py            # 3-trial runner (live / offline / public / isolated mock)
│   ├── threshold_sweep.py          # Zero-API-cost Pareto sweep over tau in [0.50, 0.99]
│   ├── render_report.py            # Updates README results block strictly from live CSV/JSON outputs
│   └── plot_results.py             # 300 DPI Matplotlib charts
├── tests/test_pipeline.py          # Offline unit & integration tests
├── docs/
│   ├── technical_note.tex          # 2-page IEEE-style technical note draft
│   └── EC2_RUNBOOK.md              # Step-by-step AWS EC2 live execution guide
├── Dockerfile
├── Makefile
├── pyproject.toml
└── requirements.txt
```

---

## Quickstart

### 1. Local Offline Setup & Verification

```bash
git clone https://github.com/Nayem95/agentic-secops-rca-remediator.git
cd agentic-secops-rca-remediator
make setup
source .venv/bin/activate
make data
make baseline     # Runs real Static Regex + 4 ML models (no API key required)
make test         # Runs pytest suite offline
```

### 2. Live 3-Trial Benchmark (AWS EC2 Recommended)

```bash
cp .env.example .env
# Add your GOOGLE_API_KEY in .env (never commit .env)
make benchmark    # Generates live CSVs, per-event predictions, McNemar p-values, metadata
make sweep        # Computes Pareto frontier across tau in [0.50, 0.99]
make plot         # Generates 300 DPI charts in evaluation/results/
make report       # Auto-updates README.md results block from real CSV/JSON outputs
make note         # Compiles docs/technical_note.tex -> docs/technical_note.pdf
```

### 3. Public Dataset Baseline (Optional Cross-Domain Validation)

```bash
make public-baseline   # Evaluates converted LogHub Linux or CIC-IDS2017 sample slices
```

See [`docs/EC2_RUNBOOK.md`](docs/EC2_RUNBOOK.md) for the full AWS EC2 `t3.medium` setup, public dataset commands (LogHub & CIC-IDS2017), and cost-control checklist.

---

## Experimental Results

<!-- RESULTS_START -->
*Status:* **Awaiting live AWS EC2 execution.** No projected or hardcoded numbers are listed here.

### Reproducibility Spec (auto-populated from `evaluation/results/run_metadata.json`)
- **Hardware / OS:** *Pending live run (target: AWS EC2 `t3.medium`, 2 vCPU, 4 GiB RAM, Ubuntu 24.04 LTS)*
- **Python / Model Version:** *Pending live run (target: Python 3.11+, `gemini-2.5-flash`)*
- **Trial Count:** `3 trials, Mean ± Std`
- **Sample Sizes:** `train = 900`, `test_standard = 300`, `test_drift = 180` (+ optional public dataset slice)

After running `make benchmark && make sweep && make plot && make report`, this section is updated automatically from `evaluation/results/benchmark_summary.csv`, `evaluation/results/ablation_summary.csv`, `evaluation/results/prevalence_projection.csv`, `evaluation/results/statistical_tests.json`, and `evaluation/results/run_metadata.json`, along with the four 300 DPI plots:
- `evaluation/results/f1_drift_comparison.png`
- `evaluation/results/latency_cost_tradeoff.png`
- `evaluation/results/pareto_threshold_sweep.png`
- `evaluation/results/calibration_and_ablation.png`
<!-- RESULTS_END -->

---

## v2 Thesis-Hardening Protections

- **Shortcut-Leakage Audit:** `data/generate_logs.py --validate-only` computes rank-based ROC-AUC of `rule_level` on `test_drift` and **fails** if `rule_level` alone exceeds `AUC = 0.80` (preventing trivial tree-split leakage on concept-drift tests).
- **Non-Trivial Remediation Verification:** `agents/tools.py` rejects `debug`-only no-ops and verifies grounded, idempotent stock `ansible.builtin.*` containment modules referencing the offending `src_ip` and attack category.
- **Depth Metrics & Statistics:** Reports Binary F1, **6-class Macro-F1**, **MITRE ATT&CK exact-match accuracy**, **ROC-AUC / PR-AUC / ECE**, **paired exact McNemar p-values**, **1,000-resample paired bootstrap 95% F1 CI**, **feature-group ablation** (`tfidf_only` vs. `structured_only` vs. `combined`), and **SOC prevalence-weighted LLM cost reduction** ($\pi \in \{1\%, 5\%, 10\%, 40\%\}$).

---

## Clean-Room & Safety Design

- **100% NDA-Safe Telemetry:** Synthetic FinTech logs use mock hostnames (`mock-pay-switch-*`, `mock-auth-gw-*`, `mock-vault-node-*`) and RFC 5737 documentation subnets (`192.0.2.0/24`, `198.51.100.0/24`, `203.0.113.0/24`).
- **Zero Split Leakage:** `data/generate_logs.py --validate-only` enforces disjoint hosts, disjoint IPs, and zero attack-template overlap between `train_logs.jsonl` and `test_drift.jsonl`.
- **Constrained Remediation:** `agents/tools.py` rejects playbooks targeting hosts other than `localhost`/`127.0.0.1`, blocks destructive shell/wildcard patterns, and runs `ansible-playbook --syntax-check` (plus `ansible-lint` when installed).

---

## Limitations & Future Work (M.Sc. Research Directions)

1. **Single-Event Context:** Current triage classifies individual telemetry records; multi-hop lateral movement requires graph/temporal correlation across hosts.
2. **Static Dry-Run Verification:** `ansible-playbook --syntax-check` and policy rules catch structural and safety bugs, not runtime idempotency side effects—future work will execute playbooks inside ephemeral Docker/microVM sandboxes.
3. **Kernel-Level Visibility:** Extending telemetry ingestion to eBPF syscall traces (e.g., Tetragon/bpftrace) would harden detection against userspace log evasion.

---

## License

MIT License — © 2026 Md. Julker Nine.
