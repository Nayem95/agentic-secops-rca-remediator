# AWS EC2 Live Benchmark Runbook

Use this checklist to execute the live 3-trial benchmark on AWS EC2 `t3.medium`, keep total cloud cost under \$2, and populate publication-grade artifacts in Git.

## 1. Launch Instance & Harden Access
- Region: `us-east-1` or `ap-southeast-1`
- Instance Type: `t3.medium` (2 vCPU, 4 GiB RAM, 30 GB `gp3`)
- OS: **Ubuntu 24.04 LTS**
- Security Group: Allow **SSH (22) from My IP only** (no `0.0.0.0/0`).
- Billing: Set a **\$5.00 AWS Budget Alert** before starting.

## 2. Bootstrap Toolchain
```bash
sudo apt-get update && sudo apt-get install -y \
  git make python3-pip python3-venv ansible-core docker.io \
  texlive-latex-base texlive-latex-recommended texlive-publishers texlive-latex-extra

git clone https://github.com/Nayem95/agentic-secops-rca-remediator.git
cd agentic-secops-rca-remediator
make setup
source .venv/bin/activate
```

## 3. Configure Secrets (Never Commit)
```bash
cp .env.example .env
nano .env   # Paste GOOGLE_API_KEY and verify GEMINI_MODEL=gemini-2.5-flash
```

## 4. Generate Clean-Room Data (+ Optional Public Corpora)
```bash
make data
make validate-data
```
*(Optional)* Download `Linux_2k.log` from LogHub and/or a CIC-IDS2017 CSV into `data/raw/` (see `data/raw/README.md`) and convert them:
```bash
python -m data.loaders.public_loaders --dataset loghub --input data/raw/loghub/Linux_2k.log --output data/external_loghub_linux.jsonl --max-events 300
python -m data.loaders.public_loaders --dataset cicids2017 --input data/raw/cicids2017/Wednesday-workingHours.pcap_ISCX.csv --output data/external_cicids2017.jsonl --max-events 300
```

## 5. Run Live 3-Trial Benchmark, Sweep & Plots
> **API Quota Note:** Full 3-trial evaluation (`300 std + 180 drift = 480 events × 3 trials = 1,440 LLM calls`) finishes in ~5–10 min on paid Gemini Flash Tier-1 (< \$0.30 estimated). If using the free tier (lower RPM), pass `--max-events 120` or increase `LLM_MIN_INTERVAL_SEC=4.2` in `.env`.

```bash
make test
make benchmark   # Full 3-trial live run (Regex, 4 ML models, Pure ADK, Hybrid)
make sweep       # Instant, zero extra API cost
make plot        # Generates 300 DPI PNGs under evaluation/results/
```

To also evaluate a converted public corpus:
```bash
python evaluation/run_benchmark.py --mode live --trials 3 --external-jsonl data/external_loghub_linux.jsonl
```

## 6. Finalize Paper, README & Push Results
1. Record the exact values from:
   - `evaluation/results/benchmark_summary.csv`
   - `evaluation/results/ablation_summary.csv`
   - `evaluation/results/prevalence_projection.csv`
   - `evaluation/results/statistical_tests.json`
   - `evaluation/results/run_metadata.json`
2. Replace the placeholder status lines in `README.md` and `docs/technical_note.tex`.
   *(Tip: pass `--resample-per-trial` to `run_benchmark.py` if you also want variance across fresh synthetic dataset seeds.)*
3. Compile the 2-page IEEE PDF:
   ```bash
   make note
   ```
4. Verify Git hygiene (`git status` must NOT show `.env` or keys), commit results/charts/PDF, and push.
5. **STOP the EC2 instance** in the AWS console immediately after pushing.
