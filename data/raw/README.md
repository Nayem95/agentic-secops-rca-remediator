# External Public Datasets (Optional Cross-Domain Validation)

To avoid redistributing large third-party archives in Git, raw academic datasets are
git-ignored. Download them locally (or on AWS EC2) and convert with `data/loaders/public_loaders.py`:

## 1. LogHub (Linux / OpenStack)
- Official repository: https://github.com/logpai/loghub
- Save `Linux_2k.log` (or full `Linux.log`) under `data/raw/loghub/`.
- Convert:
  ```bash
  python -m data.loaders.public_loaders \
    --dataset loghub \
    --input data/raw/loghub/Linux_2k.log \
    --output data/external_loghub_linux.jsonl \
    --max-events 500
  ```

## 2. CIC-IDS2017 (UNB Canadian Institute for Cybersecurity)
- Official dataset page: https://www.unb.ca/cic/datasets/ids-2017.html
- Save any day CSV (e.g., `Wednesday-workingHours.pcap_ISCX.csv`) under `data/raw/cicids2017/`.
- Convert:
  ```bash
  python -m data.loaders.public_loaders \
    --dataset cicids2017 \
    --input data/raw/cicids2017/Wednesday-workingHours.pcap_ISCX.csv \
    --output data/external_cicids2017.jsonl \
    --max-events 500
  ```
