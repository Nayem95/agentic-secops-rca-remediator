# Minimal, clean-room, reproducible container for the Hybrid SecOps Benchmark.
# Runs dataset generation, baseline ML evaluation, Ansible syntax checks, and pytest.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ANSIBLE_LOCALHOST_WARNING=False \
    ANSIBLE_INVENTORY_UNPARSED_WARNING=False

WORKDIR /app

# Install minimal system dependencies for ansible-core and plotting
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
        git \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY . .

# Generate clean-room synthetic datasets inside the image (no secrets required)
RUN python data/generate_logs.py --seed 42

# Default command runs the offline verification test suite
CMD ["pytest", "-v"]
