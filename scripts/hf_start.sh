#!/usr/bin/env bash
# Runs only inside the disposable Hugging Face Jobs container.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DOWNLOAD_TIMEOUT=180
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_LOGGING_LEVEL=WARNING VLLM_NO_USAGE_STATS=1
export SPOOL_IN_FLIGHT=32
if ! command -v gcc >/dev/null || ! command -v g++ >/dev/null; then
    apt-get -qq update -o Acquire::Retries=3
    apt-get -qq install -y --no-install-recommends build-essential
fi
if ! command -v cargo >/dev/null; then
    curl -fsSL --retry 3 --proto '=https' --tlsv1.2 https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.92.0
    . "$HOME/.cargo/env"
fi
cargo build --locked --release --quiet -j 8
export SPOOL_BIN="$PWD/target/release/spool"
python3 -c 'import httpx,yaml,aiohttp' || python3 -m pip install -q -r requirements.txt
python3 -m scripts.hf_worker
