#!/usr/bin/env bash
# Run the same credential-free regression checks locally and on pull requests.
set -euo pipefail
cd "$(dirname "$0")/.."

# Keep developer endpoints, credentials and saved runs out of test processes.
for name in "${!SPOOL_@}"; do
    case "$name" in
        SPOOL_CHROMIUM) ;;
        *) unset "$name" ;;
    esac
done
unset VLLM_BASE_URL VLLM_API_KEY OPENROUTER_API_KEY HF_TOKEN
export SPOOL_BIN="$PWD/target/debug/spool"
export COVERAGE_FILE="$PWD/target/tests.coverage"

# The lightweight unittest command allows MCP to be absent. CI requires it.
python -c 'import coverage, mcp, playwright'
cargo fmt --check
cargo build --locked --target-dir target
cargo test --locked --target-dir target

python -m coverage run --branch --source=spool,scripts -m unittest discover -s tests -v
python -m coverage run --append --branch --source=spool,scripts -m unittest -v tests.browser

python -m examples.incident --offline
python -m examples.compose --offline
python -m examples.compose --offline --recursive
python -m examples.earnings
python -m scripts.pilot_report bench/vast/360s/{rtx-pro-6000,h100,8xh200}.jsonl |
    diff -u bench/vast/360s/confirmed.csv -

python -m coverage report --precision=2 --fail-under=88
python -m coverage report --precision=2 --include='spool/*' --fail-under=90
