# Spool operator guide

Start with the [task guide](tasks.md) to run your own question, tools and evaluator from Python. This guide covers the live Polymarket app and hardware benchmarks.

Spool routes messages and inference requests in Rust. Python runs the agents. [Chat](protocols.md) supports Peer-to-peer, Hierarchical, Debate, Recursive and Committee. The separate dashboard shown below uses one live Polymarket stock contract. Each agent makes a decision, posts to a shared board, sends its observation to two neighbors, reads both channels and makes a second decision. A run ends when every agent finishes.

![White dashboard showing a completed forecast and the live NVIDIA price](dashboard.png)

The blue series updates as the market moves. The purple forecast remains fixed until the next run.

## Start the demo

Use Python 3.12+, a recent stable Rust toolchain and a C compiler. The demo runs on Linux. Run these commands from the project root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cargo build --locked
python scripts/local_model.py
python -m spool
```

The optional CPU setup downloads a pinned llama.cpp server and a quantized Qwen3.5-2B model into `.local/` on Linux x86-64. It checks both downloads against recorded SHA-256 digests. CPU runs can take several minutes. For existing vLLM servers, skip the model download and set the following variables before starting the app.

```sh
export VLLM_BASE_URL=http://127.0.0.1:18400/v1
export SPOOL_MODEL=Qwen/Qwen3.5-2B
export SPOOL_IN_FLIGHT=32
python -m spool
```

Open [Chat](http://127.0.0.1:3000) for Peer-to-peer, Debate, Recursive or Committee. To run Hierarchical too, install the extra local weights with `python scripts/local_model.py --hierarchical` before starting Spool, or [configure three model endpoints](protocols.md#serve-the-models). Chat uses the model IDs in `swarm.yaml`. The dashboard uses `SPOOL_MODEL`, which also supplies the peer model for older YAML files that omit it.

For the original forecast, open [the dashboard](http://127.0.0.1:3000/dashboard), choose **Change market**, select a stock question and click **Run swarm**. Select an agent for its private inbox and estimates. In **Messages → Board**, select the author’s **Agent ID** to inspect the agent that posted that observation. **Market data** shows the original quote and the observations behind the forecasts. **Run history** reopens saved runs. This private, single-user server has no built-in authentication. The interface permits one active forecast at a time.

### What the numbers mean

* Blue shows Polymarket YES prices. The live number is the midpoint between the best YES bid and ask, refreshed every ten seconds. It can differ from the last trade or the price displayed on Polymarket. An unavailable or stale two-sided quote blocks a new run.
* Purple shows the selected run's mean final YES probability as a horizontal reference. The difference compares that fixed estimate with the current quote in percentage points. The mean does not establish accuracy. Agents share a model and correlated inputs, and their explanations can be wrong.
* The demo uses the market's own contract data, with no separate stock exchange feed. It cannot submit orders, browse the web or access wallets. Input comes from the Gamma Stocks catalog, the CLOB YES book and the Data API v2 price history. The picker filters the 100 most active stock-tagged events to supported companies, binary Yes/No questions, and two-sided contracts with a midpoint between 4% and 96% and a spread up to 20 points.

### Tool boundary

`spool/harness.py` binds each agent to one ID and exposes a small allowlist. The host schedules calls in Python. Models return schema-constrained estimates and explanations. They do not execute code. The base `Harness` owns these operations.

```python
await agent.call("send_message", board="research", message="My estimate is 55%")
await agent.call("send_message", recipient_ids=["depth", "momentum"], message="Check the spread")
await agent.call("read_inbox", after_id=0)
await agent.call("read_message_boards", board="research", after_id=0)
```

`PolymarketHarness` adds three read-only tools bound to the host-selected market.

```python
await agent.call("get_market_price")
await agent.call("get_order_book")
await agent.call("get_price_history", hours=24)
```

The Rust process receives messages through a private JSON-lines pipe, enforces the budgets in `swarm.yaml`, records a message once before delivery and keeps the most recent bounded window on reads. The log is in `runs/<id>.jsonl` and the run record is in `runs/<id>.json`. Reads are non-destructive with an exclusive cursor. A stable per-agent assignment pins both decisions to one replica. Separate semaphores cap outstanding calls per replica. Supply comma-separated vLLM URLs for multiple replicas, with an optional `VLLM_API_KEY` in the server environment.

The six configured roles are momentum, reversal, volatility, liquidity, depth and horizon. The dashboard is for a small run. For thousands of agents use the headless benchmark below.

## Find the largest active swarm

The default deadline is 360 seconds for a full cycle. Success requires two valid model decisions per agent, a broadcast, a private send to two peers, an inbox read containing two messages and a nonempty board read. Every agent must finish. Training, model loading and market discovery are outside the timer. Agent creation, Rust startup, replaying the data through the tools, gateway queuing, model calls, delivery and message logging are inside it.

At 30,000 agents, two calls each require an average of 166.7 completed calls/s before retries, plus 60,000 sends and 60,000 reads per cycle.

### Measured six-minute capacity

Each number counts the agents in one swarm on the listed GPU host and model. Each swarm completed three consecutive cycles. These are demonstrated lower bounds on the recorded market workload. The [benchmark report](../bench/vast/README.md) includes timings, concurrency settings, costs and links to every trial.

| Host | Qwen3-0.6B | Qwen3.5-2B | Qwen3.5-9B |
|---|---:|---:|---:|
| RTX PRO 6000 WS | 38,003 agents | 13,227 agents | 4,008 agents |
| H100 SXM | 19,496 agents | 12,144 agents | 5,975 agents |
| 8 × H200 | 109,925 agents | 57,039 agents | 50,167 agents |

### Run the GPU matrix

On each GPU host, install a compatible vLLM build supporting the Qwen models and structured JSON output. Use the same vLLM version on all three machines. The runner checks the selected hardware with `nvidia-smi`. It starts one vLLM process per GPU on loopback ports starting at 18400, runs one model size at a time, and stops its own processes afterward. It can download model weights on the first run. Use idle hardware and free ports.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt vllm==0.22.1
cargo build --release --locked
```

Use the matching command on each host.

| GPU host | Command |
| --- | --- |
| 1 × NVIDIA RTX PRO 6000 Blackwell | `CUDA_VISIBLE_DEVICES=0 python -m scripts.gpu_matrix rtx-pro-6000` |
| 1 × NVIDIA H100 | `CUDA_VISIBLE_DEVICES=0 python -m scripts.gpu_matrix h100` |
| 8 × NVIDIA H200 | `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m scripts.gpu_matrix 8xh200` |

The three checkpoints are `Qwen/Qwen3-0.6B`, `Qwen/Qwen3.5-2B` and `Qwen/Qwen3.5-9B`. The 0.6B model belongs to the earlier Qwen3 family. Each replica uses BF16, a 2,048-token context, up to 96 output tokens, prefix caching and thinking disabled. On 8× H200 this tests eight independent replicas. Both calls for a given agent go to the same replica.

The runner tries 32, 64 and 128 in-flight requests per replica. It warms up, starts at 500 agents, doubles until it misses the deadline or reaches 30,000, then narrows the range to 50 agents. It tests smaller counts if 500 fails. Every passing candidate must meet the deadline three times. An invalid model response is retried once. Persistent inference errors invalidate the run, so a server fault cannot silently count as a hardware limit.

Use a smaller sweep to check configuration first, or raise the upper bound after hitting the ceiling.

```sh
python -m scripts.gpu_matrix h100 --models 2B --slots 32 --start 24 --maximum 24 --repeats 1
python -m scripts.gpu_matrix 8xh200 --maximum 100000 --step 100 --repeats 3
```

If vLLM is already running, provide one distinct URL per GPU. The direct client checks the served model names. The hardware label is supplied by the caller in this mode.

```sh
python -m spool.benchmark capacity --hardware h100 --model 2B \
  --endpoints http://127.0.0.1:18400/v1 --slots 32 64 128
```

Read `bench-results/<host-and-time>/capacity.csv` for each model's largest passing population and winning concurrency. A true `ceiling_reached` flag means the population is a lower bound. The runner records GPU names and memory, vLLM version, per-trial call rates, p95 call latency including gateway queuing, token counts where reported, failures and tool counts. The search assumes the time to finish generally increases with population. Repeat around the boundary when measurements are noisy.

### Shorter GPU benchmark

For a quick estimate on rented GPUs, build Spool in release mode and install vLLM 0.22.1. Start one command on each host with exactly the target GPUs visible. The runner accepts device indices or full UUIDs and passes numeric indices to vLLM.

```sh
python -m scripts.gpu_pilot rtx-pro-6000
python -m scripts.gpu_pilot h100
python -m scripts.gpu_pilot 8xh200
```

The pilot uses vLLM regex-constrained generation. The model produces a probability from 0 to 100 and a reason up to 64 ASCII characters long. This bounds the full JSON response to 95 bytes within the 96-token limit. The live demo and default matrix retain their original JSON schema.

The pilot warms up with eight agents per GPU. It times 512 agents per GPU at each of 32, 64, 128 and 256 in-flight requests per replica. Each probe runs the complete protocol. The fastest passing setting supplies an initial population for a 324-second target. Before the first confirmation, the pilot can raise the count twice if a trial takes less than 288 seconds. A timeout reduces the count by at least 17% and restarts the three-run check. It stops at 30,000 agents by default. Each confirmed count needs three consecutive passing trials at the same population and concurrency. The reported count is a demonstrated lower bound. A larger population or different concurrency may also pass.

The `bench-results/<host-and-time>/pilot.jsonl` file contains the hardware, probe timings, confirmation attempts and results. For a narrower search around a specific count, use the matrix runner with `--bounded`, `--start`, `--slots` and `--step`. The `--bounded` flag selects the same output format as the pilot. Both runners support `--models 2B` to test one checkpoint.

To reproduce the six-minute run on another machine, replace `8xh200` below with its hardware profile. This sweep uses a larger search ceiling than the default. For 512 slots across eight GPUs the host must allow at least 4,224 file descriptors. The runner raises its own soft limit when the hard limit permits it.

```sh
python -m scripts.gpu_pilot 8xh200 --deadline 360 --maximum 250000 --slots 128 256 512 --repeats 3
python -m scripts.pilot_report bench-results/*/pilot.jsonl > bench-results/confirmed.csv
```

For Qwen3.5 the GPU runner sets `--gdn-prefill-backend triton`. FlashInfer has a [reported hang on Hopper](https://github.com/flashinfer-ai/flashinfer/issues/3986) with high concurrency and structured output. The runner also keeps vLLM idle HTTP connections alive for 120 seconds across the message exchange. That connection setting is independent of the 360-second cycle deadline.

The report verifies the repeated completion counts, tool activity, model calls, and timings before emitting one CSV row per confirmed population.

### Reproducibility and control runs

The benchmark replays the same captured NVIDIA contract from `bench/market.json` on every machine. No live HTTP calls to Polymarket occur during timing. The snapshot is historical and never shown as a live quote. Each larger run cycles through the six roles with distinct agent IDs and a shared board, bounded to the eight latest messages. The Python host uses a bounded set of active coroutines and keeps state for the entire population. This measures a complete swarm cycle on one host, including possible host-side bottlenecks.

```sh
# Capture once and distribute the same file to each host with --snapshot.
python -m spool.benchmark capture bench/new-market.json
# Control with fixed payloads and no model. This measures communication capacity only.
python -m spool.benchmark messages --start 30000 --maximum 30000 --repeats 3
# Verify 1,000 concurrent harness reads against one live contract.
python -m scripts.check_fan_in
```

The live harness coalesces concurrent reads per market. A YES book serves both the price and depth tools for four seconds. Historical prices are cached per time range for 60 seconds. The shared Python provider caps concurrent upstream calls at eight and applies conservative 10-second windows per process. If deploying multiple workers behind one IP, share one data provider or coordinate quotas across them. See [Polymarket's published rate limits](https://docs.polymarket.com/api-reference/rate-limits).

### Tests

```sh
cargo test --locked
cargo build --locked
python -m unittest discover -s tests -v
```

The tests cover private delivery and broadcast isolation, policy failures, price freshness, request coalescing, capacity search and replica assignment with two local test endpoints. The interface uses [Geist](../web/geist-LICENSE.txt) and the [NVIDIA mark from Simple Icons](https://simpleicons.org/). Spool is independent of Polymarket and NVIDIA.

### Local validation

[Local measurements](../bench/local-results.json) come from a shared CPU environment with a four-CPU quota. In the messaging control 30,000 agents completed all three trials in 12.14, 9.76 and 6.82 seconds. Each trial included 60,000 sends and 60,000 reads, with fixed decision payloads.

The separate Qwen3.5-2B Q4 demo on llama.cpp took 213.02 seconds for six agents on a live NVIDIA contract. A three-agent replay took 69.09 seconds. Those are single runs with different inputs and runtime load. Neither is a measured maximum. The automated matrix test uses local stand-ins to verify interfaces. The [Vast.ai hardware results](../bench/vast/README.md) come from separate runs on rented GPUs.
