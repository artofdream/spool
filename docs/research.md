# Peer-to-peer research

Follow the [demo setup](guide.md#start-the-demo) and open [Chat](http://127.0.0.1:3000). Select **Peer-to-peer** and start with 16 agents. See [Hierarchical](protocols.md) to send a question directly to the orchestrator. The local model runs on the CPU and can be slow. For larger groups, set `VLLM_BASE_URL` to a running vLLM server or a comma-separated list of replicas. The chat uses the configured model and never provisions hardware.

1. Click the market name to select a contract or enter an HTTPS Polymarket link for a currently active binary stock market. For events with multiple thresholds, copy the link to the exact contract. Its settlement terms define YES. The NVIDIA example asks about **Data Center revenue strictly above $125B for Q4 FY2027**.
2. Add relevant facts or excerpts if needed. Only the Polymarket contract is fetched. Additional links remain text. The swarm can use a single timestamped snapshot of YES quotes, order book depth and price history. Spool shares that snapshot across agents to avoid a request per agent to Polymarket.
3. Pick a multiple of eight starting at 16. Type the question and press Enter. The chart appears after all final answers pass validation. Search for an agent ID across both message types to see how the forecast changed.

Peer-to-peer runs have no default ceiling. Memory, model calls and log size grow with the population. On a shared server you can [set a host limit](protocols.md#peer-to-peer) in YAML.

## What agents do

This walkthrough uses the default Peer-to-peer settings. For board-only or private exchanges, see [Configure communication](protocols.md#configure-communication). The standalone research CLI below keeps the original two-way exchange.

The [research harness](../spool/research.py) extends `PolymarketHarness`. Python schedules the stages, binds agent identities and calls the tools. The model chooses a tool, generates forecasts, selects a peer post and writes the two sides of each private exchange. This bounded protocol makes the amount of work predictable.

| Stage | Action |
| --- | --- |
| Assignment | One user post on `requests` carries the question, contract link and notes. Each agent reads it with `read_message_boards` and calls `list_friends`. |
| Research | The model chooses `get_market_price`, `get_order_book` or `get_price_history`. Every agent also sees the timestamped top quote and resolution rules. |
| Exchange | Each agent uses `send_message` to post to an eight-person research board and send a copy to a contact on another board. |
| Follow-up | Each agent reads seven peer posts and one cross-board message, chooses a board author and asks a private question. Authors use `read_inbox` and respond to each question. |
| Decision | After reading the reply, each agent posts a `final_answer` to `answers`. The payload contains an integer YES percentage `p` and a short reason `text`. |

For example, the harness publishes a validated model response with this call.

```python
import json

await agent.call(
    "send_message",
    board="answers",
    message_type="final_answer",
    message=json.dumps({"p": 49, "text": "The shared quote is close to even."}),
)
```

[Board](../spool/board.py) reads the Rust log. Missing, malformed, duplicate, unknown or misrouted votes prevent a completed result. The chart groups votes in five-point bins, with 100% in the last bin. Exact counts for each integer percentage are in `stats.histogram` in `metadata.json`. The mean probability and the fraction above 50% answer different questions. Repeated claims can reflect one shared source or the same model error. Check the evidence before relying on a reason.

## Replay the 109,000-peer experiment

The [large-run YAML](../examples/nvda-109k.yaml) selects Qwen3-0.6B with both boards and private messages enabled. The [recorded NVIDIA order book](../bench/nvda-109k.json) fixes the YES midpoint at 50% for every agent. All market tools read that snapshot locally. The model still generates new answers.

After [Getting Started](../README.md#getting-started), set `VLLM_BASE_URL` to a running Qwen3-0.6B server's `/v1` endpoint. Run `python -m examples.nvda --agents 16` for a small check. If you already have eight replicas, set `VLLM_BASE_URL` to their comma-separated endpoints and run the [same example](../examples/nvda.py) at full scale.

```sh
SPOOL_IN_FLIGHT=512 python -m examples.nvda --agents 109000 --output runs/nvda-109k
```

To call the API directly, save this 16-agent example as `replay.py` in the repo root and run `python replay.py`.

```python
import asyncio

from spool import PolymarketTask, Swarm

task = PolymarketTask("bench/nvda-109k.json")
swarm = Swarm(config="examples/nvda-109k.yaml", agents=16)
result = asyncio.run(swarm.run(task, output="runs/nvda-small"))
print(len(result.answers), "votes")
print(result.answer, "% YES")
print(result.details["usage"])
```

**Full run on eight H200s.** The YAML population requires 545,000 model calls before retries. Run the following commands inside a dedicated Linux Vast instance with vLLM 0.22.1, the Python requirements and eight visible H200s. Use a fresh output directory for each run.

```sh
cargo build --release --locked
export SPOOL_BIN="$PWD/target/release/spool"
python -m examples.nvda --vast-h200s 8 --agents 109000 --output runs/nvda-109k
```

The compute connector starts eight loopback servers on ports 18400–18407 and stops them when the run exits. You manage the rental separately. **Destroy the instance when you finish** to stop rental charges. The equivalent Python call below also checks the saved answers. Use the experiment YAML to keep the original role prompt.

```python
import asyncio
from pathlib import Path

from spool import PeerToPeer, PolymarketHarness, PolymarketTask, Swarm, Vast
from spool.runner import completed

output = Path("runs/nvda-109k-python")
task = PolymarketTask("bench/nvda-109k.json")
swarm = Swarm(
    agents=109_000,
    model="Qwen/Qwen3-0.6B",
    protocol=PeerToPeer(),
    harness=PolymarketHarness,
    compute=Vast(gpu="H200", count=8, slots=512),
    config="examples/nvda-109k.yaml",
    seed=102729,
)
result = asyncio.run(swarm.run(task, output=output))

details, board = completed(output)
assert details == result.details and board.answers == result.answers
assert len(result.answers) == 109_000
assert result.board.search(message_type="final_answer")["total"] == 109_000
print(result.answer, "% YES", details["usage"])
```

The eight replicas share the work. The 512 in-flight slots apply to each replica. The replay checks the saved votes without further inference. Keep the run directory private because it includes the agents' direct messages.

### Verification results

On December 31, 2026 we ran the public `Swarm.run` API with `PolymarketTask` on eight H200s. We reused the December 29 snapshot from the [launch experiment](../media/README.md). Inference ran on vLLM 0.22.1 with BF16 weights at model revision `c1899de289a04d12100db370d81485cdf75e47ca`. See the [measurements, input hashes and per-GPU counters](../bench/nvda-109k-results.json).

| Check | Observed |
| --- | ---: |
| Final votes matching replay, by agent ID | 109,000 / 109,000 |
| Successful calls recorded by both Spool and vLLM | 545,000 |
| Research groups of eight | 13,625 |
| Private messages including cross-group relays | 327,000 |
| Questions matched to replies | 109,000 / 109,000 |
| Board posts including the user request | 218,001 |

We checked tool choices in the agent records and matched each research post, cross-group relay, recipient, reply and final answer to the Rust message log. The mean YES estimate rose from 85.99% to 87.92%. Of the 33,058 agents that revised their estimate, two crossed the 50% line. The contract was unresolved, so forecast accuracy remains unknown.

The research stages and answer-board validation took 477.408 seconds ($4.19). Including task setup, serialization and verification inside the API took 482.705 seconds ($4.24). At $31.61 per host-hour, the rental through confirmed deletion cost an estimated $7.81 including startup, the additional audit and collection. These are prorated estimates excluding network transfers.

### Comparing the two Python configurations

We ran the same question again using `PeerToPeer()`, `PolymarketHarness`, an explicit model and the `Vast` connector above. The snapshot, YAML, seed, vLLM version, weights, replica count and 512 slots per replica were unchanged. Both runs passed every count and replay check in the table above.

| Measurement | Existing servers via `base_url` | Servers managed by `Vast` |
| --- | ---: | ---: |
| Research and board validation | 477.408 s | 482.484 s |
| API with warm replicas, including result verification | 482.705 s | 486.372 s |
| Prorated warm API cost | $4.24 | $4.27 |
| Final mean YES | 87.92% | 87.92% |

We timed model startup and shutdown separately so both columns measure the same work. The second API run took 561.178 seconds including those steps and collection of replica counters. The rental through confirmed deletion cost an estimated $5.58 before transfers. With one observation per configuration, the 0.76% difference in warm API time cannot establish a throughput change.

After timing, we changed the Python host to share one immutable contact list per peer. We checked all 109,000 contact lists against the recorded recipients and replayed the direct deliveries separately.

## Reproduce a run with a solo review

Start compatible vLLM replicas with regex structured outputs and a context window of at least 4,096 tokens for the example. Use one URL for each replica. Adjust slots for your hardware. Build the current Rust binary before running either the chat or the experiment.

```sh
cargo build --release --locked
export SPOOL_BIN="$PWD/target/release/spool"
export VLLM_BASE_URL=http://127.0.0.1:18400/v1
python -m spool.research --count 16 --slots 8 --out runs/nvidia-pilot
```

The CLI defaults to live NVIDIA data. Use `--link` for a different contract or `--snapshot runs/nvidia-pilot/snapshot.json` to use an earlier capture. Each run needs a new output directory. Use `--question` and `--notes` for a custom request. The following larger example assumes four vLLM endpoints with sufficient capacity.

```sh
export VLLM_BASE_URL=http://127.0.0.1:18400/v1,http://127.0.0.1:18401/v1,http://127.0.0.1:18402/v1,http://127.0.0.1:18403/v1
python -m spool.research --count 10000 --slots 320 --seed 102729 --out runs/nvidia-study
```

The CLI adds a separate review with each agent’s own initial estimate, the same review seed and no peer posts or replies. That review is never delivered to the agent making the final post. Its output is stored under `solo` in `agents.jsonl`. The chat omits this comparison. A complete 10,000-agent experiment with the control takes 60,000 model calls before retries, using shared inference replicas. It records 50,001 messages including the request. A 10,000-agent chat uses 50,000 model calls before retries.

Chat sessions live under `runs/research/<id>/`. History lists up to 30 completed chats. The server validates the answer log before showing a saved result. The run directory includes prompts, agent records, public messages and private exchanges. Keep it private. There is no built-in authentication. Bind to loopback or restrict access through an authenticated service.

## Optional OpenRouter summary

Set `OPENROUTER_API_KEY` through your server’s secret manager and `SPOOL_RENDER_MODEL` to an OpenRouter model ID that supports tool calling. Restart Spool. The **Summarize with OpenRouter** button sends the contract question and computed distribution to that service when clicked. The model may call `board_stats` and `search_board` to inspect public research and final posts. Those posts can repeat supplied notes. Direct messages and the raw request are excluded from the tools.

The summary can incur provider charges. It cannot modify the board or the distribution. Without either setting, local statistics and board search still work.
