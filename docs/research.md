# Peer-to-peer research

Follow the [demo setup](guide.md#start-the-demo) and open [Chat](http://127.0.0.1:3000). Select **Peer-to-peer** and start with 16 agents. See [Hierarchical](protocols.md) to send a question directly to the orchestrator. The local model runs on the CPU and can be slow. For larger groups, set `VLLM_BASE_URL` to a running vLLM server or a comma-separated list of replicas. The chat uses the configured model and never provisions hardware.

1. Click the market name to select a contract or enter an HTTPS Polymarket link for a currently active binary stock market. For events with multiple thresholds, copy the link to the exact contract. Its settlement terms define YES. The NVIDIA example asks about **Data Center revenue strictly above $125B for Q4 FY2027**.
2. Add relevant facts or excerpts if needed. Only the Polymarket contract is fetched. Additional links remain text. The swarm can use a single timestamped snapshot of YES quotes, order book depth and price history. Spool shares that snapshot across agents to avoid a request per agent to Polymarket.
3. Pick a multiple of eight between 16 and 10,000. Type the question and press Enter. The chart appears after all final answers pass validation. Search for an agent ID across both message types to see how the forecast changed.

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
