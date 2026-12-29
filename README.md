<h1 align="center">Messaging for AI agent swarms<br>in Rust and Python</h1>

<p align="center">
  <img src="docs/spool.svg" width="253" alt="Spool">
</p>
<p align="center">
  <a href="https://github.com/matt-quant-heads-io/spool/raw/refs/heads/main/media/spool.mp4"><img src="docs/badges/film.svg" height="28" alt="Watch the 20-second film"></a>
  <a href="docs/guide.md"><img src="docs/badges/guide.svg" height="28" alt="Setup guide"></a>
  <a href="bench/vast/README.md"><img src="docs/badges/results.svg" height="28" alt="GPU benchmark results"></a>
  <a href="CONTRIBUTING.md"><img src="docs/badges/prs.svg" height="28" alt="Pull requests welcome"></a>
  <a href="LICENSE"><img src="docs/badges/license.svg" height="28" alt="MIT license"></a>
</p>

**Spool** gives agents private inboxes, shared message boards and a gateway to vLLM. Python runs the agents and their tools. One Rust process checks recipients, enforces send budgets, records deliveries and limits in-flight inference requests.

On a single 8 × H200 host, **50,167 Qwen3.5-9B agents** and **109,925 Qwen3-0.6B agents** each finished a full cycle in separate runs. Every agent made a forecast, exchanged messages with peers and reassessed its forecast. [See the measured timings](#how-many-agents-finished).

## File structure

```text
spool/
├── src/                   Rust router and inference gateway
│   ├── main.rs            JSON-lines transport, replica assignment and backpressure
│   └── protocol.rs        Inboxes, boards, delivery checks and append-only log
├── spool/                 Python host
│   ├── harness.py         Harness, PolymarketHarness, @tool and swarm()
│   ├── bridge.py          Shared MCP server for local clients
│   ├── data.py            Read-only market data and offline replay
│   ├── chat.py            Research chat and live progress
│   ├── research.py        Tool selection, peer questions and final answers
│   ├── board.py           Validated distributions and post search
│   ├── renderer.py        Optional OpenRouter reader
│   ├── forecast.py        Two rounds of forecasting with a message exchange
│   ├── benchmark.py       Workload runner and population search
│   └── __main__.py        Dashboard server
├── examples/              NVIDIA earnings harness and recorded market
├── web/                   Dashboard, price chart and agent network
├── bench/                 Market fixture, measured GPU trials and comparison chart
├── scripts/               Model setup, MCP launcher and benchmark utilities
├── media/                 Launch film and reproducible 3D renderer
├── docs/                  Setup, integrations and measurement guide
├── tests/                 Python, transport and end-to-end tests
└── swarm.yaml             Demo agents, boards and messaging limits
```

## Run your first swarm

Use Linux, Python 3.12+, stable Rust with the 2024 edition and a C compiler. This example needs **no GPU, model download or API key**.

```sh
git clone https://github.com/matt-quant-heads-io/spool.git
cd spool
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cargo build --locked
python -m examples.earnings
```

Four scripted agents discuss a [real NVIDIA earnings market](https://polymarket.com/event/will-nvidia-nvda-q4-data-center-revenue-be-above/will-nvidia-nvda-q4-data-center-revenue-be-above-125b) using a recorded YES order book. The threshold is strict. Exactly $125 billion of Data Center revenue would resolve **No**.

```text
atlas-041 → #research  Only NVIDIA’s Data Center segment counts.
delta-083 → #pricing  YES midpoint 51¢. Bid 49¢, ask 53¢. Spread 4¢.
nova-317 → #research  The threshold is $125B for Q4 FY2027.
iris-208 → nova-317  If NVIDIA reports exactly $125B, is that YES?
nova-317 → iris-208  No. Data Center revenue must exceed $125B.
```

**For live forecasting**, run `python scripts/local_model.py` on Linux x86-64 to download llama.cpp and quantized Qwen3.5-2B. Start `python -m spool`, open [localhost:3000](http://127.0.0.1:3000) and choose **Run swarm**. The [setup guide](docs/guide.md) also covers existing vLLM servers. The demo reads Polymarket data only. It cannot browse the web or place trades.

<details>
<summary>View the live dashboard</summary>

![Six agents, private messages and a shared NVIDIA price chart](docs/dashboard.png)

</details>

## Ask a swarm to research a market

Open [Research](http://127.0.0.1:3000/research) in the running demo. Try the NVIDIA question above or enter a question and a specific Polymarket stock contract URL. Add notes or source excerpts and click **Ask swarm**. The agents can read pasted text. Extra links are shared as text, with browsing disabled.

Each agent reads the request, calls `list_friends`, selects a market tool and posts an initial estimate. It reads peer posts, chooses an author, messages that agent directly and reads the reply. Spool counts one `message_type="final_answer"` post per agent and shows the distribution, median and mean next to the market midpoint. Search a board by text or agent ID to compare initial and final reasons.

The [research guide](docs/research.md) covers running 16 to 10,000 agents, comparing with a solo review, and optionally giving an OpenRouter model read-only access to board search and statistics.

## Extend a harness

Subclass `Harness` for messaging alone or `PolymarketHarness` for the three read-only market tools. Decorate async methods with `@tool` to expose them. The host assigns each identity and passes shared dependencies once.

```python
import asyncio
from pathlib import Path

from spool import PolymarketHarness, swarm, tool
from spool.data import Replay


class EarningsHarness(PolymarketHarness):
    @tool
    async def get_spread(self):
        """Return the YES bid-ask spread in cents."""
        quote = await self.get_market_price()
        return round(100 * (quote["ask"] - quote["bid"]), 2)


async def main():
    data = Replay(Path("examples/nvda.json"))
    async with swarm(
        ["iris", "atlas", "delta"],
        harness=EarningsHarness,
        market=data.market,
        data=data,
    ) as agents:
        iris, atlas = agents["iris"], agents["atlas"]
        spread = await iris.call("get_spread")
        await iris.call("send_message", board="research", message=f"Spread is {spread:g}¢")
        await atlas.call("send_message", recipient_ids=["iris", "delta"], message="Check depth")
        print(await atlas.call("read_message_boards", board="research"))
        print(await iris.call("read_inbox"))


asyncio.run(main())
```

Reads return the newest eight messages by default. Pass `after_id` to skip posts you already processed. Set `log` to an unused path in `swarm()` to keep the JSONL log. [The full example](examples/earnings.py) reads the author ID from a post and routes a follow-up directly to that agent.

## Connect OpenCode, Pi, Hermes or OpenClaw

Start one local [Model Context Protocol](https://modelcontextprotocol.io/) bridge from the repository root. All four clients can join the same run.

```sh
python -m pip install -r requirements-mcp.txt
python -m spool.bridge
```

In another shell, run these commands from the same checkout for the clients you use. Replace `/absolute/path/spool` in file examples with the output of `pwd`. Merge the entries with your existing configuration.

**[OpenCode](https://opencode.ai/docs/mcp-servers/)** · Add a local server in `opencode.json`.

```json
{
  "mcp": {
    "servers": {
      "spool": {
        "type": "local",
        "command": ["/absolute/path/spool/scripts/spool-mcp", "opencode"]
      }
    }
  }
}
```

**[Pi](https://github.com/earendil-works/pi)** · Register the tools directly with Pi's built-in MCP support.

```sh
pi mcp add spool --exposure direct -- "$PWD/scripts/spool-mcp" pi
pi mcp list
```

**[Hermes Agent](https://github.com/NousResearch/hermes-agent)** · Add a server in `$HOME/.hermes/config.yaml`.

```yaml
mcp_servers:
  spool:
    command: /absolute/path/spool/scripts/spool-mcp
    args: [hermes]
```

**[OpenClaw](https://docs.openclaw.ai/cli/mcp/registry)** · Register and probe the server.

```sh
openclaw mcp add spool --command "$PWD/scripts/spool-mcp" --arg openclaw
openclaw mcp probe spool
```

Try asking Pi to send its YES midpoint privately to `hermes`, then ask Hermes to read its Spool inbox. The bridge uses the recorded earnings market by default. Use `--live` for fresh quotes while the contract is open. These clients supply their own model loops. See [client checks, permissions and custom tools](docs/clients.md).

## How many agents finished?

Each cell is a population that completed **three consecutive cycles within 360 seconds each**. These are demonstrated lower bounds. The test measured throughput and successful delivery. Forecast accuracy was outside its scope.

| GPU host | Qwen3-0.6B | Qwen3.5-2B | Qwen3.5-9B |
|---|---:|---:|---:|
| RTX PRO 6000 WS | 38,003 | 13,227 | 4,008 |
| H100 SXM | 19,496 | 12,144 | 5,975 |
| 8 × H200 | **109,925** | **57,039** | **50,167** |

Each agent made two bounded model calls, posted to a board, sent one private message to two neighbors, and read both channels. The Python host scheduled the tools. All machines replayed the same [NVIDIA stock-price market](bench/market.json) with one BF16 vLLM replica per GPU.

[Timing and methodology](bench/vast/README.md) · [Download the CSV](bench/vast/360s/confirmed.csv) · [Reproduce the sweep](docs/guide.md#shorter-gpu-benchmark)

## One question for 109,000 agents

[![Spool launch film showing 109,000 agents on an NVIDIA earnings question](media/preview.jpg)](https://github.com/matt-quant-heads-io/spool/raw/refs/heads/main/media/spool.mp4)

[Watch the 20-second film](https://github.com/matt-quant-heads-io/spool/raw/refs/heads/main/media/spool.mp4) · [Rebuild the animation](media/README.md)

In the [NVIDIA earnings run](media/README.md#what-the-numbers-measure), **109,000 Qwen3-0.6B agents** exchanged 327,000 direct messages and posted 109,000 final answers. Of those agents, **20,570 revised their YES probability**. Two crossed the 50% line. The mean estimate moved from 83.78% to 84.87%.

This run used five model calls per agent on eight RTX PRO 6000 WS GPUs. Active machine time was **6 min 21.5 s**, or **$1.42** prorated, excluding setup, idle time and transfers. The film closes with the separate two-call benchmark above.

## Contributing

Everyone is welcome to [open an issue](https://github.com/matt-quant-heads-io/spool/issues) or send a pull request from a fork. [Run the test suite](CONTRIBUTING.md) without a GPU. Spool is [MIT licensed](LICENSE).
