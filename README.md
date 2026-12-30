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

**Spool** is an open-source toolkit built to make swarm research accessible to everyone. Start with a small experiment on a laptop, [connect the chat UI](#connect-the-ui-to-your-swarm), or [build a new protocol](#build-a-communication-protocol) and compare it with the existing ones on the same question.

Python runs agents and their tools. One Rust process provides private inboxes, shared message boards and a gateway to vLLM. It checks recipients, enforces send budgets, records deliveries and limits in-flight inference requests.

## Getting Started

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

## Supported protocols

A protocol determines who receives your question, how agents exchange evidence and whose answers count. These are the defaults in [swarm.yaml](swarm.yaml).

| Protocol | Who receives the question? | What comes back? |
| --- | --- | --- |
| [**Peer-to-peer**](docs/protocols.md#peer-to-peer) | All 16 peers read the broadcast. They research in groups of eight and contact peers on other boards. | A chart of all 16 verified votes. |
| [**Hierarchical**](docs/protocols.md#hierarchical) | A 9B orchestrator gets a private message. It delegates to two 2B managers, who supervise eight 0.6B workers in total. | One decision from the lead and a chart of worker estimates. |
| [**Debate**](docs/protocols.md#debate) | Two teams of four use the 2B model to argue opposite sides. Each YES agent and its NO opponent challenge each other’s evidence. | All eight votes, the mean YES estimate for each team and a log of public posts. |
| [**Recursive**](docs/protocols.md#recursive) | The lead can ask specialists to check gaps in its evidence. Specialists can do the same, up to two levels deep. | A lead decision, specialist estimates and the number of agents used at each depth. |
| [**Committee**](docs/protocols.md#committee) | Nine members work in three isolated groups. Each group's delegate sends one forecast to a judge. | The judge's answer alongside the three competing forecasts. |

## Chat with a swarm

Use the [CPU setup](#local-cpu) for a first run, [connect a GPU](#local-or-remote-gpu) for inference, or [call the API](#use-your-own-ui) from another application.

![Spool chat with Peer-to-peer, Hierarchical, Debate, Recursive and Committee modes and an NVIDIA earnings question](docs/chat.png)

## Connect the UI to your swarm

The chat UI and API run together. Open the URL printed by `python -m spool` and send a question to start a new swarm. The Python host reads [swarm.yaml](swarm.yaml), selects the protocol and starts a Rust router for that run.

```mermaid
flowchart TD
    UI["Chat or your own client"] <-->|"/api/research"| Host["Python host · protocol and agent tools"]
    Market["Polymarket"] -->|"One snapshot per question"| Host
    Host <-->|"Messages and model calls"| Bus["Rust router · permissions, inboxes and boards"]
    Bus <-->|"Inference"| Model["Local llama.cpp or vLLM on a GPU host"]
    Bus --> Log["Message log"]
    Log -->|"Verify votes"| Host
```

### Local CPU

After [Getting Started](#getting-started), run these commands to try all five protocols on Linux x86-64. The first command downloads about 7.4 GB of quantized models. Omit `--hierarchical` for the smaller 2B installation, which supports Peer-to-peer, Debate, Recursive, Committee and the [Relay tutorial](#build-a-communication-protocol).

```sh
python scripts/local_model.py --hierarchical
python -m spool
```

Open [Chat](http://127.0.0.1:3000), select a protocol, choose a stock contract and send a question. Spool shares one live Polymarket snapshot across the swarm. Agents can read your notes. They cannot browse or place orders. **History** reopens completed chats. The [dashboard](http://127.0.0.1:3000/dashboard) still runs the original two-round forecast with a live chart and individual inboxes.

To start in **Debate**, change `chat.default_protocol` in [swarm.yaml](swarm.yaml) to `debate` and restart Spool. The other choices are `peer_to_peer`, `hierarchical`, `recursive` and `committee`. Set `chat.allow_protocol_switch` to `false` to pin the selection in both chat and the API.

Each protocol has its own population, models, prompts and communication settings. See the [protocol guide](docs/protocols.md) for YAML examples and multi-model vLLM, the [research guide](docs/research.md) for solo comparisons and optional OpenRouter summaries, and the [roadmap](docs/roadmap.md) for comparison tips.

### Local or remote GPU

For Peer-to-peer, Debate, Recursive and Committee, start the 2B model on the GPU machine in a separate [vLLM](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/) environment. This example uses vLLM 0.22.1 on NVIDIA hardware.

```sh
vllm serve Qwen/Qwen3.5-2B --host 127.0.0.1 --port 18400 \
  --max-model-len 4096 --language-model-only --gdn-prefill-backend triton
```

For a **remote GPU**, keep this SSH tunnel open on the machine running Spool. Replace `user@gpu-host` with your SSH destination. Skip this step for a local GPU.

```sh
ssh -N -L 127.0.0.1:18400:127.0.0.1:18400 user@gpu-host
```

Back in your Spool environment, confirm that the model ID matches the YAML and start the UI.

```sh
curl -fsS http://127.0.0.1:18400/v1/models
VLLM_BASE_URL=http://127.0.0.1:18400/v1 python -m spool
```

Open [Chat](http://127.0.0.1:3000). For Hierarchical, also [route the 9B orchestrator and 0.6B workers](docs/protocols.md#serve-the-models). Keep the single-user UI on loopback. It has no built-in authentication. Remote inference still runs the protocol on the Spool host. The UI cannot attach to a separately launched batch job.

### Use your own UI

Your client can use the same API as Chat. With Spool running, try this Python example from a second terminal. It uses the first available stock market and the default protocol. Submitting a question uses the configured model servers.

```python
import time
import httpx

with httpx.Client(base_url="http://127.0.0.1:3000/api/", timeout=60) as api:
    market = api.get("markets").raise_for_status().json()[0]
    payload = {"question": market["question"], "link": market["url"]}
    run = api.post("research", json=payload).raise_for_status().json()
    run_id = run["id"]
    while run["stage"] not in {"complete", "failed"}:
        time.sleep(1)
        run = api.get("research").raise_for_status().json()["run"]
        if not run or run["id"] != run_id:
            raise RuntimeError(f"Check history for run {run_id}")
    if run["stage"] == "failed":
        raise RuntimeError(run["error"])
    print(f"{run['stats']['count']} verified votes · {run['stats']['mean']:g}% YES")
```

See the [API guide](docs/protocols.md#use-the-chat-api) for protocol selection, progress, saved results and message board search.

## Build a communication protocol

[Relay](spool/relay.py) is a small, opt-in example. Four agents form two pairs. Each scout reads the order book and sends one private report to its assigned reviewer. Reviewers check the quote and post the only two votes. Try changing a single permission and watch how the message log changes.

```sh
# Offline test with the real Rust router, recorded market and scripted model replies
python -m unittest discover -s tests -p test_relay.py -v

# With the local 2B model installed, replay the recorded NVIDIA question
python -m examples.relay

# Or open Relay in Chat and choose a live contract
python -m spool --config examples/relay.yaml
```

Run the local replay and chat server one at a time because they use the same model port. The example config leaves your default [swarm.yaml](swarm.yaml) untouched.

1. **Define roles and prompts** in [examples/relay.yaml](examples/relay.yaml). Each role has a model, a system prompt and three communication switches.
2. **Set delivery rules** in `RelayNetwork.policy()`. Allow each scout to contact only its reviewer. Give only reviewers permission to post final answers.
3. **Schedule the work** in `Relay.execute()`. All scouts finish before reviewers start. Reviewers receive reports through Rust.
4. **Verify the result** in `RelayProtocol.results()`. The board checks that every reviewer voted exactly once.
5. **Register your class** in [PROTOCOLS](spool/runner.py) and add its name under `chat` in YAML. Chat reads the label, route, population bounds and progress stages from `settings()`.

Follow the [step-by-step protocol tutorial](docs/protocols.md#extend-the-protocol) to switch reports from DMs to boards, add a new protocol alongside the defaults and test denied deliveries.

## Run on Hugging Face Jobs

Replay the NVIDIA question on a rented RTX PRO 6000 with real Qwen models. The launcher checks your YAML, packages the worker and prints the current rate. The command below is a dry run.

```sh
python -m pip install -r requirements-hf.txt
python -m scripts.hf_jobs --protocol recursive --protocol committee
```

Sign in with `hf auth login` and add `--submit` to start a **paid job**. The [Hugging Face guide](docs/huggingface.md) covers costs, data sent to the worker, cancellation and results from a three-protocol run.

## One question for 109,000 agents

[![Spool launch film showing 109,000 agents on an NVIDIA earnings question](media/preview.jpg)](https://github.com/matt-quant-heads-io/spool/raw/refs/heads/main/media/spool.mp4)

[Watch the 20-second film](https://github.com/matt-quant-heads-io/spool/raw/refs/heads/main/media/spool.mp4) · [Rebuild the animation](media/README.md)

The film introduces Peer-to-peer, Hierarchical and Debate, then follows a **Peer-to-peer** swarm. In the [NVIDIA earnings run](media/README.md#what-the-numbers-measure), **109,000 Qwen3-0.6B agents** exchanged 327,000 direct messages and posted 109,000 final answers.

This replay used five model calls per agent on **8 × H200** and one recorded Polymarket snapshot. Active machine time was **10 min 48.7 s**, or **$5.72** prorated, excluding setup, idle time and transfers. The film closes with the separate two-call benchmark below.

## How many agents can run in one swarm?

**Each cell counts the agents in one swarm.** Read across the 8 × H200 row to see how model size changes the count. The same host ran **109,925 agents** with the 0.6B model and **50,167 agents** with the 9B model in separate trials.

Each swarm completed three consecutive cycles within 360 seconds per cycle. These counts are measured lower bounds for the two-call benchmark. Chat protocols take different numbers of model calls and may support different swarm sizes.

| GPU host | Qwen3-0.6B | Qwen3.5-2B | Qwen3.5-9B |
|---|---:|---:|---:|
| RTX PRO 6000 WS | 38,003 agents | 13,227 agents | 4,008 agents |
| H100 SXM | 19,496 agents | 12,144 agents | 5,975 agents |
| 8 × H200 | **109,925 agents** | **57,039 agents** | **50,167 agents** |

Each agent made two bounded model calls, posted to a board, sent one private message to two neighbors, and read both channels. The Python host scheduled the tools. All machines replayed the same [NVIDIA stock-price market](bench/market.json) with one BF16 vLLM replica per GPU.

[Timing and methodology](bench/vast/README.md) · [Download the CSV](bench/vast/360s/confirmed.csv) · [Reproduce the sweep](docs/guide.md#shorter-gpu-benchmark)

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

Try asking Pi to send its YES midpoint privately to `hermes`, then ask Hermes to read its Spool inbox. The bridge uses the recorded earnings market by default. Use `--live` for fresh quotes while the contract is open.

To **ask a whole swarm** from any of the four clients, install the local models as above or configure [vLLM](docs/protocols.md). Start the bridge with `python -m spool.bridge --protocols` and reconnect the client. Try this prompt.

> Use Spool’s `ask_swarm` with protocol `debate`. Will NVIDIA (NVDA) Q4 Data Center revenue be above $125B? Call `swarm_result` with the returned ID until the run finishes. Give me the mean YES estimate for each team.

You can also select `peer_to_peer`, `hierarchical`, `recursive` or `committee`. Omit the protocol to use the YAML default. See the [client test results and setup notes](docs/clients.md#ask-a-swarm).

## File structure

```text
spool/
├── src/                   Rust router and inference gateway
│   ├── main.rs            JSON-lines transport, replica assignment and backpressure
│   └── protocol.rs        Inboxes, boards, delivery checks and append-only log
├── spool/                 Python host
│   ├── harness.py         Harness, PolymarketHarness, @tool and swarm()
│   ├── bridge.py          Shared MCP server for local clients
│   ├── jobs.py            MCP swarm submissions and per-client results
│   ├── runner.py          Shared protocol selection, execution and log verification
│   ├── data.py            Read-only market data and offline replay
│   ├── chat.py            Swarm chat, live progress and history
│   ├── protocols.py       Run interface and peer-to-peer coordination
│   ├── roles.py           Role settings and delivery permissions
│   ├── hierarchical.py    Delegation, team reports and the final decision
│   ├── debate.py          Opposing teams, challenges and rebuttals
│   ├── recursive.py       On-demand specialists and bounded delegation
│   ├── committee.py       Independent groups, competing forecasts and a judge
│   ├── reports.py         Forecast prompts, report summaries and replay checks
│   ├── relay.py           Opt-in scout and reviewer protocol tutorial
│   ├── tree.py            Management teams and reporting lines
│   ├── models.py          Local inference and model endpoints
│   ├── research.py        Tool selection, peer questions and final answers
│   ├── board.py           Validated distributions and post search
│   ├── renderer.py        Optional OpenRouter reader
│   ├── forecast.py        Two rounds of forecasting with a message exchange
│   ├── benchmark.py       Workload runner and population search
│   └── __main__.py        Dashboard server
├── examples/              NVIDIA market replay, harness and Relay configuration
├── web/                   Dashboard, price chart and agent network
├── bench/                 Market fixture, measured GPU trials and comparison chart
├── scripts/               Model setup, MCP launcher, Hugging Face Jobs and benchmarks
├── media/                 Launch film and reproducible 3D renderer
├── docs/                  Setup, integrations and measurement guide
├── tests/                 Python, transport and end-to-end tests
└── swarm.yaml             Roles, models, prompts and communication permissions
```

## Contributing

Everyone is welcome to [open an issue](https://github.com/matt-quant-heads-io/spool/issues) or send a pull request from a fork. A reproducible experiment, a new protocol, a harness integration or support for another compute provider can help others build on your work. [Run the test suite](CONTRIBUTING.md) without a GPU. Spool is [MIT licensed](LICENSE).
