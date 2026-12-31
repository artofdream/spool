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

**Spool** is an open-source toolkit for running and studying AI agent swarms. Give the swarm a question, evidence and tools in Python. Choose how agents communicate in Python or YAML. Spool routes messages and model calls through Rust, verifies the final answers and hands the result to your evaluator.

[Write your own task](#write-your-own-task) · [Compare protocols](#supported-protocols) · [Try the Polymarket UI](#chat-with-a-swarm) · [Connect an existing harness](#connect-opencode-pi-hermes-or-openclaw)

## Getting Started

Run a checkout failure investigation on Linux with Python 3.12+, stable Rust and a C compiler. The first run needs **no GPU, model download or API key**.

```sh
git clone https://github.com/matt-quant-heads-io/spool.git
cd spool
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cargo build --locked
python -m examples.incident --offline
```

Look for **Correct: True** and **Agents: 7**. The [example](examples/incident.py) runs the Recursive protocol with scripted model replies. The agents call the log tool, exchange reports through Rust and return one diagnosis for grading.

To run the same task with a real model on a Linux x86-64 CPU, download the local 2B model once and omit `--offline`. If you've already configured [vLLM](#local-or-remote-gpu), skip the download.

```sh
python scripts/local_model.py
python -m examples.incident --agents 3
```

The lead can recruit up to two specialists here. The answer, grade and number of agents can vary.

## Write your own task

Save this as `my_task.py` in the repository root. After setting up a model, run `python my_task.py`.

```python
import asyncio

from spool import Harness, Recursive, Swarm, Task, tool


class ServiceLogs(Harness):
    @tool
    async def read_log(self):
        return "DNS and TLS passed. Database connections in use: 100/100. New connections rejected."


class ResearchTask(Task):
    question = "What is the most likely cause of the checkout failure?"
    choices = ("database limit", "DNS failure", "expired certificate")
    evidence = "Checkout scaled from 4 to 12 replicas just before errors began."
    required_tools = ("read_log",)

    async def evaluate(self, answer):
        return answer == "database limit"


swarm = Swarm(agents=3, protocol=Recursive(), harness=ServiceLogs)
result = asyncio.run(swarm.run(ResearchTask()))
print(result.answer)
print(result.evaluation)
print(result.details["tools"])
```

Each researcher calls `read_log` once. Agents can discuss their reasoning freely. The final answer must match one of the `choices`. Only the host calls `evaluate`, after checking the final message and its sender. Omit `choices` for free text or start with just `Task("Why did checkout fail?", evidence=logs)`.

Try the [runnable example](examples/compose.py) twice to compare Debate and Recursive on the same evidence. Both commands use scripted model replies.

```sh
python -m examples.compose --offline
python -m examples.compose --offline --recursive
```

### What can I change?

| To change | Use | Example |
| --- | --- | --- |
| The question, evidence or grading rule | `Task` | `ResearchTask()` |
| The tools a researcher can call | `Harness` | `harness=ServiceLogs` |
| Who talks to whom and who decides | Protocol | `protocol=Debate(rounds=2)` |
| Population, model assignments and seed | `Swarm` | `agents=16, model="Qwen/Qwen3-0.6B"` |
| Where inference runs | Compute | `compute=Local()` or `compute=VLLM("http://localhost:8000/v1")` |

Omitted settings come from [swarm.yaml](swarm.yaml) and your model environment. Existing calls with protocol names, `base_url=` and task-defined `@tool` methods still work. See the [task guide](docs/tasks.md#choose-a-harness-and-compute) for role-specific models, shared data and a custom compute connector.

## Supported protocols

All five protocols work with custom Python tasks and the built-in Polymarket example. These are the defaults in [swarm.yaml](swarm.yaml).

| Protocol | How agents work | Whose answer counts |
| --- | --- | --- |
| [**Peer-to-peer**](docs/protocols.md#peer-to-peer) | 16 agents share findings in groups of eight and message peers across groups. | All 16 peers |
| [**Hierarchical**](docs/protocols.md#hierarchical) | A 9B orchestrator briefs two 2B managers who supervise eight 0.6B workers. | The orchestrator |
| [**Debate**](docs/protocols.md#debate) | Two teams of four challenge and rebut each other's claims, then answer independently. | All eight debaters |
| [**Recursive**](docs/protocols.md#recursive) | A lead asks specialists for help when uncertain. Specialists can delegate again, up to seven agents in total. | The lead |
| [**Committee**](docs/protocols.md#committee) | Nine members work in three groups. Each delegate submits one conclusion to a judge. | The judge |

For text tasks, `result.answers` maps voter IDs to their answers. The default aggregate is the most common exact text, with ties broken by voter ID. Override `aggregate` for your own voting rule. [PolymarketTask](docs/tasks.md#run-a-polymarket-task) averages verified YES probabilities.

See [what the five protocols answered](docs/task-runs.md) when we gave each one the same checkout logs, latency measurements and NVIDIA market snapshot.

## Chat with a swarm

Chat is the live Polymarket example. Choose a binary stock contract and compare the swarm’s forecast with the market price. Use the [CPU setup](#local-cpu) for a first run, [connect a GPU](#local-or-remote-gpu) for inference, or [call the API](#use-your-own-ui) from another application.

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

Sign in with `hf auth login` and add `--submit` to start a **paid job**. The [Hugging Face guide](docs/huggingface.md) covers costs, data sent to the worker, cancellation and results from all five protocols.

## One question for 109,000 agents

[![Spool launch film showing 109,000 agents on an NVIDIA earnings question](media/preview.jpg)](https://github.com/matt-quant-heads-io/spool/raw/refs/heads/main/media/spool.mp4)

[Watch the 20-second film](https://github.com/matt-quant-heads-io/spool/raw/refs/heads/main/media/spool.mp4) · [Rebuild the animation](media/README.md)

The film introduces Peer-to-peer, Hierarchical and Debate, then follows a **Peer-to-peer** swarm. In the [NVIDIA earnings run](media/README.md#what-the-numbers-measure), **109,000 Qwen3-0.6B agents** exchanged 327,000 direct messages and posted 109,000 final answers.

This replay used five model calls per agent on **8 × H200** and one recorded Polymarket snapshot. Active machine time was **10 min 48.7 s**, or **$5.72** prorated, excluding setup, idle time and transfers. The film closes with the separate two-call benchmark below.

### Run it through the Task API

We repeated the question through `Swarm.run(PolymarketTask(...))` on eight H200s. **All 109,000 votes matched on replay.** The [new run](docs/research.md#verification-results) took **8 min 2.7 s** through the API, or **$4.24** prorated. Including provisioning, the extra audit and shutdown, the estimated rental was **$7.81** before transfers.

Point `VLLM_BASE_URL` at a Qwen3-0.6B server and try the [Python example](examples/nvda.py) with 16 peers.

```sh
python -m examples.nvda --agents 16
```

On an **already allocated** eight-H200 Vast host, the [same example](examples/nvda.py) can start and stop all eight vLLM replicas for you. See the [host setup and replay checks](docs/research.md#replay-the-109000-peer-experiment). Allocation and billing stay under your control.

```sh
SPOOL_BIN="$PWD/target/release/spool" python -m examples.nvda --agents 109000 --vast-h200s 8 --output runs/nvda-109k
```

You can also use the [109,000-agent YAML](examples/nvda-109k.yaml) with an existing replica pool. Peer-to-peer has no built-in upper limit. Hosts can set `chat.peer_to_peer.max_agents` to control the size of a run.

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

Pass a `Harness` subclass to [Swarm](#write-your-own-task) to give researchers reusable tools. To control the agent loop yourself, use the lower-level `swarm()` context manager below. Subclass `PolymarketHarness` for the three read-only market tools. The host assigns each identity and passes shared dependencies once.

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
│   ├── api.py             Swarm.run() and TaskResult
│   ├── config.py          Python protocol options and role model overrides
│   ├── compute.py         Inference routes, local models and existing servers
│   ├── gpu.py             GPU inventory and vLLM for Vast and Hugging Face
│   ├── task.py            Task, shared evidence and researcher tools
│   ├── market_task.py     PolymarketTask and market observations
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
│   ├── reports.py         Report summaries and replay checks
│   ├── relay.py           Opt-in scout and reviewer protocol tutorial
│   ├── tree.py            Management teams and reporting lines
│   ├── models.py          Local inference and model endpoints
│   ├── research.py        Tool selection, peer questions and final answers
│   ├── board.py           Validated distributions and post search
│   ├── renderer.py        Optional OpenRouter reader
│   ├── forecast.py        Two rounds of forecasting with a message exchange
│   ├── benchmark.py       Workload runner and population search
│   └── __main__.py        Dashboard server
├── examples/              Incident task, NVIDIA market replay and Relay protocol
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
