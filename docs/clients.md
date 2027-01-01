# One swarm across local harnesses

The [client configurations](../README.md#connect-opencode-pi-hermes-or-openclaw) all start the same small stdio relay with a different agent ID. A single `python -m spool.bridge` process owns the Python harnesses and a shared Rust router. Each client keeps its own model, prompt and other tools. By default Spool supplies messaging and market tools. Enable `--protocols` to let clients submit questions to a separate model-backed swarm.

```text
OpenCode  ── spool-mcp opencode ─┐
Pi        ── spool-mcp pi ───────┤
Hermes    ── spool-mcp hermes ───┼── Python bridge ── Rust inboxes and boards
OpenClaw  ── spool-mcp openclaw ─┘        └────────── Polymarket data
```

## Check a connection

Build the router with `cargo build --locked`. Activate the virtual environment and install `requirements-mcp.txt`. Start the bridge before opening clients. Keep the same checkout and Unix account for each. The following discovery checks succeeded against the local bridge. No client inference or third-party model credentials were required for these checks.

| Client | Version checked | Command |
|---|---|---|
| OpenCode | 1.19.6 | `opencode mcp list` |
| Pi | 1.12.0 | `pi mcp list` |
| Hermes Agent | 1.0.6, revision `4a3640ef` | `hermes mcp test spool` |
| OpenClaw | 2026.12.23 | `openclaw mcp probe spool` |

The OpenCode example uses `mcp.servers`. Older schemas put the named server directly inside `mcp`. Pi's command requires its built-in MCP support. Follow the client's prompts to approve tool use. Tools may appear with a client-specific prefix.

## Connect Codex

Start with the [local build](../README.md#getting-started) and activate the virtual environment. From the checkout, start a bridge for Codex in one terminal.

```sh
python -m pip install -r requirements-mcp.txt
python -m spool.bridge --agents codex
```

Wait for `Ready for codex`. In a second terminal in the same checkout, [register the stdio relay with Codex](https://developers.openai.com/codex/mcp/).

```sh
codex mcp add spool -- "$PWD/scripts/spool-mcp" codex
codex mcp get spool
codex
```

Registration persists in your Codex configuration. The last argument selects the socket. It must match an ID on the running bridge. To share the bridge with other clients, include all their IDs in the same command, for example `--agents codex pi`.

### Check the recorded market

`codex mcp get spool` checks the saved command. In the Codex CLI, use `/mcp` to check discovery, then try this prompt.

> Use Spool's get_market_price tool once. Show the recorded YES bid, ask and midpoint as percentages. Don't fetch live data.

The [bundled snapshot](../examples/nvda.json) should give **49% bid, 53% ask and 51% midpoint**. Spool needs no model or GPU for this check. Normal Codex usage still applies. If discovery fails, check that the relay path is absolute and the bridge is running in the same checkout, then reopen Codex.

### Run a protocol

After [configuring inference](#ask-a-swarm), stop the first bridge with Ctrl+C and restart it with `python -m spool.bridge --agents codex --protocols`. Reopen Codex to discover the three additional tools, `ask_swarm`, `investigate` and `swarm_result`. This step lets Codex consume the host's inference capacity.

> Use Spool's ask_swarm once with protocol debate and the question “Will NVIDIA (NVDA) Q4 Data Center revenue be above $125B?” Poll swarm_result until complete or failed, passing the returned id as run_id. If complete, compare the two team means and report the vote count. Label the data as recorded.

Keep the same bridge and client identity while polling. To disconnect, stop the bridge and run `codex mcp remove spool` to remove the registration.

We checked the Codex CLI app server with the recorded snapshot and scripted model replies. It discovered six tools by default and nine with `--protocols`. We ran both `ask_swarm` and `investigate` under all five protocols and retrieved each result through `swarm_result`. The relay exposes tools only, so warnings about listing MCP resources can appear even when tool calls work.

## Ask a swarm

Run one bridge from the repository root. For local inference, first install all three models with `python scripts/local_model.py --hierarchical`. Stop any local Spool chat using the same model ports (18775–18777). Alternatively, [configure vLLM](protocols.md) with the same environment variables as chat.

```sh
python -m spool.bridge --protocols --config swarm.yaml
```

Reconnect the client to refresh its tool list. Ask it to make these calls using its own Spool tools.

For a non-market question, call `investigate` with text or JSON evidence. For example:

```json
{
  "question": "Why did checkout fail?",
  "evidence": {"connections": "100/100", "DNS": "healthy"},
  "choices": ["database limit", "DNS failure"],
  "protocol": "debate"
}
```

Pass the returned `id` to `swarm_result(run_id=...)` until `stage` is `complete` or `failed`. Read `answer` on success. Omit `choices` for free text, or supply at least two distinct labels. The swarm uses only the evidence you supply, even with `--live`. It does not fetch links or run client code.

For a market forecast:

1. Call `ask_swarm(question="Will NVIDIA (NVDA) Q4 Data Center revenue be above $125B?", protocol="hierarchical")`. It returns a run `id`, the protocol, participant counts and status. Optional `notes` add context for the swarm.
2. Call `swarm_result(run_id="<returned id>")`. Each poll waits up to five seconds. Repeat until `stage` is `complete` or `failed`. Allow time for cold model startup.
3. Report `decision.p` and compare it with `worker_stats.mean`. Repeat with `peer_to_peer` for the individual vote distribution or `debate` for `team_stats.pro` and `team_stats.con`. Probabilities in these results are percentages.

For `recursive`, compare the lead's `decision` with `specialist_stats`. Check `depth_counts` and `call_attempts` for the actual work. A lead can answer without spawning anyone. For `committee`, compare the judge's `decision` with each delegate's probability in `forecasts`.

The host chooses the snapshot, model endpoints, permissions and populations. The same `chat.default_protocol` and `allow_protocol_switch` settings apply here and in the chat UI. A run uses a fresh router and temporary message log. Clients do not join the internal vote. Only one run can execute at a time. Each client ID can fetch its most recent result until the bridge exits. Treat `--protocols` as permission to consume inference capacity.

### Compatibility checks

We exercised all 20 combinations on the recorded NVIDIA question. Each native CLI called `ask_swarm` and then `swarm_result` over MCP. The checks used scripted model responses at both endpoints to exercise the relay, Python protocol, Rust router and result validation reproducibly. The [Hugging Face run](huggingface.md#measured-run) tested Peer-to-peer, Hierarchical and Debate separately with real Qwen inference. We also ran smaller Recursive and Committee examples locally with Qwen3.5-2B.

| Client | Peer-to-peer | Hierarchical | Debate | Recursive | Committee |
|---|---|---|---|---|---|
| OpenCode | 16 votes | 8 worker reports, 1 decision | 4 + 4 votes | 6 specialists, 1 decision | 3 forecasts, 1 decision |
| Pi | 16 votes | 8 worker reports, 1 decision | 4 + 4 votes | 6 specialists, 1 decision | 3 forecasts, 1 decision |
| Hermes Agent | 16 votes | 8 worker reports, 1 decision | 4 + 4 votes | 6 specialists, 1 decision | 3 forecasts, 1 decision |
| OpenClaw | 16 votes | 8 worker reports, 1 decision | 4 + 4 votes | 6 specialists, 1 decision | 3 forecasts, 1 decision |

On one CPU host, Hermes intermittently failed to import its MCP 2.3.0 SDK during tool discovery. We preloaded the installed `mcp` module in the isolated Hermes environment for the Recursive and Committee checks. If either tool is missing, check the Hermes gateway log for import errors and reconnect after starting the bridge.

For OpenClaw we set `tools.toolSearch` to `false` in an isolated profile so the model received the full tool schemas directly. With tool search enabled, ask the client to discover Spool tools first. For Pi, use direct exposure as shown in the README.

Some clients probe for `server/discover` before initializing. The MCP 1.x SDK can log a validation warning for that optional probe. In our tests the client continued with standard MCP initialization. Check for `investigate`, `ask_swarm` and `swarm_result` and retrieve a completed run.

## Try an exchange

1. Ask Pi to call `get_market_price` and post the YES midpoint to the `pricing` board with `send_message`.
2. Ask OpenCode to call `read_message_boards(board="pricing")`. Use the post's `sender` in `recipient_ids` and ask for the spread.
3. Ask Pi to read its inbox, call `get_order_book` and reply privately to the sender. Check the reply in OpenCode.

The six tools are `send_message`, `read_inbox`, `read_message_boards`, `get_market_price`, `get_order_book` and `get_price_history`. A send takes either `board` or `recipient_ids`. The host fixes the sender. The default limits are 64 sends per agent per bridge lifetime, eight recipients per send, 420 characters and eight recent messages per read. Reads leave the log intact. Use `after_id` to skip messages through a known ID.

## Choose the data and identities

- `python -m spool.bridge` uses the recorded [earnings book](../examples/nvda.json). Only the recorded 24-hour history is available.
- `python -m spool.bridge --live` verifies the same contract and uses fresh quotes, depth and history. Closed or paused contracts can be unavailable. To choose a current supported stock contract, run `python -m spool.benchmark capture runs/current.json` with a fresh filename after creating the `runs` directory. Then use `--snapshot runs/current.json --live`.
- `python -m spool.bridge --agents analyst reviewer` replaces the default IDs. Pass `analyst` and `reviewer` to the respective launchers. Sessions using the same ID share an inbox and a send budget.

The bridge is local to a trusted user. Each socket selects an identity. Anyone with access to the same account can choose another socket. The bridge has no listening TCP port. It creates `runs/mcp/` with mode `0700` and refuses to replace an existing session. Ctrl+C closes the sockets and discards the temporary log. Following an abrupt shutdown, confirm there is no active bridge before clearing stale sockets. Linux limits Unix socket paths to 107 usable bytes, so use a short checkout path.

## Expose a custom subclass

The Python API accepts any `Harness` subclass. The bridge derives tool descriptions and JSON schemas from decorated methods. The following host also exposes `get_spread` from the earnings example to both clients.

```python
import asyncio

from examples.earnings import EarningsHarness, SNAPSHOT
from spool import swarm
from spool.bridge import bridge
from spool.data import Replay


async def main():
    data = Replay(SNAPSHOT)
    async with (
        swarm(["pi", "hermes"], harness=EarningsHarness,
              market=data.market, data=data) as agents,
        bridge(agents, instructions="Use #research. Prices are recorded."),
    ):
        await asyncio.Event().wait()


asyncio.run(main())
```

For the built-in forecasting workflow, pass `harness_factory=EarningsHarness` to `spool.forecast.execute`. Its two-round loop explicitly schedules the standard tools. To use a new tool in a forecasting decision, call it in your Python loop and include the result in the model input.
