# One swarm across local harnesses

The [client configurations](../README.md#connect-opencode-pi-hermes-or-openclaw) all start the same small stdio relay with a different agent ID. A single `python -m spool.bridge` process owns the Python harnesses and one Rust router. A client keeps its own model, prompt and other tools. Spool only supplies the messaging and market tools in this setup.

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
