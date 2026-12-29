"""Share a local Spool run with stdio MCP clients under the same Unix account."""

import argparse
import asyncio
import json
import re
import signal
from contextlib import AsyncExitStack, asynccontextmanager
from functools import partial
from pathlib import Path

import httpx
from mcp import types
from mcp.server import Server
from mcp.server.fastmcp.tools import Tool
from mcp.server.stdio import stdio_server

from .data import MarketData, Replay, Unavailable
from .harness import ROOT, PolymarketHarness, swarm

SOCKETS = ROOT / "runs" / "mcp"
CLIENTS = ["opencode", "pi", "hermes", "openclaw"]


def server_for(agent, instructions):
    """The server owns the identity and discovers only methods marked with @tool."""
    server = Server("spool", instructions=instructions)
    tools = []
    for name, method in agent.tools.items():
        schema = Tool.from_function(method).parameters
        schema["additionalProperties"] = False
        tools.append(
            types.Tool(name=name, description=method.__doc__, inputSchema=schema)
        )

    @server.list_tools()
    async def list_tools():
        return tools

    @server.call_tool()
    async def call(name, arguments):
        try:
            result = await agent.call(name, **arguments)
        except (httpx.HTTPError, Unavailable):
            raise ValueError(
                "Market data unavailable. Check the contract or retry later."
            ) from None
        return [
            types.TextContent(type="text", text=json.dumps(result, ensure_ascii=False))
        ]

    return server


class SocketText:
    """Adapt a Unix stream to the SDK's newline-delimited stdio transport."""

    def __init__(self, reader, writer):
        self.reader = reader
        self.writer = writer

    async def __aiter__(self):
        async for line in self.reader:
            yield line.decode("utf-8")

    async def write(self, text):
        self.writer.write(text.encode("utf-8"))

    async def flush(self):
        await self.writer.drain()


async def session(server, reader, writer):
    stream = SocketText(reader, writer)
    try:
        async with stdio_server(stream, stream) as (incoming, outgoing):
            await server.run(incoming, outgoing, server.create_initialization_options())
    finally:
        writer.close()
        await writer.wait_closed()


@asynccontextmanager
async def bridge(agents, directory=SOCKETS, *, instructions=""):
    """One private socket per agent. Refuse to take over an existing bridge."""
    if any(not re.fullmatch(r"[a-zA-Z0-9_-]{1,40}", name) for name in agents):
        raise ValueError(
            "Use letters, numbers, underscores and hyphens in agent IDs (1–40)"
        )
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    async with AsyncExitStack() as stack:
        stack.callback(directory.rmdir)
        for name, agent in agents.items():
            path = directory / (name + ".sock")
            server = server_for(
                agent, f"You are {name}. Members: {', '.join(agents)}. {instructions}"
            )
            listener = await asyncio.start_unix_server(
                partial(session, server), path=path, limit=1048576
            )
            stack.callback(path.unlink, missing_ok=True)
            await stack.enter_async_context(listener)
        yield


async def main(args):
    replay = Replay(args.snapshot)
    market = replay.market
    async with httpx.AsyncClient(timeout=25) as http:
        if args.live:
            data = MarketData(http)
            market = await data.verify(market)
            mode = "Live Polymarket"
        else:
            data = replay
            mode = "Recorded snapshot, 24h history only"
        instructions = (
            f"Boards: research, pricing. {mode}. {market['question']} {market['url']}"
        )
        async with (
            swarm(
                args.agents,
                harness=PolymarketHarness,
                market=market,
                data=data,
                boards=["research", "pricing"],
            ) as agents,
            bridge(agents, instructions=instructions),
        ):
            print(
                f"{instructions}\nReady for {', '.join(agents)}. Press Ctrl+C to close.",
                flush=True,
            )
            stopped = asyncio.Event()
            asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stopped.set)
            await stopped.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", nargs="+", default=CLIENTS)
    parser.add_argument("--snapshot", type=Path, default=ROOT / "examples/nvda.json")
    parser.add_argument(
        "--live", action="store_true", help="Verify the contract and read fresh data"
    )
    try:
        asyncio.run(main(parser.parse_args()))
    except KeyboardInterrupt:
        pass
    except FileExistsError:
        parser.error(
            f"{SOCKETS} already exists. Stop the existing bridge or remove stale sockets."
        )
