"""Share a local Spool run with stdio MCP clients under the same Unix account."""

import argparse
import asyncio
import json
import os
import re
import signal
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

import httpx
import yaml
from mcp import types
from mcp.server import Server
from mcp.server.fastmcp.tools import Tool
from mcp.server.stdio import stdio_server

from .data import MarketData, Replay, Unavailable
from .harness import ROOT, PolymarketHarness, swarm
from .jobs import SwarmHarness, SwarmJobs
from .models import LocalModels
from .roles import PeerRole
from .runner import ProtocolCatalog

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
        except (PermissionError, Unavailable) as exc:
            raise ValueError(str(exc)) from None
        except httpx.HTTPError:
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


@asynccontextmanager
async def listen(server, path):
    clients = set()
    closing = False

    async def session(reader, writer):
        stream = SocketText(reader, writer)
        try:
            async with stdio_server(stream, stream) as (incoming, outgoing):
                await server.run(
                    incoming, outgoing, server.create_initialization_options()
                )
        finally:
            clients.discard(writer)
            writer.close()
            await writer.wait_closed()

    def connect(reader, writer):
        if closing:
            # Accept may have been queued before the listener was closed.
            writer.close()
            return
        clients.add(writer)
        return session(reader, writer)

    listener = await asyncio.start_unix_server(connect, path=path, limit=1048576)
    try:
        yield
    finally:
        closing = True
        listener.close()
        # Background gateways can keep a stdio relay open after the CLI exits.
        # Close accepted streams before waiting for the listener to drain.
        for writer in clients:
            writer.close()
        try:
            await listener.wait_closed()
        finally:
            path.unlink(missing_ok=True)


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
            await stack.enter_async_context(listen(server, path))
        yield


async def main(args):
    replay = Replay(args.snapshot)
    market = replay.market
    async with httpx.AsyncClient(timeout=25) as http, AsyncExitStack() as stack:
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
        options = {}
        if args.protocols:
            config = yaml.safe_load(args.config.read_text())["chat"]
            endpoint = os.getenv("VLLM_BASE_URL")
            local = None if endpoint else LocalModels()
            catalog = ProtocolCatalog(
                config,
                endpoint or local.url(PeerRole.model),
                local=local,
                model=os.getenv("SPOOL_MODEL", PeerRole.model),
            )
            jobs = SwarmJobs(catalog, args.snapshot, live=args.live)
            stack.push_async_callback(jobs.close)
            options["jobs"] = jobs
            names = [
                k
                for k, v in catalog.options.items()
                if not (v.get("disabled") or v.get("unavailable"))
            ]
            instructions += f" Swarm protocols: {', '.join(names) or 'none available'}. Default: {catalog.default}."
        async with (
            swarm(
                args.agents,
                harness=SwarmHarness if args.protocols else PolymarketHarness,
                market=market,
                data=data,
                boards=["research", "pricing"],
                **options,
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
    parser.add_argument(
        "--protocols",
        action="store_true",
        help="Allow clients to start model-backed swarms using the host's YAML configuration.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "swarm.yaml",
        help="Trusted host settings for --protocols",
    )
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
