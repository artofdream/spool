"""Start the actual MCP CLI in an isolated checkout and connect through stdio."""

import asyncio
import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import AsyncExitStack, asynccontextmanager
from importlib.util import find_spec
from pathlib import Path

from aiohttp.test_utils import TestServer

from spool.harness import ROOT
from tests.fakes import model_app


@asynccontextmanager
async def host(root, endpoint):
    # The launcher and bridge locate sockets relative to the checkout. Never
    # open or replace a developer's runs/mcp, even when a bridge is running.
    (root / "spool").mkdir()
    for path in (ROOT / "spool").glob("*.py"):
        shutil.copy(path, root / "spool")
    for name in ("scripts/spool-mcp", "swarm.yaml", "examples/nvda.json"):
        (root / name).parent.mkdir(exist_ok=True)
        shutil.copy(ROOT / name, root / name)
    binary = Path(os.environ.get("SPOOL_BIN", ROOT / "target/debug/spool")).resolve()
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "spool.bridge",
        "--protocols",
        cwd=root,
        env={
            "PATH": os.environ["PATH"],
            "SPOOL_BIN": str(binary),
            "VLLM_BASE_URL": endpoint,
            "SPOOL_BACKEND": "vllm",
        },
        stdout=asyncio.subprocess.PIPE,
    )
    try:
        while line := await process.stdout.readline():
            if b"Ready for " in line:
                break
        else:
            raise RuntimeError("MCP host exited before starting")
        yield
    finally:
        if process.returncode is None:
            process.terminate()
        try:
            await asyncio.wait_for(process.wait(), 10)
        except TimeoutError:
            process.kill()
            await process.wait()
            raise
    if process.returncode:
        raise RuntimeError(f"Bridge stopped with code {process.returncode}")


@unittest.skipUnless(find_spec("mcp"), "install requirements-mcp.txt")
class BridgeCLITests(unittest.TestCase):
    def test_four_identities_across_five_protocols(self):
        with tempfile.TemporaryDirectory() as directory:
            asyncio.run(self.check_bridge(Path(directory)))

    async def check_bridge(self, root):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        async with (
            asyncio.timeout(120),
            TestServer(model_app()) as server,
            host(root, str(server.make_url("/v1"))),
            AsyncExitStack() as clients,
        ):
            sessions = {}
            for name in ("pi", "hermes", "openclaw", "opencode"):
                options = StdioServerParameters(
                    command=str(root / "scripts/spool-mcp"), args=[name]
                )
                pipes = await clients.enter_async_context(stdio_client(options))
                client = await clients.enter_async_context(ClientSession(*pipes))
                await client.initialize()
                tools = {tool.name for tool in (await client.list_tools()).tools}
                self.assertEqual(
                    tools,
                    {
                        "read_inbox",
                        "read_message_boards",
                        "send_message",
                        "get_price_history",
                        "get_order_book",
                        "get_market_price",
                        "ask_swarm",
                        "investigate",
                        "swarm_result",
                    },
                )
                sessions[name] = client

            async def call(client, tool, **args):
                result = await client.call_tool(tool, args)
                self.assertFalse(result.isError, result.content)
                return json.loads(result.content[0].text)

            await call(
                sessions["pi"],
                "send_message",
                recipient_ids=["hermes"],
                message="Check the book",
            )
            self.assertEqual(await call(sessions["opencode"], "read_inbox"), [])
            self.assertEqual(
                (await call(sessions["hermes"], "read_inbox"))[0]["sender"], "pi"
            )
            votes = {
                "peer_to_peer": 16,
                "hierarchical": 1,
                "debate": 8,
                "recursive": 1,
                "committee": 1,
            }
            for name, client in sessions.items():
                for protocol, total in votes.items():
                    with self.subTest(identity=name, protocol=protocol):
                        result = await call(
                            client,
                            "ask_swarm",
                            question="Will NVIDIA exceed the target?",
                            protocol=protocol,
                        )
                        key = result["id"]
                        while result["stage"] not in ("complete", "failed"):
                            result = await call(client, "swarm_result", run_id=key)
                        self.assertEqual(result["id"], key)
                        self.assertEqual(result["stage"], "complete")
                        self.assertEqual(result["source"], "replay")
                        self.assertEqual(result["protocol"], protocol)
                        self.assertEqual(result["stats"]["count"], total)
                        self.assertEqual(result["stats"]["mean"], 51)
            foreign = await sessions["pi"].call_tool("swarm_result", {"run_id": key})
            self.assertTrue(foreign.isError)
            investigation = await call(
                sessions["pi"],
                "investigate",
                question="Why did checkout fail?",
                evidence={"connections": "100/100", "DNS": "healthy"},
                choices=["database limit", "DNS failure"],
                protocol="debate",
            )
            while investigation["stage"] not in {"complete", "failed"}:
                investigation = await call(
                    sessions["pi"], "swarm_result", run_id=investigation["id"]
                )
            self.assertEqual(investigation["answer"], "database limit")
            self.assertNotIn("contract", investigation)
            foreign = await sessions["hermes"].call_tool(
                "swarm_result", {"run_id": investigation["id"]}
            )
            self.assertTrue(foreign.isError)
        self.assertFalse((root / "runs/mcp").exists())
