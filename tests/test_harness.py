import asyncio
import json
import shutil
import tempfile
import unittest
from contextlib import AsyncExitStack
from importlib.util import find_spec
from pathlib import Path

from examples.earnings import SNAPSHOT, EarningsHarness, conversation
from spool import Harness, swarm, tool
from spool.data import Replay
from spool.harness import ROOT


class HarnessTests(unittest.IsolatedAsyncioTestCase):
    async def test_example(self):
        scope, quote, threshold, question, reply = await conversation()
        self.assertEqual(scope["board"], "research")
        self.assertEqual(question["recipient_ids"], [threshold["sender"]])
        self.assertEqual(reply["sender"], threshold["sender"])
        self.assertIsNone(question["board"])
        self.assertEqual(reply["recipient_ids"], [question["sender"]])
        self.assertIsNone(reply["board"])
        self.assertEqual(quote["board"], "pricing")
        self.assertIn("51¢", quote["message"])
        self.assertIn("4¢", quote["message"])

    async def test_extension_and_send_limit(self):
        class Counter(Harness):
            @tool
            async def unread(self, after_id: int = 0):
                return len(await self.read_inbox(after_id))

            async def private(self):
                raise AssertionError

        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "log.jsonl"
            async with swarm(
                ["a", "b"], harness=Counter, log=log, max_sends=1
            ) as agents:
                await agents["a"].call(
                    "send_message", message="Hi", recipient_ids=["b"]
                )
                with self.assertRaisesRegex(ValueError, "budget exceeded"):
                    await agents["a"].call(
                        "send_message", message="Again", board="research"
                    )
                self.assertEqual(await agents["b"].call("unread"), 1)
                self.assertEqual(await agents["b"].call("unread", after_id=1), 0)
                with self.assertRaisesRegex(ValueError, "unavailable"):
                    await agents["a"].call("private")
            self.assertEqual(json.loads(log.read_text())["sender"], "a")

    async def test_snapshot_history(self):
        data = Replay(SNAPSHOT)
        self.assertTrue(await data.history(data.market))
        with self.assertRaises(ValueError):
            await data.history(data.market, 1)


@unittest.skipUnless(find_spec("mcp"), "install requirements-mcp.txt")
class ClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_clients_share_the_rust_bus(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        from spool.bridge import bridge

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            wrapper = base / "scripts" / "spool-mcp"
            wrapper.parent.mkdir()
            shutil.copy(ROOT / "scripts" / "spool-mcp", wrapper)
            directory = base / "runs" / "mcp"
            data = Replay(SNAPSHOT)
            async with (
                swarm(
                    ["a", "b"], harness=EarningsHarness, market=data.market, data=data
                ) as agents,
                bridge(agents, directory),
                AsyncExitStack() as stack,
            ):

                async def connect(agent):
                    streams = await stack.enter_async_context(
                        stdio_client(
                            StdioServerParameters(command=str(wrapper), args=[agent])
                        )
                    )
                    client = await stack.enter_async_context(ClientSession(*streams))
                    await client.initialize()
                    return client

                a, b = await connect("a"), await connect("b")
                self.assertEqual(
                    {t.name for t in (await a.list_tools()).tools},
                    set(agents["a"].tools),
                )

                async def call(client, name, **args):
                    result = await client.call_tool(name, args)
                    self.assertFalse(result.isError, result.content)
                    return json.loads(result.content[0].text)

                self.assertEqual(await call(a, "get_spread"), 4)
                self.assertEqual((await call(b, "get_market_price"))["yes"], 0.51)
                await call(a, "send_message", recipient_ids=["b"], message="One")
                self.assertEqual(await call(a, "read_inbox"), [])
                self.assertEqual((await call(b, "read_inbox"))[0]["sender"], "a")
                await call(b, "send_message", board="research", message="Two")
                self.assertEqual(
                    (await call(a, "read_message_boards"))[0]["message"], "Two"
                )
                bad = await a.call_tool(
                    "send_message", {"agent": "b", "message": "Hi", "board": "research"}
                )
                self.assertTrue(bad.isError)
                with self.assertRaises(FileExistsError):
                    async with bridge(agents, directory):
                        self.fail("Duplicate bridge accepted")
            self.assertFalse(directory.exists())

    async def test_idle_client_does_not_block_shutdown(self):
        from spool.bridge import bridge

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "mcp"
            async with asyncio.timeout(5):
                async with bridge({"reader": Harness("reader", None)}, directory):
                    reader, writer = await asyncio.open_unix_connection(
                        directory / "reader.sock"
                    )
                    self.addAsyncCleanup(writer.wait_closed)
                    self.addCleanup(writer.close)
                    await asyncio.sleep(0)
                self.assertEqual(await reader.read(), b"")
                self.assertFalse(directory.exists())

    async def test_identity_is_a_safe_filename(self):
        from spool.bridge import bridge

        with self.assertRaises(ValueError):
            async with bridge({"../abc": None}):
                self.fail("Path accepted")
