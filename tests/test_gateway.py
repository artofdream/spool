"""Concurrent calls across the real pipe, Rust router and loopback model endpoint."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import TestServer

from spool.harness import Harness, Spool

POLICY = {
    "boards": ["research"],
    "max_sends": 4,
    "max_read": 4,
    "max_chars": 100,
    "max_recipients": 1,
}


class GatewayTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.log = Path(self.enterContext(tempfile.TemporaryDirectory())) / "log.jsonl"
        self.started, self.release = asyncio.Event(), asyncio.Event()
        self.calls = []
        self.active = self.peak = 0
        app = web.Application()
        app.router.add_post("/v1/chat/completions", self.serve)
        server = await self.enterAsyncContext(TestServer(app))
        self.url = str(server.make_url("/v1"))

    async def serve(self, request):
        body = await request.json()
        tag = body["tag"]
        self.calls.append((body["model"], tag))
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            if tag == "hold":
                self.started.set()
                await self.release.wait()
            if tag == "overloaded":
                return web.Response(status=503)
            if tag == "invalid":
                return web.Response(text="bad JSON")
            if tag == "missing":
                return web.json_response({"choices": []})
            return web.json_response({"choices": [{"message": {"content": tag}}]})
        finally:
            self.active -= 1

    def start(self, slots=2):
        routes = {"small": self.url, "large": self.url + "/"}
        return Spool.start(
            self.log, ["a", "b"], POLICY, self.url, model_routes=routes, slots=slots
        )

    async def chat(self, bus, tag, model="small", owner="a"):
        return await bus.request(owner, "chat", body={"model": model, "tag": tag})

    async def test_one_shared_slot_per_endpoint_even_across_models(self):
        async with asyncio.timeout(10), self.start(slots=1) as bus:
            first = asyncio.create_task(self.chat(bus, "hold"))
            await self.started.wait()
            try:
                queued = asyncio.create_task(self.chat(bus, "next", "large", "b"))
                await asyncio.sleep(0)
                # A round trip on the same pipe acts as a barrier while inference waits.
                await Harness("b", bus).send_message(
                    "still responsive", recipient_ids=["a"]
                )
                self.assertEqual(
                    (await Harness("a", bus).read_inbox())[0]["sender"], "b"
                )
                self.assertEqual(self.calls, [("small", "hold")])
            finally:
                self.release.set()
            self.assertEqual(await asyncio.gather(first, queued), ["hold", "next"])
            self.assertEqual(self.peak, 1)

    async def test_cancelled_call_and_late_reply_cannot_steal_other_responses(self):
        async with asyncio.timeout(10), self.start() as bus:
            held = asyncio.create_task(self.chat(bus, "hold"))
            await self.started.wait()
            try:
                self.assertEqual(await self.chat(bus, "faster", "large"), "faster")
                held.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await held
                self.assertFalse(bus.waiting)
            finally:
                self.release.set()
            tags = [str(i) for i in range(16)]
            self.assertEqual(
                await asyncio.gather(*(self.chat(bus, t) for t in tags)), tags
            )
            self.assertFalse(bus.waiting)
            self.assertEqual(self.peak, 2)

    async def test_failures_release_slots_and_never_deliver_a_vote(self):
        async with asyncio.timeout(10), self.start(slots=1) as bus:
            with self.assertRaisesRegex(ValueError, "no inference route"):
                await self.chat(bus, "bad", "absent")
            with self.assertRaisesRegex(ValueError, "unknown agent"):
                await self.chat(bus, "bad", owner="unknown")
            self.assertFalse(self.calls)
            for tag in ("overloaded", "invalid", "missing"):
                with (
                    self.subTest(tag=tag),
                    self.assertRaisesRegex(RuntimeError, "inference"),
                ):
                    await self.chat(bus, tag)
                self.assertEqual(await self.chat(bus, "recovered"), "recovered")
            self.assertEqual(self.log.read_bytes(), b"")

    async def test_router_exit_unblocks_pending_and_future_requests(self):
        async with asyncio.timeout(10), self.start() as bus:
            pending = asyncio.create_task(self.chat(bus, "hold"))
            await self.started.wait()
            try:
                bus.process.terminate()
                await bus.process.wait()
                with self.assertRaisesRegex(RuntimeError, "process stopped"):
                    await pending
                with self.assertRaisesRegex(RuntimeError, "process stopped"):
                    await self.chat(bus, "again")
                self.assertFalse(bus.waiting)
            finally:
                self.release.set()

    async def test_existing_log_is_never_truncated(self):
        saved = json.dumps({"prior": "keep me"}) + "\n"
        self.log.write_text(saved)
        with self.assertRaisesRegex(RuntimeError, "startup failed"):
            async with self.start():
                self.fail("Reused a previous run's log")
        self.assertEqual(self.log.read_text(), saved)
