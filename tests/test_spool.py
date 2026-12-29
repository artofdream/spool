import asyncio
import json
import tempfile
import time
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import httpx
import yaml
from aiohttp import web
from aiohttp.test_utils import TestServer

from spool.benchmark import DEFAULT_SNAPSHOT, Replay, capacity, measure
from spool.data import MarketData, Unavailable, active, parse_book
from spool.harness import ROOT, Harness, PolymarketHarness, Spool

CONFIG = yaml.safe_load((ROOT / "swarm.yaml").read_text())


class MarketTests(unittest.IsolatedAsyncioTestCase):
    async def test_coalesce_and_isolate(self):
        requests = Counter()

        async def serve(req):
            requests[req.url.path] += 1
            await asyncio.sleep(0.005)
            self.assertEqual(req.method, "GET")
            if req.url.path == "/book":
                return httpx.Response(
                    200,
                    json={
                        "asset_id": "token",
                        "timestamp": int(time.time() * 1000),
                        "bids": [
                            {"price": ".4", "size": 12},
                            {"price": ".5", "size": 1},
                        ],
                        "asks": [
                            {"price": ".7", "size": 3},
                            {"price": ".6", "size": 1},
                        ],
                    },
                )
            return httpx.Response(200, json={"data": [{"timestamp": 50, "price": 0.5}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
            data = MarketData(client)
            m = {"id": "a", "token": "token", "end": "2099-01-01T00:00:00Z"}
            a = PolymarketHarness("test", None, m, data)
            self.assertEqual(
                set(a.tools),
                {
                    "get_order_book",
                    "get_market_price",
                    "get_price_history",
                    "read_inbox",
                    "read_message_boards",
                    "send_message",
                },
            )
            results = await asyncio.gather(
                *(a.call("get_market_price") for _ in range(1000))
            )
            results[0]["yes"] = 0
            self.assertTrue(all(r["yes"] == 0.55 for r in results[1:]))
            self.assertEqual((await a.call("get_order_book"))["bid"], 0.5)
            self.assertEqual(await a.call("get_price_history"), ((50000, 0.5),))
            self.assertEqual(requests, {"/book": 1, "/v2/prices-history": 1})
            with self.assertRaises(TypeError):
                await a.call("get_market_price", market_id="other")
            with self.assertRaises(ValueError):
                await a.call("web_search", query="x")
            with self.assertRaises(ValueError):
                await a.call("get_price_history", hours=-1)
            with self.assertRaises(Unavailable):
                await data.quote({**m, "end": "2000-01-01T00:00:00Z"})
            self.assertFalse(
                active({"active": True, "acceptingOrders": True, "closed": True})
            )

    def test_reject_unknown_missing_and_stale_quotes(self):
        book = {
            "asset_id": "yes",
            "timestamp": 0,
            "asks": [{"price": 0.7, "size": 10}],
            "bids": [{"price": 0.4, "size": 1}],
        }
        for b in [
            book,
            {**book, "asset_id": "other"},
            {**book, "asks": []},
            {**book, "bids": []},
            {**book, "asks": [{"price": 0.3, "size": 1}]},
        ]:
            with self.assertRaises(Unavailable):
                parse_book(b, {"id": "demo", "token": "yes"})


class IntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_mailboxes_and_broadcast(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "events.jsonl"
            async with Spool.start(
                log, list("abcd"), CONFIG["policy"], "http://127.0.0.1:1/v1"
            ) as bus:
                a, b, c, dest = [Harness(key, bus) for key in "abcd"]
                with self.assertRaises(ValueError):
                    await a.call(
                        "send_message", message="Hi", recipient_ids=["b", "bad"]
                    )
                await a.call("send_message", message="Hi", recipient_ids=["b", "c"])
                await b.call("send_message", message="Hello", board="research")
                self.assertEqual(await dest.call("read_inbox"), [])
                self.assertEqual((await b.call("read_inbox"))[0]["message"], "Hi")
                self.assertEqual((await c.call("read_inbox"))[0]["sender"], "a")
                self.assertEqual(
                    (await dest.call("read_message_boards"))[0]["message"], "Hello"
                )
                with self.assertRaises(TypeError):
                    await a.call("read_inbox", agent="b")
            self.assertEqual(len(log.read_text().splitlines()), 2)

    async def test_two_replicas_both_rounds(self):
        seen = [[], []]
        peak = [0, 0]
        outstanding = [0, 0]

        def endpoint(index):
            async def reply(req):
                outstanding[index] += 1
                peak[index] = max(peak[index], outstanding[index])
                body = await req.json()
                seen[index].append(body["messages"][-1]["content"])
                await asyncio.sleep(0.005)
                outstanding[index] -= 1
                return web.json_response(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {"probability": 52, "reason": "A test vote."}
                                    )
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 128, "completion_tokens": 12},
                    }
                )

            app = web.Application()
            app.router.add_post("/v1/chat/completions", reply)
            return TestServer(app)

        async with endpoint(0) as left, endpoint(1) as right:
            urls = ",".join(str(s.make_url("/v1")) for s in [left, right])
            with patch.dict("os.environ", {"VLLM_API_KEY": "test"}):
                sample = await measure(
                    Replay(DEFAULT_SNAPSHOT), CONFIG, 8, 1, 15, urls, "fake-model"
                )
            self.assertTrue(sample["passed"])
            self.assertEqual(sample["model_agents"], 8)
            self.assertEqual(sample["calls"], 16)
            self.assertEqual(sample["output_tokens"], 192)
            self.assertEqual(peak, [1, 1])
            for node, batch in enumerate(seen):
                self.assertEqual(len(batch), 8)
                for i in range(node, 8, 2):
                    self.assertTrue(any(f"-{i}. " in prompt for prompt in batch[:4]))
                    self.assertTrue(
                        any(f"-{i}. Your first" in prompt for prompt in batch[4:])
                    )
            self.assertTrue(all("Peer evidence" in req for req in seen[0][4:]))

    async def test_messages_control(self):
        r = await measure(
            Replay(DEFAULT_SNAPSHOT),
            CONFIG,
            12,
            4,
            15,
            "http://127.0.0.1:1/v1",
            "none",
            transport=True,
        )
        self.assertTrue(r["passed"])
        self.assertEqual(r["model_agents"], 0)
        self.assertEqual(r["tools"]["send_message"], 24)

    async def test_measured_capacity(self):
        for ceiling in [0, 3, 400, 1001, 4000]:
            tested = []

            async def trial(n, maximum=ceiling, attempts=tested):
                attempts.append(n)
                return n <= maximum

            cap = await capacity(trial, 500, 2000, 1)
            self.assertEqual(cap, min(2000, ceiling))
            if cap:
                self.assertIn(cap, tested)
