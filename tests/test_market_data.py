"""Exercise the public read-only market provider against canned HTTP responses."""

import asyncio
import tempfile
import unittest
from functools import partial
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

from scripts import check_fan_in
from spool import benchmark
from spool.data import (
    CLOB,
    GAMMA,
    HISTORY,
    MarketData,
    Replay,
    Unavailable,
    Window,
    contract,
)
from spool.research import capture

NOW = 1_800_000_000
RAW = {
    "id": "42",
    "question": "Will NVIDIA (NVDA) exceed the revenue target?",
    "slug": "nvda-quarter",
    "description": "Quarterly data center revenue.",
    "active": True,
    "acceptingOrders": True,
    "endDate": "2099-01-01T00:00:00Z",
    "outcomes": '["No","Yes"]',
    "clobTokenIds": '["7","8"]',
    "bestBid": "0.46",
    "bestAsk": "0.48",
    "volume24hr": 100,
}
EVENT = {"slug": "earnings", "markets": [RAW]}
MARKET = contract(RAW, EVENT)
BOOK = {
    "asset_id": "8",
    "timestamp": NOW * 1000,
    "bids": [{"price": ".46", "size": 7}],
    "asks": [{"price": ".48", "size": 8}],
}


class MarketDataTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.clock = self.enterContext(patch("spool.data.time"))
        self.clock.time.return_value = NOW
        self.clock.monotonic.return_value = 0
        self.responses = {
            GAMMA + "/events": [EVENT],
            GAMMA + "/events/slug/earnings": EVENT,
            GAMMA + "/markets/42": RAW,
            CLOB + "/book": BOOK,
            HISTORY: {
                "data": [{"timestamp": i, "price": ".47"} for i in reversed(range(20))]
            },
        }
        self.calls = []

        def respond(request):
            self.assertEqual(request.method, "GET")
            url = str(request.url.copy_with(query=None))
            self.calls.append((url, dict(request.url.params)))
            return httpx.Response(200, json=self.responses[url])

        self.transport = httpx.MockTransport(respond)
        client = await self.enterAsyncContext(
            httpx.AsyncClient(transport=self.transport)
        )
        self.data = MarketData(client)

    async def test_discovery_filters_unusable_contracts_and_selects_yes(self):
        excluded = [
            {"closed": True},
            {"active": False},
            {"acceptingOrders": False},
            {"archived": True},
            {"endDate": "2000-01-01T00:00:00Z"},
            {"outcomes": '["Up","Down"]'},
            {"question": "Will an index rise?"},
            {"clobTokenIds": ["only-one"]},
            {"bestBid": 0.7},
            {"bestBid": 0.001, "bestAsk": 0.02},
            {"bestAsk": 0.95},
            {"outcomes": "broken"},
        ]
        event = {**EVENT, "markets": [dict(RAW, **changes) for changes in excluded]}
        self.responses[GAMMA + "/events"] = [event]
        with self.assertRaises(Unavailable):
            await self.data.markets()
        event["markets"].append(RAW)
        (market,) = await self.data.markets()
        self.assertEqual(market["token"], "8")
        self.assertEqual(
            market["url"], "https://polymarket.com/event/earnings/nvda-quarter"
        )
        self.assertEqual(self.calls[0][1]["tag_slug"], "stocks")
        self.assertEqual(await self.data.markets(), [market])
        self.assertEqual(len(self.calls), 2)

    async def test_resolve_and_reverify_before_spending_inference(self):
        for link in (
            "http://polymarket.com/event/earnings",
            "https://example.org/event/earnings",
            "https://polymarket.com/invalid/other",
            MARKET["url"] + "/extra",
        ):
            with self.subTest(link=link), self.assertRaises(ValueError):
                await self.data.from_link(link)
        self.assertFalse(self.calls)
        event_url = MARKET["url"].rsplit("/", 1)[0]
        self.assertEqual(await self.data.from_link(event_url), MARKET)
        self.responses[GAMMA + "/events/slug/earnings"] = {
            **EVENT,
            "markets": [{**RAW, "slug": "other"}, RAW],
        }
        with self.assertRaisesRegex(ValueError, "several"):
            await self.data.from_link(event_url)
        self.assertEqual(await self.data.from_link(MARKET["url"]), MARKET)
        with self.assertRaises(Unavailable):
            await self.data.from_link(event_url + "/missing")
        self.responses[GAMMA + "/events/slug/earnings"] = {**EVENT, "slug": "other"}
        with self.assertRaises(Unavailable):
            await self.data.from_link(event_url)
        for changes in ({"closed": True}, {"id": "45"}, {"clobTokenIds": ["7", "9"]}):
            self.responses[GAMMA + "/markets/42"] = dict(RAW, **changes)
            with self.assertRaises(Unavailable):
                await self.data.verify(MARKET)

    async def test_history_buckets_sorted_filtered_and_cached_separately(self):
        self.responses[HISTORY] = {
            "data": [
                {"timestamp": 2, "price": "1"},
                {"timestamp": 1, "price": 0},
                {"timestamp": 3, "price": None},
                {"timestamp": 4, "price": 1.1},
            ]
        }
        for hours, interval, bucket in (
            (1, "1h", 60),
            (6, "6h", 120),
            (24, "1d", 300),
            (168, "1w", 1800),
        ):
            for _ in range(2):
                self.assertEqual(
                    await self.data.history(MARKET, hours), ((1000, 0.0), (2000, 1.0))
                )
            self.assertEqual(
                self.calls[-1],
                (
                    HISTORY,
                    {
                        "token_id": "8",
                        "interval": interval,
                        "bucket_seconds": str(bucket),
                    },
                ),
            )
        self.assertEqual(len(self.calls), 4)

    async def test_one_thousand_readers_share_one_book_and_one_history(self):
        # Avoid collecting thousands of asyncio allocation traces for this batch.
        loop = asyncio.get_running_loop()
        self.addCleanup(loop.set_debug, loop.get_debug())
        loop.set_debug(False)
        with patch.object(
            httpx, "AsyncClient", partial(httpx.AsyncClient, transport=self.transport)
        ):
            await check_fan_in.main()
        self.assertCountEqual(
            [url for url, _ in self.calls], [GAMMA + "/events", CLOB + "/book", HISTORY]
        )

    async def test_benchmark_capture_selects_id_and_preserves_existing_snapshot(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(
                httpx,
                "AsyncClient",
                partial(httpx.AsyncClient, transport=self.transport),
            ),
        ):
            path = Path(tmp) / "snapshot.json"
            with self.assertRaisesRegex(ValueError, "No active stock contract"):
                await benchmark.capture(path, "404")
            self.assertFalse(path.exists())
            await benchmark.capture(path, "42")
            self.assertEqual(Replay(path).market, MARKET)
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                await benchmark.capture(path, "42")
            self.assertEqual(path.read_bytes(), before)

    async def test_capture_is_replayable_and_rejects_sparse_history(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "spool.research.httpx.AsyncClient",
                return_value=httpx.AsyncClient(transport=self.transport),
            ),
        ):
            path = Path(tmp) / "market.json"
            await capture(path, MARKET)
            replay = Replay(path)
            self.assertEqual((await replay.quote(MARKET))["yes"], 0.47)
            self.assertEqual(len(await replay.history(MARKET)), 20)
            self.assertIn((CLOB + "/book", {"token_id": "8"}), self.calls)
        self.responses[HISTORY] = {"data": []}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "spool.research.httpx.AsyncClient",
                return_value=httpx.AsyncClient(transport=self.transport),
            ),
        ):
            path = Path(tmp) / "market.json"
            with self.assertRaisesRegex(ValueError, "Insufficient"):
                await capture(path, MARKET)
            self.assertFalse(path.exists())

    async def test_cancelled_reader_does_not_cancel_other_readers_or_cache_a_failure(
        self,
    ):
        started, release = asyncio.Event(), asyncio.Event()
        requests = 0

        async def serve(request):
            nonlocal requests
            requests += 1
            started.set()
            await release.wait()
            return httpx.Response(429 if requests == 1 else 200, json=BOOK)

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client,
            asyncio.timeout(5),
        ):
            data = MarketData(client)
            a = asyncio.create_task(data.book(MARKET))
            await started.wait()
            b = asyncio.create_task(data.book(MARKET))
            await asyncio.sleep(0)
            a.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await a
            release.set()
            with self.assertRaisesRegex(Unavailable, "clob.polymarket.com"):
                await b
            self.assertEqual(requests, 1)
            self.assertEqual((await data.quote(MARKET))["yes"], 0.47)
            await data.book(MARKET)
            self.assertEqual(requests, 2)
            self.clock.monotonic.return_value = 4
            await data.book(MARKET)
            self.assertEqual(requests, 3)

    async def test_sliding_budget_reopens_after_ten_seconds(self):
        budget = Window(2)
        await budget.acquire()
        self.clock.monotonic.return_value = 3
        await budget.acquire()
        self.clock.monotonic.side_effect = [4, 10]
        with patch("spool.data.asyncio.sleep", new_callable=AsyncMock) as sleep:
            await budget.acquire()
            sleep.assert_awaited_once_with(6)
