"""Read-only providers. No trading calls or user-provided endpoints."""

import asyncio
import json
import re
import time
from collections import deque
from datetime import datetime
from urllib.parse import urlsplit

import httpx

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
HISTORY = "https://data-api.polymarket.com/v2/prices-history"


# The Stocks tag includes ETFs, indices and macroeconomic contracts. Keep the
# demo universe explicit, but discover the current strikes and expiries at runtime.
COMPANIES = {
    "NVDA": "NVIDIA",
    "AAPL": "Apple",
    "TSLA": "Tesla",
    "MSFT": "Microsoft",
    "AMZN": "Amazon",
    "GOOGL": "Alphabet",
    "META": "Meta",
    "AMD": "AMD",
    "MU": "Micron",
    "PLTR": "Palantir",
    "INTC": "Intel",
    "NFLX": "Netflix",
    "COIN": "Coinbase",
    "SPCX": "SpaceX",
    "RKLB": "Rocket Lab",
    "ORCL": "Oracle",
    "AVGO": "Broadcom",
    "MSTR": "Strategy",
    "CRM": "Salesforce",
    "HOOD": "Robinhood",
    "ARM": "Arm Holdings",
    "TSM": "TSMC",
    "JPM": "JPMorgan",
    "UBER": "Uber",
}


class Unavailable(Exception):
    pass


def active(m):
    return (
        m.get("active")
        and m.get("acceptingOrders")
        and not m.get("closed")
        and not m.get("archived")
        and datetime.fromisoformat(m["endDate"]).timestamp() > time.time()
    )


def contract(m, event):
    if not active(m):
        return None
    question = m["question"]
    ticker = next(
        (
            symbol
            for symbol, company in COMPANIES.items()
            if f"({symbol})" in question
            or re.search(r"\b" + re.escape(company) + r"\b", question, re.IGNORECASE)
        ),
        None,
    )
    if not ticker:
        return None
    outcomes, tokens = (
        json.loads(m[key]) if isinstance(m[key], str) else m[key]
        for key in ("outcomes", "clobTokenIds")
    )
    if sorted(outcomes) != ["No", "Yes"] or len(tokens) != 2:
        return None
    bid, ask = float(m.get("bestBid") or 0), float(m.get("bestAsk") or 1)
    if not 0 < bid <= ask < 1:
        return None
    return {
        "id": m["id"],
        "token": tokens[outcomes.index("Yes")],
        "ticker": ticker,
        "company": COMPANIES[ticker],
        "question": question,
        "url": f"https://polymarket.com/event/{event['slug']}/{m['slug']}",
        "rules": m["description"],
        "end": m["endDate"],
        "volume": m.get("volume24hr", 0),
        "approx": (bid + ask) / 2,
        "spread": ask - bid,
    }


def parse_book(raw, market):
    if str(raw.get("asset_id")) != market["token"]:
        raise Unavailable("Order book does not match the selected contract.")

    def levels(side):
        return sorted(
            (
                (float(o["price"]), float(o["size"]))
                for o in raw[side]
                if float(o["size"]) > 0
            ),
            reverse=side == "bids",
        )[:5]

    bids, asks = levels("bids"), levels("asks")
    bid = bids[0][0] if bids else 0
    ask = asks[0][0] if asks else 1
    if not 0 < bid <= ask < 1:
        raise Unavailable("No two-sided YES quote. Choose another market.")
    ts = int(raw["timestamp"]) / 1000
    if abs(time.time() - ts) > 90:
        raise Unavailable("The order book is stale. Waiting for a fresh quote.")
    mid = (bid + ask) / 2
    return {
        "market_id": market["id"],
        "bids": tuple(bids),
        "asks": tuple(asks),
        "yes": round(mid, 6),
        "no": round(1 - mid, 6),
        "bid": bid,
        "ask": ask,
        "as_of": int(ts * 1000),
    }


class Window:
    """A sliding 10-second budget shared by all callers of one upstream route."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.starts = deque()

    async def acquire(self):
        while True:
            now = time.monotonic()
            while self.starts and self.starts[0] <= now - 10:
                self.starts.popleft()
            if len(self.starts) < self.capacity:
                self.starts.append(now)
                return
            await asyncio.sleep(self.starts[0] + 10 - now)


class MarketData:
    def __init__(self, http: httpx.AsyncClient):
        self.http = http
        self._cache = {}
        self._pending = {}
        self._slots = asyncio.Semaphore(8)
        self._budgets = {
            "book": Window(1200),
            "history": Window(160),
            "gamma": Window(240),
        }

    async def _cached(self, key, ttl, call):
        """Coalesce identical simultaneous calls without replaying failures or old quotes."""
        now = time.monotonic()
        if key in self._cache and self._cache[key][0] > now:
            return self._cache[key][1]
        if key not in self._pending:

            async def fill():
                try:
                    data = await call()
                    if len(self._cache) > 512:
                        self._cache.clear()
                    self._cache[key] = time.monotonic() + ttl, data
                    return data
                finally:
                    self._pending.pop(key, None)

            self._pending[key] = asyncio.create_task(fill())
        return await asyncio.shield(self._pending[key])

    async def _get(self, url, **params):
        try:
            key = (
                "book"
                if url.startswith(CLOB)
                else "history"
                if url == HISTORY
                else "gamma"
            )
            async with self._slots:
                await self._budgets[key].acquire()
                response = await self.http.get(url, params=params)
            response.raise_for_status()
            return response
        except httpx.HTTPError as error:
            raise Unavailable(
                f"{urlsplit(url).hostname} is unavailable. Please retry."
            ) from error

    async def markets(self):
        async def fetch():
            events = (
                await self._get(
                    GAMMA + "/events",
                    tag_slug="stocks",
                    active="true",
                    closed="false",
                    limit=100,
                    order="volume24hr",
                    ascending="false",
                )
            ).json()
            choices = []
            for event in events:
                for item in event.get("markets", []):
                    try:
                        m = contract(item, event)
                    except (KeyError, ValueError, TypeError):
                        continue
                    if m and 0.04 < m["approx"] < 0.96 and m["spread"] <= 0.20:
                        choices.append(m)
            if not choices:
                raise Unavailable("No active stock markets with two-sided quotes.")
            # Prefer a liquid, near-term stock price question as the first demo.
            return sorted(
                choices,
                key=lambda m: (
                    not (
                        m["ticker"] == "NVDA"
                        and "(HIGH)" in m["question"]
                        and m["volume"] > 50
                        and datetime.fromisoformat(m["end"]).timestamp() - time.time()
                        < 7 * 86400
                    ),
                    -m["volume"],
                    m["spread"],
                ),
            )

        return await self._cached("markets", 120, fetch)

    async def from_link(self, link):
        """Resolve a public event URL without ever requesting a caller-provided host."""
        url = urlsplit(link.strip())
        path = re.fullmatch(
            r"/event/([a-z0-9-]{1,220})(?:/([a-z0-9-]{1,220}))?/?", url.path
        )
        if (
            url.scheme != "https"
            or url.netloc not in ("polymarket.com", "www.polymarket.com")
            or not path
        ):
            raise ValueError("Use an HTTPS Polymarket event or market link.")
        event_slug, slug = path.groups()
        event = (await self._get(f"{GAMMA}/events/slug/{event_slug}")).json()
        if event.get("slug") != event_slug:
            raise Unavailable("Polymarket returned a different event.")
        markets = event["markets"]
        if not slug and len(markets) != 1:
            raise ValueError(
                "This event has several outcomes. Paste the link to one specific market."
            )
        for item in markets:
            if not slug or item["slug"] == slug:
                choice = contract(item, event)
                if choice:
                    return choice
        raise Unavailable(
            "Choose an active binary stock contract with a two-sided quote."
        )

    async def verify(self, market):
        current = (await self._get(f"{GAMMA}/markets/{market['id']}")).json()
        if not active(current):
            raise Unavailable(
                "This market has closed or paused. Select another contract."
            )
        checked = contract(current, {"slug": market["url"].split("/")[-2]})
        if (
            not checked
            or checked["token"] != market["token"]
            or checked["id"] != market["id"]
        ):
            raise Unavailable("Market changed. Please refresh the market list.")
        return checked

    async def quote(self, market):
        book = await self.book(market)
        return {
            key: value for key, value in book.items() if key not in ("bids", "asks")
        }

    async def book(self, market):
        if datetime.fromisoformat(market["end"]).timestamp() <= time.time():
            raise Unavailable("This contract has ended. Choose another market.")

        async def fetch():
            book = (await self._get(CLOB + "/book", token_id=market["token"])).json()
            return parse_book(book, market)

        return (await self._cached(("quote", market["token"]), 4, fetch)).copy()

    async def history(self, market, hours=24):
        periods = {1: ("1h", 60), 6: ("6h", 120), 24: ("1d", 300), 168: ("1w", 1800)}
        if type(hours) is not int or hours not in periods:
            raise ValueError("Choose 1, 6, 24 or 168 hours")

        async def fetch():
            interval, bucket = periods[hours]
            data = (
                await self._get(
                    HISTORY,
                    token_id=market["token"],
                    interval=interval,
                    bucket_seconds=bucket,
                )
            ).json()["data"]
            return tuple(
                sorted(
                    [
                        (int(p["timestamp"]) * 1000, float(p["price"]))
                        for p in data
                        if p.get("price") is not None and 0 <= float(p["price"]) <= 1
                    ]
                )
            )

        return await self._cached(("history", market["token"], hours), 60, fetch)


class Replay:
    """Read a captured Polymarket book and 24-hour history without network access."""

    def __init__(self, path):
        self.path = path
        doc = json.loads(path.read_text())
        self.market = doc["market"]
        self.snapshot = doc["book"]
        self.series = tuple(map(tuple, doc["history"]))
        if self.snapshot["market_id"] != self.market["id"]:
            raise ValueError("Snapshot belongs to another market")

    async def quote(self, market):
        return {k: v for k, v in self.snapshot.items() if k not in ("bids", "asks")}

    async def book(self, market):
        return self.snapshot

    async def history(self, market, hours=24):
        if hours != 24:
            raise ValueError("Only the 24-hour history is available in a replay")
        return self.series
