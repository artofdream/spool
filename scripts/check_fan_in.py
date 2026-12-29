"""Count the upstream requests made by 1,000 local harnesses on a single market."""

import asyncio
from collections import Counter

import httpx

from spool.data import MarketData
from spool.harness import PolymarketHarness


async def main():
    hits = Counter()

    async def count(request):
        hits[request.url.path] += 1

    async with httpx.AsyncClient(event_hooks={"request": [count]}, timeout=25) as http:
        data = MarketData(http)
        market = (await data.markets())[0]
        print("Contract:", market["question"])
        print("Discovery:", dict(hits))
        hits.clear()

        async def forecast_inputs(index):
            agent = PolymarketHarness(str(index), None, market, data)
            return await asyncio.gather(
                agent.call("get_market_price"),
                agent.call("get_order_book"),
                agent.call("get_price_history", hours=24),
            )

        batch = await asyncio.gather(*(forecast_inputs(i) for i in range(1000)))
        print("Readers:", len(batch), "Requests:", dict(hits))
        print("Snapshot:", batch[0][0], "history points:", len(batch[0][2]))
        assert all(v == batch[0] for v in batch)
        assert hits == {"/book": 1, "/v2/prices-history": 1}


if __name__ == "__main__":
    asyncio.run(main())
