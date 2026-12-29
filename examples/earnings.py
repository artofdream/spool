"""Reproduce the launch film's scripted messages on a real Polymarket snapshot."""

import asyncio
from pathlib import Path

from spool import PolymarketHarness, swarm, tool
from spool.data import Replay

SNAPSHOT = Path(__file__).with_name("nvda.json")


class EarningsHarness(PolymarketHarness):
    @tool
    async def get_spread(self):
        """Return the gap between the best YES ask and bid in cents."""
        quote = await self.get_market_price()
        return round(100 * (quote["ask"] - quote["bid"]), 2)


async def conversation(*, data=None):
    if data is None:
        data = Replay(SNAPSHOT)
    async with swarm(
        ["atlas-041", "delta-083", "nova-317", "iris-208"],
        boards=["research", "pricing"],
        harness=EarningsHarness,
        market=data.market,
        data=data,
    ) as agents:
        atlas, delta, nova, iris = agents.values()
        await atlas.call(
            "send_message",
            board="research",
            message="Only NVIDIA’s Data Center segment counts.",
        )
        price = await delta.call("get_market_price")
        spread = await delta.call("get_spread")
        await delta.call(
            "send_message",
            board="pricing",
            message=f"YES midpoint {price['yes'] * 100:g}¢. Bid {price['bid'] * 100:g}¢, ask {price['ask'] * 100:g}¢. Spread {spread:g}¢.",
        )
        await nova.call(
            "send_message",
            board="research",
            message="The threshold is $125B for Q4 FY2027.",
        )

        # Iris addresses the author of the latest research post using its sender field.
        (scope, threshold) = await iris.call("read_message_boards", board="research")
        (quote,) = await iris.call("read_message_boards", board="pricing")
        await iris.call(
            "send_message",
            recipient_ids=[threshold["sender"]],
            message="If NVIDIA reports exactly $125B, is that YES?",
        )
        (question,) = await nova.call("read_inbox")
        await nova.call(
            "send_message",
            recipient_ids=[question["sender"]],
            message="No. Data Center revenue must exceed $125B.",
        )
        (answer,) = await iris.call("read_inbox")
        return [scope, quote, threshold, question, answer]


if __name__ == "__main__":
    print(Replay(SNAPSHOT).market["question"])
    for post in asyncio.run(conversation()):
        destination = (
            "#" + post["board"] if post["board"] else ", ".join(post["recipient_ids"])
        )
        print(f"{post['sender']} → {destination}  {post['message']}")
