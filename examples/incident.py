"""Investigate an incident with any Spool protocol. Use --offline for a scripted check."""

import argparse
import asyncio
from pathlib import Path

from spool import Swarm, Task, tool


class ResearchTask(Task):
    question = "What is the most likely cause of the checkout failure?"
    choices = ("database limit", "DNS failure", "expired certificate")
    evidence = "Errors started immediately after checkout scaled from 4 to 12 replicas."

    @tool
    async def read_log(self):
        return (
            "14:02 DNS lookup succeeded. TLS certificate valid. "
            "14:03 postgres: remaining connection slots are reserved for administrators. "
            "14:03 checkout: 100/100 application connections in use. New connections rejected."
        )

    async def evaluate(self, answer):
        diagnosis = answer.partition(".")[0]
        return diagnosis.strip().casefold() == "database limit"


async def main(args):
    async def run(endpoint=None):
        swarm = Swarm(protocol=args.protocol, agents=args.agents, base_url=endpoint)
        result = await swarm.run(ResearchTask(), output=args.output)
        print("Answer:", result.answer)
        print("Correct:", result.evaluation)
        print("Agents:", result.details["agents"])
        print("Tool calls:", result.details["tools"])

    if args.offline:
        from .scripted import scripted_server

        print("Offline check with scripted model responses.")
        async with scripted_server() as server:
            await run(str(server.make_url("/v1")))
    else:
        await run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", default="recursive")
    parser.add_argument(
        "--agents", type=int, help="Override this protocol's population setting."
    )
    parser.add_argument("--output", type=Path, help="Keep logs in a new directory.")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use scripted replies, no model required.",
    )
    asyncio.run(main(parser.parse_args()))
