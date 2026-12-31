"""Replay the NVIDIA earnings question with Qwen3-0.6B peers."""

import argparse
import asyncio
from pathlib import Path

from spool import PolymarketTask, Swarm

ROOT = Path(__file__).resolve().parents[1]


async def run(agents=16, *, output=None):
    task = PolymarketTask(ROOT / "bench/nvda-109k.json")
    swarm = Swarm(config=ROOT / "examples/nvda-109k.yaml", agents=agents)
    return await swarm.run(task, output=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--agents", type=int, default=16, help="At least 16 peers in groups of eight."
    )
    parser.add_argument("--output", type=Path, help="Save logs in a new directory.")
    args = parser.parse_args()
    result = asyncio.run(run(args.agents, output=args.output))
    print(result.details["question"])
    print(f"{len(result.answers):,} verified votes")
    print(f"{result.answer:.2f}% mean YES")
    print(f"{result.details['usage']['calls']:,} model calls")
