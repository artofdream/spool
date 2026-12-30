"""Run the scout and reviewer tutorial on recorded NVIDIA data with real models."""

import asyncio
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from spool.data import Replay
from spool.models import LocalModels
from spool.research import MARKET
from spool.runner import ProtocolCatalog

CONFIG = Path(__file__).with_suffix(".yaml")


async def main():
    chat = yaml.safe_load(CONFIG.read_text())["chat"]
    endpoint = os.getenv("VLLM_BASE_URL")
    local = None if endpoint else LocalModels()
    catalog = ProtocolCatalog(
        chat,
        endpoint or local.url(chat["relay"]["roles"]["reviewer"]["model"]),
        local=local,
    )
    protocol = catalog.select("relay")

    def progress(stage, done, total):
        if done == total:
            print(f"{stage} {done}/{total}", flush=True)

    try:
        if local:
            await local.ready(protocol.models.values())
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            snapshot = path / "snapshot.json"
            snapshot.write_bytes(MARKET.read_bytes())
            data = Replay(snapshot)
            question = data.market["question"]
            print(question, flush=True)
            run, board = await catalog.execute(
                protocol, protocol.agents, path, data, question, "", progress
            )
            for key, probability in sorted(board.answers.items()):
                print(f"{key} · {probability}% YES")
            print(f"{run['stats']['count']} votes · {run['stats']['mean']:g}% mean YES")
    finally:
        if local:
            await local.close()


if __name__ == "__main__":
    asyncio.run(main())
