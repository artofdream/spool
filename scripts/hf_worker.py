"""Execute a packaged Spool chat configuration inside a single GPU job."""

import asyncio
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from spool.data import Replay
from spool.gpu import HuggingFace, devices_for, model_order
from spool.runner import ProtocolCatalog, parse_input

MARKER = "SPOOL_RESULT "


def plan(spec):
    catalog = ProtocolCatalog(spec["chat"], "http://127.0.0.1:18400/v1")
    names = spec["protocols"]
    if not names or len(set(names)) != len(names):
        raise ValueError("Select one or more distinct protocols.")
    selected = [catalog.select(name) for name in names]
    models = {model for p in selected for model in p.models.values()}
    routes = {
        model: f"http://127.0.0.1:{18400 + i}/v1"
        for i, model in enumerate(model_order(models))
    }
    for protocol in selected:
        parse_input(spec, protocol)
        protocol.routes = {model: routes[model] for model in protocol.models.values()}
    return catalog, selected, routes


async def research(catalog, selected, spec, snapshot):
    results = []
    for protocol in selected:
        question, _, notes, size = parse_input(spec, protocol)
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = directory / "snapshot.json"
            path.write_bytes(snapshot.read_bytes())
            data = Replay(path)

            def progress(stage, done, total, name=protocol.name):
                if done == 0 or done == total:
                    print(f"{name} {stage} {done}/{total}", flush=True)

            run, _ = await catalog.execute(
                protocol, size, directory, data, question, notes, progress
            )
            meta = json.loads((directory / "metadata.json").read_text())
            with (directory / "messages.jsonl").open() as stream:
                traffic = Counter(
                    "board" if json.loads(row)["board"] else "direct" for row in stream
                )
            result = {
                key: run[key]
                for key in (
                    "protocol",
                    "agents",
                    "models",
                    "duration",
                    "midpoint",
                    "as_of",
                    "stats",
                    "team_stats",
                    "worker_stats",
                    "members",
                    "groups",
                    "committee_stats",
                    "forecasts",
                    "specialist_stats",
                    "specialists",
                    "depth_counts",
                    "max_agents",
                    "max_calls",
                    "call_attempts",
                    "decision",
                    "rounds",
                    "managers",
                    "workers",
                )
                if key in run
            }
            result.update(traffic=dict(traffic), calls=meta["usage"]["calls"])
            results.append(result)
    return results


async def run_job(spec):
    catalog, selected, routes = plan(spec)
    gpu = devices_for(spec["gpu"], 1)[0][2]
    print("GPU inventory", gpu, flush=True)
    compute = HuggingFace(gpu=spec["gpu"])
    async with compute.connect({key: key for key in routes}) as inference:
        for protocol in selected:
            protocol.routes = {
                name: inference.routes[name] for name in protocol.models.values()
            }
        results = await research(catalog, selected, spec, Path("snapshot.json"))
    return gpu, results


def main():
    spec = json.loads(Path("request.json").read_text())
    gpu, results = asyncio.run(run_job(spec))
    for result in results:
        print(
            MARKER + json.dumps({"gpu": gpu, **result}, separators=(",", ":")),
            flush=True,
        )


if __name__ == "__main__":
    main()
