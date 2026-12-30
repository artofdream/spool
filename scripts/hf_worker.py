"""Execute a packaged Spool chat configuration inside a single GPU job."""

import asyncio
import json
import os
import signal
import subprocess
import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

from spool.data import Replay
from spool.runner import ProtocolCatalog, parse_input

# Separate vLLM instances let the orchestrator, managers and workers use
# different weights on the same GPU. Reserve space for the three CUDA contexts.
FRACTIONS = {
    "Qwen/Qwen3-0.6B": 0.14,
    "Qwen/Qwen3.5-2B": 0.20,
    "Qwen/Qwen3.5-9B": 0.48,
}
MARKER = "SPOOL_RESULT "


def plan(spec):
    catalog = ProtocolCatalog(spec["chat"], "http://127.0.0.1:18400/v1")
    names = spec["protocols"]
    if not names or len(set(names)) != len(names):
        raise ValueError("Select one or more distinct protocols.")
    selected = [catalog.select(name) for name in names]
    models = {model for p in selected for model in p.models.values()}
    if not models <= FRACTIONS.keys():
        raise ValueError("The GPU job supports the three Qwen models in swarm.yaml.")
    routes = {
        model: f"http://127.0.0.1:{18400 + i}/v1"
        for i, model in enumerate(sorted(models, key=FRACTIONS.get, reverse=True))
    }
    for protocol in selected:
        parse_input(spec, protocol)
        protocol.routes = {model: routes[model] for model in protocol.models.values()}
    return catalog, selected, routes


@contextmanager
def serve(model, url, fraction):
    port = str(httpx.URL(url).port)
    args = [
        "vllm",
        "serve",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        port,
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "4096",
        "--language-model-only",
        "--enable-prefix-caching",
        "--gpu-memory-utilization",
        str(fraction),
        "--max-num-seqs",
        "32",
        "--enforce-eager",
    ]
    if "Qwen3.5" in model:
        args.extend(["--gdn-prefill-backend", "triton"])
    print(f"Loading {model}", flush=True)
    proc = subprocess.Popen(args, start_new_session=True)
    try:
        deadline = time.monotonic() + 600
        with httpx.Client(trust_env=False, timeout=4) as client:
            while True:
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"Could not start {model}. Check the vLLM logs.")
                try:
                    response = client.get(url + "/models")
                    if response.is_success and any(
                        row["id"] == model for row in response.json()["data"]
                    ):
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(2)
        yield
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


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


def main():
    spec = json.loads(Path("request.json").read_text())
    catalog, selected, routes = plan(spec)
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).splitlines()
    if len(devices) != 1 or spec["gpu"] not in devices[0]:
        raise RuntimeError(f"Expected one {spec['gpu']}, got {devices}")
    print("GPU inventory", devices, flush=True)
    with ExitStack() as stack:
        for model, url in routes.items():
            fraction = 0.88 if len(routes) == 1 else FRACTIONS[model]
            stack.enter_context(serve(model, url, fraction))
        results = asyncio.run(research(catalog, selected, spec, Path("snapshot.json")))
    for result in results:
        print(
            MARKER + json.dumps({"gpu": devices[0], **result}, separators=(",", ":")),
            flush=True,
        )


if __name__ == "__main__":
    main()
