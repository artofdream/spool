"""Find and confirm a fast concurrency setting without a full capacity sweep."""

import argparse
import asyncio
import importlib.metadata
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import yaml

from scripts.gpu_matrix import inventory, replicas
from spool.benchmark import (
    DEFAULT_DEADLINE,
    DEFAULT_SNAPSHOT,
    HARDWARE,
    MODELS,
    Replay,
    measure,
    verify_models,
)
from spool.harness import ROOT


async def pilot(trial, slots, replicas_count, deadline, maximum, repeats):
    """Compare equal workloads, then confirm a population with full rounds."""

    async def attempt(stage, size, cap):
        result = await trial(stage, size, cap)
        if (
            not result["passed"]
            and result.get("calls") == 0
            and result["failure"] == "deadline"
        ):
            raise RuntimeError(
                f"No model calls finished during {stage}. Check vLLM health"
            )
        if not result["passed"] and result["failure"] != "deadline":
            raise RuntimeError(f"Invalid {stage} trial: {result['failure']}")
        return result

    warm = await attempt("warmup", min(maximum, 8 * replicas_count), min(slots))
    if not warm["passed"]:
        raise RuntimeError("Warmup missed the deadline")
    size = min(maximum, max(slots) * replicas_count * 2)
    probes = []
    for cap in slots:
        run = await attempt("probe", size, cap)
        if run["passed"]:
            probes.append(run)
    if not probes:
        raise RuntimeError("All probes timed out. Reduce concurrency or probe size")
    fastest = min(probes, key=lambda r: r["seconds"])
    cap = fastest["slots_per_replica"]
    # Aim for 10% spare time. Only observed trials can establish capacity.
    size = min(maximum, max(size, int(size * deadline * 0.90 / fastest["seconds"])))
    streak = 0
    increases = 0
    missed = False
    for _ in range(repeats + 6):
        run = await attempt("confirm", size, cap)
        if not run["passed"]:
            # Shrink faster for substantial misses. Use actual calls for progress
            # because every agent gets a first vote before any second votes.
            fraction = min(1, run.get("calls", 2 * size) / (2 * size))
            size = max(3, int(size * min(0.83, 0.90 * fraction)))
            streak = 0
            missed = True
            continue
        if (
            not missed
            and not streak
            and increases < 2
            and size < maximum
            and run["seconds"] < deadline * 0.8
        ):
            increases += 1
            size = min(maximum, int(size * deadline * 0.90 / run["seconds"]))
            continue
        streak += 1
        if streak == repeats:
            return {
                "agents": size,
                "slots_per_replica": cap,
                "repeats": repeats,
                "ceiling_reached": size == maximum,
            }
    raise RuntimeError("Could not confirm a population within the trial budget")


async def run_model(args, model, endpoints, emit):
    replay = Replay(args.snapshot)
    config = yaml.safe_load((ROOT / "swarm.yaml").read_text())
    await verify_models(endpoints.split(","), model)

    async def trial(stage, size, cap):
        result = await measure(
            replay, config, size, cap, args.deadline, endpoints, model, bounded=True
        )
        emit("trial", model=model, stage=stage, **result)
        if not result["passed"] and result["failure"] == "deadline":
            await asyncio.sleep(3)
        return result

    return await pilot(
        trial,
        args.slots,
        HARDWARE[args.hardware],
        args.deadline,
        args.maximum,
        args.repeats,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hardware", choices=HARDWARE)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--slots", nargs="+", type=int, default=[32, 64, 128, 256])
    parser.add_argument("--deadline", type=int, default=DEFAULT_DEADLINE)
    parser.add_argument("--maximum", type=int, default=30000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--port", type=int, default=18400)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--results", type=Path, default=ROOT / "bench-results")
    args = parser.parse_args()
    if args.maximum < 3 or min(args.repeats, args.deadline, *args.slots) < 1:
        parser.error("Need at least 3 agents and positive limits")
    devices = inventory(args.hardware)
    os.environ.setdefault("SPOOL_BIN", str(ROOT / "target/release/spool"))
    if not Path(os.environ["SPOOL_BIN"]).is_file():
        parser.error("Build Spool with cargo build --release --locked")
    folder = args.results / (
        args.hardware + datetime.now(UTC).strftime("-%Y%m%dT%H%M%S%fZ")
    )
    folder.mkdir(exist_ok=False, parents=True)

    def emit(kind, **data):
        line = json.dumps(
            dict(kind=kind, hardware=args.hardware, utc=int(time.time()), **data)
        )
        print("SPOOL_RECORD", line, flush=True)
        with (folder / "pilot.jsonl").open("a") as out:
            print(line, file=out)

    emit(
        "host",
        gpus=[{"name": d[2], "memory_mib": d[3], "driver": d[4]} for d in devices],
        vllm=importlib.metadata.version("vllm"),
        dtype="bfloat16",
        reason_limit=64,
        context=2048,
        market=Replay(args.snapshot).market["id"],
        deadline=args.deadline,
        maximum=args.maximum,
        slots=args.slots,
        repeats=args.repeats,
    )
    for name in args.models:
        model = MODELS[name]
        logs = folder / name
        logs.mkdir()
        emit(
            "loading",
            model=model,
            gdn_prefill="triton" if name in ("2B", "9B") else None,
        )
        try:
            with replicas(
                devices, model, logs, max(args.slots), args.port
            ) as endpoints:
                result = asyncio.run(run_model(args, model, endpoints, emit))
                emit("confirmed", model=model, **result)
        except Exception as exc:
            emit("error", model=model, error=str(exc))
            raise


if __name__ == "__main__":
    main()
