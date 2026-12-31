"""Run the three model sizes on one selected Linux NVIDIA host using vLLM."""

import argparse
import asyncio
import csv
import json
import os
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from spool.benchmark import (
    DEFAULT_DEADLINE,
    DEFAULT_SNAPSHOT,
    HARDWARE,
    MODELS,
    benchmark,
)
from spool.gpu import devices_for, ensure_socket_limit, replicas
from spool.harness import ROOT

__all__ = ["ensure_socket_limit", "inventory", "replicas"]


def inventory(profile):
    gpu = {"rtx-pro-6000": "RTX PRO 6000", "h100": "H100", "8xh200": "H200"}[profile]
    try:
        return devices_for(gpu, HARDWARE[profile])
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("hardware", choices=HARDWARE)
    p.add_argument(
        "--bounded",
        action="store_true",
        help="Use the GPU pilot format with 64-character reasons",
    )
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--slots", type=int, nargs="+", default=[32, 64, 128])
    p.add_argument("--start", type=int, default=500)
    p.add_argument("--maximum", type=int, default=30000)
    p.add_argument("--step", type=int, default=50)
    p.add_argument("--deadline", type=int, default=DEFAULT_DEADLINE)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--port", type=int, default=18400)
    p.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    p.add_argument("--results", type=Path, default=ROOT / "bench-results")
    args = p.parse_args()
    if (
        min(args.start, args.maximum) < 3
        or min(args.repeats, args.step, args.deadline, *args.slots) < 1
    ):
        p.error("Use sizes of at least 3 and positive limits")
    devices = inventory(args.hardware)
    os.environ.setdefault("SPOOL_BIN", str(ROOT / "target/release/spool"))
    if not Path(os.environ["SPOOL_BIN"]).is_file():
        p.error("Build Spool with cargo build --release --locked")
    if not shutil.which("vllm"):
        p.error("Install vLLM on this GPU host")
    args.mode = "capacity"
    args.results /= args.hardware + "-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    args.results.mkdir(exist_ok=False, parents=True)
    metadata = {
        "gpus": [{"name": r[2], "memory_mib": r[3], "driver": r[4]} for r in devices],
        "vllm": subprocess.check_output(["vllm", "--version"], text=True).strip(),
        "dtype": "bfloat16",
        "context": 2048,
    }
    (args.results / "hardware.json").write_text(json.dumps(metadata, indent=2))
    with (args.results / "capacity.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "hardware",
                "model",
                "replicas",
                "seconds_budget",
                "agents_passed",
                "slots_per_replica",
                "ceiling_reached",
            ]
        )
        for size in args.models:
            args.model = size
            logs = args.results / size
            logs.mkdir()
            with replicas(
                devices, MODELS[size], logs, max(args.slots), args.port
            ) as args.endpoints:
                result = asyncio.run(benchmark(args))
                writer.writerow(
                    [
                        args.hardware,
                        size,
                        len(devices),
                        args.deadline,
                        result["tested_capacity"],
                        result["best_slots_per_replica"],
                        result["ceiling_reached"],
                    ]
                )
                file.flush()


if __name__ == "__main__":
    main()
