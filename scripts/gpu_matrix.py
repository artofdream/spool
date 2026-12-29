"""Run the three model sizes on one selected Linux NVIDIA host using vLLM."""

import argparse
import asyncio
import csv
import json
import os
import resource
import shutil
import signal
import subprocess
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import httpx

from spool.benchmark import (
    DEFAULT_DEADLINE,
    DEFAULT_SNAPSHOT,
    HARDWARE,
    MODELS,
    benchmark,
)
from spool.harness import ROOT


def inventory(profile):
    if not shutil.which("nvidia-smi"):
        raise SystemExit(
            "This host has no nvidia-smi. Run this command on the GPU host."
        )
    details = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    rows = list(csv.reader(details.splitlines(), skipinitialspace=True))
    by_id = {ident: row for row in rows for ident in row[:2]}
    visible = os.getenv("CUDA_VISIBLE_DEVICES", ",".join(row[0] for row in rows)).split(
        ","
    )
    if len(visible) != HARDWARE[profile] or any(i not in by_id for i in visible):
        raise SystemExit(
            f"Select exactly {HARDWARE[profile]} GPUs using CUDA_VISIBLE_DEVICES"
        )
    devices = [by_id[i] for i in visible]
    label = {"rtx-pro-6000": "RTX PRO 6000", "h100": "H100", "8xh200": "H200"}[profile]
    if len({d[1] for d in devices}) != len(devices) or not all(
        label in d[2] for d in devices
    ):
        raise SystemExit(f"Each selected device must be a different {label}.")
    return devices


def ensure_socket_limit(replica_count, slots):
    """Reserve enough descriptors for HTTP connections on all replicas."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    required = replica_count * slots + 128
    if soft == resource.RLIM_INFINITY or soft >= required:
        return
    if hard != resource.RLIM_INFINITY and hard < required:
        raise RuntimeError(
            f"The host allows {hard} file descriptors. "
            f"Set nofile to at least {required} or reduce --slots."
        )
    new_soft = max(8192, 2 * required)
    if hard != resource.RLIM_INFINITY:
        new_soft = min(hard, new_soft)
    resource.setrlimit(resource.RLIMIT_NOFILE, (new_soft, hard))
    print(f"Open file limit raised from {soft} to {new_soft}", flush=True)


@contextmanager
def replicas(devices, model, directory, max_seqs, port, *, context_length=2048):
    ensure_socket_limit(len(devices), max_seqs)
    # Avoid FlashInfer's SM90 GDN prefill hang under structured generation.
    # https://github.com/flashinfer-ai/flashinfer/issues/3986
    prefill = (
        ["--gdn-prefill-backend", "triton"]
        if model in (MODELS["2B"], MODELS["9B"])
        else []
    )
    processes = []
    endpoints = []
    try:
        for i, gpu in enumerate(devices):
            endpoint = f"http://127.0.0.1:{port + i}"
            endpoints.append(endpoint)
            log = directory / f"vllm-{gpu[0]}.log"
            # One independent replica on each GPU. No inter-GPU synchronization.
            with log.open("w") as file:
                proc = subprocess.Popen(
                    [
                        "vllm",
                        "serve",
                        model,
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(port + i),
                        "--dtype",
                        "bfloat16",
                        "--max-model-len",
                        str(context_length),
                        "--language-model-only",
                        "--enable-prefix-caching",
                        "--gpu-memory-utilization",
                        "0.90",
                        "--max-num-seqs",
                        str(max_seqs),
                        "--tensor-parallel-size",
                        "1",
                        *prefill,
                    ],
                    # vLLM 0.22 parses the visible device as an integer.
                    # Use PCI order so CUDA and nvidia-smi agree on indices.
                    env={
                        **os.environ,
                        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                        "CUDA_VISIBLE_DEVICES": gpu[0],
                        # No inference happens at the message barrier. Let
                        # reqwest expire idle connections first (90 seconds).
                        "VLLM_HTTP_TIMEOUT_KEEP_ALIVE": "120",
                    },
                    stdout=file,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            processes.append(proc)
        deadline = time.monotonic() + 1800
        pending = set(endpoints)
        with httpx.Client(trust_env=False, timeout=3) as client:
            while pending:
                if (
                    any(p.poll() is not None for p in processes)
                    or time.monotonic() > deadline
                ):
                    raise RuntimeError(
                        f"One or more vLLM servers could not start. See {directory}"
                    )
                for endpoint in list(pending):
                    try:
                        if client.get(endpoint + "/health").is_success:
                            pending.remove(endpoint)
                    except httpx.HTTPError:
                        continue
                if pending:
                    time.sleep(3)
        yield ",".join(url + "/v1" for url in endpoints)
    finally:
        for proc in processes:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
        for proc in processes:
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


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
