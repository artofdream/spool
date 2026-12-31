"""Host-side, loopback-only vLLM pools for GPU jobs and the capacity benchmark."""

import asyncio
import csv
import os
import shutil
import signal
import socket
import subprocess
import time
from contextlib import ExitStack, asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

import httpx

from .compute import Inference

# Concurrent model pools on 80 GB or larger devices. Leave room for CUDA contexts.
FRACTIONS = {
    "Qwen/Qwen3-0.6B": 0.14,
    "Qwen/Qwen3.5-2B": 0.20,
    "Qwen/Qwen3.5-9B": 0.48,
}


def devices_for(gpu, count):
    if (
        not isinstance(gpu, str)
        or not gpu.strip()
        or type(count) is not int
        or count < 1
    ):
        raise ValueError("Choose a GPU name and a positive device count.")
    if not shutil.which("nvidia-smi"):
        raise RuntimeError(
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
    if len(visible) != count or any(i not in by_id for i in visible):
        raise RuntimeError(f"Select exactly {count} GPUs using CUDA_VISIBLE_DEVICES")
    devices = [by_id[i] for i in visible]
    if len({d[1] for d in devices}) != len(devices) or not all(
        gpu in d[2] for d in devices
    ):
        raise RuntimeError(f"Each selected device must be a different {gpu}.")
    return devices


def ensure_socket_limit(replica_count, slots):
    """Reserve enough descriptors for HTTP connections on all replicas."""
    import resource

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
def replicas(
    devices,
    model,
    directory,
    max_seqs,
    port,
    *,
    context_length=2048,
    fraction=0.90,
    eager=False,
    stop=None,
):
    ensure_socket_limit(len(devices), max_seqs)
    # Avoid FlashInfer's SM90 GDN prefill hang under structured generation.
    # https://github.com/flashinfer-ai/flashinfer/issues/3986
    prefill = ["--gdn-prefill-backend", "triton"] if "Qwen3.5" in model else []
    # A different job already listening here must never receive this job's prompts.
    for i in range(len(devices)):
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port + i))
    processes = []
    endpoints = []
    try:
        for i, gpu in enumerate(devices):
            endpoint = f"http://127.0.0.1:{port + i}"
            endpoints.append(endpoint)
            log = directory / f"vllm-{gpu[0]}.log"
            # One independent replica on each GPU. No inter-GPU synchronization.
            with log.open("x") as file:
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
                        str(fraction),
                        "--max-num-seqs",
                        str(max_seqs),
                        "--tensor-parallel-size",
                        "1",
                        *prefill,
                        *(["--enforce-eager"] if eager else []),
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
                        f"Could not start {model}. Check the vLLM logs in {directory}."
                    )
                for endpoint in list(pending):
                    try:
                        if client.get(endpoint + "/health").is_success:
                            pending.remove(endpoint)
                    except httpx.HTTPError:
                        continue
                if pending:
                    if stop is None:
                        time.sleep(3)
                    elif stop.wait(3):
                        raise RuntimeError("GPU startup cancelled")
        yield ",".join(url + "/v1" for url in endpoints)
    finally:
        for proc in processes:
            if proc.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGTERM)
        for proc in processes:
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def model_order(models):
    unique = set(models)
    if not unique or not unique <= FRACTIONS.keys():
        raise ValueError("The GPU job supports the three Qwen models in swarm.yaml.")
    return sorted(unique, key=FRACTIONS.get, reverse=True)


@dataclass(frozen=True, kw_only=True)
class GPUHost:
    """Start one independent vLLM replica per model per visible GPU on this host."""

    gpu: str
    count: int = 1
    slots: int = 128
    port: int = 18400
    logs: Path | None = None
    eager = False

    def _start(self, stack, models, stop):
        order = model_order(models.values())
        if type(self.slots) is not int or self.slots < 1:
            raise ValueError("Use a positive number of slots per replica.")
        devices = devices_for(self.gpu, self.count)
        if (
            type(self.port) is not int
            or not 0 < self.port <= 65536 - len(order) * self.count
        ):
            raise ValueError("Invalid port range for the requested replicas.")
        if len(order) > 1 and any(int(row[3]) < 78000 for row in devices):
            raise ValueError("Mixed-model GPU jobs require at least 80 GB per device.")
        ensure_socket_limit(len(order) * self.count, self.slots)
        root = (
            Path(stack.enter_context(TemporaryDirectory(prefix="spool-vllm-")))
            if self.logs is None
            else Path(self.logs)
        )
        routes = {}
        for i, model in enumerate(order):
            if stop.is_set():
                raise RuntimeError("GPU startup cancelled")
            multiple = len(order) > 1
            directory = root / f"pool-{i}"
            directory.mkdir(parents=True, mode=0o700)
            routes[model] = stack.enter_context(
                replicas(
                    devices,
                    model,
                    directory,
                    self.slots,
                    self.port + i * self.count,
                    context_length=4096,
                    fraction=FRACTIONS[model]
                    if multiple
                    else (0.88 if self.eager else 0.90),
                    eager=self.eager or multiple,
                    stop=stop,
                )
            )
        return Inference(routes, self.slots)

    @asynccontextmanager
    async def connect(self, models):
        # Startup polls vLLM in a worker. Cancellation must finish handing off
        # ownership before closing the stack, even while weights are loading.
        stack = ExitStack()
        stop = Event()
        startup = asyncio.create_task(
            asyncio.to_thread(self._start, stack, models, stop)
        )
        try:
            yield await asyncio.shield(startup)
        finally:
            stop.set()
            try:
                await asyncio.gather(startup, return_exceptions=True)
            finally:
                await asyncio.to_thread(stack.close)


class Vast(GPUHost):
    """Manage vLLM inside a provisioned Vast.ai instance. No rental API calls."""


@dataclass(frozen=True, kw_only=True)
class HuggingFace(GPUHost):
    """Manage vLLM inside a Hugging Face Job, using its smaller eager batches."""

    slots: int = 32
    eager = True
