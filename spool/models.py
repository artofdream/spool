"""Server-owned inference endpoints. Clients cannot supply URLs or model IDs."""

import asyncio
import os
import socket
from contextlib import ExitStack, suppress
from typing import ClassVar

import httpx

from .data import Unavailable
from .harness import ROOT


class LocalModels:
    # One llama.cpp process per distinct set of weights. Peer chat shares the manager.
    files: ClassVar = {
        "Qwen/Qwen3.5-2B": ("qwen", 18775, 3),
        "Qwen/Qwen3.5-9B": ("orchestrator", 18776, 1),
        "Qwen/Qwen3-0.6B": ("worker", 18777, 3),
    }

    def __init__(self, *, private_ports=False):
        self.processes = {}
        self.ports = {model: spec[1] for model, spec in self.files.items()}
        if private_ports:
            # A Python task must not share a long-running chat or bridge's ports.
            with ExitStack() as stack:
                for model in self.files:
                    sock = stack.enter_context(socket.socket())
                    sock.bind(("127.0.0.1", 0))
                    self.ports[model] = sock.getsockname()[1]

    def available(self, model):
        if model not in self.files:
            return False
        name, _, _ = self.files[model]
        return (ROOT / ".local" / (name + ".gguf")).is_file()

    def url(self, model):
        if model not in self.files:
            raise ValueError(
                f"No local weights for {model}. Set VLLM_BASE_URL to use a custom model."
            )
        return f"http://127.0.0.1:{self.ports[model]}/v1"

    async def start(self, model):
        if not self.available(model):
            raise Unavailable(
                "Run python scripts/local_model.py --hierarchical or configure vLLM."
            )
        if model in self.processes and self.processes[model].returncode is None:
            return
        name, _, slots = self.files[model]
        self.processes[model] = await asyncio.create_subprocess_exec(
            ROOT / ".local/llama/llama-server",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.ports[model]),
            "--no-ui",
            "--cache-ram",
            "256",
            "--parallel",
            str(slots),
            "--ctx-size",
            str(slots * 4096),
            "--threads",
            "3",
            "--threads-batch",
            "3",
            "--poll",
            "0",
            "--reasoning",
            "off",
            "--alias",
            model,
            "-m",
            ROOT / ".local" / (name + ".gguf"),
        )

    async def ready(self, models):
        async with httpx.AsyncClient(trust_env=False, timeout=2) as client:
            for model in dict.fromkeys(models):
                await self.start(model)
                # Cold startup of the 9B process can take over a minute on CPU.
                for _ in range(300):
                    if self.processes[model].returncode is not None:
                        raise Unavailable(
                            f"The {model} process stopped. Check the server log."
                        )
                    with suppress(httpx.HTTPError):
                        reply = await client.get(self.url(model) + "/models")
                        if reply.is_success and any(
                            item["id"] == model for item in reply.json()["data"]
                        ):
                            break
                    await asyncio.sleep(0.5)
                else:
                    raise Unavailable(f"{model} is warming up. Please retry.")

    async def close(self):
        for proc in self.processes.values():
            if proc.returncode is None:
                proc.terminate()
        await asyncio.gather(*(proc.wait() for proc in self.processes.values()))


def model_settings(models, setting, default):
    """Roles sharing one model must agree on its endpoint and request format."""
    values = {}
    for role, model in models.items():
        value = os.environ.get(f"SPOOL_{role.upper()}_{setting}", default)
        if not value or values.setdefault(model, value) != value:
            raise ValueError(f"Configure one consistent {setting} per model.")
    return values
