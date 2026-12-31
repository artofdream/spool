"""Host-side inference lifecycle with no GPU, network, or rental required."""

import asyncio
import socket
import unittest
from contextlib import contextmanager
from threading import Event
from unittest.mock import Mock, patch

from spool import HuggingFace, Vast

SMALL = "Qwen/Qwen3-0.6B"
LARGE = "Qwen/Qwen3.5-9B"


class GPUComputeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.devices = self.enterContext(patch("spool.gpu.devices_for"))
        self.devices.return_value = [["0", "id-0", "H200", "140000"]]

    async def test_multi_gpu_roles_share_model_pools(self):
        calls = []
        self.devices.return_value.append(["1", "id-1", "H200", "140000"])

        @contextmanager
        def serve(devices, model, directory, slots, port, **options):
            self.assertEqual(devices, self.devices.return_value)
            self.assertTrue(directory.is_dir())
            calls.append((model, slots, port, options["fraction"]))
            try:
                yield f"http://127.0.0.1:{port}/v1,http://127.0.0.1:{port + 1}/v1"
            finally:
                calls.append(model)

        provider = Vast(gpu="H200", count=2, slots=512)
        models = {"manager": SMALL, "worker": SMALL, "orchestrator": LARGE}
        with patch("spool.gpu.replicas", serve):
            async with provider.connect(models) as inference:
                inference.validate(models)
                self.assertEqual(inference.slots, 512)
                self.assertIn(":18403/", inference.routes[SMALL])
                self.assertIn(":18400/", inference.routes[LARGE])
            self.devices.assert_called_once_with("H200", 2)
        self.assertEqual(
            calls, [(LARGE, 512, 18400, 0.48), (SMALL, 512, 18402, 0.14), SMALL, LARGE]
        )

    async def test_load_failure_releases_previous_pool(self):
        closed = []

        @contextmanager
        def serve(devices, model, directory, slots, port, **options):
            self.assertEqual(slots, 32)
            self.assertTrue(options["eager"])
            if model == SMALL:
                raise RuntimeError("load failed")
            try:
                yield "http://127.0.0.1:18400/v1"
            finally:
                closed.append(model)

        provider = HuggingFace(gpu="H200")
        with (
            patch("spool.gpu.replicas", serve),
            self.assertRaisesRegex(RuntimeError, "load failed"),
        ):
            async with provider.connect({"lead": LARGE, "specialist": SMALL}):
                self.fail("Startup did not fail")
        self.assertEqual(closed, [LARGE])

    async def test_cancel_while_loading_does_not_leak_processes(self):
        started, closed = Event(), Event()

        @contextmanager
        def serve(*args, stop, **kwargs):
            started.set()
            self.assertTrue(stop.wait(10))
            try:
                yield "http://127.0.0.1:18400/v1"
            finally:
                closed.set()

        async def use_pool():
            async with Vast(gpu="H200").connect({"peer": SMALL}):
                self.fail("Startup should have been cancelled")

        with patch("spool.gpu.replicas", serve):
            job = asyncio.create_task(use_pool())
            self.assertTrue(await asyncio.to_thread(started.wait, 5))
            job.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await job
            self.assertTrue(closed.is_set())

    async def test_existing_listener_never_receives_traffic(self):
        spawn = Mock()
        with socket.socket() as sock, patch("spool.gpu.subprocess.Popen", spawn):
            sock.bind(("127.0.0.1", 0))
            sock.listen()
            provider = Vast(gpu="H200", port=sock.getsockname()[1])
            with self.assertRaises(OSError):
                async with provider.connect({"peer": SMALL}):
                    self.fail("Port is occupied")
            spawn.assert_not_called()

    async def test_unknown_weights_and_undersized_gpu_fail_before_launch(self):
        self.devices.return_value[0][3] = "24000"
        with patch("spool.gpu.replicas") as serve:
            for models in ({"peer": "unknown"}, {"lead": LARGE, "specialist": SMALL}):
                with self.assertRaises(ValueError):
                    async with Vast(gpu="H200").connect(models):
                        self.fail("Invalid GPU placement")
            serve.assert_not_called()
