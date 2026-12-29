import contextlib
import io
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestServer

from scripts.gpu_matrix import ensure_socket_limit, inventory, replicas
from spool.benchmark import DEFAULT_SNAPSHOT, HARDWARE, MODELS, benchmark


class MatrixTests(unittest.IsolatedAsyncioTestCase):
    def test_host_validation(self):
        with (
            patch("scripts.gpu_matrix.shutil.which", return_value="nvidia-smi"),
            patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7"}),
            patch(
                "scripts.gpu_matrix.subprocess.check_output",
                return_value="".join(
                    f"{i}, id{i}, NVIDIA H200, 143771, example\n" for i in range(8)
                ),
            ),
        ):
            self.assertEqual(len(inventory("8xh200")), 8)
            with self.assertRaises(SystemExit):
                inventory("h100")

    def test_multi_gpu_socket_budget(self):
        with (
            patch("scripts.gpu_matrix.resource.getrlimit") as limits,
            patch("scripts.gpu_matrix.resource.setrlimit") as change,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            limits.return_value = (1024, 4096)
            ensure_socket_limit(1, 256)
            change.assert_not_called()
            ensure_socket_limit(8, 256)
            self.assertEqual(change.call_args.args[1], (4096, 4096))
            limits.return_value = (1024, 1024)
            with self.assertRaisesRegex(RuntimeError, "nofile"):
                ensure_socket_limit(8, 128)

    def test_replica_processes_use_numeric_devices_in_selected_order(self):
        rows = [["3", "GPU-x"], ["1", "GPU-y"]]
        with (
            tempfile.TemporaryDirectory() as td,
            patch("scripts.gpu_matrix.subprocess.Popen") as spawn,
            patch("scripts.gpu_matrix.httpx.Client") as client,
        ):
            process = spawn.return_value
            process.poll.side_effect = [None, None, 0, 0]
            client.return_value.__enter__.return_value.get.return_value.is_success = (
                True
            )
            with replicas(rows, MODELS["2B"], Path(td), 256, 18400) as endpoints:
                self.assertEqual(
                    endpoints, "http://127.0.0.1:18400/v1,http://127.0.0.1:18401/v1"
                )
                for call in spawn.call_args_list:
                    cmd = call.args[0]
                    self.assertEqual(
                        cmd[cmd.index("--gdn-prefill-backend") + 1], "triton"
                    )
                envs = [call.kwargs["env"] for call in spawn.call_args_list]
                self.assertEqual([e["CUDA_VISIBLE_DEVICES"] for e in envs], ["3", "1"])
                self.assertTrue(
                    all(int(e["VLLM_HTTP_TIMEOUT_KEEP_ALIVE"]) > 90 for e in envs)
                )
                self.assertTrue(
                    all(e["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID" for e in envs)
                )

    async def test_all_matrix_configurations_with_test_servers(self):
        # Exercise the real Rust gateway without labeling synthetic timings as GPU results.
        async def models(request):
            return web.json_response({"data": [{"id": m} for m in MODELS.values()]})

        async def predict(request):
            body = await request.json()
            self.assertIn(body["model"], MODELS.values())
            return web.json_response(
                {
                    "choices": [
                        {"message": {"content": '{"probability":43,"reason":"test"}'}}
                    ]
                }
            )

        async def endpoint(stack):
            app = web.Application()
            app.router.add_get("/v1/models", models)
            app.router.add_post("/v1/chat/completions", predict)
            server = await stack.enter_async_context(TestServer(app))
            return str(server.make_url("/v1"))

        async with contextlib.AsyncExitStack() as stack:
            replicas = [await endpoint(stack) for _ in range(8)]
            with (
                tempfile.TemporaryDirectory() as td,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                for hardware, count in HARDWARE.items():
                    for model in MODELS:
                        args = Namespace(
                            mode="capacity",
                            hardware=hardware,
                            model=model,
                            slots=[4],
                            endpoints=",".join(replicas[:count]),
                            results=Path(td),
                            start=8,
                            maximum=8,
                            repeats=1,
                            step=1,
                            deadline=30,
                            snapshot=DEFAULT_SNAPSHOT,
                        )
                        result = await benchmark(args)
                        self.assertEqual(result["tested_capacity"], 8)
                        self.assertTrue(result["ceiling_reached"])
                        self.assertEqual(result["replicas"], count)
