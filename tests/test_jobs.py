"""Offline coverage for the MCP and GPU job entry points. Never submit paid work."""

import asyncio
import base64
import io
import json
import os
import tarfile
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import yaml
from aiohttp.test_utils import TestServer

from scripts import hf_jobs, hf_worker
from spool.data import Replay
from spool.harness import ROOT, swarm
from spool.jobs import SwarmHarness, SwarmJobs
from spool.research import MARKET
from spool.runner import ProtocolCatalog
from tests.fakes import model_app

QUESTION = Replay(MARKET).market["question"]
MODES = ["peer_to_peer", "hierarchical", "debate", "recursive", "committee"]


def settings():
    return yaml.safe_load((ROOT / "swarm.yaml").read_text())["chat"]


class JobTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.enterContext(patch.dict(os.environ, {"SPOOL_BACKEND": "vllm"}))
        server = await self.enterAsyncContext(TestServer(model_app()))
        self.url = str(server.make_url("/v1"))
        self.catalog = ProtocolCatalog(settings(), self.url)
        self.jobs = SwarmJobs(self.catalog, MARKET)
        self.addAsyncCleanup(self.jobs.close)

    @unittest.skipUnless(find_spec("mcp"), "install requirements-mcp.txt")
    async def test_mcp_tools_run_each_protocol(self):
        from mcp.shared.memory import create_connected_server_and_client_session

        from spool.bridge import server_for

        data = Replay(MARKET)
        async with (
            swarm(
                ["pi"],
                harness=SwarmHarness,
                market=data.market,
                data=data,
                jobs=self.jobs,
            ) as clients,
            create_connected_server_and_client_session(
                server_for(clients["pi"], "")
            ) as session,
            asyncio.timeout(60),
        ):

            async def call(name, **params):
                response = await session.call_tool(name, params)
                self.assertFalse(response.isError, response.content)
                return json.loads(response.content[0].text)

            blocked = await session.call_tool(
                "ask_swarm", {"question": QUESTION, "agents": 128}
            )
            self.assertTrue(blocked.isError)
            self.assertIsNone(self.jobs.task)
            for mode, count in zip(MODES, [16, 1, 8, 1, 1], strict=True):
                run = await call("ask_swarm", question=QUESTION, protocol=mode)
                while run["stage"] not in {"complete", "failed"}:
                    run = await call("swarm_result", run_id=run["id"])
                self.assertEqual(run["stage"], "complete")
                self.assertEqual(run["question"], QUESTION)
                self.assertEqual(run["protocol"], mode)
                self.assertEqual(run["stats"]["count"], count)

            self.jobs.live = True
            for invalid in ({"agents": 32}, {"choices": ["only"]}, {"model": "other"}):
                blocked = await session.call_tool(
                    "investigate", {"question": "Why?", **invalid}
                )
                self.assertTrue(blocked.isError)
            with patch("spool.jobs.capture") as capture:
                for mode in MODES:
                    run = await call(
                        "investigate",
                        question="Why?",
                        evidence="No slots.",
                        protocol=mode,
                    )
                    while run["stage"] not in {"complete", "failed"}:
                        run = await call("swarm_result", run_id=run["id"])
                    self.assertEqual(run["source"], "task")
                    self.assertIn("Database limit", run["answer"])
                    self.assertNotIn("link", run)
                capture.assert_not_called()

    async def test_scope_and_single_run(self):
        pending = self.jobs.start("pi", QUESTION, "debate", "")
        with self.assertRaisesRegex(ValueError, "already running"):
            self.jobs.start("opencode", QUESTION, "peer_to_peer", "")
        with self.assertRaisesRegex(ValueError, "Unknown run"):
            await self.jobs.result("hermes", pending["id"])
        await asyncio.wait_for(self.jobs.task, timeout=30)
        data = await self.jobs.result("pi", pending["id"])
        self.assertEqual(data["stage"], "complete")
        self.assertEqual(data["traffic"], {"board": 33, "direct": 24})
        self.assertEqual(data["question"], QUESTION)
        self.assertEqual(data["stats"]["count"], 8)
        self.assertEqual(data["source"], "replay")
        self.assertEqual(data["id"], pending["id"])
        self.assertEqual(pending["stage"], "starting")

    async def test_pin_and_fail_closed(self):
        config = settings()
        config.update(default_protocol="hierarchical", allow_protocol_switch=False)
        catalog = ProtocolCatalog(config, self.url)
        jobs = SwarmJobs(catalog, MARKET)
        self.addAsyncCleanup(jobs.close)
        with self.assertRaises(PermissionError):
            jobs.start("pi", QUESTION, "debate", "")
        with self.assertRaises(ValueError):
            jobs.start("pi", "", None, "")
        with (
            patch.object(
                catalog, "execute", side_effect=RuntimeError("internal detail")
            ),
            self.assertLogs("spool.jobs", level="ERROR"),
        ):
            row = jobs.start("pi", QUESTION, None, "")
            self.assertEqual(row["protocol"], "hierarchical")
            await jobs.task
            failed = await jobs.result("pi", row["id"])
        self.assertEqual(failed["stage"], "failed")
        self.assertNotIn("internal detail", str(failed))

    async def test_worker_executes_all_protocols(self):
        spec = {"chat": settings(), "question": QUESTION, "protocols": MODES}
        catalog, protocols, routes = hf_worker.plan(spec)
        self.assertEqual(len(routes), 3)
        self.assertEqual(len(set(routes.values())), 3)
        for protocol in protocols:
            protocol.routes = {name: self.url for name in protocol.models.values()}
        results = await hf_worker.research(catalog, protocols, spec, MARKET)
        self.assertEqual([r["protocol"] for r in results], MODES)
        self.assertEqual([r["calls"] for r in results], [80, 14, 32, 10, 13])
        self.assertEqual([r["stats"]["count"] for r in results], [16, 1, 8, 1, 1])
        self.assertEqual(results[3]["depth_counts"], [1, 2, 4])
        self.assertEqual(results[4]["committee_stats"]["count"], 3)
        lines = [
            hf_worker.MARKER + json.dumps({**row, "gpu": "NVIDIA H200"})
            for row in results
        ]
        self.assertEqual(
            len(hf_jobs.results(lines, dict(spec, gpu="H200"))), len(MODES)
        )
        for index, changes in [
            (3, {"depth_counts": [1, 6]}),
            (3, {"call_attempts": 13}),
            (4, {"forecasts": {}}),
        ]:
            bad = lines.copy()
            bad[index] = hf_worker.MARKER + json.dumps(
                {**results[index], "gpu": "NVIDIA H200", **changes}
            )
            with self.assertRaisesRegex(RuntimeError, "Inconsistent job"):
                hf_jobs.results(bad, dict(spec, gpu="H200"))
        self.assertEqual(results[1]["worker_stats"]["count"], 8)
        self.assertEqual(results[2]["team_stats"]["pro"]["count"], 4)
        self.assertEqual(results[0]["traffic"], {"board": 33, "direct": 48})


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(
            config=ROOT / "swarm.yaml",
            protocol=None,
            question=None,
            snapshot=MARKET,
            flavor="rtx-pro-6000",
            agents=None,
            timeout=15,
        )
        self.spec = hf_jobs.request(self.args)

    def test_bundle_is_limited_to_worker_files(self):
        with patch.dict(os.environ, {"HF_TOKEN": "fake-submitter-value"}):
            data = base64.b64decode(hf_jobs.bundle(self.spec, MARKET))
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            self.assertEqual(
                set(archive.getnames()),
                set(hf_jobs.FILES) | {"request.json", "snapshot.json"},
            )
            for entry in archive:
                self.assertTrue(entry.isfile())
                self.assertNotIn(
                    b"fake-submitter-value", archive.extractfile(entry).read()
                )
            self.assertEqual(json.load(archive.extractfile("request.json")), self.spec)
            self.assertEqual(
                archive.extractfile("snapshot.json").read(), MARKET.read_bytes()
            )

    def test_validate_settings_before_submission(self):
        self.args.protocol = ["debate"]
        self.args.agents = 3
        with self.assertRaises(ValueError):
            hf_jobs.request(self.args)
        self.args.protocol = MODES
        with self.assertRaises(ValueError):
            hf_jobs.request(self.args)
        self.spec["chat"]["peer_to_peer"]["model"] = "unlisted"
        with self.assertRaises(ValueError):
            hf_worker.plan(self.spec)

    def summary(self, **changes):
        row = {
            "protocol": "peer_to_peer",
            "gpu": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            "agents": 16,
            "models": {"peer": "Qwen/Qwen3.5-2B"},
            "duration": 10,
            "calls": 80,
            "stats": {"count": 16, "histogram": [0] * 51 + [16] + [0] * 49},
        }
        return hf_worker.MARKER + json.dumps({**row, **changes})

    def test_check_job_results_before_reporting_costs(self):
        for lines in (
            [],
            [self.summary()] * 2,
            [self.summary(gpu="H100")],
            [self.summary(duration=-1)],
            [self.summary(agents=24)],
        ):
            with self.assertRaises(RuntimeError):
                hf_jobs.results(lines, self.spec)

    def test_cancel_on_interruption(self):
        api = Mock()
        api.run_job.return_value = SimpleNamespace(
            id="job1",
            owner=SimpleNamespace(name="test"),
            url="jobs/job1",
            status=SimpleNamespace(stage="RUNNING"),
        )
        with (
            patch("scripts.hf_jobs.time.sleep", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            hf_jobs.launch(api, self.args, self.spec, "payload", 2.75)
        api.cancel_job.assert_called_once_with(namespace="test", job_id="job1")
        self.assertEqual(api.run_job.call_args.kwargs["timeout"], 900)
        self.assertEqual(
            api.run_job.call_args.kwargs["env"], {"SPOOL_BUNDLE": "payload"}
        )

    def test_completed_job_costs(self):
        api = Mock()
        api.run_job.return_value = SimpleNamespace(
            id="job1",
            owner=SimpleNamespace(name="test"),
            url="jobs/job1",
            status=SimpleNamespace(stage="COMPLETED"),
            durations=SimpleNamespace(running_secs=120),
        )
        api.fetch_job_logs.return_value = ["startup", self.summary()]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("scripts.hf_jobs.ROOT", Path(tmp)),
        ):
            report = hf_jobs.launch(api, self.args, self.spec, "payload", 3.6)
            self.assertEqual(
                report, json.loads((Path(tmp) / "runs/hf/job1.json").read_text())
            )
        self.assertEqual(report["results"][0]["active_usd"], 0.01)
        self.assertEqual(report["estimated_job_usd"], 0.12)
        api.cancel_job.assert_not_called()
