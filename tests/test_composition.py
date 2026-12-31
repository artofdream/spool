"""Exercise the independent Swarm inputs through the real Rust router."""

import asyncio
import json
import os
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import yaml
from aiohttp import web
from aiohttp.test_utils import TestServer

from examples.compose import Investigation, ServiceLogs
from examples.incident import ResearchTask
from examples.scripted import reply
from spool import (
    VLLM,
    Committee,
    Debate,
    Harness,
    Hierarchical,
    Inference,
    PeerToPeer,
    PolymarketHarness,
    PolymarketTask,
    Recursive,
    Relay,
    Swarm,
    Task,
    tool,
)
from spool.harness import ROOT
from spool.research import MARKET
from spool.runner import completed
from tests.fakes import model_app


class CompositionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.calls = []
        self.url = await self.endpoint("default")
        self.compute = VLLM(self.url, slots=4)

    async def endpoint(self, label):
        async def handle(request):
            self.calls.append((label, await request.json()))
            return await reply(request)

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle)
        server = await self.enterAsyncContext(TestServer(app))
        return str(server.make_url("/v1"))

    async def test_every_protocol_gets_tools_only_on_researchers(self):
        seen = []

        class Logs(ServiceLogs):
            @tool
            async def read_log(self):
                seen.append(self.agent_id)
                return await super().read_log()

        for selection, agents, researchers, voters in (
            (PeerToPeer(), 16, 16, 16),
            (Hierarchical(managers=1), 2, 2, 1),
            (Debate(rounds=2), 2, 2, 2),
            (Recursive(uncertainty_threshold=0), 3, 3, 1),
            (Committee(groups=2), 4, 4, 1),
            (Relay(), 4, 4, 2),
        ):
            with self.subTest(protocol=selection):
                self.calls.clear()
                seen.clear()
                config = (
                    "examples/relay.yaml"
                    if isinstance(selection, Relay)
                    else "swarm.yaml"
                )
                run = Swarm(
                    protocol=selection,
                    agents=agents,
                    harness=Logs,
                    config=ROOT / config,
                    model="custom-model",
                    compute=self.compute,
                )
                output = self.root / selection.name
                result = await run.run(Investigation(), output=output)
                self.assertTrue(result.evaluation)
                self.assertEqual(len(result.answers), voters)
                self.assertEqual(result.details["tools"]["read_log"], researchers)
                self.assertEqual(len(set(seen)), researchers)
                self.assertTrue(
                    all(payload["model"] == "custom-model" for _, payload in self.calls)
                )
                self.assertEqual(
                    set(result.details["models"].values()), {"custom-model"}
                )
                self.assertEqual(completed(output)[1].answers, result.answers)
                if isinstance(selection, Debate):
                    self.assertEqual(result.details["rounds"], 2)
                if isinstance(selection, Hierarchical | Committee):
                    self.assertTrue(set(seen).isdisjoint(result.answers))

    async def test_custom_harness_can_combine_with_task_tools(self):
        class Logs(Harness):
            @tool
            async def read_metric(self, *, service):
                return f"{self.agent_id} checked {service}"

        class Incident(ResearchTask):
            async def observe(self, agent):
                self.visible = set(agent.tools)
                return [
                    await agent.call("read_metric", service="checkout"),
                    await agent.call("read_log"),
                ]

        task = Incident()
        result = await Swarm(
            protocol=PeerToPeer(post_boards=False), harness=Logs, compute=self.compute
        ).run(task)
        self.assertEqual(task.visible, {"read_log", "read_metric"})
        self.assertEqual(result.details["tools"]["read_metric"], 16)
        self.assertEqual(result.details["tools"]["list_friends"], 16)
        self.assertEqual(result.board.search()["total"], 0)
        prompts = json.dumps(self.calls)
        self.assertIn("checked checkout", prompts)
        self.assertIn("postgres: remaining", prompts)

    async def test_explicit_market_harness_for_peers_and_roles(self):
        owners = set()

        class Book(PolymarketHarness):
            @tool
            async def get_market_price(self):
                owners.add(self.agent_id)
                return await super().get_market_price()

            @tool
            async def get_order_book(self):
                owners.add(self.agent_id)
                return await super().get_order_book()

        server = await self.enterAsyncContext(TestServer(model_app()))
        for selection, count in ((PeerToPeer(), 16), (Hierarchical(), 8)):
            owners.clear()
            result = await Swarm(
                protocol=selection,
                harness=Book,
                model="Qwen/Qwen3-0.6B",
                compute=VLLM(str(server.make_url("/v1"))),
            ).run(PolymarketTask(MARKET))
            self.assertEqual(len(owners), count)
            self.assertEqual(result.answer, 51)

    async def test_openai_server_receives_only_portable_schema_requests(self):
        result = await Swarm(
            protocol=Recursive(), agents=2, compute=VLLM(self.url, backend="openai")
        ).run(ResearchTask())
        self.assertEqual(result.answer, "database limit")
        for _, body in self.calls:
            self.assertEqual(
                set(body),
                {"model", "messages", "temperature", "max_tokens", "response_format"},
            )
            self.assertEqual(body["response_format"]["type"], "json_schema")

    async def test_per_role_models_reach_the_right_server_and_keep_yaml_defaults(self):
        url = await self.endpoint("lead")
        upstream = "Qwen/Qwen3.5-2B"
        compute = VLLM({"custom": url, upstream: self.url})
        with patch.dict(
            os.environ, SPOOL_LEAD_URL="http://invalid", SPOOL_BACKEND="llama"
        ):
            result = await Swarm(
                protocol=Recursive(uncertainty_threshold=0),
                agents=2,
                model={"lead": "custom"},
                compute=compute,
            ).run(ResearchTask())
        self.assertEqual(
            result.details["models"], {"lead": "custom", "specialist": upstream}
        )
        self.assertEqual(
            [(label, body["model"]) for label, body in self.calls],
            [("lead", "custom"), ("default", upstream), ("lead", "custom")],
        )
        self.assertTrue(all("structured_outputs" in body for _, body in self.calls))

    async def test_lead_and_specialist_use_different_request_formats(self):
        lead = await self.endpoint("lead")
        routes = {"planner": lead, "worker": self.url}
        backends = {"planner": "openai", "worker": "vllm"}
        result = await Swarm(
            protocol=Recursive(uncertainty_threshold=0),
            agents=2,
            model={"lead": "planner", "specialist": "worker"},
            compute=VLLM(routes, backend=backends),
        ).run(ResearchTask())
        self.assertTrue(result.evaluation)
        self.assertEqual(
            [label for label, _ in self.calls], ["lead", "default", "lead"]
        )
        for label, body in self.calls:
            self.assertEqual("response_format" in body, label == "lead")
            self.assertEqual("structured_outputs" in body, label == "default")
            self.assertEqual("seed" in body, label == "default")

    async def test_peer_backend_override_applies_to_the_shared_model(self):
        with patch.dict(os.environ, SPOOL_BACKEND="vllm", SPOOL_PEER_BACKEND="llama"):
            result = await Swarm(
                protocol=PeerToPeer(), base_url=self.url
            ).run(ResearchTask())
        self.assertTrue(result.evaluation)
        self.assertTrue(all("response_format" in body for _, body in self.calls))

    async def test_invalid_backend_maps_fail_before_inference(self):
        for mapping in ({}, {"m": "other"}, {"m": "llama", "extra": "vllm"}):
            with (
                self.subTest(mapping=mapping),
                self.assertRaisesRegex(ValueError, "backend"),
            ):
                await Swarm(
                    protocol=PeerToPeer(),
                    model="m",
                    compute=VLLM(self.url, backend=mapping),
                ).run(ResearchTask())
        self.assertFalse(self.calls)

    async def test_swapping_harnesses_is_run_local(self):
        class Other(ServiceLogs):
            @tool
            async def read_log(self):
                return "Second data source"

        task = Investigation()

        async def one(harness, model):
            return await Swarm(
                protocol=Recursive(),
                agents=1,
                model=model,
                harness=harness,
                compute=self.compute,
            ).run(task)

        await asyncio.gather(one(ServiceLogs, "a"), one(Other, "b"))
        prompts = {body["model"]: json.dumps(body) for _, body in self.calls}
        self.assertIn("Second data source", prompts["b"])
        self.assertNotIn("Second data source", prompts["a"])
        self.assertIn("Postgres", prompts["a"])
        self.assertNotIn("Postgres", prompts["b"])
        self.assertFalse(task._tools)

    async def test_invalid_settings_and_capabilities_fail_before_compute(self):
        class Override(Harness):
            @tool
            async def read_inbox(self):
                pass

        class MissingArgument(Harness):
            @tool
            async def read_metric(self, key):
                pass

        class Sync(Harness):
            @tool
            def read_metric(self):
                pass

        compute = Mock()
        for task, kwargs, error in (
            (Task("Q"), {"harness": Override}, ValueError),
            (ResearchTask(), {"harness": ServiceLogs}, ValueError),
            (Task("Q"), {"harness": Sync}, TypeError),
            (Task("Q"), {"harness": MissingArgument}, TypeError),
            (Task("Q"), {"harness": PolymarketHarness}, TypeError),
            (PolymarketTask(MARKET), {"harness": Harness}, ValueError),
            (Investigation(), {}, ValueError),
            (Task("Q"), {"model": {"manager": "bad"}}, ValueError),
            (Task("Q"), {"model": ""}, ValueError),
            (Task("Q"), {"protocol": Recursive(), "agents": 8}, ValueError),
            (Task("Q"), {"protocol": Debate(rounds=0)}, ValueError),
            (Task("Q"), {"protocol": Relay()}, ValueError),
            (Task("Q"), {"base_url": self.url}, ValueError),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(error):
                await Swarm(compute=compute, **kwargs).run(task)

        path = self.root / "locked.yaml"
        config = yaml.safe_load((ROOT / "swarm.yaml").read_text())
        config["chat"].update(allow_protocol_switch=False)
        config["chat"]["peer_to_peer"]["max_agents"] = 16
        path.write_text(yaml.safe_dump(config))
        with self.assertRaises(PermissionError):
            await Swarm(config=path, protocol=Debate(), compute=compute).run(Task("Q"))
        with self.assertRaises(ValueError):
            await Swarm(
                config=path, protocol=PeerToPeer(), agents=24, compute=compute
            ).run(Task("Q"))
        compute.connect.assert_not_called()

    async def test_bad_routes_and_cancellation_release_custom_compute(self):
        events = []
        task = ResearchTask()
        task.evaluate = AsyncMock()
        url = self.url

        class Pool:
            @asynccontextmanager
            async def connect(self, models):
                events.append(("open", dict(models)))
                try:
                    routes = dict.fromkeys(models.values(), url) if self.ready else {}
                    yield Inference(routes)
                finally:
                    events.append("closed")

        pool = Pool()
        swarm = Swarm(protocol=Recursive(), agents=1, compute=pool, model="inference")
        pool.ready = False
        with self.assertRaises(ValueError):
            await swarm.run(task)
        pool.ready = True

        def cancel(*_):
            raise asyncio.CancelledError

        with self.assertRaises(asyncio.CancelledError):
            await swarm.run(task, progress=cancel)
        self.assertEqual(
            events,
            [
                ("open", {"lead": "inference", "specialist": "inference"}),
                "closed",
            ]
            * 2,
        )
        self.assertFalse(self.calls)
        task.evaluate.assert_not_awaited()
