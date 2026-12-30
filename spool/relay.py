"""Opt-in tutorial protocol. One scout hands evidence to one voting reviewer."""

import json

from .board import Board
from .protocols import RoleProtocol, Run, StagedDiscussion
from .research import generate
from .roles import Channel, broadcast_permissions, delivery_policy


def pairs(size):
    if type(size) is not int or not 2 <= size <= 100 or size % 2:
        raise ValueError("Relay needs an even number of agents from 2 to 100.")
    return {f"scout-{i}": f"reviewer-{i}" for i in range(size // 2)}


class RelayNetwork:
    """Use the same channels to configure Rust and to send and check reports."""

    def __init__(self, size, roles):
        self.pairs = pairs(size)
        self.roles = {scout: roles["scout"] for scout in self.pairs}
        self.roles.update(
            {reviewer: roles["reviewer"] for reviewer in self.pairs.values()}
        )
        self.reports = {
            scout: Channel.between(roles["scout"], roles["reviewer"], scout)
            for scout in self.pairs
        }

    def policy(self):
        access = broadcast_permissions(self.roles, voters=set(self.pairs.values()))
        for scout, reviewer in self.pairs.items():
            self.reports[scout].allow(access, scout, [reviewer])
        # A reviewer can receive both a private request and a private report.
        # A scout can deliver one report over both channels.
        return delivery_policy(access, max_read=2, max_sends=2)


class RelayProtocol(RoleProtocol):
    name = "relay"

    def __init__(self, *, agents, roles):
        if set(roles) != {"scout", "reviewer"}:
            raise ValueError("Configure a scout and a reviewer.")
        super().__init__(roles)
        self.agents = agents
        RelayNetwork(agents, self.roles)  # Reject disconnected roles at startup.

    def settings(self):
        return {
            "size": self.agents,
            "min": 2,
            "max": 100,
            "step": 2,
            "model": self.models["reviewer"],
            **self.role_settings(),
            "label": "Relay",
            "route": "Each scout sends one report to a reviewer. Only reviewers vote.",
            "stages": {
                "collect": [
                    "Collecting evidence",
                    "Scouts check the market and send their reports.",
                ],
                "assess": [
                    "Reviewing reports",
                    "Each reviewer weighs one report and votes.",
                ],
            },
        }

    def participants(self, size):
        pairs(size)
        return {"agents": size, "model": self.models["reviewer"], "models": self.models}

    async def run(self, request: Run):
        network = RelayNetwork(request.size, self.roles)
        await self.run_roles(request, network, Relay, network.roles)

    @staticmethod
    def results(path, meta):
        # History must be readable even after the host changes its YAML.
        voters = pairs(meta["agents"]).values()
        private = not meta["channels"]["reviewer"]["post_boards"]
        board = Board(
            path / "messages.jsonl",
            voters,
            private_final=private,
            text=meta.get("answer_format") == "text",
        )
        return board, {
            "models": meta["models"],
            "channels": meta["channels"],
            "private_final": private,
        }


class Relay(StagedDiscussion):
    async def execute(self):
        self.request = {
            "message_type": "research_request",
            "message": f"{self.run.question}\n{self.run.notes}".strip(),
        }
        if any(role.read_boards for role in self.network.roles.values()):
            await self.tools["user"].call(
                "send_message", board="requests", **self.request
            )
        await self.stage("collect", self.network.pairs, self.collect)
        await self.stage("assess", self.network.pairs, self.assess)

    async def infer(self, key, index, observation, kind):
        role = self.network.roles[key]
        if role.read_boards:
            channel = Channel(False, "requests")
        else:
            channel = Channel(True, None)
            await self.tools["user"].call(
                "send_message", recipient_ids=[key], **self.request
            )
        request = await channel.receive(self.tools[key], ["user"], "research_request")
        if self.run.text:
            prompt = f"Request: {request['user']}\n{observation}"
            return await self.respond(key, prompt, index, final=kind == "estimate")
        market = self.run.task.data.market
        task = (
            f"Request: {request['user']}\nContract: {market['question']}\n"
            f"Settlement rules: {market['rules'][:2000]}\n"
        )
        if kind == "estimate":
            task += "Return p (integer YES probability from 0 to 100) and text (a short reason).\n"
        return await generate(
            self.bus,
            key,
            role.model,
            role.system_prompt,
            task + observation,
            kind,
            self.run.seed + index,
        )

    async def collect(self, scout, index):
        signal = await self.run.task.observation(
            self.tools[scout], index % 4, self.run.question
        )
        report = await self.infer(scout, index, signal, "answer")
        await self.network.reports[scout].send(
            self.tools[scout], [self.network.pairs[scout]], "research", report["text"]
        )

    async def assess(self, scout, index):
        reviewer = self.network.pairs[scout]
        agent = self.tools[reviewer]
        # Read through the router. No Python variable carries the report across stages.
        reports = await self.network.reports[scout].receive(agent, [scout], "research")
        if self.run.text:
            detail = await self.run.task.collect(agent, self.run.question)
        else:
            quote = await agent.call("get_market_price")
            detail = f"YES midpoint: {quote['yes']:.1%}."
        vote = await self.infer(
            reviewer,
            index,
            f"{detail} Scout report: {reports[scout]}",
            "estimate",
        )
        target = (
            {"board": "answers"}
            if self.network.roles[reviewer].post_boards
            else {"recipient_ids": ["user"]}
        )
        await agent.call(
            "send_message",
            **target,
            message_type="final_answer",
            message=json.dumps(vote),
        )
