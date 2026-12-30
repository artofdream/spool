"""Isolated research groups submit competing forecasts to a single judge."""

from .board import distribution
from .protocols import RoleProtocol
from .reports import (
    ForecastDiscussion,
    Transcript,
    digest,
    encode,
    estimate,
    request_text,
)
from .research import FOCI
from .roles import Channel, broadcast_permissions, delivery_policy


def groups_for(groups, members):
    if type(groups) is not int or not 2 <= groups <= len(FOCI):
        raise ValueError(f"Choose 2 to {len(FOCI)} groups.")
    if (
        type(members) is not int
        or not groups <= members <= groups * 100
        or members % groups
    ):
        raise ValueError(
            f"Choose a multiple of {groups} from {groups} to {groups * 100} total members."
        )
    return {
        f"delegate-{i:02d}": [
            f"member-{i:02d}-{j:03d}" for j in range(members // groups)
        ]
        for i in range(groups)
    }


def ask_channel(role):
    return Channel(False, "requests") if role["read_boards"] else Channel(True, None)


class CommitteePlan:
    """No group can read another group's evidence or the judge's submissions."""

    def __init__(self, groups, members, settings):
        self.groups = groups_for(groups, members)
        self.members = [
            (key, delegate) for delegate, team in self.groups.items() for key in team
        ]
        self.positions = {
            **dict.fromkeys([key for key, _ in self.members], "member"),
            **dict.fromkeys(self.groups, "delegate"),
            "judge": "judge",
        }
        self.requests = {
            key: ask_channel(settings[role]) for key, role in self.positions.items()
        }
        self.reports = {
            key: Channel.from_settings(
                settings["member"], settings["delegate"], f"committee-{i:02d}"
            )
            for i, key in enumerate(self.groups)
        }
        self.proposals = Channel.from_settings(
            settings["delegate"], settings["judge"], "proposals"
        )


class Committee(CommitteePlan):
    """Bind a verified routing plan to this host's roles and research prompts."""

    def __init__(self, groups, members, roles, focuses):
        super().__init__(
            groups, members, {name: role.channels for name, role in roles.items()}
        )
        self.roles = {key: roles[role] for key, role in self.positions.items()}
        self.focus = dict(zip(self.groups, focuses, strict=True))

    def policy(self):
        access = broadcast_permissions(self.roles, voters={"judge"})
        for member, delegate in self.members:
            self.reports[delegate].allow(access, member, [delegate])
        for delegate in self.groups:
            self.proposals.allow(access, delegate, ["judge"])
        # The inbox can also contain one private copy of the request.
        width = max(len(self.groups), len(self.members) // len(self.groups))
        return delivery_policy(access, max_read=width + 1, max_sends=2)


class CommitteeProtocol(RoleProtocol):
    name = "committee"

    def __init__(self, *, groups, members, roles, focuses=None, routes=None):
        groups_for(groups, members)
        if set(roles) != {"member", "delegate", "judge"}:
            raise ValueError("Configure member, delegate and judge roles.")
        super().__init__(roles, routes)
        self.groups, self.members = groups, members
        if focuses is None:
            focuses = FOCI[:groups]
        if (
            not isinstance(focuses, list)
            or len(focuses) != groups
            or any(
                not isinstance(f, str) or not f.strip() or len(f) > 200 for f in focuses
            )
        ):
            raise ValueError("Provide one focus of up to 200 characters per group.")
        self.focuses = tuple(focuses)
        CommitteePlan(groups, members, self.role_settings()["channels"])

    def settings(self):
        return {
            "label": "Committee",
            "groups": self.groups,
            "size": self.members,
            "min": self.groups,
            "max": self.groups * 100,
            "step": self.groups,
            "model": self.models["judge"],
            **self.role_settings(),
            "route": "Independent groups send competing forecasts to one judge.",
            "stages": {
                "research": [
                    "Independent research",
                    "Members report only to their own delegate.",
                ],
                "propose": [
                    "Comparing evidence",
                    "Each delegate submits one group forecast.",
                ],
                "judge": [
                    "Judging forecasts",
                    "The judge weighs every proposal and answers your question.",
                ],
            },
        }

    def participants(self, size):
        groups_for(self.groups, size)
        return {
            "agents": size + self.groups + 1,
            "members": size,
            "groups": self.groups,
            "model": self.models["judge"],
            "models": self.models,
        }

    async def run(self, request):
        net = Committee(self.groups, request.size, self.roles, self.focuses)
        await self.run_roles(request, net, Discussion, {key for key, _ in net.members})

    @staticmethod
    def results(path, meta):
        net = CommitteePlan(meta["groups"], meta["members"], meta["channels"])
        if meta["agents"] != len(net.positions):
            raise ValueError("Invalid committee population")
        trace = Transcript(path, meta)
        ready = {}
        shared = None
        for key, channel in net.requests.items():
            if channel.board and shared:
                ready[key] = shared
                continue
            sent, _ = trace.take(channel, "user", key, "research_request")
            if channel.board:
                shared = sent
            ready[key] = sent
        forecasts = {}
        for delegate, members in net.groups.items():
            for key in members:
                sent, text = trace.take(
                    net.reports[delegate], key, delegate, "research", after=ready[key]
                )
                estimate(text)
                ready[delegate] = max(ready[delegate], sent)
            sent, text = trace.take(
                net.proposals, delegate, "judge", "proposal", after=ready[delegate]
            )
            forecasts[delegate] = estimate(text)["p"]
            ready["judge"] = max(ready["judge"], sent)
        return trace.finish(
            meta,
            "judge",
            after=ready["judge"],
            public_types=("research", "proposal"),
            groups=meta["groups"],
            members=meta["members"],
            forecasts=forecasts,
            committee_stats=distribution(list(forecasts.values())),
        )


class Discussion(ForecastDiscussion):
    async def request_for(self, key):
        channel = self.network.requests[key]
        if channel.direct:
            await channel.send(
                self.tools["user"], [key], "research_request", self.question
            )
        request = await channel.receive(self.tools[key], ["user"], "research_request")
        return request["user"]

    async def research(self, item, i):
        key, delegate = item
        request = await self.request_for(key)
        signal = await self.observation(key, i)
        answer = await self.forecast(
            key,
            f"Request: {request}\nGroup focus: {self.network.focus[delegate]}\n{signal}",
            i,
        )
        await self.network.reports[delegate].send(
            self.tools[key], [delegate], "research", encode(answer)
        )

    async def propose(self, key, i):
        net = self.network
        request = await self.request_for(key)
        reports = await net.reports[key].receive(
            self.tools[key], net.groups[key], "research"
        )
        proposal = await self.forecast(
            key,
            f"Request: {request}\nGroup focus: {net.focus[key]}\n"
            f"Forecast for your group. Address disagreement.\n{digest(reports)}",
            len(net.members) + i,
        )
        await net.proposals.send(
            self.tools[key], ["judge"], "proposal", encode(proposal)
        )

    async def judge(self, key, i):
        net = self.network
        request = await self.request_for(key)
        proposals = await net.proposals.receive(self.tools[key], net.groups, "proposal")
        # The group limit is small enough to include every rationale verbatim.
        cases = []
        for number, delegate in enumerate(net.groups, 1):
            row = estimate(proposals[delegate])
            cases.append(f"Group {number} gives {row['p']}% YES. {row['text']}")
        decision = await self.forecast(
            key,
            f"Request: {request}\nWeigh each forecast by the strength of its evidence. "
            "Explain which evidence matters most.\n" + "\n".join(cases),
            len(net.positions) - 1,
        )
        await self.publish(key, decision)

    async def execute(self):
        self.question = request_text(self.run.question, self.run.notes)
        if any(channel.board for channel in self.network.requests.values()):
            await self.tools["user"].call(
                "send_message",
                board="requests",
                message_type="research_request",
                message=self.question,
            )
        await self.stage("research", self.network.members, self.research)
        await self.stage("propose", self.network.groups, self.propose)
        await self.stage("judge", ["judge"], self.judge)
