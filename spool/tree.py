"""Compile a management tree into explicit, per-identity delivery permissions."""

from dataclasses import dataclass

from .roles import Channel, Role, delivery_policy, permissions


@dataclass(frozen=True)
class Team:
    parent: str
    members: tuple[str, ...]
    down: Channel
    up: Channel

    @classmethod
    def build(cls, parent, members, senior, junior, board):
        return cls(
            parent,
            tuple(members),
            Channel.between(senior, junior, board),
            Channel.between(junior, senior, board),
        )

    async def assign(self, tools, text):
        await self.down.send(tools[self.parent], self.members, "assignment", text)

    async def task(self, tools, member):
        received = await self.down.receive(tools[member], [self.parent], "assignment")
        return received[self.parent]

    async def report(self, tools, member, text):
        await self.up.send(tools[member], [self.parent], "research", text)

    async def collect(self, tools):
        return await self.up.receive(tools[self.parent], self.members, "research")


class Tree:
    def __init__(
        self,
        roles: dict[str, Role],
        managers: int,
        workers: int,
        *,
        inspect_worker_boards=False,
    ):
        leads = [f"manager-{i:03d}" for i in range(managers)]
        ids = [f"worker-{i:05d}" for i in range(workers)]
        self.head = Team.build(
            "orchestrator", leads, roles["orchestrator"], roles["manager"], "management"
        )
        self.teams = [
            Team.build(
                lead,
                ids[i::managers],
                roles["manager"],
                roles["worker"],
                f"team-{i:03d}",
            )
            for i, lead in enumerate(leads)
        ]
        self.roles = {
            "orchestrator": roles["orchestrator"],
            **dict.fromkeys(leads, roles["manager"]),
            **dict.fromkeys(ids, roles["worker"]),
        }
        self.workers = [
            (team, worker) for team in self.teams for worker in team.members
        ]
        self.inspections = [
            (Channel(False, team.up.board), team.members)
            for team in self.teams
            if inspect_worker_boards
            and roles["orchestrator"].read_boards
            and team.up.board
        ]

    def policy(self):
        access = permissions(self.roles)
        # A private user request is independent of inter-agent DMs.
        access["user"]["direct"].append("orchestrator")
        for channel, _ in self.inspections:
            access["orchestrator"]["read"].add(channel.board)
        if self.roles["orchestrator"].post_boards:
            access["orchestrator"]["post"].add("answers")
            access["user"]["read"].add("answers")
        else:
            access["orchestrator"]["direct"].append("user")
        widest = 0
        for team in [self.head, *self.teams]:
            widest = max(widest, len(team.members))
            team.down.allow(access, team.parent, team.members)
            for member in team.members:
                team.up.allow(access, member, [team.parent])
        # Inboxes hold one assignment plus all reports. Boards also hold one brief.
        return delivery_policy(access, max_read=widest + 1, max_sends=widest + 3)
