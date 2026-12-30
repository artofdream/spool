"""Compile a management tree into explicit, per-identity delivery permissions."""

from dataclasses import dataclass

from .harness import Harness


@dataclass(frozen=True)
class Role:
    model: str
    system_prompt: str
    direct_messages: bool
    read_boards: bool
    post_boards: bool

    def __post_init__(self):
        for value in (self.model, self.system_prompt):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Each role needs a model and a system prompt.")
        for flag in (self.direct_messages, self.read_boards, self.post_boards):
            if type(flag) is not bool:
                raise ValueError("Communication switches must be booleans.")


@dataclass(frozen=True)
class Channel:
    """One direction of a parent-child link. Both endpoints must opt in."""

    direct: bool
    board: str | None

    @classmethod
    def between(cls, sender: Role, recipient: Role, board: str):
        direct = sender.direct_messages and recipient.direct_messages
        public = sender.post_boards and recipient.read_boards
        if not (direct or public):
            raise ValueError(
                f"No delivery path on {board}. Enable DMs or board posting and reading."
            )
        return cls(direct, board if public else None)

    def allow(self, access, sender, recipients):
        if self.direct:
            access[sender]["direct"].extend(recipients)
        if self.board:
            access[sender]["post"].add(self.board)
            for target in recipients:
                access[target]["read"].add(self.board)

    async def send(self, agent: Harness, recipients, kind, text):
        if self.direct:
            for recipient in recipients:
                await agent.call(
                    "send_message",
                    recipient_ids=[recipient],
                    message_type=kind,
                    message=text,
                )
        if self.board:
            await agent.call(
                "send_message", board=self.board, message_type=kind, message=text
            )

    async def receive(self, agent: Harness, senders, kind):
        """Only consume delivered messages. Reconcile dual delivery exactly once."""
        streams = []
        if self.direct:
            streams.append(await agent.call("read_inbox"))
        if self.board:
            streams.append(await agent.call("read_message_boards", board=self.board))
        expected = set(senders)
        result = None
        for stream in streams:
            items = [
                m
                for m in stream
                if m["message_type"] == kind and m["sender"] in expected
            ]
            received = {m["sender"]: m["message"] for m in items}
            if len(items) != len(expected) or received.keys() != expected:
                raise ValueError(f"Incomplete or duplicate {kind} delivery")
            if result is not None and received != result:
                raise ValueError("Inconsistent direct and board deliveries")
            result = received
        return result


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
        def rights(model):
            return {"model": model, "direct": [], "post": set(), "read": set()}

        access = {key: rights(role.model) for key, role in self.roles.items()}
        # A private user request is a host operation, independent of inter-agent DMs.
        access["user"] = rights(None)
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
        boards = set()
        for rules in access.values():
            boards.update(rules["post"])
            for field in ("post", "read"):
                rules[field] = sorted(rules[field])
        # Inboxes hold one assignment plus all reports. Boards also hold one brief.
        return {
            "boards": sorted(boards),
            "max_read": widest + 1,
            "max_sends": widest + 3,
            "max_chars": 2000,
            "max_recipients": 1,
            "access": access,
        }
