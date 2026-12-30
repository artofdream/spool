"""Server-owned model, instructions and communication permissions for each role."""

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

    @property
    def channels(self):
        return {
            "direct_messages": self.direct_messages,
            "read_boards": self.read_boards,
            "post_boards": self.post_boards,
        }


@dataclass(frozen=True)
class PeerRole(Role):
    """Defaults also support the original agent-count-only YAML and research CLI."""

    model: str = "Qwen/Qwen3.5-2B"
    system_prompt: str = "You are a research agent. Check the evidence before forming an independent answer."
    direct_messages: bool = True
    read_boards: bool = True
    post_boards: bool = True

    @property
    def shared_research(self):
        return self.read_boards and self.post_boards

    def __post_init__(self):
        super().__post_init__()
        if not (self.direct_messages or self.shared_research):
            raise ValueError("Peers need direct messages or both board permissions.")


@dataclass(frozen=True)
class Channel:
    """One direction of a communication link. Both endpoints must opt in."""

    direct: bool
    board: str | None

    @classmethod
    def between(cls, sender: Role, recipient: Role, board: str):
        return cls.from_settings(sender.channels, recipient.channels, board)

    @classmethod
    def from_settings(cls, sender, recipient, board):
        direct = sender["direct_messages"] and recipient["direct_messages"]
        public = sender["post_boards"] and recipient["read_boards"]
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
        if not recipients:
            raise ValueError("Missing channel recipients")
        if self.direct:
            for recipient in recipients:
                sent = await agent.call(
                    "send_message",
                    recipient_ids=[recipient],
                    message_type=kind,
                    message=text,
                )
        if self.board:
            sent = await agent.call(
                "send_message", board=self.board, message_type=kind, message=text
            )

        return sent["id"]

    async def receive(self, agent: Harness, senders, kind, *, after_id=0):
        """Only consume delivered messages. Reconcile dual delivery exactly once."""
        streams = []
        if self.direct:
            streams.append(await agent.call("read_inbox", after_id=after_id))
        if self.board:
            streams.append(
                await agent.call(
                    "read_message_boards", board=self.board, after_id=after_id
                )
            )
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


def permissions(roles):
    def rights(model):
        return {"model": model, "direct": [], "post": set(), "read": set()}

    return {
        "user": rights(None),
        **{key: rights(role.model) for key, role in roles.items()},
    }


def broadcast_permissions(roles, *, voters=None):
    """Give everyone the question. Only voters may return a final answer."""
    access = permissions(roles)
    host = access["user"]
    for key, role in roles.items():
        if role.read_boards:
            host["post"].add("requests")
            access[key]["read"].add("requests")
        else:
            host["direct"].append(key)
        if voters is not None and key not in voters:
            continue
        if role.post_boards:
            access[key]["post"].add("answers")
            host["read"].add("answers")
        else:
            access[key]["direct"].append("user")
    host["max_sends"] = len(host["direct"]) + len(host["post"])
    return access


def delivery_policy(access, *, max_read, max_sends, max_recipients=1):
    boards = set()
    for rules in access.values():
        boards.update(rules["post"])
        for field in ("post", "read"):
            rules[field] = sorted(rules[field])
    return {
        "boards": sorted(boards),
        "max_read": max_read,
        "max_sends": max_sends,
        "max_chars": 2000,
        "max_recipients": max_recipients,
        "access": access,
    }
