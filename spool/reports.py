"""Research, single-decision delivery and replay checks for role-based protocols."""

import json
from collections import Counter

from .board import Board, distribution, text_answer
from .protocols import StagedDiscussion
from .research import valid_local
from .roles import Channel


def encode(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def request_text(question, notes):
    return f"{question}\n{notes}".strip()


def digest(reports, *, text=False):
    """Count every vote. Bound the evidence passed into a single model context."""
    if text:
        reasons = {
            key: estimate(value, text=True)["text"]
            for key, value in sorted(reports.items())
        }
        # Count repeated conclusions once when selecting representative reports.
        counts = Counter(reasons.values())
        authors = {}
        for key, reason in reasons.items():
            authors.setdefault(reason, key)
        return f"{len(reasons)} reports, {len(counts)} distinct. Sample:\n" + "\n".join(
            f"{authors[reason]} ({n} reports): {reason}"
            for reason, n in counts.most_common(6)
        )
    items = []
    for key, payload in reports.items():
        vote = estimate(payload)
        items.append((vote["p"], key, vote["text"]))
    items.sort()
    scores = [item[0] for item in items]
    stats = distribution(scores)
    # Deterministic quantiles keep dissent visible even on a large team.
    sample = (
        [items[i * (len(items) - 1) // 5] for i in range(6)]
        if len(items) > 6
        else items
    )
    return (
        f"{len(scores)} reports. Mean YES {stats['mean']:.2f}%, median {stats['median']}%, "
        f"range {scores[0]}–{scores[-1]}%. Selected reasons across that range:\n"
        + "\n".join(f"{key} gave {p}% YES. {reason}" for p, key, reason in sample)
    )


def final_channel(role):
    return Channel(False, "answers") if role["post_boards"] else Channel(True, None)


def estimate(payload, *, text=False):
    row = json.loads(payload)
    if not (text_answer(row) if text else valid_local("estimate", row)):
        raise ValueError("Invalid research report")
    return row


class ReportDiscussion(StagedDiscussion):
    async def observation(self, key, index, assignment):
        return await self.run.task.observation(self.tools[key], index, assignment)

    async def publish(self, key, answer):
        channel = final_channel(self.network.roles[key].channels)
        await channel.send(self.tools[key], ["user"], "final_answer", encode(answer))


class Transcript:
    """Consume exactly the expected deliveries, in dependency order, on replay."""

    def __init__(self, path, meta):
        self.log = path / "messages.jsonl"
        self.messages = {}
        self.traffic = Counter()
        request = request_text(meta["question"], meta["notes"])
        with self.log.open() as stream:
            for number, line in enumerate(stream, 1):
                row = json.loads(line)
                board, recipients = row["board"], row["recipient_ids"]
                if (
                    row["id"] != number
                    or not isinstance(recipients, list)
                    or len(recipients) != (1 if board is None else 0)
                    or not isinstance(row["message"], str)
                    or not row["message"].strip()
                    or (
                        row["message_type"] == "research_request"
                        and row["message"] != request
                    )
                ):
                    raise ValueError("Invalid delivery")
                address = (row["sender"], row["message_type"], board, tuple(recipients))
                if address in self.messages:
                    raise ValueError("Duplicate delivery")
                self.messages[address] = number, row["message"]
                self.traffic["direct" if board is None else "board"] += 1
        if self.traffic.total() != meta["tools"].get("send_message", 0) + sum(
            sender == "user" for sender, *_ in self.messages
        ):
            raise ValueError("Send count does not match the transcript")

    def take(self, channel, sender, target, kind, *, after=0):
        """A dual delivery uses the same payload, DM first, and counts once."""
        paths = []
        if channel.direct:
            paths.append((None, (target,)))
        if channel.board:
            paths.append((channel.board, ()))
        text = None
        for destination in paths:
            item = self.messages.pop((sender, kind, *destination), None)
            if (
                item is None
                or item[0] <= after
                or (text is not None and item[1] != text)
            ):
                raise ValueError(f"Missing, inconsistent or out-of-order {kind}")
            after, text = item
        return after, text

    def finish(self, meta, voter, *, after, public_types, **details):
        channel = final_channel(meta["channels"][voter])
        _, text = self.take(channel, voter, "user", "final_answer", after=after)
        if self.messages:
            raise ValueError("Unexpected messages in transcript")
        prose = meta.get("answer_format") == "text"
        board = Board(
            self.log,
            [voter],
            private_final=channel.direct,
            public_types=public_types,
            text=prose,
        )
        return board, {
            "decision": estimate(text, text=prose),
            "private_final": channel.direct,
            "models": meta["models"],
            "channels": meta["channels"],
            "traffic": dict(self.traffic),
            **details,
        }
