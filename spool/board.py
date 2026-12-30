"""Validate the published answers and expose a searchable view of public posts."""

import json
from collections import Counter
from statistics import mean, median


def distribution(scores):
    counts = Counter(scores)
    return {
        "count": len(scores),
        "mean": mean(scores),
        "median": median(scores),
        "histogram": [counts[p] for p in range(101)],
        "above": sum(p > 50 for p in scores),
        "below": sum(p < 50 for p in scores),
        "even": counts[50],
    }


def summarize(values, *, text=False):
    if text:
        return {"count": len(values), "counts": dict(Counter(values))}
    return distribution(values)


def text_answer(answer):
    return (
        isinstance(answer, dict)
        and answer.keys() == {"text"}
        and isinstance(answer["text"], str)
        and bool(answer["text"].strip())
        and len(answer["text"]) <= 384
    )


class Board:
    def __init__(
        self,
        path,
        agent_ids,
        *,
        private_final=False,
        private_senders=(),
        public_types=("research",),
        text=False,
    ):
        expected = set(agent_ids)
        self.posts = []
        self.public_types = public_types
        self.answers = answers = {}
        self.decision = None
        types = Counter()
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                kind = row["message_type"]
                if kind == "final_answer":
                    sender = row["sender"]
                    answer = json.loads(row["message"])
                    private = private_final or sender in private_senders
                    if (
                        row["board"] != (None if private else "answers")
                        or row["recipient_ids"] != (["user"] if private else [])
                        or sender not in expected
                        or sender in answers
                        or not isinstance(answer, dict)
                        or not isinstance(answer.get("text"), str)
                        or not answer["text"].strip()
                        or (text and not text_answer(answer))
                        or (
                            not text
                            and (
                                type(answer.get("p")) is not int
                                or not 0 <= answer["p"] <= 100
                            )
                        )
                    ):
                        raise ValueError("Invalid or duplicate final answer")
                    answers[sender] = answer["text"].strip() if text else answer["p"]
                    if len(expected) == 1:
                        self.decision = answer
                    if private:
                        continue
                elif (
                    not row["board"] or row["recipient_ids"] or kind not in public_types
                ):
                    # The user's instructions and all private messages stay out of search.
                    continue
                types[kind] += 1
                self.posts.append(row)
        if not expected or answers.keys() != expected:
            raise ValueError("Incomplete answers board")
        self.stats = {
            **summarize(list(answers.values()), text=text),
            "types": dict(types),
            "boards": len({p["board"] for p in self.posts}),
        }

    def search(self, query="", message_type="", offset=0, limit=10):
        if (
            not isinstance(query, str)
            or len(query) > 120
            or message_type not in ("", "final_answer", *self.public_types)
            or type(offset) is not int
            or offset < 0
            or type(limit) is not int
            or not 1 <= limit <= 30
        ):
            raise ValueError("Invalid search")
        term = query.strip().casefold()
        posts = [
            p
            for p in self.posts
            if (not message_type or p["message_type"] == message_type)
            and (
                not term
                or term in f"{p['sender']} {p['board']} {p['message']}".casefold()
            )
        ]
        return {"total": len(posts), "posts": posts[offset : offset + limit]}
