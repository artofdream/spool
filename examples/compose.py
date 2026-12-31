"""Swap the agent tools, model or protocol without rewriting the research task."""

import argparse
import asyncio

from spool import VLLM, Debate, Harness, Local, Recursive, Swarm, Task, tool


class ServiceLogs(Harness):
    """Each researcher has a separate harness and the host assigns its ID."""

    @tool
    async def read_log(self):
        return "DNS and TLS passed. Postgres rejected new connections at 100/100."


class Investigation(Task):
    question = "Why did checkout start returning 503 errors?"
    evidence = "The error rate rose when checkout scaled from 4 to 12 replicas."
    choices = ("database limit", "DNS failure", "expired certificate")
    required_tools = ("read_log",)

    async def evaluate(self, answer):
        return answer == "database limit"


async def investigate(compute, protocol):
    swarm = Swarm(
        agents=2,
        protocol=protocol,
        model="Qwen/Qwen3.5-2B",
        harness=ServiceLogs,
        compute=compute,
    )
    return await swarm.run(Investigation())


async def main(args):
    protocol = Recursive() if args.recursive else Debate(rounds=1)
    if args.offline:
        from examples.scripted import scripted_server

        async with scripted_server() as server:
            result = await investigate(VLLM(str(server.make_url("/v1"))), protocol)
    else:
        result = await investigate(Local(), protocol)
    print("Protocol:", result.details["protocol"])
    print("Verified answers:", result.answers)
    print("Correct:", result.evaluation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use scripted replies.")
    parser.add_argument("--recursive", action="store_true", help="Run Recursive.")
    asyncio.run(main(parser.parse_args()))
