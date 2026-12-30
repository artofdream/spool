# What happened when we ran three tasks

We ran each task once per protocol with real model inference on one RTX PRO 6000 Server Edition. These small runs test the [Python API](tasks.md). A single answer per setting cannot establish which protocol performs best.

| Protocol | Checkout diagnosis | Latency grade | NVIDIA forecast |
| --- | --- | --- | ---: |
| Peer-to-peer | `database limit` (pass) | Pass | 76.69% YES |
| Hierarchical | `DNS failure` (fail) | Pass | 80% YES |
| Debate | `database limit` (pass) | Pass | 67.88% YES |
| Recursive | `database limit` (pass) | Pass | 95% YES |
| Committee | `database limit` (pass) | Fail | 60% YES |

The table reports the **aggregate** returned by `Swarm.run`. The incident and latency columns use different grading rules. The market had no known outcome at the time.

## How to interpret the results

**Checkout incident.** The [example](../examples/incident.py) gives researchers a simulated log with successful DNS and TLS checks and 100 of 100 database connections in use. All 16 peers and all eight debaters chose `database limit`. The Hierarchical orchestrator answered `DNS failure`. Its managers' reports arrived and its vote was valid, but the evaluator marked that answer incorrect.

**Batch latency.** A second task asked for the slowest stage and its measured duration. The evaluator required both `enrich` and `840` in the aggregate. Committee named the right stage but omitted the duration. Debate included both strings and passed despite giving an incorrect total. The three stages add up to 869 ms. Check every quantity that matters to your experiment, especially when grading free text.

**NVIDIA market.** We captured [this Polymarket contract](https://polymarket.com/event/what-price-will-nvda-hit-in-december-2026/will-nvda-reach-144-in-december-2026-from-december-21) at 22:48:08 UTC on December 30, 2026. All protocols received the same order book and 287 price samples. The YES midpoint was 8.1%. The market column shows the mean of the final voters' YES probabilities. All five forecasts were well above the midpoint. The [bundled snapshot](../examples/nvda.json) covers a different NVIDIA contract.

## Try the latency task

After [setting up a model](tasks.md#1-run-the-example), save this as `latency.py` in the repository root and run `python latency.py`. Change the protocol to repeat the exercise.

```python
import asyncio

from spool import Swarm, Task, tool


class Latency(Task):
    question = (
        "Which stage accounts for most of the batch latency, and why? "
        "Give the stage name and its measured duration."
    )
    evidence = "The stages run sequentially, once each, with no retries."

    @tool
    async def durations(self, *, batch):
        return {"batch": batch, "durations_ms": {"parse": 12, "enrich": 840, "write": 17}}

    async def observe(self, agent):
        return await agent.call("durations", batch="B7")

    async def evaluate(self, answer):
        return "enrich" in answer.lower() and "840" in answer


result = asyncio.run(Swarm(protocol="recursive").run(Latency()))
print(result.answer)
print(result.evaluation)
```

## Run details

We used vLLM 0.22.1 on Hugging Face Jobs, the [YAML defaults](../swarm.yaml) and seed `102729`. Most roles used Qwen3.5-2B. Hierarchical used a Qwen3.5-9B orchestrator, two Qwen3.5-2B managers and eight Qwen3-0.6B workers. The host ran the Python task classes in a dedicated validation job. The standard Hugging Face launcher runs the Polymarket example.

The Recursive lead answered the incident and market questions alone and recruited six specialists for latency. We verified all 81 final votes by replaying the logs without calling the models again. Across the 15 runs, Spool recorded 400 model calls and 627 deliveries (330 direct and 297 board posts). Those counts include 15 user requests and separate deliveries of the same report over both channels.

The GPU job ran for 645 seconds, including compilation, model loading and shutdown. At $2.75 per hour, the prorated cost was about $0.49.

## Additional checks

A separate job ran eight more examples on the same GPU type with Qwen3.5-2B. It took 298 seconds and cost about $0.23 prorated.

- **Minimal YAML.** Three runs used only `default_protocol: peer_to_peer` and `peer_to_peer: {agents: 16}` under `chat`. One tool read the [published benchmark CSV](../bench/vast/360s/confirmed.csv). All 16 peers correctly identified the H100 as supporting more Qwen3.5-9B agents than the 6000 Pro. The other runs repeated the incident and NVIDIA tasks.
- **Documentation.** We ran the [README example](../README.md#write-your-own-task) and four complete scripts from the [task guide](tasks.md). Both incident scripts passed. In the example with different metrics per researcher, the judge answered `memory` and the evaluator marked it wrong. The plain question and the bundled market replay had no evaluator.

We also ran the same Committee script on a CPU with llama.cpp and quantized Qwen3.5-2B. This time the judge answered `connections` and passed. Both runs made six metric reads and ten model calls. A single trial cannot explain the difference.
