# Bring your own problem

A **task** defines the question, evidence, tools and grading rule. A **protocol** decides who investigates, who can exchange messages and whose answers count. You can change either independently.

See [three tasks run with real models](task-runs.md) for example answers, two failed grades and the cost of testing all five protocols.

## 1. Run the example

Complete [Getting Started](../README.md#getting-started) and run these commands from the repository root.

```sh
python -m examples.incident --offline
python -m examples.incident --offline --protocol committee
```

The [incident](../examples/incident.py) asks why checkout failed after a deployment. The first run recruits six specialists. The second splits nine researchers into three groups with a delegate each and one judge. Both print `Correct: True`. The [scripted replies](../examples/scripted.py) make this a check of routing, tools and grading. To study model quality, run the same experiment with inference.

**Local CPU** on Linux x86-64

```sh
python scripts/local_model.py
python -m examples.incident --agents 3
```

This starts a private llama.cpp server, runs the task with up to three agents and closes the server. A lead can finish alone. Add `--hierarchical` to the installer if you also want the default 9B and 0.6B roles.

**Existing vLLM server** with the configured model and structured JSON output

```sh
export VLLM_BASE_URL=http://127.0.0.1:18400/v1
python -m examples.incident --protocol debate --agents 4
```

See [model routing](protocols.md#serve-the-models) for multiple endpoints. Passing `Swarm(base_url=...)` explicitly sends all roles to that endpoint. Use trusted endpoints because they receive your inputs and any configured `VLLM_API_KEY`. For an existing llama.cpp server, set `SPOOL_BACKEND=llama` as well as `VLLM_BASE_URL`.

## 2. Start with a question

Save this as `my_task.py`. With either model setup above, run `python my_task.py`.

```python
import asyncio

from spool import Swarm, Task

task = Task(
    "Which service should we investigate first? Give one reason.",
    evidence={"checkout": "503 errors", "payments": "healthy", "database": "pool exhausted"},
)
result = asyncio.run(Swarm(protocol="recursive", agents=3).run(task))
print(result.answer)
print(result.answers)
```

In a notebook with a running event loop, use `result = await Swarm(protocol="recursive").run(task)`.

A question can contain up to 2,000 characters. Use `evidence` for shared text or JSON data. Every model call can see it. Keep evidence short enough to leave room for messages and a reply. A URL is plain text unless you write a tool to fetch it.

**Need an exact label?** Set `choices = ("database limit", "DNS failure", "expired certificate")` on your class or pass `choices=` to `Task(...)`. Use at least two distinct labels of up to 150 characters each. The model receives a constrained output schema, and Spool checks the final votes against the labels. Researchers can still write free-form reports. See the [classification example](../examples/incident.py).

## 3. Add tools and an evaluator

Here is a complete example with a different observation for each researcher. Save it as `investigate.py` and run `python investigate.py`.

```python
import asyncio

from spool import Swarm, Task, tool


class ResearchTask(Task):
    question = "Which resource ran out? Begin with one word: connections, memory, or disk."
    evidence = "The checkout service scaled from 4 to 12 replicas at 14:02."
    focuses = ("Check resource limits.", "Test another explanation.")

    @tool
    async def read_metric(self, source):
        readings = {
            "app": "Memory 52% used. Disk 34% used.",
            "db": "100 of 100 connections in use. New sessions refused.",
        }
        return readings[source]

    async def observe(self, agent):
        source = "db" if agent.id.endswith("0") else "app"
        return await agent.call("read_metric", source=source)

    async def evaluate(self, answer):
        first = answer.split()[0].casefold().strip(".,:")
        return {"correct": first == "connections"}


result = asyncio.run(Swarm(protocol="committee", agents=6).run(ResearchTask()))
print(result.answer)
print(result.evaluation)
print(result.details["tools"]["read_metric"])
```

Each two-member group sees one database reading and one application reading. Expect six calls to `read_metric` and one call to `evaluate`. The judge can still be wrong.

- **`@tool`** marks an async method for researchers. By default each researcher runs every decorated method once with no arguments. Precompute costly shared data in `evidence` to avoid repeating a network request per agent.
- **`observe(self, agent)`** chooses the calls and their arguments in Python. You can use `agent.id`, `agent.assignment`, `agent.tools` and `await agent.call(name, **kwargs)`. Return short text or JSON. The model sees that return value. It cannot choose arbitrary Python methods.
- **`focuses`** rotates short instructions among researchers. Committee also uses these for group instructions unless you set `chat.committee.focuses` in YAML.
- **`evaluate(self, answer)`** receives the aggregate exactly once after message verification. Return a boolean, score or breakdown. The default is `None`. Keep the answer key in this method so agents cannot read it.

A task instance is shared by concurrent researchers. Keep per-agent data in local variables. Tools run with your Python process's permissions. Treat assignments and messages as untrusted input, and keep sensitive values out of model inputs and logs.

## 4. Choose who answers

`Swarm()` uses the `chat` section of [swarm.yaml](../swarm.yaml). Pass `config="my_swarm.yaml"` to use a copy. The same role models, instructions, communication permissions and protocol lock apply as in [Chat](protocols.md). Omitting `agents` uses the selected protocol's default.

| Protocol | What `agents` controls | Who calls task tools | Final voters |
| --- | --- | --- | --- |
| `peer_to_peer` | Multiples of 8 starting at 16. Optional host limit via [`max_agents`](protocols.md#peer-to-peer) | Every peer | All peers |
| `hierarchical` | Total workers across managers | Workers | Orchestrator |
| `debate` | Even total across both teams | Both sides | All debaters after rebuttals |
| `recursive` | Cap including the lead, up to YAML `max_agents` | Lead and recruited specialists | Lead |
| `committee` | Total members, divisible by group count | Members | Judge |

Text answers can contain up to 384 characters. Spool strips outer whitespace and counts exact matches. Ties go to the answer whose first voter ID sorts earliest. For open-ended prose, answers often differ in wording. Choose a protocol with one final voter or customize the voting rule.

For example, add this method to the class above to count labels across debaters. Also import `Counter` from `collections`.

```python
def aggregate(self, answers):
    labels = [text.split()[0].casefold().strip(".,:") for text in answers.values()]
    return Counter(labels).most_common(1)[0][0]
```

Spool passes `aggregate` a dictionary mapping voter IDs to answers, sorted by ID. It passes the returned value to your evaluator. Intermediate reports never count as extra votes.

## 5. Keep a run

Logs are temporary by default. Supply a **new directory** to save one run. Spool refuses to overwrite an existing directory.

```python
import asyncio

from examples.incident import ResearchTask
from spool import Swarm

result = asyncio.run(
    Swarm(protocol="recursive", agents=3, seed=42).run(
        ResearchTask(), output="runs/incident-01"
    )
)
print(result.answer, result.evaluation)
print(result.details["usage"])
print(result.board.search(message_type="research", limit=3))
```

| File | Contents |
| --- | --- |
| `result.json` | Aggregate and evaluation. Return JSON-compatible values when saving. |
| `metadata.json` | Question, models, population, usage, timings and verified statistics |
| `messages.jsonl` | Full delivery log, including private messages |
| `agents.jsonl` | Additional peer observations and message IDs for Peer-to-peer |
| `snapshot.json` | Captured book and history for Polymarket tasks |

`result.answers` includes private final votes for the host. Board search excludes direct messages and user requests. Treat the whole directory as private. To recheck the messages later without calling a model or rerunning your evaluator, use `details, board = completed(Path("runs/incident-01"))` with `from pathlib import Path` and `from spool.runner import completed`. Keep your task source and inputs separately if you want to repeat the experiment.

## Run a Polymarket task

```python
import asyncio

from spool import PolymarketTask, Swarm

task = PolymarketTask("examples/nvda.json")
result = asyncio.run(Swarm(protocol="recursive", agents=3).run(task))
print(result.answer, "% YES")
print(result.details["stats"]["mean"])
```

The built-in [PolymarketTask](../spool/market_task.py) uses recorded market tools and returns the mean YES probability from 0 to 100. A single final voter contributes its own probability. Use [Chat](../README.md#chat-with-a-swarm) for a live market. To explore just the messaging layer, run `python -m examples.earnings` without a model.

To run the NVIDIA earnings experiment with Qwen3-0.6B, follow the [109,000-peer replay](research.md#replay-the-109000-peer-experiment). You can start with 16 peers using the same task and configuration.

Custom tasks run as trusted Python code. The bundled browser, MCP forecast tools and Hugging Face launcher still use the market workflow. They do not accept or upload arbitrary task classes. Use the [harness guide](../README.md#extend-a-harness) for a custom agent loop or the [Relay tutorial](protocols.md#extend-the-protocol) for a new communication pattern.
