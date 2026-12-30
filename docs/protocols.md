# Swarm protocols

[Chat](http://127.0.0.1:3000) runs one question at a time. A protocol chooses the participants, routes the request, schedules model calls and verifies the result. A harness binds each identity to its tools. The Rust router handles delivery and inference. See the [roadmap](roadmap.md) for the planned experiments.

Use **Ask a follow-up** to put the previous question and answer in the editable context field. Review it before sending. Each turn takes a fresh snapshot. Switching protocols or markets clears the attached follow-up. **History** lists each completed turn separately.

## Choose a protocol

**Peer-to-peer** broadcasts the question to the requests board. Each group has eight peers. Each agent exchanges evidence, asks one board author a private question and posts a final YES probability. The [original experiment](research.md) counts one vote per peer.

**Hierarchical** sends the question, link and notes to the orchestrator's private inbox. The default run uses 11 agent identities and 3 model instances.

| Stage | Who acts | What they receive and send |
| --- | --- | --- |
| Plan | 1 Qwen3.5-9B orchestrator | Read the private request. Send a brief to the managers. |
| Delegate | 2 Qwen3.5-2B managers | Read the brief. Give their respective teams an evidence check. |
| Research | 8 Qwen3-0.6B workers | Check the shared market snapshot and send an estimate with a reason to their manager. |
| Aggregate | Each manager | Check every assigned worker reported, then send one estimate and rationale to the orchestrator. |
| Decide | The orchestrator | Weigh the managers' reports against the original request. Return one final answer. |

The default hierarchy needs 14 successful model calls before retries. Workers are assigned round-robin across managers. Every report contributes to the count, mean, median and range at its parent. Each parent receives up to six reasons sampled across that range. A manager's estimate can differ from the worker mean. The worker chart is descriptive. Only the orchestrator can produce the accepted final answer.

## Configure communication

Edit the `chat` section of [swarm.yaml](../swarm.yaml) and restart the server. Set `default_protocol` to `peer_to_peer` or `hierarchical`. Each hierarchical role has its own `model`, `system_prompt` and three independent switches.

| Flag | When enabled |
| --- | --- |
| `direct_messages` | Allow DMs along a parent–child link when both endpoints opt in. |
| `read_boards` | Allow reading the role's shared boards when the sender can post. |
| `post_boards` | Allow writing to a shared board when the recipient can read. The orchestrator also publishes its final decision on `answers`. |

The orchestrator and managers share `management`. Each manager and its workers have a separate team board. Set `inspect_worker_boards: true` to let the orchestrator cross-check published worker reports directly when it has board read access. It receives a separate digest of those reports. The workers still count once.

The same assignment or report travels through every enabled channel. Recipients check that both copies match. Disable board posting for a role to keep its outgoing reports off the boards. If the orchestrator cannot post, its answer travels privately to the user. Initial user delivery is always private, even in board-only coordination. A model can repeat supplied information in its own output. Keep secrets out of questions and prompts.

To use only DMs, disable board reads and posts on all three roles. To use only boards between agents, disable DMs on all roles and enable both board switches. Spool rejects disconnected configurations before inference. Rust checks each direct recipient, board read, board write and model assignment. The default dashboard and peer protocols keep their existing policies.

The chat's count control sets the number of peers or the number of **workers**. Set `managers` in YAML between 1 and 100, with 1 to 100 workers per manager. These are input bounds. The [hardware benchmarks](../bench/vast/README.md) measure a different protocol. The browser cannot change prompts, role permissions or inference endpoints.

## Serve the models

Follow the [setup guide](guide.md#start-the-demo) to install dependencies and build Rust. On Linux x86-64 the CPU setup supports all three roles.

```sh
python scripts/local_model.py --hierarchical
python -m spool
```

The installer verifies the SHA-256 digest of each download. The 2B server starts on loopback port 18775. The first hierarchical request loads the 9B and 0.6B servers on 18776 and 18777. Allow several minutes on CPU. Start with a small group.

For vLLM, start each model with its configured name, structured regex output and at least 4,096 tokens of context. Set the following values on the Spool host. Each URL points to an already running service.

```sh
export VLLM_BASE_URL=http://127.0.0.1:18400/v1
export SPOOL_MANAGER_URL="$VLLM_BASE_URL"
export SPOOL_ORCHESTRATOR_URL=http://127.0.0.1:18401/v1
export SPOOL_WORKER_URL=http://127.0.0.1:18402/v1
export SPOOL_IN_FLIGHT=32
python -m spool
```

`VLLM_BASE_URL` handles the peer model and any role without an override. A gateway serving all three models can use that variable alone. Set a comma-separated list for replicas of the same model. Each agent stays on one replica. The concurrency limit is shared by calls to the same URL. Only use trusted endpoints because they receive the configured `VLLM_API_KEY`, if present. Never commit credentials.

## Extend the protocol

See [SwarmProtocol](../spool/protocols.py) and [HierarchicalProtocol](../spool/hierarchical.py). Implement `settings()` for public controls, `participants(size)` for validation, `run(request)` for scheduling and `results(path, meta)` for replay. Register the protocol for both new and saved runs in [chat.py](../spool/chat.py). Add progress labels and controls in the [chat client](../web/research.js). Test offline with a recorded snapshot and local model stubs as in [test_hierarchical.py](../tests/test_hierarchical.py).

`POST /api/research` accepts `protocol`, `question`, `link`, optional `notes` and optional `agents`. In hierarchical mode `agents` specifies workers. The response reports `workers`, `managers` and total `agents` including the orchestrator. Poll `GET /api/research` for progress and use `GET /api/research/history` to reopen a completed run. Private logs stay under `runs/research/`. Board search excludes DMs and user requests. The optional OpenRouter reader is limited to peer runs.
