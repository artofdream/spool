# Run a task against Strata

Start an installed [Strata](https://github.com/Niko1221/Strata) profile with one slot. Use its loopback address and the model ID from `/v1/models`. The example uses port 19378. Run the following commands from a Spool checkout with the Rust router built and the Python dependencies installed.

```sh
python -m scripts.probe_server http://127.0.0.1:19378/v1 --model qwen3.8-flash-next-iq3_xxs
```

The probe checks a structured answer, then tries `seed` and `chat_template_kwargs` separately. The task below doesn't require either optional field.

```python
import asyncio
from spool import Swarm, Task, VLLM

compute = VLLM("http://127.0.0.1:19378/v1", backend="openai", slots=1)
swarm = Swarm(protocol="recursive", agents=1,
              model="qwen3.8-flash-next-iq3_xxs", compute=compute)
task = Task(
    "Which stage took the longest? Choose a label from the measurements.",
    evidence={"parse": 12, "enrich": 840, "write": 17},
    choices=("parse", "enrich", "write"),
)
result = asyncio.run(swarm.run(task))
print(result.answer, result.details["usage"])
```

## One local run

Windows, RTX 3090 (24 GiB), Strata CLI 0.2.10 with CUDA engine 0.1.56, Qwen3.8-Flash-Next IQ3_XXS, DFlash2, 4,096-token context, memory-mapped experts, three CPU workers and one inference slot. The server ran offline. On Windows, set `SPOOL_BIN` to the full path to `target/debug/spool.exe`.

- Startup to ready: 39.2 s. All three probe requests passed in 91.1 s total.
- The subsequent task returned `enrich` in one call: 314 prompt tokens and 293 completion tokens. `Swarm.run` took 39.9 s including prompt processing. Strata reported 11.2 tokens/s during decode.

This checks a single request at a time, not concurrent capacity or model accuracy. The server reported that its optional `jsonschema` package was absent. Spool validated the returned answers; passing the probe does not establish server-side schema enforcement or that the server honored the optional fields.
