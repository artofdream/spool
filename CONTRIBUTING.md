# Contributing to Spool

Anyone can contribute. Fork the repository, create a branch and open a pull request against [main](https://github.com/matt-quant-heads-io/spool). Documentation fixes, new harness examples, reproductions and test cases are welcome. You can [open an issue](https://github.com/matt-quant-heads-io/spool/issues) to discuss a design or report a bug.

## Local checks

The [regression suite](docs/testing.md) runs on Linux with Python 3.12, a C compiler and stable Rust with rustfmt. It uses the Rust router, recorded evidence, scripted inference and a headless browser. No provider credentials or GPU are needed.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-test.txt
python -m playwright install --with-deps --only-shell chromium
bash scripts/test.sh
```

The last command runs the same checks as pull request CI. If Chromium is already installed, skip the browser installation and run `SPOOL_CHROMIUM=/usr/bin/chromium bash scripts/test.sh` with its actual path. See [focused tests and scale checks](docs/testing.md#focused-checks) for faster development loops and the opt-in 109,000-agent run.

## Choosing a test

- **Tasks** can start from the [incident example](examples/incident.py) and [task guide](docs/tasks.md). Use synthetic or public evidence. Check your collector and evaluator with a correct and an incorrect answer. [Task tests](tests/test_tasks.py) exercise all five protocols through the public API.
- **Harnesses** belong in Python. Keep the caller's identity out of tool arguments. Annotate parameters and use a short docstring so MCP clients can discover new tools. See [the earnings example](examples/earnings.py).
- **Communication protocols** can start from the [Relay tutorial](docs/protocols.md#extend-the-protocol). It shows how to set roles, restrict deliveries, register your class and expose it in Chat. Test with the [recorded market and local stubs](tests/test_relay.py).
- **Delivery rules** belong in Rust. Include a rejection case and check that a failed send delivers nothing. Exercise private and public paths separately.
- **Benchmarks** should specify hardware, model, concurrency, workload, timing window and completed cycles. Identify simulated or replayed inputs.
- **Dashboard changes** should include a narrow-screen check and a screenshot when useful. Use public market data and avoid showing private messages.

Keep your pull request focused and include the commands you ran. Review `git diff --cached` before committing. Leave credentials, raw client settings, user logs, weights and rental details on your machine. See [security guidance](SECURITY.md) for sensitive reports.

Contributions are accepted under the [MIT license](LICENSE). Retain appropriate notices for third-party assets.
