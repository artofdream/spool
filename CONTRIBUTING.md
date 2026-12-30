# Contributing to Spool

Anyone can contribute. Fork the repository, create a branch and open a pull request against [main](https://github.com/matt-quant-heads-io/spool). Documentation fixes, new harness examples, reproductions and test cases are welcome. You can [open an issue](https://github.com/matt-quant-heads-io/spool/issues) to discuss a design or report a bug.

## Local checks

The test suite runs on Linux with Python 3.12, a C compiler and stable Rust. It uses local model stubs and captured market data. No API credentials, rented hardware or live trading accounts are needed.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-mcp.txt
cargo fmt --check
cargo build --locked
cargo test --locked
python -m unittest discover -s tests -v
python -m examples.incident --offline
python -m examples.earnings
```

The Rust integration tests use `target/debug/spool` by default. Set `SPOOL_BIN` to point at another build. The incident example should report a correct diagnosis with seven agents. The earnings example should produce three public posts and two private messages. You can verify the recorded benchmark results locally with the [report commands](bench/vast/README.md).

## Choosing a test

- **Tasks** can start from the [incident example](examples/incident.py) and [task guide](docs/tasks.md). Use synthetic or public evidence. Check your collector and evaluator with a correct and an incorrect answer. [Task tests](tests/test_tasks.py) exercise all five protocols through the public API.
- **Harnesses** belong in Python. Keep the caller's identity out of tool arguments. Annotate parameters and use a short docstring so MCP clients can discover new tools. See [the earnings example](examples/earnings.py).
- **Communication protocols** can start from the [Relay tutorial](docs/protocols.md#extend-the-protocol). It shows how to set roles, restrict deliveries, register your class and expose it in Chat. Test with the [recorded market and local stubs](tests/test_relay.py).
- **Delivery rules** belong in Rust. Include a rejection case and check that a failed send delivers nothing. Exercise private and public paths separately.
- **Benchmarks** should specify hardware, model, concurrency, workload, timing window and completed cycles. Identify simulated or replayed inputs.
- **Dashboard changes** should include a narrow-screen check and a screenshot when useful. Use public market data and avoid showing private messages.

Keep your pull request focused and include the commands you ran. Review `git diff --cached` before committing. Leave credentials, raw client settings, user logs, weights and rental details on your machine. See [security guidance](SECURITY.md) for sensitive reports.

Contributions are accepted under the [MIT license](LICENSE). Retain appropriate notices for third-party assets.
