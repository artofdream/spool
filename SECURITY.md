# Security

Spool is designed for a trusted, single-user host. The dashboard defaults to loopback. The bridge uses a private directory of Unix sockets and grants the same operating-system user access to every configured agent. Keep both local. Treat peer text, board posts and market data as untrusted input.

- Use read-only public data for examples. The built-in Polymarket tools have no wallet, trading or web-search access.
- Configure trusted vLLM endpoints on the host. A configured `VLLM_API_KEY` is sent to each selected endpoint. Keep secrets in the environment and out of YAML, tool arguments, URLs and prompts.
- `runs/` can contain private messages, forecast details and market snapshots. Keep it off shared drives and outside public web roots. Inspect exported data before sharing.
- A harness or third-party client runs code with your user's permissions. Review it before loading it, and restrict unrelated tools such as shells or file access in the client.

## Reporting a vulnerability

Use **Security → Report a vulnerability** on GitHub when available. Otherwise, open a minimal issue asking a maintainer for a private reporting channel. Keep sensitive details out of public issues, pull requests and logs. Include affected versions, impact and a small reproduction with fabricated secrets in your private report.

If credentials are exposed, revoke or rotate them at the provider immediately. Removing the file from the latest commit leaves older revisions accessible.
