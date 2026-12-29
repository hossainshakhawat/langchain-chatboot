# ADR-0005: Local-only models behind a privacy guard; no default provider

## Status
Accepted (M1.1, M1.2).

## Context
The owner decided that no document text may leave the machine (D4) and that there is no default provider (D1).

## Decision
**Guarantee, stated precisely:** this application never sends text to a non-loopback endpoint and never configures
remote providers or tracing. What a local model server does with the text (Ollama cloud models, a gateway that forwards
upstream) is outside the guard and is handled by deployment requirements.

Providers are `ollama`, `openai_compatible` (a server on this machine) and `huggingface_local` (embeddings only).
Startup fails with `CONFIG_PROVIDER_NOT_SET` when one is missing. `check_endpoint` is the only gate: it rejects unknown
providers, `-cloud` / `:cloud` model tags, and every host that is not `localhost` or a loopback literal (a LAN box only
by exact IP in `privacy.allowed_hosts`); there are no DNS lookups. Clients are hermetic: explicit `base_url`
(`localhost` becomes `127.0.0.1`), `trust_env=False`, `follow_redirects=False`, and for OpenAI-compatible clients
`openai_proxy=None` (langchain-openai otherwise reads `OPENAI_PROXY` from the environment and refuses to start with a
custom HTTP client). The four tracing variables are rejected and then forced to `false`; library telemetry is off.

## Alternatives
- Hosted providers behind PII redaction: cannot guarantee no leak; rejected by the owner.
- An OS egress firewall as the only control: outside this repository, so it cannot replace the guard.
- No remote client packages at all: stronger, but the guard plus no hosted extras gets most of it.

## Consequences
Deployment requirements, repeated in the README: run Ollama with `OLLAMA_NO_CLOUD=1`, and apply a default-deny outbound
OS rule for the user that runs the model server and this application (with a temporary exception for one-time
downloads). `privacy.allow_remote_providers: true` stays as an explicit, logged, unsupported escape hatch.
Small local models are slower and less reliable, hence the tolerant parsers, longer timeouts, the passthrough
dispatcher and the extractive fallback. Python-level egress is checked by the autouse socket-block fixture; Rust-level
code (Chroma, `hf_xet`) is covered by the network-less CI run.
