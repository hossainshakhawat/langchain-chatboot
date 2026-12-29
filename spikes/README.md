# Spikes

Small, throw-away scripts that check library behaviour the plan (`docs/PLAN.md`) depends on. Each prints what it observed. Results from a real run, with versions and Python versions, are in `docs/SPIKE_RESULTS.md`. Nothing here is imported by the application.

| Script | Ledger ids | What it checks | Extra needed |
|---|---|---|---|
| `spike_langgraph.py` | S1a, S1b, S1c, S1d | `max_concurrency` throttles `Send`; a node `TimeoutPolicy` counts queue wait; a raising `Send` branch fails the whole `ainvoke`; `input_schema`/`output_schema`/`context_schema`, `Runtime`, `draw_mermaid` | none |
| `spike_recursion.py` | S1e | Minimum completing `recursion_limit` for the plan's topology at R = 0, 1, 2, 5 rewrite rounds (expects `4R+6`) | none |
| `spike_chroma.py` | S2 | `langchain-chroma`: overwrite by id, scores, filter, space change | **`spikes` extra** (`langchain-chroma`) |
| `spike_chroma_vec.py` | S2b | `langchain-chroma` with precomputed vectors: by-vector relevance score is raw distance | **`spikes` extra** |
| `spike_chroma_direct.py` | S2b | Direct `chromadb`: upsert overwrite, cosine distances, `where`, delete, empty query, reopen with another space | none |
| `spike_chroma_cfg.py` | S2c | `where={}` and two-key `where` raise; `get_max_batch_size()` and the over-limit upsert; collection-name rule; `configuration["hnsw"]["space"]` | none |
| `spike_hf.py` | S3 | HF streaming: slice syntax fails, `.take()`/`.skip()` work, local dirs and `json`/`text` builders are accepted by `load_dataset`, `trust_remote_code` is not rejected, missing id and split errors | `datasets`, `pyarrow` (network for the missing-id lookup; set `HF_HUB_OFFLINE=1` to see the offline error) |
| `spike_misc.py` | S4, S6 | Splitters and their metadata, fake models and embeddings, `with_structured_output` on a fake, callback `raise_error`, `pydantic-settings` YAML plus env precedence, httpx options | `pydantic-settings`, `pyyaml`, `tiktoken` (downloads an encoding), `httpx` |
| `spike_pdf.py` | S5 | pypdf and python-docx error classes for empty, garbage, truncated, encrypted and blank inputs | `pypdf`, `python-docx` |
| S7 | (not scripted) | Real-provider checks (`with_structured_output`, `usage_metadata`, 429 shape); need API keys | live only |

## Running

Pins used for the recorded results are listed in `docs/SPIKE_RESULTS.md`. Until `pyproject.toml` exists (task M1.0 in the plan):

```
python -m venv .venv && . .venv/bin/activate
pip install langgraph==1.3.6 langchain==1.7.1 langchain-core==1.9.7 langchain-text-splitters==1.2.0 \
    langchain-chroma==1.2.0 chromadb==1.5.9 datasets==5.2.0 pyarrow pypdf==7.4.2 python-docx==1.2.0 \
    httpx==0.29.0 pydantic-settings==2.16.4 pyyaml tiktoken==0.14.0
spikes/run_all.sh out/ python          # one output file per script, exit status 0 when all ran
```

After M1.0, `pyproject.toml` declares the `spikes` extra (`langchain-chroma`), and CI runs `uv run --extra spikes spikes/run_all.sh out/` on Python 3.11 and 3.12. The scripts print observations rather than assert; a human (or the CI diff against `docs/SPIKE_RESULTS.md`) judges them. Addresses such as `0x7f...` and timings vary between runs.
