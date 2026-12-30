"""Live tier (never runs in CI): the adapter against a REAL self-hosted Langfuse on this machine.

    RAG_LIVE_LANGFUSE_HOST=http://127.0.0.1:3000 \\
    RAG_LIVE_LANGFUSE_PUBLIC_KEY=... RAG_LIVE_LANGFUSE_SECRET_KEY=... \\
    uv run pytest -m live tests/live/test_langfuse_live.py

Start Langfuse as the README (Observability) describes. This checks that the server **accepts** the exported batches
(HTTP 2xx, counted as ``spans_exported``, ``export_failures == 0``). It does not read the traces back: look at the UI,
at the trace named ``rag.query``, to confirm the structure, the token usage and that no text appears. Not run by the
author of this test (no Langfuse server was available).
"""

from __future__ import annotations

import os

import pytest

pytest.importorskip("langfuse")

from agentic_rag.observability import use_telemetry  # noqa: E402
from agentic_rag.observability.factory import build_telemetry  # noqa: E402
from tests.fakes import make_config  # noqa: E402

pytestmark = pytest.mark.live
HOST = os.environ.get("RAG_LIVE_LANGFUSE_HOST")
PK = os.environ.get("RAG_LIVE_LANGFUSE_PUBLIC_KEY")
SK = os.environ.get("RAG_LIVE_LANGFUSE_SECRET_KEY")


@pytest.mark.skipif(not (HOST and PK and SK), reason="needs RAG_LIVE_LANGFUSE_HOST and both key variables")
def test_a_real_langfuse_accepts_a_metadata_only_trace() -> None:
    assert HOST and PK and SK
    cfg = make_config(
        observability={"langfuse": {"enabled": True, "host": HOST, "flush_timeout_s": 10, "export_timeout_s": 10}}
    )
    tel = build_telemetry(cfg, {"LANGFUSE_PUBLIC_KEY": PK, "LANGFUSE_SECRET_KEY": SK})
    with use_telemetry(tel), tel.span("rag.query", request_id="a1b2c3d4") as root:
        with tel.span("llm.synthesizer", kind="generation", role="synthesizer", model="live-check") as call:
            call.set(input_tokens=11, output_tokens=7, tokens_estimated=False)
        root.set(status="answered", llm_calls=1, citations=0)
    tel.flush()
    stats = tel.stats()
    tel.shutdown()
    assert stats["export_failures"] == 0 and stats["spans_exported"] == 2, stats
