"""Fresh-interpreter probe: build the telemetry with monitoring OFF and report which langfuse modules got imported."""

import sys

import agentic_rag.app  # noqa: F401
import agentic_rag.observability  # noqa: F401
from agentic_rag.observability.factory import build_telemetry
from tests.fakes import make_config

build_telemetry(make_config(), env={})
leaked = sorted(m for m in sys.modules if m.split(".")[0] == "langfuse")
print(f"LEAK {leaked}" if leaked else "CLEAN")
