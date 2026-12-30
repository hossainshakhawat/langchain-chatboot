"""Child process for the process-exit tests: build the real telemetry, emit spans, shut down, then exit.

usage: python helpers_langfuse_exit_probe.py PORT EXPORT_TIMEOUT_S FLUSH_TIMEOUT_S TRACES

Prints ``SHUTDOWN_START <epoch>`` just before ``shutdown()`` and ``MAIN_DONE <epoch> <stats>`` just after it. The
parent measures how long the whole process then takes to end (that is what an operator waits for).
"""

import sys
import time

from agentic_rag.observability.factory import build_telemetry
from tests.fakes import make_config

port, export_timeout, flush_timeout, traces = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
close = (sys.argv[5] if len(sys.argv) > 5 else "close") == "close"  # "leave" = the library user never calls shutdown
cfg = make_config(
    observability={
        "langfuse": {
            "enabled": True,
            "host": f"http://127.0.0.1:{port}",
            "export_timeout_s": export_timeout,
            "flush_timeout_s": flush_timeout,
        }
    }
)
keys = {"LANGFUSE_PUBLIC_KEY": "pk-lf-test-0123456789", "LANGFUSE_SECRET_KEY": "sk-lf-test-fedcba9876"}  # pragma: allowlist secret
tel = build_telemetry(cfg, keys)
for _ in range(traces):
    with tel.span("rag.query", request_id="abcd1234") as root:
        root.set(status="answered")
print(f"SHUTDOWN_START {time.time()}", flush=True)
if close:
    tel.shutdown()
print(f"MAIN_DONE {time.time()} {tel.stats()}", flush=True)
