"""Imports modules in a fresh interpreter, then reports which provider packages got imported.

With ``PROBE_MODULES`` (comma separated) only those modules are imported; otherwise the fakes and the runtime.
"""

import importlib
import json
import os
import sys

modules = [m for m in os.environ.get("PROBE_MODULES", "").split(",") if m] or ["tests.fakes", "agentic_rag.runtime"]
for name in modules:
    importlib.import_module(name)

providers = ("langchain_ollama", "langchain_openai", "langchain_huggingface", "ollama", "openai")
print(json.dumps([name for name in providers if name in sys.modules]))
