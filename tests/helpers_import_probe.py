"""Imports the fakes and the runtime, then reports which provider packages got imported."""

import json
import sys

import tests.fakes  # noqa: F401
from agentic_rag import runtime  # noqa: F401

providers = ("langchain_ollama", "langchain_openai", "langchain_huggingface", "ollama", "openai")
print(json.dumps([name for name in providers if name in sys.modules]))
