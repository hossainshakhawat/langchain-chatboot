"""CI probe (not a test): does Rust-level code (Chroma, hf_xet) try to connect when its telemetry flags are NOT set?

Run it inside ``unshare -rn`` with ANONYMIZED_TELEMETRY and HF_HUB_DISABLE_TELEMETRY deliberately unset. It prints
``probe ok`` when a Chroma add and query finish with no network; a failure is a finding for docs/STATUS.md.
"""

from __future__ import annotations

import os
import sys
import tempfile

import chromadb


def main() -> int:
    for name in ("ANONYMIZED_TELEMETRY", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ.pop(name, None)
    with tempfile.TemporaryDirectory() as tmp:
        client = chromadb.PersistentClient(path=tmp)
        collection = client.get_or_create_collection("probe", embedding_function=None)  # type: ignore[arg-type]
        collection.add(ids=["a"], embeddings=[[0.1, 0.2, 0.3]], documents=["probe"])
        hits = collection.query(query_embeddings=[[0.1, 0.2, 0.3]], n_results=1)
        assert hits["ids"] == [["a"]]
    print("probe ok")  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())
