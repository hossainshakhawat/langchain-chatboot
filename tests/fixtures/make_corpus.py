"""Regenerates the binary fixtures under tests/fixtures/corpus (synthetic content only).

Run from the repo root: uv run python tests/fixtures/make_corpus.py
"""

from __future__ import annotations

from pathlib import Path

from tests import pdf_fixtures as fx

CORPUS = Path(__file__).parent / "corpus"

PAGES = [
    ["Quarterly maintenance handbook", "Page one covers the cooling pump schedule.", "The pump is inspected every 90 days."],
    ["Page two covers the alarm thresholds.", "The pressure alarm triggers at 42 units."],
    ["Page three lists the spare parts: gasket kit, filter cartridge, seal ring."],
]

if __name__ == "__main__":
    CORPUS.mkdir(parents=True, exist_ok=True)
    fx.make_good_pdf(CORPUS / "maintenance_handbook.pdf", PAGES)
    print(f"wrote {CORPUS / 'maintenance_handbook.pdf'}")
