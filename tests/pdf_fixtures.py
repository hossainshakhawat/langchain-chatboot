"""Synthetic PDF fixtures: good, image-only, encrypted, truncated, empty, and a PNG named .pdf."""

from __future__ import annotations

import io
import struct
import zlib
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

GOOD_PAGES = [
    ["Quarterly maintenance handbook", "Page one covers the cooling pump schedule.", "The pump is inspected every 90 days."],
    ["Page two covers the alarm thresholds.", "The pressure alarm triggers at 42 units."],
    ["Page three lists the spare parts: gasket kit, filter cartridge, seal ring."],
]


def make_good_pdf(path: Path, pages: list[list[str]] | None = None) -> Path:
    pages = pages if pages is not None else GOOD_PAGES
    pdf = canvas.Canvas(str(path), pagesize=letter, invariant=True)
    for lines in pages:
        y = 720
        for line in lines:
            pdf.drawString(72, y, line)
            y -= 18
        pdf.showPage()
    pdf.save()
    return path


def make_image_only_pdf(path: Path, pages: int = 2) -> Path:
    """Pages hold only vector graphics: a valid PDF with no text layer (stands in for a scan)."""
    pdf = canvas.Canvas(str(path), pagesize=letter, invariant=True)
    for i in range(pages):
        pdf.rect(72, 400, 300 + i, 200, fill=1)
        pdf.showPage()
    pdf.save()
    return path


def make_encrypted_pdf(path: Path, password: str = "fixture-password") -> Path:  # noqa: S107
    source = path.with_suffix(".plain.pdf")
    make_good_pdf(source)
    writer = PdfWriter()
    for page in PdfReader(str(source)).pages:
        writer.add_page(page)
    writer.encrypt(password)
    with path.open("wb") as handle:
        writer.write(handle)
    source.unlink()
    return path


def make_truncated_pdf(path: Path) -> Path:
    source = path.with_suffix(".full.pdf")
    make_good_pdf(source)
    data = source.read_bytes()
    source.unlink()
    path.write_bytes(data[: len(data) // 2])
    return path


def make_garbage_pdf(path: Path) -> Path:
    path.write_bytes(b"this is definitely not a pdf document " * 20)
    return path


def make_empty_file(path: Path) -> Path:
    path.write_bytes(b"")
    return path


def make_png_named_pdf(path: Path) -> Path:
    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(b"\x00\x00\x00\x00")) + chunk(b"IEND", b"")
    path.write_bytes(png)
    return path


def pdf_bytes(pages: list[list[str]] | None = None) -> bytes:
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=letter, invariant=True)
    for lines in pages if pages is not None else GOOD_PAGES:
        y = 720
        for line in lines:
            pdf.drawString(72, y, line)
            y -= 18
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()
