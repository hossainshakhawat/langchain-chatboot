import io
from pypdf import PdfReader, PdfWriter
from pypdf.errors import PdfReadError
def t(label, fn):
    try: print("OK  ", label, "->", fn())
    except Exception as e: print("RAISES", label, "->", type(e).__module__ + "." + type(e).__name__, str(e)[:100])
t("empty bytes", lambda: PdfReader(io.BytesIO(b"")))
t("garbage", lambda: PdfReader(io.BytesIO(b"not a pdf at all")))
w = PdfWriter(); w.add_blank_page(200, 200)
b = io.BytesIO(); w.write(b)
r = PdfReader(io.BytesIO(b.getvalue()))
print("blank page: pages=", len(r.pages), "text=", repr(r.pages[0].extract_text()), "encrypted=", r.is_encrypted)
t("truncated", lambda: len(PdfReader(io.BytesIO(b.getvalue()[:60])).pages))
w2 = PdfWriter(); w2.add_blank_page(200, 200); w2.encrypt("pw")
b2 = io.BytesIO(); w2.write(b2)
r2 = PdfReader(io.BytesIO(b2.getvalue()))
print("encrypted flag:", r2.is_encrypted)
t("encrypted page access w/o password", lambda: len(r2.pages))
print("decrypt right pw:", r2.decrypt("pw"))
import docx, zipfile
t("docx garbage", lambda: docx.Document(io.BytesIO(b"junk")))
