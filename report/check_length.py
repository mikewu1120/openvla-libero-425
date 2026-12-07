"""Fail if the report is longer than the course limit.

The course allows at most 5 pages without references. We hold the whole PDF, references included, to 5 pages,
which satisfies the limit under any reading.

    python -I report/check_length.py            # checks report/main.pdf
"""
import sys
from pathlib import Path

from pypdf import PdfReader

LIMIT = 5

pdf = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "main.pdf"
pages = PdfReader(str(pdf)).pages
refs = next((i for i, p in enumerate(pages, 1) if "References" in (p.extract_text() or "")), None)
print(f"{pdf.name}: {len(pages)} pages in total (limit {LIMIT}); references start on page {refs}")
if len(pages) > LIMIT:
    sys.exit(f"TOO LONG: cut {len(pages) - LIMIT} page(s) before handing this in")
print("OK")
