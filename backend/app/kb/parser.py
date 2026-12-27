"""Multi-format document extraction (PDF, DOCX, MD, TXT, Web URL) and semantic chunking."""

from __future__ import annotations

import io
import re
from pathlib import Path

import httpx
from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from pypdf import PdfReader

from app.security_ssrf import fetch_url_safe


def extract_text_from_file(file_path: Path, filename: str) -> str:
    ext = Path(filename).suffix.lower()
    raw = file_path.read_bytes()

    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(raw))
        pages = []
        for idx, page in enumerate(reader.pages):
            txt = (page.extract_text() or "").strip()
            if txt:
                pages.append(f"[Page {idx + 1}]\n{txt}")
        return "\n\n".join(pages)

    if ext == ".docx":
        doc = DocxDocument(io.BytesIO(raw))
        parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_txt = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_txt:
                    parts.append(row_txt)
        return "\n".join(parts)

    # Plain text / Markdown / CSV / JSON / Code
    for enc in ("utf-8", "utf-8-sig", "gb18030", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


async def extract_text_from_url(url: str) -> tuple[str, str]:
    async with httpx.AsyncClient(timeout=20.0) as client:
        r = await fetch_url_safe(
            client,
            "GET",
            url,
            allow_private=False,
            headers={"User-Agent": "AIRE-KB-Bot/1.0"},
        )
        r.raise_for_status()
        html = r.text
    soup = BeautifulSoup(html, "lxml")
    title = (soup.title.string or url).strip() if soup.title and soup.title.string else url
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "aside"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return title[:180], "\n".join(lines)


def chunk_text(text: str, chunk_size: int = 520, overlap: int = 80) -> list[str]:
    text = re.sub(r"\r\n?", "\n", text).strip()
    if not text:
        return []
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks: list[str] = []
    buf = ""

    def _flush_long(segment: str) -> None:
        nonlocal buf
        sentences = re.split(r"(?<=[。！？.!?\n])", segment)
        for s in sentences:
            s = s.strip()
            if not s:
                continue
            if len(buf) + len(s) + 1 <= chunk_size:
                buf = f"{buf}\n{s}".strip() if buf else s
            else:
                if buf:
                    chunks.append(buf)
                    tail = buf[-overlap:] if overlap > 0 and len(buf) > overlap else ""
                    buf = f"{tail}\n{s}".strip() if tail else s
                else:
                    # Hard slice very long sentence without punctuation
                    for start in range(0, len(s), chunk_size - overlap):
                        piece = s[start : start + chunk_size].strip()
                        if piece:
                            chunks.append(piece)
                    buf = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            _flush_long(para)
        elif len(buf) + len(para) + 2 <= chunk_size:
            buf = f"{buf}\n\n{para}".strip() if buf else para
        else:
            if buf:
                chunks.append(buf)
                tail = buf[-overlap:] if overlap > 0 and len(buf) > overlap else ""
                buf = f"{tail}\n\n{para}".strip() if tail else para
            else:
                buf = para
    if buf:
        chunks.append(buf)
    return chunks
