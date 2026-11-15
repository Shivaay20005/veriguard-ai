"""Turn an uploaded artefact into plain text.

Supported: .txt .md .pdf .docx .py .java .cpp .c .js .ts .csv .json
PDF uses pypdf; DOCX is read with the standard library only (zipfile + XML) so the
project has no dependency on python-docx.
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

MAX_CHARS = 200_000
TEXT_EXTENSIONS = {
    ".txt", ".md", ".markdown", ".text", ".rtf", ".csv", ".json", ".log",
    ".py", ".java", ".cpp", ".cc", ".c", ".h", ".hpp", ".js", ".ts", ".jsx",
    ".tsx", ".cs", ".go", ".rs", ".rb", ".php", ".kt", ".swift", ".sql", ".sh",
}
DOCX_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
CODE_EXTENSIONS = {
    ".py", ".java", ".cpp", ".cc", ".c", ".h", ".hpp", ".js", ".ts", ".jsx",
    ".tsx", ".cs", ".go", ".rs", ".rb", ".php", ".kt", ".swift", ".sql", ".sh",
}


class ParseError(RuntimeError):
    """Raised when a file cannot be converted to text."""


def _clean(text: str, *, preserve_indent: bool = False) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if preserve_indent:
        # Source code: keep leading whitespace (it is a feature), trim only the right edge.
        lines = [line.rstrip() for line in text.split("\n")]
        collapsed: list[str] = []
        blanks = 0
        for line in lines:
            if not line.strip():
                blanks += 1
                if blanks > 2:
                    continue
            else:
                blanks = 0
            collapsed.append(line)
        return "\n".join(collapsed).strip("\n")[:MAX_CHARS]
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()[:MAX_CHARS]


def _read_plain(raw: bytes) -> str:
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _extract_pdf(raw: bytes) -> str:
    try:
        from pypdf import PdfReader  # imported lazily so plain text works without it
    except ImportError as exc:  # pragma: no cover - pypdf is in requirements
        raise ParseError("PDF support needs pypdf: pip install pypdf") from exc

    reader = PdfReader(io.BytesIO(raw))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:  # noqa: BLE001
            raise ParseError("PDF is password protected and could not be opened") from exc
    pages: list[str] = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:  # noqa: BLE001 - a single bad page must not kill the upload
            pages.append("")
    text = "\n\n".join(p for p in pages if p.strip())
    if not text.strip():
        raise ParseError("PDF contains no extractable text (scanned image?). OCR it first.")
    return text


def _extract_docx(raw: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            xml = zf.read("word/document.xml")
    except (KeyError, zipfile.BadZipFile) as exc:
        raise ParseError("Not a valid .docx file (bad zip container)") from exc

    root = ET.fromstring(xml)
    blocks: list[str] = []
    table_paras = {
        id(para)
        for table in root.iter(f"{DOCX_NS}tbl")
        for para in table.iter(f"{DOCX_NS}p")
    }
    for para in root.iter(f"{DOCX_NS}p"):
        if id(para) in table_paras:
            continue
        pieces = [node.text or "" for node in para.iter(f"{DOCX_NS}t")]
        line = "".join(pieces).strip()
        if line:
            blocks.append(line)
    for table in root.iter(f"{DOCX_NS}tbl"):
        for row in table.iter(f"{DOCX_NS}tr"):
            cells = []
            for cell in row.iter(f"{DOCX_NS}tc"):
                cells.append("".join(n.text or "" for n in cell.iter(f"{DOCX_NS}t")).strip())
            if any(cells):
                blocks.append(" | ".join(cells))
    text = "\n".join(blocks)
    if not text.strip():
        raise ParseError("DOCX contains no readable paragraphs")
    return text


def extract_text_from_bytes(raw: bytes, filename: str) -> dict:
    """Convert raw file bytes into text plus lightweight metadata."""
    ext = Path(filename).suffix.lower()
    if not raw:
        raise ParseError("Uploaded file is empty")
    if len(raw) > 25 * 1024 * 1024:
        raise ParseError("File exceeds the 25 MB upload limit")

    if ext == ".pdf":
        text = _extract_pdf(raw)
    elif ext == ".docx":
        text = _extract_docx(raw)
    elif ext in TEXT_EXTENSIONS or ext == "":
        text = _read_plain(raw)
    else:
        # Unknown binary extension: try text first, refuse if it looks binary.
        sample = raw[:2048]
        if b"\x00" in sample:
            raise ParseError(f"Unsupported binary format: {ext or 'no extension'}")
        text = _read_plain(raw)

    text = _clean(text, preserve_indent=ext in CODE_EXTENSIONS)
    if not text:
        raise ParseError("No text could be extracted from the file")
    return {
        "text": text,
        "filename": filename,
        "extension": ext or ".txt",
        "chars": len(text),
        "words": len(text.split()),
        "lines": text.count("\n") + 1,
    }


def extract_text_from_path(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        raise ParseError(f"File not found: {p}")
    return extract_text_from_bytes(p.read_bytes(), p.name)
