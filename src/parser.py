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
# One constant for the upload cap: the route checks it before reading the body,
# the parser checks it again for callers that pass bytes directly.
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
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


def _extract_pdf(raw: bytes) -> tuple[str, list[int], int]:
    try:
        from pypdf import PdfReader  # imported lazily so plain text works without it
    except ImportError as exc:  # pragma: no cover - pypdf is in requirements
        raise ParseError("PDF support needs pypdf: pip install pypdf") from exc

    # Opening is where corrupt, truncated and non-PDF uploads fail. Those errors
    # come from pypdf's stream layer (PdfStreamError, EOFError, zlib.error …),
    # not from the per-page loop, so they must be translated here or the route
    # turns a bad upload into a 500 instead of a 400.
    try:
        reader = PdfReader(io.BytesIO(raw))
        if reader.is_encrypted:
            from pypdf import PasswordType

            if reader.decrypt("") == PasswordType.NOT_DECRYPTED:
                raise ParseError("PDF is password protected and could not be opened")
        total_pages = len(reader.pages)
    except ParseError:
        raise
    except Exception as exc:  # noqa: BLE001 - every pypdf failure is a bad upload
        raise ParseError(
            f"PDF could not be opened ({type(exc).__name__}). It may be corrupt or encrypted."
        ) from exc

    pages: list[str] = []
    failed: list[int] = []
    try:
        for index, page in enumerate(reader.pages, 1):
            try:
                pages.append(page.extract_text() or "")
            except Exception:  # noqa: BLE001 - a single bad page must not kill the upload
                pages.append("")
                failed.append(index)
    except Exception as exc:  # noqa: BLE001 - lazy page tree can still fail mid-iteration
        raise ParseError(
            f"PDF page tree could not be read ({type(exc).__name__})."
        ) from exc
    text = "\n\n".join(p for p in pages if p.strip())
    if not text.strip():
        detail = f" Pages that failed extraction: {failed}." if failed else ""
        raise ParseError(
            "PDF contains no extractable text (scanned image?). OCR it first." + detail
        )
    return text, failed, total_pages


def _extract_docx(raw: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            info = zf.getinfo("word/document.xml")
            # A small zip can inflate to gigabytes; refuse before decompressing.
            if info.file_size > MAX_UPLOAD_BYTES:
                raise ParseError("DOCX expands beyond the 25 MB text limit")
            xml = zf.read(info)
    except ParseError:
        raise
    except (KeyError, zipfile.BadZipFile) as exc:
        raise ParseError("Not a valid .docx file (bad zip container)") from exc
    except Exception as exc:  # noqa: BLE001 - damaged streams raise zlib.error/EOFError
        raise ParseError(
            f"Not a valid .docx file ({type(exc).__name__}). The archive is damaged "
            "or uses an unsupported compression method."
        ) from exc

    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        raise ParseError("DOCX XML is malformed") from exc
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
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ParseError("File exceeds the 25 MB upload limit")

    notes: dict = {}
    if ext == ".pdf":
        text, failed_pages, total_pages = _extract_pdf(raw)
        if failed_pages:
            notes["pages_failed"] = failed_pages
            notes["pages_total"] = total_pages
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
    result = {
        "text": text,
        "filename": filename,
        "extension": ext or ".txt",
        "chars": len(text),
        "words": len(text.split()),
        "lines": text.count("\n") + 1,
    }
    if notes:
        result["notes"] = notes
    return result


def extract_text_from_path(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        raise ParseError(f"File not found: {p}")
    return extract_text_from_bytes(p.read_bytes(), p.name)
