"""
Core file-system tools for the LLM Resume File Assistant.

Supported input formats: PDF, TXT, DOCX.
All public functions return JSON-serializable values (dict/list).
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import re

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}


def _metadata(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "name": path.name,
        "filepath": str(path.resolve()),
        "extension": path.suffix.lower(),
        "size_bytes": stat.st_size,
        "modified_date": datetime.fromtimestamp(
            stat.st_mtime, tz=timezone.utc
        ).astimezone().isoformat(timespec="seconds"),
    }


def _extract_text(path: Path) -> str:
    extension = path.suffix.lower()
    if extension == ".txt":
        return path.read_text(encoding="utf-8", errors="replace")
    if extension == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        return "\\n".join(page.extract_text() or "" for page in reader.pages)
    if extension == ".docx":
        from docx import Document
        document = Document(str(path))
        paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
        # Include text in tables as well, since resumes often use tables.
        for table in document.tables:
            for row in table.rows:
                paragraphs.extend(cell.text for cell in row.cells if cell.text.strip())
        return "\\n".join(paragraphs)
    raise ValueError(f"Unsupported file type: {extension or '(no extension)'}")


def read_file(filepath: str) -> dict[str, Any]:
    """Read a PDF, TXT or DOCX file and return its text plus metadata."""
    try:
        path = Path(filepath).expanduser()
        if not path.exists():
            return {"success": False, "error": "file_not_found", "message": f"File not found: {filepath}"}
        if not path.is_file():
            return {"success": False, "error": "not_a_file", "message": f"Not a file: {filepath}"}
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            return {"success": False, "error": "unsupported_format",
                    "message": f"Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"}
        content = _extract_text(path)
        return {"success": True, "content": content, "metadata": _metadata(path),
                "character_count": len(content)}
    except Exception as exc:
        return {"success": False, "error": type(exc).__name__, "message": str(exc)}


def list_files(directory: str, extension: str | None = None) -> list[dict[str, Any]]:
    """List files (recursively) and return metadata. Optional extension filter."""
    try:
        root = Path(directory).expanduser()
        if not root.exists():
            return [{"success": False, "error": "directory_not_found", "message": f"Directory not found: {directory}"}]
        if not root.is_dir():
            return [{"success": False, "error": "not_a_directory", "message": f"Not a directory: {directory}"}]
        wanted = extension.lower() if extension else None
        if wanted and not wanted.startswith("."):
            wanted = "." + wanted
        results = []
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            if wanted and path.suffix.lower() != wanted:
                continue
            try:
                results.append(_metadata(path))
            except OSError:
                continue
        return results
    except Exception as exc:
        return [{"success": False, "error": type(exc).__name__, "message": str(exc)}]


def write_file(filepath: str, content: str) -> dict[str, Any]:
    """Write UTF-8 text, creating parent directories when required."""
    try:
        path = Path(filepath).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return {"success": True, "filepath": str(path.resolve()),
                "bytes_written": path.stat().st_size, "message": "File written successfully."}
    except Exception as exc:
        return {"success": False, "error": type(exc).__name__, "message": str(exc)}


def search_in_file(filepath: str, keyword: str) -> dict[str, Any]:
    """Case-insensitive search returning each match and surrounding context."""
    if not keyword:
        return {"success": False, "error": "empty_keyword", "message": "Keyword cannot be empty."}
    result = read_file(filepath)
    if not result.get("success"):
        return result
    content = result["content"]
    matches = []
    pattern = re.compile(re.escape(keyword), re.IGNORECASE)
    for match in pattern.finditer(content):
        start, end = match.span()
        context_start = max(0, start - 80)
        context_end = min(len(content), end + 80)
        matches.append({
            "matched_text": content[start:end],
            "start_index": start,
            "context": content[context_start:context_end].replace("\\n", " "),
        })
    return {"success": True, "filepath": result["metadata"]["filepath"],
            "keyword": keyword, "match_count": len(matches), "matches": matches}
