"""Extract plain text from uploaded documents (.txt, .md, .pdf, .docx).

PDF and DOCX support uses optional libraries (pypdf, python-docx). If they
are not installed, a clear error tells the user how to install them instead
of crashing with an import traceback.
"""

from __future__ import annotations

from pathlib import Path


class UnsupportedFileError(ValueError):
    """Raised when a file type cannot be read."""


def extract_text_from_bytes(data: bytes, filename: str) -> str:
    """Extract text from raw file *data* based on the *filename* extension."""
    suffix = Path(filename).suffix.lower()
    if suffix in {".txt", ".md", ""}:
        return data.decode("utf-8", errors="replace")
    if suffix == ".pdf":
        return _extract_pdf(data)
    if suffix == ".docx":
        return _extract_docx(data)
    raise UnsupportedFileError(
        f"Unsupported file type '{suffix}'. Please upload a .txt, .md, .pdf or .docx file."
    )


def extract_text_from_path(path: str | Path) -> str:
    """Extract text from a file on disk."""
    path = Path(path)
    return extract_text_from_bytes(path.read_bytes(), path.name)


def _extract_pdf(data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        try:
            from PyPDF2 import PdfReader  # older package name
        except ImportError as exc:
            raise UnsupportedFileError(
                "PDF support needs the 'pypdf' package: pip install pypdf"
            ) from exc
    import io

    try:
        reader = PdfReader(io.BytesIO(data))
        pages = [(page.extract_text() or "") for page in reader.pages]
    except Exception as exc:
        raise UnsupportedFileError(f"Could not read this PDF file: {exc}") from exc
    return "\n".join(pages).strip()


def _extract_docx(data: bytes) -> str:
    try:
        import docx
    except ImportError as exc:
        raise UnsupportedFileError(
            "DOCX support needs the 'python-docx' package: pip install python-docx"
        ) from exc
    import io

    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise UnsupportedFileError(f"Could not read this DOCX file: {exc}") from exc
    return "\n".join(paragraph.text for paragraph in document.paragraphs).strip()
