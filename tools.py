import json
from pathlib import Path
import pdfplumber

BASE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = BASE_DIR / "reports"
CACHE_DIR = BASE_DIR / "cache"
SNIPPET_RADIUS = 45


def _company_dir(company: str) -> Path:
    """Return the validated directory for a company's reports."""
    base = REPORTS_DIR.resolve()
    target = (base / company).resolve()
    if target == base or not target.is_relative_to(base):
        raise ValueError(f"Invalid company name: {company!r}")
    if not target.is_dir():
        raise FileNotFoundError(f"No report folder found for company: {company!r}")
    return target


def _report_path(company: str, file: str) -> Path:
    """Return the validated path to a PDF report inside a company's folder."""
    folder = _company_dir(company)
    target = (folder / file).resolve()
    if not target.is_relative_to(folder):
        raise ValueError(f"Invalid file name: {file!r}")
    if not target.is_file() or target.suffix.lower() != ".pdf":
        raise FileNotFoundError(f"PDF report not found: {company}/{file}")
    return target


def _make_snippet(text: str, index: int, length: int) -> str:
    """Build a short excerpt centered around a match inside normalized text."""
    start = max(0, index - SNIPPET_RADIUS)
    end = min(len(text), index + length + SNIPPET_RADIUS)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""
    return f"{prefix}{text[start:end].strip()}{suffix}"


def list_reports(company: str) -> list[str]:
    """Return sorted PDF file names in reports/<company>/."""
    return [p.name for p in sorted(_company_dir(company).glob("*.pdf"))]


def _page_cache_path(company: str, pdf_path: Path) -> Path:
    return CACHE_DIR / "pages" / company / f"{pdf_path.name}.json"


def _load_or_extract_pages(company: str, pdf_path: Path) -> list[str]:
    """Return extracted text per page, cached on disk in cache/pages/."""
    stat = pdf_path.stat()
    cache_path = _page_cache_path(company, pdf_path)

    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                cached.get("size") == stat.st_size
                and cached.get("mtime_ns") == stat.st_mtime_ns
                and isinstance(cached.get("pages"), list)
            ):
                return cached["pages"]
        except (OSError, json.JSONDecodeError):
            pass

    with pdfplumber.open(pdf_path) as pdf:
        pages = [pdf_page.extract_text() or "" for pdf_page in pdf.pages]

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "pages": pages,
    }
    cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return pages


def get_page_text(company: str, file: str, page: int) -> str:
    """Return cached extracted text for one 1-based page of a PDF report."""
    pdf_path = _report_path(company, file)
    pages = _load_or_extract_pages(company, pdf_path)
    if page < 1 or page > len(pages):
        raise ValueError(
            f"Page {page} out of range for {pdf_path.name} (1-{len(pages)})"
        )
    return pages[page - 1]


def search_pages(company: str, query: str) -> list[dict]:
    """Search all PDFs in reports/<company>/ for query (case-insensitive).

    Returns a list of dicts with keys: file, page (1-based), snippet.
    Returns one result per matching page.
    """
    needle = " ".join(query.lower().split())
    if not needle:
        return []

    folder = _company_dir(company)
    results: list[dict] = []

    for pdf_path in sorted(folder.glob("*.pdf")):
        pages = _load_or_extract_pages(company, pdf_path)
        for page_num, raw_text in enumerate(pages, start=1):
            normalized = " ".join(raw_text.split())
            match_index = normalized.lower().find(needle)
            if match_index != -1:
                results.append(
                    {
                        "file": pdf_path.name,
                        "page": page_num,
                        "snippet": _make_snippet(
                            normalized, match_index, len(needle)
                        ),
                    }
                )

    return results


def read_page(company: str, file: str, page: int) -> dict:
    """Read the text and extracted tables from one 1-based page of a PDF report.

    Returns a dict with keys: file, page, text, tables.
    """
    pdf_path = _report_path(company, file)

    with pdfplumber.open(pdf_path) as pdf:
        if page < 1 or page > len(pdf.pages):
            raise ValueError(
                f"Page {page} out of range for {pdf_path.name} (1-{len(pdf.pages)})"
            )
        pdf_page = pdf.pages[page - 1]
        return {
            "file": pdf_path.name,
            "page": page,
            "text": pdf_page.extract_text() or "",
            "tables": pdf_page.extract_tables() or [],
        }
