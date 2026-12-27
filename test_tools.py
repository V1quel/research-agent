from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import tools


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _make_pdf(path: Path, page_streams: list[str]) -> None:
    """Write a minimal valid multi-page PDF without extra dependencies."""
    objects: list[bytes] = []

    def add_obj(body: str | bytes) -> int:
        data = body.encode("latin-1") if isinstance(body, str) else body
        objects.append(data)
        return len(objects)

    catalog_id = add_obj("")  # placeholder
    pages_id = add_obj("")  # placeholder
    font_id = add_obj("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_ids: list[int] = []
    for stream in page_streams:
        stream_bytes = stream.encode("latin-1")
        content_id = add_obj(
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1")
            + stream_bytes
            + b"\nendstream"
        )
        page_id = add_obj(
            f"<< /Type /Page /Parent {pages_id} 0 R "
            f"/MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>"
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode(
        "latin-1"
    )
    objects[pages_id - 1] = (
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("latin-1")
    )

    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj_id, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{obj_id} 0 obj\n".encode("latin-1"))
        output.extend(body)
        output.extend(b"\nendobj\n")

    xref_pos = len(output)
    output.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode("latin-1"))
    output.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("latin-1")
    )
    path.write_bytes(output)


def _page1_stream() -> str:
    lines = [
        "BT /F1 12 Tf 72 740 Td (Acme Annual Report 2025) Tj ET",
        "BT /F1 12 Tf 72 720 Td (Strong recurring revenue growth across all regions.) Tj ET",
        # Simple 2x2 grid table with explicit lines so pdfplumber detects it.
        "0.5 w",
        "72 680 m 372 680 l S",
        "72 650 m 372 650 l S",
        "72 620 m 372 620 l S",
        "72 680 m 72 620 l S",
        "222 680 m 222 620 l S",
        "372 680 m 372 620 l S",
        f"BT /F1 11 Tf 82 661 Td ({_pdf_escape('Metric')}) Tj ET",
        f"BT /F1 11 Tf 232 661 Td ({_pdf_escape('2025')}) Tj ET",
        f"BT /F1 11 Tf 82 631 Td ({_pdf_escape('Revenue')}) Tj ET",
        f"BT /F1 11 Tf 232 631 Td ({_pdf_escape('$42M')}) Tj ET",
    ]
    return "\n".join(lines)


def _page2_stream() -> str:
    return "\n".join(
        [
            "BT /F1 12 Tf 72 740 Td (Outlook and Operating) Tj ET",
            "BT /F1 12 Tf 72 720 Td (Margin expansion remains the top priority.) Tj ET",
        ]
    )


class ToolsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base_dir = Path(self.tmp.name)
        self.reports_dir = self.base_dir / "reports"
        self.cache_dir = self.base_dir / "cache"
        acme_dir = self.reports_dir / "acme"
        acme_dir.mkdir(parents=True)
        _make_pdf(acme_dir / "annual-2025.pdf", [_page1_stream(), _page2_stream()])
        self.reports_patcher = patch.object(tools, "REPORTS_DIR", self.reports_dir)
        self.cache_patcher = patch.object(tools, "CACHE_DIR", self.cache_dir)
        self.reports_patcher.start()
        self.cache_patcher.start()

    def tearDown(self) -> None:
        self.cache_patcher.stop()
        self.reports_patcher.stop()
        self.tmp.cleanup()

    def test_search_pages_case_insensitive_and_across_lines(self) -> None:
        hits = tools.search_pages("acme", "RECURRING REVENUE")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["file"], "annual-2025.pdf")
        self.assertEqual(hits[0]["page"], 1)
        self.assertIn("recurring revenue", hits[0]["snippet"].lower())

        cross_line_hits = tools.search_pages("acme", "operating margin")
        self.assertEqual(len(cross_line_hits), 1)
        self.assertEqual(cross_line_hits[0]["page"], 2)

    def test_search_pages_no_matches_or_empty_query(self) -> None:
        self.assertEqual(tools.search_pages("acme", "nonexistent"), [])
        self.assertEqual(tools.search_pages("acme", "   "), [])

    def test_read_page_returns_text_and_table(self) -> None:
        page1 = tools.read_page("acme", "annual-2025.pdf", 1)
        self.assertEqual(page1["file"], "annual-2025.pdf")
        self.assertEqual(page1["page"], 1)
        self.assertIn("Acme Annual Report 2025", page1["text"])
        self.assertEqual(
            page1["tables"],
            [[["Metric", "2025"], ["Revenue", "$42M"]]],
        )

        page2 = tools.read_page("acme", "annual-2025.pdf", 2)
        self.assertIn("Margin expansion", page2["text"])
        self.assertEqual(page2["tables"], [])

    def test_errors_and_path_safety(self) -> None:
        with self.assertRaises(ValueError):
            tools.read_page("acme", "annual-2025.pdf", 3)
        with self.assertRaises(FileNotFoundError):
            tools.search_pages("missing-co", "revenue")
        with self.assertRaises(FileNotFoundError):
            tools.read_page("acme", "missing.pdf", 1)
        with self.assertRaises(ValueError):
            tools.search_pages("..", "revenue")
        with self.assertRaises(ValueError):
            tools.read_page("acme", "../annual-2025.pdf", 1)

    def test_search_pages_uses_disk_cache(self) -> None:
        first_hits = tools.search_pages("acme", "recurring revenue")
        self.assertEqual(len(first_hits), 1)
        cache_file = self.cache_dir / "pages" / "acme" / "annual-2025.pdf.json"
        self.assertTrue(cache_file.is_file())

        with patch.object(tools.pdfplumber, "open", side_effect=AssertionError("should use cache")):
            second_hits = tools.search_pages("acme", "operating margin")
        self.assertEqual(len(second_hits), 1)
        self.assertEqual(second_hits[0]["page"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
