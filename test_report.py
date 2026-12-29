import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from google.genai import types

import agent
import checks
import report
import tools
from test_tools import _make_pdf


class _FakeModels:
    def __init__(self, text: str) -> None:
        self.text = text
        self.last_prompt = ""

    def generate_content(self, *, model, contents, config):
        self.last_prompt = contents[0].parts[0].text
        return types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(
                        role="model",
                        parts=[types.Part.from_text(text=self.text)],
                    )
                )
            ]
        )


class _FakeClient:
    def __init__(self, text: str) -> None:
        self.models = _FakeModels(text)


def _page_stream(lines: list[str]) -> str:
    y = 740
    parts = []
    for line in lines:
        escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        parts.append(f"BT /F1 11 Tf 72 {y} Td ({escaped}) Tj ET")
        y -= 18
    return "\n".join(parts)


class ReportTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.reports_dir = base / "reports"
        self.cache_dir = base / "cache"
        self.output_dir = base / "output"
        acme_dir = self.reports_dir / "acme"
        acme_dir.mkdir(parents=True)
        _make_pdf(
            acme_dir / "annual_2025.pdf",
            [
                _page_stream(
                    [
                        "EUR million 2025 2024",
                        "Revenue 120 100",
                        "Operating profit 18 20",
                        "EBITA 22 21",
                        "Net debt 50 30",
                        "Total equity 100 100",
                        "Earnings per share 2.00 1.80",
                        "Dividend per share 1.00 0.90",
                    ]
                ),
                _page_stream(
                    [
                        "Forward-looking statements disclaimer: actual results may differ materially.",
                        "We undertake any obligation to update these statements.",
                    ]
                ),
                _page_stream(
                    [
                        "Key risks and uncertainties 2025",
                        "Supply chain disruption and FX volatility may affect margins.",
                        "Revenue growth was mainly due to stronger service demand.",
                    ]
                ),
            ],
        )
        _make_pdf(
            acme_dir / "q3_2026.pdf",
            [
                _page_stream(
                    [
                        "EUR million 1-9/2026 1-9/2025",
                        "Earnings per share 1.70 1.20",
                    ]
                )
            ],
        )
        self.p1 = patch.object(tools, "REPORTS_DIR", self.reports_dir)
        self.p2 = patch.object(tools, "CACHE_DIR", self.cache_dir)
        self.p3 = patch.object(report, "OUTPUT_DIR", self.output_dir)
        self.p1.start()
        self.p2.start()
        self.p3.start()

    def tearDown(self) -> None:
        self.p3.stop()
        self.p2.stop()
        self.p1.stop()
        self.tmp.cleanup()

    def test_write_report_uses_only_verified_rows_and_labels_both_pe(self) -> None:
        agent.save_figure("acme", "revenue", "120", "EUR million", "2025", "annual_2025.pdf", 1, "Revenue")
        agent.save_figure("acme", "revenue", "100", "EUR million", "2024", "annual_2025.pdf", 1, "Revenue")
        agent.save_figure("acme", "reported operating profit", "18", "EUR million", "2025", "annual_2025.pdf", 1, "Operating profit")
        agent.save_figure("acme", "reported operating profit", "20", "EUR million", "2024", "annual_2025.pdf", 1, "Operating profit")
        agent.save_figure("acme", "comparable operating profit", "22", "EUR million", "2025", "annual_2025.pdf", 1, "EBITA", label="EBITA")
        agent.save_figure("acme", "net debt", "50", "EUR million", "2025", "annual_2025.pdf", 1, "Net debt", label="Net debt")
        agent.save_figure("acme", "net debt", "30", "EUR million", "2024", "annual_2025.pdf", 1, "Net debt", label="Net debt")
        agent.save_figure("acme", "total equity", "100", "EUR million", "2025", "annual_2025.pdf", 1, "Total equity", label="Total equity")
        agent.save_figure("acme", "EPS", "2.00", "EUR", "2025", "annual_2025.pdf", 1, "Earnings per share")
        agent.save_figure("acme", "EPS", "1.70", "EUR", "Q1-Q3 2026", "q3_2026.pdf", 1, "Earnings per share")
        agent.save_figure("acme", "EPS", "1.20", "EUR", "Q1-Q3 2025", "q3_2026.pdf", 1, "Earnings per share")
        agent.save_figure("acme", "dividend per share", "1.00", "EUR", "2025", "annual_2025.pdf", 1, "Dividend per share")
        # Deliberately bad figure that must fail verification and stay OUT of report table!
        agent.save_figure("acme", "orders received", "999", "EUR million", "2025", "annual_2025.pdf", 1, "Missing row")

        results = checks.check_company("acme")
        checks.save_check_results(results)

        fake_client = _FakeClient(
            json.dumps(
                {
                    "drivers": [
                        {
                            "statement": "Revenue grew because of stronger service demand.",
                            "file": "annual_2025.pdf",
                            "page": 3,
                            "quote": "mainly due to stronger service demand",
                        },
                        {
                            "statement": "Hallucinated driver not on page.",
                            "file": "annual_2025.pdf",
                            "page": 3,
                            "quote": "completely fabricated quote not present",
                        },
                    ],
                    "risks": [
                        {
                            "risk": "Supply chain disruption and FX volatility.",
                            "file": "annual_2025.pdf",
                            "page": 3,
                            "quote": "Supply chain disruption and FX volatility",
                        },
                        {
                            "risk": "Forward-looking statements may differ materially.",
                            "file": "annual_2025.pdf",
                            "page": 2,
                            "quote": "Forward-looking statements disclaimer",
                        },
                        {
                            "risk": "Invented risk not on cited page.",
                            "file": "annual_2025.pdf",
                            "page": 3,
                            "quote": "nonexistent risk quote",
                        },
                    ],
                }
            )
        )
        out_path = report.write_report("acme", share_price=40.0, client=fake_client)
        md = out_path.read_text(encoding="utf-8")

        self.assertEqual(out_path, self.output_dir / "acme.md")
        self.assertIn("Comparable measure (EBITA)", md)
        self.assertIn("annual_2025.pdf p.1", md)
        # LTM EPS = 2.00 + 1.70 - 1.20 = 2.50 -> P/E LTM = 16.00x; P/E 2025 = 20.00x
        self.assertIn("LTM EPS (FY 2025 + Q1-Q3 2026 - Q1-Q3 2025): **2.50 EUR**", md)
        self.assertIn("**P/E (LTM EPS: FY 2025 + Q1-Q3 2026 - Q1-Q3 2025)**: 16.00x", md)
        self.assertIn("**P/E (FY 2025 EPS)**: 20.00x", md)
        self.assertIn("FLAG: Falling operating margin", md)
        self.assertIn("FLAG: Rising net debt", md)
        # Verified driver and concrete risk appear with page citations.
        self.assertIn("Revenue grew because of stronger service demand.", md)
        self.assertIn("Supply chain disruption and FX volatility.", md)
        self.assertIn("annual_2025.pdf, p. 3", md)
        # Disclaimers and unverified quotes MUST be omitted!
        self.assertNotIn("Hallucinated driver", md)
        self.assertNotIn("Forward-looking statements", md)
        self.assertNotIn("Invented risk", md)
        # Unverified orders received row appears in unverified section, NOT in the metrics table.
        self.assertIn("## What Could Not Be Verified", md)
        self.assertNotIn("| orders received |", md)
        self.assertIn("**orders received** (2025)", md)
        self.assertIn("buy or sell recommendation", fake_client.models.last_prompt.lower())
        self.assertIn("do not repeat the metrics table", fake_client.models.last_prompt.lower())

    def test_format_figures_table_reads_from_db(self) -> None:
        agent.save_figure("acme", "comparable operating profit", "22", "EUR million", "2025", "annual_2025.pdf", 1, "EBITA", label="EBITA")
        agent.save_figure("acme", "orders received", None, None, "2025", None, None, "not found")
        table = agent.format_figures_table("acme")
        self.assertIn("comparable operating profit", table)
        self.assertIn("22", table)
        self.assertIn("EBITA", table)
        self.assertIn("MISSING", table)

    def test_dagger_and_unconfirmed_ratio_in_report(self) -> None:
        agent.save_figure("acme", "revenue", "120", "EUR million", "2025", "annual_2025.pdf", 1, "Revenue")
        agent.save_figure("acme", "reported operating profit", "18", "EUR million", "2025", "annual_2025.pdf", 1, "Operating profit")
        agent.save_figure("acme", "EPS", "2.00", "EUR", "2025", "annual_2025.pdf", 1, "Earnings per share")

        # Mark only revenue 2025 as verified without column check.
        results = checks.check_company("acme")
        for item in results:
            if item["metric"] == "revenue":
                item["check_status"] = "verified, column not checked"
        checks.save_check_results(results)

        out_path = report.write_report("acme", share_price=40.0, use_llm=False)
        md = out_path.read_text(encoding="utf-8")
        self.assertIn("120†", md)
        self.assertNotIn("120.0", md)
        self.assertIn("† Row label and number were verified", md)
        self.assertIn("2025: 15.00% **(unconfirmed)**", md)
        self.assertIn("**P/E (FY 2025 EPS)**: 20.00x\n", md)

    def test_comparable_label_fallback_and_row_number_formatting(self) -> None:
        self.assertEqual(
            report._display_metric_name(
                "comparable operating profit",
                {"comparable operating profit": "Operating profit"},
            ),
            "Comparable operating profit",
        )
        self.assertEqual(
            report._display_metric_name(
                "comparable operating profit",
                {"comparable operating profit": "Comparable EBITDA"},
            ),
            "Comparable measure (Comparable EBITDA)",
        )
        self.assertEqual(
            report._display_metric_name("comparable operating profit", {}),
            "Comparable operating profit",
        )
        # No ".0" on whole numbers, consistent decimals on fractional numbers in same row.
        self.assertEqual(report._format_value(360.0, "EUR million", decimals=1), "360")
        self.assertEqual(report._format_value(308.6, "EUR million", decimals=1), "308.6")
        self.assertEqual(report._format_value(19016.0, "EUR million", decimals=1), "19,016")
        self.assertEqual(report._format_value(1.25, "EUR", decimals=2), "1.25")


if __name__ == "__main__":
    unittest.main(verbosity=2)
