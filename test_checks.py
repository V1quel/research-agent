from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import agent
import checks
import tools
from test_tools import _make_pdf, _page1_stream


class ChecksTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.reports_dir = base / "reports"
        self.cache_dir = base / "cache"
        acme_dir = self.reports_dir / "acme"
        acme_dir.mkdir(parents=True)
        _make_pdf(acme_dir / "annual_2025.pdf", [_page1_stream()])
        self.reports_patcher = patch.object(tools, "REPORTS_DIR", self.reports_dir)
        self.cache_patcher = patch.object(tools, "CACHE_DIR", self.cache_dir)
        self.reports_patcher.start()
        self.cache_patcher.start()

    def tearDown(self) -> None:
        self.cache_patcher.stop()
        self.reports_patcher.stop()
        self.tmp.cleanup()

    def test_unit_normalization(self) -> None:
        self.assertEqual(
            checks.normalize_unit_and_value("revenue", "2.5", "EUR billion"),
            (2500.0, "EUR million", None),
        )
        self.assertEqual(
            checks.normalize_unit_and_value("revenue", "500", "EUR thousand"),
            (0.5, "EUR million", None),
        )
        self.assertEqual(
            checks.normalize_unit_and_value("EPS", "1.25", "EUR"),
            (1.25, "EUR", None),
        )
        self.assertEqual(
            checks.normalize_unit_and_value("dividend per share", "85", "cents"),
            (0.85, "EUR", None),
        )

    def test_check_figure_passes_and_fails(self) -> None:
        good = {
            "company": "acme",
            "metric": "revenue",
            "value": "42",
            "unit": "EUR million",
            "period": "2025",
            "file": "annual_2025.pdf",
            "page": 1,
            "quote": "Revenue $42M",
            "status": "found",
        }
        res_good = checks.check_figure(good)
        self.assertTrue(res_good["ok"])
        self.assertEqual(res_good["norm_value"], 42.0)

        bad = dict(good, value="999", quote="Not on this page", unit="widgets")
        res_bad = checks.check_figure(bad)
        self.assertFalse(res_bad["ok"])
        self.assertGreaterEqual(len(res_bad["errors"]), 3)

    def test_ratios_and_flags(self) -> None:
        data = [
            ("revenue", "2024", "100", "EUR million"),
            ("revenue", "2025", "120", "EUR million"),
            ("reported operating profit", "2024", "20", "EUR million"),
            ("reported operating profit", "2025", "18", "EUR million"),
            ("net debt", "2024", "30", "EUR million"),
            ("net debt", "2025", "50", "EUR million"),
            ("total equity", "2024", "100", "EUR million"),
            ("total equity", "2025", "100", "EUR million"),
            ("EPS", "2025", "2.0", "EUR"),
            ("dividend per share", "2025", "1.0", "EUR"),
        ]
        results = []
        for metric, period, value, unit in data:
            val, norm_unit, err = checks.normalize_unit_and_value(metric, value, unit)
            self.assertIsNone(err)
            results.append(
                {
                    "metric": metric,
                    "period": period,
                    "ok": True,
                    "missing": False,
                    "errors": [],
                    "norm_value": val,
                    "norm_unit": norm_unit,
                    "raw": {},
                }
            )

        ratios = checks.calculate_ratios(results, share_price=40.0)
        self.assertAlmostEqual(ratios["operating_margin_pct"]["2024"], 20.0)
        self.assertAlmostEqual(ratios["operating_margin_pct"]["2025"], 15.0)
        self.assertAlmostEqual(ratios["revenue_growth_pct"]["2025 vs 2024"], 20.0)
        self.assertAlmostEqual(ratios["net_debt_to_equity"]["2025"], 0.5)
        self.assertAlmostEqual(ratios["pe_ratio"], 20.0)
        self.assertAlmostEqual(ratios["dividend_yield_pct"], 2.5)

        flags = checks.detect_flags(results, ratios)
        self.assertEqual(len(flags), 2)
        self.assertTrue(any("Falling operating margin" in f for f in flags))
        self.assertTrue(any("Rising net debt" in f for f in flags))

    def test_retry_failed_once_calls_agent_with_errors(self) -> None:
        failed = [
            {
                "metric": "revenue",
                "period": "2025",
                "errors": ["quote not found on annual_2025.pdf page 1"],
                "raw": {
                    "value": "42",
                    "unit": "EUR million",
                    "file": "annual_2025.pdf",
                    "page": 1,
                },
            }
        ]
        with patch.object(agent, "run_agent", return_value="retried") as run_mock:
            out = checks.retry_failed_once("acme", failed, model="gemini-3.5-flash-lite")
        self.assertEqual(out, "retried")
        run_mock.assert_called_once()
        prompt_used = run_mock.call_args.kwargs["prompt_override"]
        self.assertIn("quote not found", prompt_used)
        self.assertIn("revenue (2025)", prompt_used)


if __name__ == "__main__":
    unittest.main(verbosity=2)
