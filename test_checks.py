import sqlite3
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
            "quote": "Revenue",
            "status": "found",
        }
        res_good = checks.check_figure(good)
        self.assertTrue(res_good["ok"])
        self.assertEqual(res_good["norm_value"], 42.0)

        bad = dict(good, value="999", quote="Not on this page", unit="widgets")
        res_bad = checks.check_figure(bad)
        self.assertFalse(res_bad["ok"])
        self.assertGreaterEqual(len(res_bad["errors"]), 2)

    def test_label_and_number_must_share_same_line(self) -> None:
        page_text = (
            "Key figures 2025\n"
            "Operating profit 12 100 120 95\n"
            "Other income 14 250 180 77\n"
        )
        with patch.object(tools, "get_page_text", return_value=page_text):
            ok_item = {
                "company": "acme",
                "metric": "reported operating profit",
                "value": "120",
                "unit": "EUR million",
                "period": "2025",
                "file": "annual_2025.pdf",
                "page": 1,
                "quote": "Operating profit",
                "status": "found",
            }
            self.assertTrue(checks.check_figure(ok_item)["ok"])

            # 180 exists on the page, but on a different line from "Operating profit".
            wrong_line = dict(ok_item, value="180")
            res = checks.check_figure(wrong_line)
            self.assertFalse(res["ok"])
            self.assertTrue(any("same line" in e for e in res["errors"]))

            # Label missing entirely.
            missing_label = dict(ok_item, quote="Net sales")
            res_missing = checks.check_figure(missing_label)
            self.assertFalse(res_missing["ok"])
            self.assertTrue(any("row label" in e for e in res_missing["errors"]))

    def test_balance_sheet_rules(self) -> None:
        interim_two_col = (
            "Consolidated balance sheet\n"
            "30 Sep 31 Dec\n"
            "2026 2025\n"
            "Total equity 360.0 325.9\n"
            "Total equity attributable to owners of parent company 355.0 320.0\n"
            "Net debt -20.0 14.3\n"
            "Financial net debt -15.0 18.0\n"
        )
        interim_three_col = (
            "Consolidated balance sheet\n"
            "30 Sep 30 Sep 31 Dec\n"
            "2026 2025 2025\n"
            "Net debt 20.0 38.0 14.3\n"
        )

        # Adjusted net debt variant rejected.
        with patch.object(tools, "get_page_text", return_value=interim_two_col):
            fin_nd = {
                "company": "acme",
                "metric": "net debt",
                "value": "-15.0",
                "unit": "EUR million",
                "period": "Q1-Q3 2026",
                "file": "q3_2026.pdf",
                "page": 5,
                "quote": "Financial net debt",
                "label": "Financial net debt",
                "status": "found",
            }
            res_fin = checks.check_figure(fin_nd)
            self.assertFalse(res_fin["ok"])
            self.assertTrue(any("financial net debt" in e for e in res_fin["errors"]))

            # Equity attributable to owners rejected.
            sub_eq = {
                "company": "acme",
                "metric": "total equity",
                "value": "355.0",
                "unit": "EUR million",
                "period": "Q1-Q3 2026",
                "file": "q3_2026.pdf",
                "page": 5,
                "quote": "Total equity attributable to owners of parent company",
                "label": "Total equity attributable to owners of parent company",
                "status": "found",
            }
            res_eq = checks.check_figure(sub_eq)
            self.assertFalse(res_eq["ok"])
            self.assertTrue(any("non-controlling" in e for e in res_eq["errors"]))

            # Plain Total equity on 30 Sep 2026 passes.
            ok_eq = dict(sub_eq, value="360.0", quote="Total equity", label="Total equity")
            self.assertTrue(checks.check_figure(ok_eq)["ok"])

            # Q1-Q3 2025 fails when 2025 column is 31 Dec, not 30 Sep!
            dec_comp = {
                "company": "acme",
                "metric": "net debt",
                "value": "14.3",
                "unit": "EUR million",
                "period": "Q1-Q3 2025",
                "file": "q3_2026.pdf",
                "page": 5,
                "quote": "Net debt",
                "label": "Net debt",
                "status": "found",
            }
            res_dec = checks.check_figure(dec_comp)
            self.assertFalse(res_dec["ok"])
            self.assertTrue(any("30 September 2025" in e for e in res_dec["errors"]))

        # Q1-Q3 2025 passes when header has 30 Sep 2025 column.
        with patch.object(tools, "get_page_text", return_value=interim_three_col):
            ok_sep25 = {
                "company": "acme",
                "metric": "net debt",
                "value": "38.0",
                "unit": "EUR million",
                "period": "Q1-Q3 2025",
                "file": "q3_2026.pdf",
                "page": 5,
                "quote": "Net debt",
                "label": "Net debt",
                "status": "found",
            }
            self.assertTrue(checks.check_figure(ok_sep25)["ok"])

        # Explicit 1-9/YYYY column header (distinct from 1-12/YYYY) also passes.
        key_figures_header = "MEUR 1-9/2026 1-9/2025 1-12/2025\nNet debt -20.0 38.0 14.3\n"
        with patch.object(tools, "get_page_text", return_value=key_figures_header):
            self.assertTrue(checks.check_figure(ok_sep25)["ok"])

    def test_inconsistent_net_debt_definitions_fail(self) -> None:
        rows = [
            {
                "company": "acme",
                "metric": "net debt",
                "value": "10",
                "unit": "EUR million",
                "period": "2024",
                "file": "annual_2025.pdf",
                "page": 1,
                "quote": "Net debt",
                "label": "Net debt",
                "status": "found",
            },
            {
                "company": "acme",
                "metric": "net debt",
                "value": "12",
                "unit": "EUR million",
                "period": "2025",
                "file": "annual_2025.pdf",
                "page": 1,
                "quote": "Interest-bearing net debt",
                "label": "Interest-bearing net debt",
                "status": "found",
            },
        ]
        page = "Balance sheet 2024 2025\nNet debt 10\nInterest-bearing net debt 12\n"
        with patch.object(checks, "load_figures", return_value=rows), patch.object(
            tools, "get_page_text", return_value=page
        ):
            results = checks.check_company("acme")
        self.assertEqual(len(results), 2)
        self.assertTrue(all(not r["ok"] for r in results))
        self.assertTrue(
            all(any("inconsistent net debt" in e for e in r["errors"]) for r in results)
        )

    def test_start_of_line_wrapped_label_and_column_match(self) -> None:
        page_text = (
            "Key figures\n"
            "EUR million 2025 2024\n"
            "Earnings per share, EUR 1.65 1.76\n"
            "Diluted earnings per share, EUR 1.64 1.75\n"
            "Comparable operating\n"
            "profit 94.2 90.3\n"
        )
        with patch.object(tools, "get_page_text", return_value=page_text):
            # "Earnings per share" must match its own row, NOT "Diluted earnings per share".
            diluted_val = {
                "company": "acme",
                "metric": "EPS",
                "value": "1.64",
                "unit": "EUR",
                "period": "2025",
                "file": "annual_2025.pdf",
                "page": 1,
                "quote": "Earnings per share",
                "status": "found",
            }
            self.assertFalse(checks.check_figure(diluted_val)["ok"])

            # Correct value in the 2025 column passes.
            eps_2025 = dict(diluted_val, value="1.65")
            self.assertTrue(checks.check_figure(eps_2025)["ok"])

            # 2024 value cited as 2025 fails the column check!
            wrong_col = dict(diluted_val, value="1.76")
            res_col = checks.check_figure(wrong_col)
            self.assertFalse(res_col["ok"])
            self.assertTrue(any("2025 column" in e for e in res_col["errors"]))

            # Label wrapped across two lines passes for the matching period column.
            wrapped = {
                "company": "acme",
                "metric": "comparable operating profit",
                "value": "94.2",
                "unit": "EUR million",
                "period": "2025",
                "file": "annual_2025.pdf",
                "page": 1,
                "quote": "Comparable operating profit",
                "label": "Comparable operating profit",
                "status": "found",
            }
            self.assertTrue(checks.check_figure(wrapped)["ok"])

    def test_save_check_results_and_verified_only_ratios(self) -> None:
        agent.save_figure("acme", "revenue", "42", "EUR million", "2025", "annual_2025.pdf", 1, "Revenue")
        agent.save_figure("acme", "reported operating profit", "999", "EUR million", "2025", "annual_2025.pdf", 1, "Bad row")
        agent.save_figure("acme", "orders received", None, None, "2025", None, None, "not found")

        results = checks.check_company("acme")
        checks.save_check_results(results)

        conn = sqlite3.connect(self.cache_dir / "figures.db")
        try:
            statuses = {
                metric: (check_status, check_reason)
                for metric, check_status, check_reason in conn.execute(
                    "SELECT metric, check_status, check_reason FROM figures WHERE company='acme'"
                ).fetchall()
            }
        finally:
            conn.close()

        self.assertEqual(statuses["revenue"][0], "verified, column not checked")
        self.assertIsNone(statuses["revenue"][1])
        self.assertEqual(statuses["reported operating profit"][0], "failed")
        self.assertTrue(statuses["reported operating profit"][1])
        self.assertEqual(statuses["orders received"][0], "missing")

        verified_only = checks.load_verified_figures("acme")
        self.assertEqual([r["metric"] for r in verified_only], ["revenue"])

        # Ratios must ignore failed rows even if norm_value happens to exist.
        for item in results:
            if item["metric"] == "reported operating profit":
                item["norm_value"] = 999.0
        ratios = checks.calculate_ratios(results)
        self.assertEqual(ratios["operating_margin_pct"], {})

    def test_side_by_side_table_rows(self) -> None:
        page_text = (
            "EUR million 2025 2024 2023 EUR million 2025 2024 2023\n"
            "Gross margin, % 55.2 56.3 55.8 Equity 325.9 308.6 267.9\n"
            "% of net sales 14.3 14.7 12.3 Net debt 14.3 40.6 -28.2\n"
            "Depreciation 27.7 24.3 24.3 Orders received 517.2 565.6 528.1**\n"
            "Margin, % 10.0 9.0 8.0 Diluted earnings per share 1.64 1.75 1.50\n"
        )
        with patch.object(tools, "get_page_text", return_value=page_text):
            base = {"company": "acme", "unit": "EUR million", "file": "annual_2025.pdf", "page": 1, "status": "found"}
            self.assertTrue(checks.check_figure(dict(base, metric="total equity", period="2025", value="325.9", quote="Equity", label="Equity"))["ok"])
            self.assertTrue(checks.check_figure(dict(base, metric="net debt", period="2024", value="40.6", quote="Net debt", label="Net debt"))["ok"])
            self.assertTrue(checks.check_figure(dict(base, metric="orders received", period="2025", value="517.2", quote="Orders received"))["ok"])

            # Wrong period column still fails on side-by-side tables.
            wrong_col = checks.check_figure(dict(base, metric="net debt", period="2025", value="40.6", quote="Net debt", label="Net debt"))
            self.assertFalse(wrong_col["ok"])
            self.assertTrue(any("2025 column" in e for e in wrong_col["errors"]))

            # "Earnings per share" must still NOT match "Diluted earnings per share".
            diluted = checks.check_figure(dict(base, metric="EPS", unit="EUR", period="2025", value="1.64", quote="Earnings per share"))
            self.assertFalse(diluted["ok"])

    def test_confident_column_check_and_sentence_fallback(self) -> None:
        # Mismatched column count (extra value/note column with no Note header) -> verified, column not checked.
        mismatched = "EUR million 2025 2024\nRevenue 1 19016 20635\n"
        with patch.object(tools, "get_page_text", return_value=mismatched):
            res = checks.check_figure(
                {
                    "company": "acme",
                    "metric": "revenue",
                    "value": "19016",
                    "unit": "EUR million",
                    "period": "2025",
                    "file": "annual_2025.pdf",
                    "page": 1,
                    "quote": "Revenue",
                    "status": "found",
                }
            )
            self.assertTrue(res["ok"])
            self.assertFalse(res["column_checked"])

        # Footnote mark like 2) must be ignored when checking columns.
        with_footnote = "EUR 2025 2024\nDividend per share 0.74 2) 0.90\n"
        with patch.object(tools, "get_page_text", return_value=with_footnote):
            res_fn = checks.check_figure(
                {
                    "company": "acme",
                    "metric": "dividend per share",
                    "value": "0.74",
                    "unit": "EUR",
                    "period": "2025",
                    "file": "annual_2025.pdf",
                    "page": 1,
                    "quote": "Dividend per share",
                    "status": "found",
                }
            )
            self.assertTrue(res_fn["ok"])
            self.assertTrue(res_fn["column_checked"])

        # Prose sentence starting mid-line -> verified, column not checked.
        prose = "The Board of Directors will propose a dividend of EUR 0.20 (0.20) per share for 2025.\n"
        with patch.object(tools, "get_page_text", return_value=prose):
            res_prose = checks.check_figure(
                {
                    "company": "acme",
                    "metric": "dividend per share",
                    "value": "0.20",
                    "unit": "EUR",
                    "period": "2025",
                    "file": "annual_2025.pdf",
                    "page": 2,
                    "quote": "Board of Directors will propose a dividend of EUR 0.20 (0.20) per share",
                    "status": "found",
                }
            )
            self.assertTrue(res_prose["ok"])
            self.assertFalse(res_prose["column_checked"])

    def test_ratios_mark_unconfirmed_only_when_input_column_unchecked(self) -> None:
        results = [
            {"metric": "revenue", "period": "2024", "ok": True, "missing": False, "check_status": "verified", "norm_value": 100.0},
            {"metric": "revenue", "period": "2025", "ok": True, "missing": False, "check_status": "verified, column not checked", "norm_value": 120.0},
            {"metric": "reported operating profit", "period": "2024", "ok": True, "missing": False, "check_status": "verified", "norm_value": 20.0},
            {"metric": "reported operating profit", "period": "2025", "ok": True, "missing": False, "check_status": "verified", "norm_value": 18.0},
            {"metric": "EPS", "period": "2025", "ok": True, "missing": False, "check_status": "verified", "norm_value": 2.0},
        ]
        ratios = checks.calculate_ratios(results, share_price=40.0)
        unconfirmed = ratios["unconfirmed"]
        self.assertIn("operating_margin_pct:2025", unconfirmed)
        self.assertNotIn("operating_margin_pct:2024", unconfirmed)
        self.assertIn("revenue_growth_pct:2025 vs 2024", unconfirmed)
        self.assertNotIn("pe_ratio", unconfirmed)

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
            ("EPS", "Q1-Q3 2025", "1.2", "EUR"),
            ("EPS", "Q1-Q3 2026", "1.7", "EUR"),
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
        self.assertAlmostEqual(ratios["ltm_eps"], 2.5)
        self.assertAlmostEqual(ratios["pe_ltm_ratio"], 16.0)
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
                "missing": False,
                "errors": ["quote not found on annual_2025.pdf page 1"],
                "raw": {
                    "value": "42",
                    "unit": "EUR million",
                    "file": "annual_2025.pdf",
                    "page": 1,
                },
            },
            {
                "metric": "comparable operating profit",
                "period": "2025",
                "missing": True,
                "errors": [],
                "raw": {},
            },
        ]
        with patch.object(agent, "run_agent", return_value="retried") as run_mock:
            out = checks.retry_failed_once("acme", failed, model="gemini-3.5-flash-lite")
        self.assertEqual(out, "retried")
        run_mock.assert_called_once()
        prompt_used = run_mock.call_args.kwargs["prompt_override"]
        self.assertIn("quote not found", prompt_used)
        self.assertIn("revenue (2025)", prompt_used)
        self.assertIn("comparable operating profit (2025): -> MISSING", prompt_used)
        self.assertIn("alternative performance measures", prompt_used.lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
