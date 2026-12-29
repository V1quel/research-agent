import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from google.genai import errors, types

import agent
import tools
from test_tools import _make_pdf, _page1_stream


class _FakeModels:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    def generate_content(self, **kwargs):
        self.calls += 1
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class _FakeClient:
    def __init__(self, responses):
        self.models = _FakeModels(responses)


def _fn_response(name: str, args: dict, call_id: str = "1") -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(
                                id=call_id, name=name, args=args
                            )
                        )
                    ],
                )
            )
        ]
    )


def _text_response(text: str) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=text)],
                )
            )
        ]
    )


class AgentTest(unittest.TestCase):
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

    def test_save_figure_stores_found_and_missing_in_sqlite(self) -> None:
        agent.save_figure(
            "acme", "revenue", "42", "USD million", "2025", "annual_2025.pdf", 1, "Revenue $42M"
        )
        agent.save_figure(
            "acme", "orders received", None, None, "2025", None, None, "not found"
        )
        agent.save_figure(
            "acme",
            "comparable operating profit",
            "9.5",
            "USD million",
            "2025",
            "annual_2025.pdf",
            1,
            "EBITA was USD 9.5 million",
            label="EBITA",
        )

        conn = sqlite3.connect(self.cache_dir / "figures.db")
        try:
            rows = dict(
                (metric, (value, status, label))
                for metric, value, status, label in conn.execute(
                    "SELECT metric, value, status, label FROM figures WHERE company = 'acme'"
                ).fetchall()
            )
        finally:
            conn.close()

        self.assertEqual(rows["revenue"], ("42", "found", None))
        self.assertEqual(rows["orders received"], (None, "missing", None))
        self.assertEqual(rows["comparable operating profit"], ("9.5", "found", "EBITA"))

    def test_clear_balance_sheet_figures_before_rerun(self) -> None:
        agent.save_figure("acme", "revenue", "42", "EUR million", "2025", "annual_2025.pdf", 1, "Revenue")
        agent.save_figure("acme", "net debt", "10", "EUR million", "2025", "annual_2025.pdf", 1, "Net debt")
        agent.save_figure("acme", "total equity", "80", "EUR million", "2025", "annual_2025.pdf", 1, "Total equity")
        agent.save_figure("other", "net debt", "99", "EUR million", "2025", "annual_2025.pdf", 1, "Net debt")

        # Retry pass (prompt_override set) must NOT wipe balance sheet rows.
        agent.run_agent("acme", client=_FakeClient([_text_response("ok")]), prompt_override="retry one")
        conn = sqlite3.connect(self.cache_dir / "figures.db")
        try:
            count_after_retry = conn.execute(
                "SELECT COUNT(*) FROM figures WHERE company='acme' AND metric IN ('net debt', 'total equity')"
            ).fetchone()[0]
        finally:
            conn.close()
        self.assertEqual(count_after_retry, 2)

        # Full run (prompt_override=None) clears old net debt & total equity for target company only.
        agent.run_agent("acme", client=_FakeClient([_text_response("ok")]))
        conn = sqlite3.connect(self.cache_dir / "figures.db")
        try:
            acme_metrics = {
                row[0]
                for row in conn.execute("SELECT metric FROM figures WHERE company='acme'").fetchall()
            }
            other_metrics = {
                row[0]
                for row in conn.execute("SELECT metric FROM figures WHERE company='other'").fetchall()
            }
        finally:
            conn.close()
        self.assertEqual(acme_metrics, {"revenue"})
        self.assertEqual(other_metrics, {"net debt"})

    def test_run_agent_executes_and_logs_tools(self) -> None:
        client = _FakeClient(
            [
                _fn_response("search_pages", {"company": "acme", "query": "revenue"}, "c1"),
                _fn_response("read_page", {"company": "acme", "file": "annual_2025.pdf", "page": 1}, "c2"),
                _fn_response(
                    "save_figure",
                    {
                        "company": "acme",
                        "metric": "revenue",
                        "value": "42",
                        "unit": "USD million",
                        "period": "2025",
                        "file": "annual_2025.pdf",
                        "page": 1,
                        "quote": "Revenue $42M",
                    },
                    "c3",
                ),
                _text_response("Done extracting acme."),
            ]
        )

        summary = agent.run_agent("acme", model="gemini-3.5-flash-lite", client=client)
        self.assertEqual(summary, "Done extracting acme.")
        self.assertEqual(client.models.calls, 4)

        log_lines = (self.cache_dir / "tool_calls.jsonl").read_text(encoding="utf-8").splitlines()
        logged_tools = [json.loads(line)["tool"] for line in log_lines]
        self.assertEqual(logged_tools, ["search_pages", "read_page", "save_figure"])

    def test_rate_limit_retries_and_25_call_limit(self) -> None:
        rate_err = errors.ClientError(429, {"error": {"message": "rate limit"}})
        server_err = errors.ServerError(503, {"error": {"message": "high demand"}})
        client_retry = _FakeClient([rate_err, server_err, _text_response("Recovered")])
        with patch.object(agent.time, "sleep") as sleep_mock:
            summary = agent.run_agent("acme", client=client_retry)
        self.assertEqual(summary, "Recovered")
        self.assertEqual(client_retry.models.calls, 3)
        self.assertEqual(sleep_mock.call_count, 2)

        endless = [
            _fn_response("search_pages", {"company": "acme", "query": "revenue"}, f"c{i}")
            for i in range(agent.MAX_MODEL_CALLS + 5)
        ]
        client_cap = _FakeClient(endless)
        fake_now = [0.0]

        def advance(secs: float) -> None:
            fake_now[0] += secs

        with patch.object(
            agent.time, "monotonic", side_effect=lambda: fake_now[0]
        ), patch.object(agent.time, "sleep", side_effect=advance):
            summary_cap = agent.run_agent("acme", client=client_cap)
        self.assertEqual(client_cap.models.calls, agent.MAX_MODEL_CALLS)
        self.assertIn("25-call limit", summary_cap)

    def test_rate_pacer_rpm_and_tpm(self) -> None:
        pacer_rpm = agent._RatePacer("gemini-3.8-flash")
        self.assertEqual(pacer_rpm.rpm, 5)
        with patch.object(agent.time, "monotonic", return_value=100.0), patch.object(
            agent.time, "sleep"
        ) as sleep_mock:
            for _ in range(5):
                pacer_rpm.record(100)
            sleep_mock.side_effect = lambda _: pacer_rpm.events.clear()
            pacer_rpm.wait_if_needed(100)
            sleep_mock.assert_called_once()

        pacer_tpm = agent._RatePacer("gemini-3.5-flash-lite")
        self.assertEqual(pacer_tpm.rpm, 15)
        self.assertEqual(pacer_tpm.tpm, 250_000)
        with patch.object(agent.time, "monotonic", return_value=100.0), patch.object(
            agent.time, "sleep"
        ) as sleep_mock:
            pacer_tpm.record(240_000)
            sleep_mock.side_effect = lambda _: pacer_tpm.events.clear()
            pacer_tpm.wait_if_needed(20_000)
            sleep_mock.assert_called_once()

    def test_read_page_history_is_preserved(self) -> None:
        seen_histories: list[list[str]] = []

        class _CapturingModels:
            def __init__(self) -> None:
                self._responses = [
                    _fn_response("read_page", {"company": "acme", "file": "annual_2025.pdf", "page": 1}, "r1"),
                    _fn_response("search_pages", {"company": "acme", "query": "revenue"}, "s1"),
                    _text_response("Done."),
                ]

            def generate_content(self, *, contents, **kwargs):
                texts = []
                for content in contents:
                    for part in content.parts or []:
                        if (
                            part.function_response
                            and part.function_response.name == "read_page"
                        ):
                            texts.append(part.function_response.response.get("text", ""))
                seen_histories.append(texts)
                return self._responses.pop(0)

        client = type("_CapClient", (), {"models": _CapturingModels()})()
        summary = agent.run_agent("acme", client=client)
        self.assertEqual(summary, "Done.")
        # On call 3 (after another tool call), the full read_page text from call 1 must still be present.
        self.assertTrue(seen_histories[2])
        self.assertIn("Acme Annual Report 2025", seen_histories[2][0])

    def test_prints_total_tokens_from_usage_metadata(self) -> None:
        resp = _text_response("All done.")
        resp.usage_metadata = types.GenerateContentResponseUsageMetadata(
            prompt_token_count=1200,
            candidates_token_count=300,
            thoughts_token_count=50,
            total_token_count=1550,
        )
        client = _FakeClient([resp])
        with patch("builtins.print") as print_mock:
            agent.run_agent("acme", client=client)
        printed = "\n".join(" ".join(str(a) for a in c.args) for c in print_mock.call_args_list)
        self.assertIn("1,550 total", printed)
        self.assertIn("prompt: 1,200", printed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
