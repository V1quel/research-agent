import argparse
from collections import deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any

from google import genai
from google.genai import errors, types

import tools

DEFAULT_MODEL = "gemini-3.5-flash-lite"
MAX_MODEL_CALLS = 25
REQUEST_TIMEOUT_MS = 60_000
MAX_RATE_LIMIT_RETRIES = 6
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
WINDOW_SECONDS = 60.0
MAX_SEARCH_RESULTS_FOR_MODEL = 15

# Free-tier limits per model (requests per minute, tokens per minute).
RATE_LIMITS: dict[str, dict[str, int]] = {
    "gemini-3.5-flash-lite": {"rpm": 15, "tpm": 250_000},
    "gemini-3.8-flash": {"rpm": 5, "tpm": 250_000},
    "gemini-helium": {"rpm": 5, "tpm": 250_000},
}
DEFAULT_RATE_LIMIT = {"rpm": 5, "tpm": 250_000}

MISSING_VALUES = {"", "missing", "not found", "n/a", "none", "null"}

SYSTEM_PROMPT = """You are a financial research assistant extracting verified figures from PDF reports.

Extract these metrics:
- revenue
- reported operating profit
- comparable operating profit (or the company's own alternative performance measure for operating profit, such as comparable EBITDA, EBITA, comparable EBIT, or adjusted operating profit; always record the company's FULL row name in label — including qualifiers like "Comparable" or "Adjusted", never just "Operating profit" from under a section header)
- net profit
- net debt (use the company's plain "Net debt" or "interest-bearing net debt" line, NOT adjusted variants such as "Financial net debt"; use the same definition for every period and save the company's own name in label)
- total equity (use the "Total equity" line including non-controlling interests, NEVER a subtotal such as equity attributable to owners/parent company)
- EPS
- dividend per share
- orders received (where reported)

Extract these periods:
- 2025 and 2024 from the annual report
- Q1-Q3 2026 and Q1-Q3 2025 from the interim report

Rules:
1. Use search_pages to locate candidate pages, then always call read_page to verify numbers, units, and labels before calling save_figure.
2. Call save_figure for every metric and period combination.
3. If a search returns no hits, try alternative names before marking a figure missing, for example:
   - revenue: "net sales", "turnover", "sales"
   - reported operating profit: "operating profit", "EBIT", "operating income", "operating result"
   - comparable operating profit: "comparable operating profit", "comparable EBIT", "adjusted operating profit", "comparable operating result". If none of those are found, search for the company's alternative performance measures: "alternative performance measures", "EBITA", "adjusted EBITA", "comparable EBITA", "key figures". Save the company's reported measure under metric="comparable operating profit" and pass the company's exact own name for it in label (and include it in quote).
   - net profit: "profit for the period", "result for the period", "profit attributable", "net income"
   - net debt: "net debt", "interest-bearing net debt", "net interest-bearing debt". Do NOT use adjusted variants such as "Financial net debt" or "adjusted net debt". Keep the exact same line definition for every period and record the company's own name for it in label.
   - total equity: "total equity", "equity total". NEVER use a subtotal such as "equity attributable to owners" or "equity attributable to equity holders of the parent".
   - EPS: "earnings per share", "basic EPS", "diluted EPS"
   - dividend per share: "dividend", "proposed dividend", "DPS"
   - orders received: "order intake", "new orders", "orders"
4. Balance sheet dates: always check the column header date before saving net debt or total equity. Comparative columns in interim reports are often 31 December, not the previous 30 September. For Q1-Q3 periods, balance sheet values MUST be as of 30 September of that year. Never calculate, infer, or substitute a 31 December value for a Q1-Q3 period — if the 30 September figure is not printed, mark it missing with value=None.
5. Never guess or calculate a missing figure. If a metric is genuinely not reported for a period (for example dividend per share in an interim report, or orders received if the company does not report it), call save_figure with value=None, file=None, page=None, and quote="not found".
6. For quote, pass ONLY the row label (or short phrase in prose) as printed on the page (for example "Net sales" or "Operating profit") — do NOT copy the whole table row of numbers. Always cite the exact page where the number actually appears; never cite a page from memory or save a calculated/derived value. Copy values, units (e.g. "EUR million", "EUR"), file names, 1-based page numbers, and (when the report uses a different line-item name) label directly from the report.
7. Batch independent tool calls together in a single turn to stay well within the 25-call limit.
8. When finished, summarize what was found and what was marked missing.
"""


def _db_path() -> Path:
    return tools.CACHE_DIR / "figures.db"


def _log_path() -> Path:
    return tools.CACHE_DIR / "tool_calls.jsonl"


def _init_db() -> sqlite3.Connection:
    db_path = _db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS figures (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            company TEXT NOT NULL,
            metric TEXT NOT NULL,
            value TEXT,
            unit TEXT,
            period TEXT NOT NULL,
            file TEXT,
            page INTEGER,
            quote TEXT,
            label TEXT,
            status TEXT NOT NULL,
            check_status TEXT,
            check_reason TEXT,
            updated_at TEXT NOT NULL,
            UNIQUE(company, metric, period)
        )
        """
    )
    cols = {row[1] for row in conn.execute("PRAGMA table_info(figures)").fetchall()}
    if "label" not in cols:
        conn.execute("ALTER TABLE figures ADD COLUMN label TEXT")
    if "check_status" not in cols:
        conn.execute("ALTER TABLE figures ADD COLUMN check_status TEXT")
    if "check_reason" not in cols:
        conn.execute("ALTER TABLE figures ADD COLUMN check_reason TEXT")
    conn.commit()
    return conn


def clear_balance_sheet_figures(company: str) -> int:
    """Delete old net debt and total equity rows for a company before re-running."""
    conn = _init_db()
    try:
        with conn:
            cur = conn.execute(
                """
                DELETE FROM figures
                WHERE company = ? AND LOWER(metric) IN ('net debt', 'total equity')
                """,
                (company.strip(),),
            )
            return cur.rowcount
    finally:
        conn.close()


def save_figure(
    company: str,
    metric: str,
    value: str | None,
    unit: str | None,
    period: str,
    file: str | None,
    page: int | None,
    quote: str | None,
    label: str | None = None,
) -> dict:
    """Save one extracted financial figure (or a missing record) to SQLite.

    Pass value=None when a figure is not reported after searching alternatives.
    For quote, pass only the row label printed on the cited page (for example
    "Net sales" or "Operating profit") — verification checks that the number
    appears on the same line as that label.
    Use label to record the company's own name for the metric when it differs
    (for example "EBITA" or "Comparable EBIT" for comparable operating profit).
    """
    clean_value = value.strip() if isinstance(value, str) else None
    is_missing = clean_value is None or clean_value.lower() in MISSING_VALUES
    status = "missing" if is_missing else "found"
    stored_value = None if is_missing else clean_value
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    conn = _init_db()
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO figures
                    (company, metric, value, unit, period, file, page, quote, label, status, check_status, check_reason, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?)
                ON CONFLICT(company, metric, period) DO UPDATE SET
                    value = excluded.value,
                    unit = excluded.unit,
                    file = excluded.file,
                    page = excluded.page,
                    quote = excluded.quote,
                    label = excluded.label,
                    status = excluded.status,
                    check_status = NULL,
                    check_reason = NULL,
                    updated_at = excluded.updated_at
                """,
                (
                    company.strip(),
                    metric.strip(),
                    stored_value,
                    unit.strip() if isinstance(unit, str) else unit,
                    period.strip(),
                    file.strip() if isinstance(file, str) else file,
                    page,
                    quote.strip() if isinstance(quote, str) else quote,
                    label.strip() if isinstance(label, str) else label,
                    status,
                    now,
                ),
            )
    finally:
        conn.close()

    return {
        "saved": True,
        "company": company.strip(),
        "metric": metric.strip(),
        "period": period.strip(),
        "value": stored_value,
        "label": label.strip() if isinstance(label, str) else label,
        "status": status,
    }


def _preview_result(result: Any) -> str:
    if isinstance(result, list):
        return f"{len(result)} match(es)"
    if isinstance(result, dict):
        if "text" in result:
            return (
                f"{len(result['text'])} chars, "
                f"{len(result.get('tables', []))} table(s)"
            )
        if "status" in result:
            return f"status={result['status']}, value={result.get('value')}"
    return str(result)[:160]


def _log_tool_call(
    company: str,
    model: str,
    step: int,
    name: str,
    args: dict[str, Any],
    result: Any = None,
    error: str | None = None,
) -> None:
    log_path = _log_path()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "company": company,
        "model": model,
        "step": step,
        "tool": name,
        "args": args,
        "result_preview": None if error else _preview_result(result),
        "error": error,
    }
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _retry_delay(exc: errors.APIError, attempt: int) -> float:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers:
        retry_after = headers.get("retry-after") or headers.get("Retry-After")
        if retry_after:
            try:
                return max(1.0, float(retry_after))
            except ValueError:
                pass
    return min(60.0, 5.0 * (2**attempt))


class _RatePacer:
    """Tracks requests and tokens over a rolling 60-second window per model."""

    def __init__(self, model: str, rpm: int | None = None, tpm: int | None = None) -> None:
        limits = RATE_LIMITS.get(model, DEFAULT_RATE_LIMIT)
        self.model = model
        self.rpm = rpm if rpm is not None else limits["rpm"]
        self.tpm = tpm if tpm is not None else limits["tpm"]
        self.events: deque[tuple[float, int]] = deque()

    def _prune(self, now: float) -> None:
        while self.events and now - self.events[0][0] >= WINDOW_SECONDS:
            self.events.popleft()

    def wait_if_needed(self, estimated_tokens: int) -> None:
        while True:
            now = time.monotonic()
            self._prune(now)
            tokens_used = sum(t for _, t in self.events)
            over_rpm = len(self.events) >= self.rpm
            over_tpm = bool(self.events) and (tokens_used + estimated_tokens > self.tpm)
            if not over_rpm and not over_tpm:
                return
            oldest_ts = self.events[0][0]
            delay = max(0.5, WINDOW_SECONDS - (now - oldest_ts) + 0.5)
            reason = (
                f"{len(self.events)}/{self.rpm} RPM"
                if over_rpm
                else f"{tokens_used:,}+{estimated_tokens:,}/{self.tpm:,} TPM"
            )
            print(
                f"Pacing ({self.model}): waiting {delay:.1f}s ({reason})...",
                file=sys.stderr,
            )
            time.sleep(delay)

    def record(self, tokens_used: int) -> None:
        now = time.monotonic()
        self._prune(now)
        self.events.append((now, max(0, tokens_used)))


def _estimate_tokens(contents: list[types.Content], system_instruction: str) -> int:
    chars = len(system_instruction)
    for content in contents:
        for part in content.parts or []:
            if part.text:
                chars += len(part.text)
            elif part.function_response and part.function_response.response:
                chars += len(json.dumps(part.function_response.response, ensure_ascii=False))
            elif part.function_call and part.function_call.args:
                chars += len(json.dumps(part.function_call.args, ensure_ascii=False))
    return chars // 4


def _extract_token_usage(response: Any) -> dict[str, int]:
    usage = getattr(response, "usage_metadata", None)
    if not usage:
        return {"prompt": 0, "output": 0, "thoughts": 0, "total": 0}
    prompt = usage.prompt_token_count or 0
    output = usage.candidates_token_count or 0
    thoughts = usage.thoughts_token_count or 0
    total = (
        usage.total_token_count
        if usage.total_token_count is not None
        else (prompt + output + thoughts)
    )
    return {"prompt": prompt, "output": output, "thoughts": thoughts, "total": total}


def _generate_with_retry(
    client: genai.Client,
    model: str,
    contents: list[types.Content],
    config: types.GenerateContentConfig,
    pacer: _RatePacer,
) -> Any:
    est_tokens = _estimate_tokens(contents, SYSTEM_PROMPT)
    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
        pacer.wait_if_needed(est_tokens)
        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
            usage = _extract_token_usage(response)
            pacer.record(usage["total"] or est_tokens)
            return response
        except errors.APIError as exc:
            if exc.code not in RETRYABLE_STATUS_CODES or attempt == MAX_RATE_LIMIT_RETRIES:
                raise
            pacer.record(0)
            delay = _retry_delay(exc, attempt)
            label = "Rate limited" if exc.code == 429 else "Transient API error"
            print(
                f"{label} ({exc.code}). Waiting {delay:.1f}s before retry "
                f"({attempt + 1}/{MAX_RATE_LIMIT_RETRIES})...",
                file=sys.stderr,
            )
            time.sleep(delay)


def _execute_tool(
    tool_map: dict[str, Any],
    company: str,
    model: str,
    step: int,
    call: types.FunctionCall,
) -> types.Part:
    name = call.name or ""
    args = dict(call.args or {})
    func = tool_map.get(name)

    if func is None:
        msg = f"Unknown tool: {name}"
        _log_tool_call(company, model, step, name, args, error=msg)
        return types.Part.from_function_response(
            name=name, response={"error": msg}, id=call.id
        )

    try:
        result = func(**args)
        _log_tool_call(company, model, step, name, args, result=result)
        if name == "search_pages" and isinstance(result, list):
            payload: dict[str, Any] = {
                "results": result[:MAX_SEARCH_RESULTS_FOR_MODEL],
                "total_matches": len(result),
            }
            if len(result) > MAX_SEARCH_RESULTS_FOR_MODEL:
                payload["note"] = (
                    f"Showing first {MAX_SEARCH_RESULTS_FOR_MODEL} of {len(result)} "
                    "matches. Try a more specific query."
                )
        else:
            payload = result if isinstance(result, dict) else {"results": result}
    except Exception as exc:
        _log_tool_call(company, model, step, name, args, error=str(exc))
        payload = {"error": str(exc)}

    return types.Part.from_function_response(name=name, response=payload, id=call.id)


def run_agent(
    company: str,
    model: str = DEFAULT_MODEL,
    client: genai.Client | None = None,
    prompt_override: str | None = None,
    max_calls: int = MAX_MODEL_CALLS,
) -> str:
    """Run the manual function-calling loop for one company."""
    report_files = tools.list_reports(company)
    if not report_files:
        raise FileNotFoundError(f"No PDF reports found in reports/{company}/")

    if client is None:
        if not os.environ.get("GEMINI_API_KEY"):
            raise RuntimeError("GEMINI_API_KEY environment variable is not set.")
        client = genai.Client(
            http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS)
        )

    if prompt_override is None:
        removed = clear_balance_sheet_figures(company)
        if removed:
            print(
                f"Cleared {removed} old balance sheet row(s) "
                f"(net debt / total equity) for {company}."
            )

    tool_map = {
        "search_pages": tools.search_pages,
        "read_page": tools.read_page,
        "save_figure": save_figure,
    }
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools=[tools.search_pages, tools.read_page, save_figure],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        temperature=0.0,
    )

    files_list = ", ".join(report_files)
    prompt = prompt_override or (
        f"Company: {company}\n"
        f"Available PDF reports in reports/{company}/: {files_list}\n"
        "Extract and save all requested metrics and periods using the tools. "
        "Record missing figures explicitly with value=None."
    )
    contents: list[types.Content] = [
        types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
    ]
    pacer = _RatePacer(model)
    totals = {"prompt": 0, "output": 0, "thoughts": 0, "total": 0}
    calls_made = 0

    try:
        for step in range(1, max_calls + 1):
            print(f"[{step}/{max_calls}] Calling {model} for {company}...")
            response = _generate_with_retry(client, model, contents, config, pacer)
            calls_made += 1
            usage = _extract_token_usage(response)
            for key in totals:
                totals[key] += usage[key]

            candidates = response.candidates or []
            if not candidates or not candidates[0].content:
                return response.text or "Model returned an empty response."

            model_content = candidates[0].content
            contents.append(model_content)

            calls = [
                part.function_call
                for part in (model_content.parts or [])
                if part.function_call
            ]
            if not calls:
                return response.text or ""

            response_parts = [
                _execute_tool(tool_map, company, model, step, call) for call in calls
            ]
            contents.append(types.Content(role="user", parts=response_parts))

        return f"Reached the {max_calls}-call limit for {company}."
    finally:
        print(
            f"\nTokens used: {totals['total']:,} total "
            f"(prompt: {totals['prompt']:,}, output: {totals['output']:,}, "
            f"thoughts: {totals['thoughts']:,}) across {calls_made} call(s)."
        )


def format_figures_table(company: str) -> str:
    """Format saved figures for a company from SQLite as a readable table."""
    periods = ["2024", "2025", "Q1-Q3 2025", "Q1-Q3 2026"]
    conn = _init_db()
    try:
        rows = conn.execute(
            """
            SELECT metric, period, value, unit, status, label
            FROM figures
            WHERE company = ?
            ORDER BY metric, period
            """,
            (company.strip(),),
        ).fetchall()
    finally:
        conn.close()

    if not rows:
        return f"No figures saved in database for {company}."

    grouped: dict[str, dict[str, str]] = {}
    units: dict[str, str] = {}
    labels: dict[str, str] = {}
    for metric, period, value, unit, status, label in rows:
        grouped.setdefault(metric, {})
        grouped[metric][period] = value if status == "found" and value is not None else "MISSING"
        if unit and status == "found":
            units[metric] = unit
        if label:
            labels[metric] = label

    header = ["Metric", *periods, "Unit", "Own label"]
    table_rows = [header]
    for metric in sorted(grouped):
        vals = [grouped[metric].get(p, "-") for p in periods]
        table_rows.append([metric, *vals, units.get(metric, "-"), labels.get(metric, "-")])

    widths = [max(len(r[i]) for r in table_rows) for i in range(len(header))]
    fmt = " | ".join(f"{{:<{w}}}" for w in widths)
    sep = "-+-".join("-" * w for w in widths)
    lines = [fmt.format(*table_rows[0]), sep]
    for row in table_rows[1:]:
        lines.append(fmt.format(*row))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract company financial figures from PDF reports using Gemini."
    )
    parser.add_argument("company", help="Folder name under reports/")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Gemini model name (default: {DEFAULT_MODEL})",
    )
    args = parser.parse_args()

    run_agent(args.company, model=args.model)
    print(f"\n=== Saved Figures: {args.company} ===")
    print(format_figures_table(args.company))
    print(f"\nSaved figures DB: {_db_path()}")
    print(f"Tool call log:    {_log_path()}")


if __name__ == "__main__":
    main()
