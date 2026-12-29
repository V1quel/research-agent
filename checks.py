import argparse
import re
import sqlite3
import sys
from typing import Any

from google.genai import errors as genai_errors

import agent
import tools

PER_SHARE_METRICS = {"eps", "dividend per share"}
RETRY_MAX_CALLS = 10

PERIOD_COMPARISONS = [
    ("2024", "2025"),
    ("Q1-Q3 2025", "Q1-Q3 2026"),
]
ALL_PERIODS = ["2024", "2025", "Q1-Q3 2025", "Q1-Q3 2026"]

# Maps normalized unit strings to (target_unit, multiplier).
MONEY_UNITS: dict[str, float] = {
    "eur million": 1.0,
    "eur millions": 1.0,
    "million eur": 1.0,
    "millions eur": 1.0,
    "eur m": 1.0,
    "eurm": 1.0,
    "meur": 1.0,
    "m€": 1.0,
    "€m": 1.0,
    "€ million": 1.0,
    "€ millions": 1.0,
    "eur billion": 1000.0,
    "eur billions": 1000.0,
    "billion eur": 1000.0,
    "beur": 1000.0,
    "eur bn": 1000.0,
    "€bn": 1000.0,
    "€ billion": 1000.0,
    "eur thousand": 0.001,
    "eur thousands": 0.001,
    "thousand eur": 0.001,
    "keur": 0.001,
    "teur": 0.001,
    "eur k": 0.001,
    "€k": 0.001,
    "€ thousand": 0.001,
    "eur": 1e-6,
    "euro": 1e-6,
    "euros": 1e-6,
    "€": 1e-6,
}

PER_SHARE_UNITS: dict[str, float] = {
    "eur": 1.0,
    "euro": 1.0,
    "euros": 1.0,
    "€": 1.0,
    "eur/share": 1.0,
    "eur per share": 1.0,
    "€/share": 1.0,
    "cent": 0.01,
    "cents": 0.01,
    "eur cent": 0.01,
    "eur cents": 0.01,
    "snt": 0.01,
}

_NUMBER_RE = re.compile(
    r"\(?[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:[.,]\d+)?\)?"
)


def _norm_text(text: str) -> str:
    text = text.replace("\u2212", "-").replace("\u2013", "-").replace("\u00a0", " ")
    return " ".join(text.split()).lower()


def _parse_number(raw: str | None) -> float | None:
    if raw is None:
        return None
    s = raw.strip().replace("\u2212", "-").replace("\u2013", "-").replace("\u00a0", " ")
    if not s:
        return None
    negative = False
    if s.startswith("(") and s.endswith(")"):
        negative = True
        s = s[1:-1].strip()
    s = s.replace(" ", "")
    if "," in s and "." in s:
        # Assume whichever separator appears last is the decimal mark.
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        parts = s.split(",")
        if len(parts) == 2 and len(parts[1]) in (1, 2):
            s = s.replace(",", ".")
        else:
            s = s.replace(",", "")
    try:
        num = float(s)
    except ValueError:
        return None
    return -num if negative else num


def normalize_unit_and_value(
    metric: str, value: str | None, unit: str | None
) -> tuple[float | None, str | None, str | None]:
    """Normalize monetary figures to EUR million and per-share values to EUR."""
    num = _parse_number(value)
    if num is None:
        return None, None, f"unparseable number: {value!r}"
    if not unit or not unit.strip():
        return None, None, "missing unit"

    unit_key = " ".join(unit.strip().lower().split())
    if metric.strip().lower() in PER_SHARE_METRICS:
        factor = PER_SHARE_UNITS.get(unit_key)
        if factor is None:
            return None, None, f"unsupported per-share unit: {unit!r}"
        return num * factor, "EUR", None

    factor = MONEY_UNITS.get(unit_key)
    if factor is None:
        return None, None, f"unsupported monetary unit: {unit!r}"
    return num * factor, "EUR million", None


def _number_appears_on_page(value: str, page_text: str) -> bool:
    target = _parse_number(value)
    if target is None:
        return False
    normalized_page = page_text.replace("\u2212", "-").replace("\u2013", "-")
    for match in _NUMBER_RE.findall(normalized_page):
        candidate = _parse_number(match)
        if candidate is None:
            continue
        if abs(candidate - target) < 1e-6:
            return True
        # Parentheses mean negative in accounting tables, or comparative year in prose.
        stripped = match.strip()
        if stripped.startswith("(") and stripped.endswith(")") and abs(-candidate - target) < 1e-6:
            return True
    return False


def load_figures(company: str) -> list[dict[str, Any]]:
    """Load saved figures for a company from cache/figures.db."""
    db_path = tools.CACHE_DIR / "figures.db"
    if not db_path.is_file():
        return []
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT company, metric, value, unit, period, file, page, quote, label, status
            FROM figures
            WHERE company = ?
            ORDER BY metric, period
            """,
            (company,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def check_figure(row: dict[str, Any]) -> dict[str, Any]:
    """Verify quote, number, unit normalization, and period for one figure row."""
    errors: list[str] = []
    metric = row["metric"]
    period = (row.get("period") or "").strip()

    if row.get("status") != "found":
        return {
            "company": row["company"],
            "metric": metric,
            "period": period,
            "ok": True,
            "missing": True,
            "errors": [],
            "norm_value": None,
            "norm_unit": None,
            "raw": row,
        }

    # 1. Period stated
    if not period:
        errors.append("period is missing")

    # 2. Unit normalization
    norm_value, norm_unit, unit_err = normalize_unit_and_value(
        metric, row.get("value"), row.get("unit")
    )
    if unit_err:
        errors.append(unit_err)

    # 3. Cited file/page exists and contains quote, number, and period year
    file_name = row.get("file")
    page_num = row.get("page")
    quote = row.get("quote") or ""
    if not file_name or not page_num:
        errors.append("missing cited file or page")
    else:
        try:
            page_text = tools.get_page_text(row["company"], file_name, int(page_num))
        except (FileNotFoundError, ValueError) as exc:
            errors.append(f"cannot read cited page: {exc}")
        else:
            norm_page = _norm_text(page_text)
            if not quote.strip():
                errors.append("quote is empty")
            elif _norm_text(quote) not in norm_page:
                errors.append(f"quote not found on {file_name} page {page_num}")

            if not _number_appears_on_page(row.get("value") or "", page_text):
                errors.append(
                    f"number {row.get('value')!r} not found on {file_name} page {page_num}"
                )

            year_match = re.search(r"\b(20\d{2})\b", period)
            if year_match and year_match.group(1) not in page_text:
                errors.append(
                    f"period year {year_match.group(1)} not stated on {file_name} page {page_num}"
                )

    return {
        "company": row["company"],
        "metric": metric,
        "period": period,
        "ok": not errors,
        "missing": False,
        "errors": errors,
        "norm_value": norm_value,
        "norm_unit": norm_unit,
        "raw": row,
    }


def check_company(company: str) -> list[dict[str, Any]]:
    return [check_figure(row) for row in load_figures(company)]


def retry_failed_once(
    company: str,
    failed: list[dict[str, Any]],
    model: str = agent.DEFAULT_MODEL,
    client: Any = None,
) -> str:
    """Send failed figures back to the agent once to re-verify and re-save."""
    if not failed:
        return ""
    lines = [
        f"Company: {company}",
        f"Available PDF reports in reports/{company}/: {', '.join(tools.list_reports(company))}",
        "",
        "These previously saved figures failed automated verification. "
        "Re-read the report pages, fix each one, and call save_figure with an exact "
        "verbatim quote, exact number, valid unit, and stated period from the cited page "
        "(or save value=None if truly not reported):",
    ]
    for item in failed:
        raw = item["raw"]
        reasons = "; ".join(item["errors"])
        lines.append(
            f"- {item['metric']} ({item['period']}): saved value={raw.get('value')!r} "
            f"unit={raw.get('unit')!r} file={raw.get('file')!r} page={raw.get('page')!r} "
            f"-> FAILED: {reasons}"
        )
    prompt = "\n".join(lines)
    return agent.run_agent(
        company,
        model=model,
        client=client,
        prompt_override=prompt,
        max_calls=RETRY_MAX_CALLS,
    )


def _index_normalized(results: list[dict[str, Any]]) -> dict[tuple[str, str], float]:
    index: dict[tuple[str, str], float] = {}
    for item in results:
        if not item["missing"] and item["ok"] and item["norm_value"] is not None:
            key = (item["metric"].strip().lower(), item["period"].strip())
            index[key] = item["norm_value"]
    return index


def calculate_ratios(
    results: list[dict[str, Any]], share_price: float | None = None
) -> dict[str, Any]:
    """Calculate financial ratios in plain Python from verified normalized figures."""
    vals = _index_normalized(results)

    op_margins: dict[str, float] = {}
    debt_to_equity: dict[str, float] = {}
    for period in ALL_PERIODS:
        rev = vals.get(("revenue", period))
        op = vals.get(("reported operating profit", period))
        if rev and op is not None:
            op_margins[period] = (op / rev) * 100.0

        debt = vals.get(("net debt", period))
        equity = vals.get(("total equity", period))
        if debt is not None and equity:
            debt_to_equity[period] = debt / equity

    rev_growth: dict[str, float] = {}
    for prev, curr in PERIOD_COMPARISONS:
        r_prev = vals.get(("revenue", prev))
        r_curr = vals.get(("revenue", curr))
        if r_prev and r_curr is not None:
            rev_growth[f"{curr} vs {prev}"] = ((r_curr - r_prev) / abs(r_prev)) * 100.0

    pe: float | None = None
    pe_note: str | None = None
    div_yield: float | None = None
    if share_price is not None and share_price > 0:
        eps_2025 = vals.get(("eps", "2025"))
        if eps_2025 is not None:
            if eps_2025 > 0:
                pe = share_price / eps_2025
            else:
                pe_note = f"n/a (2025 EPS is {eps_2025:.2f} EUR)"
        dps_2025 = vals.get(("dividend per share", "2025"))
        if dps_2025 is not None:
            div_yield = (dps_2025 / share_price) * 100.0

    return {
        "operating_margin_pct": op_margins,
        "revenue_growth_pct": rev_growth,
        "net_debt_to_equity": debt_to_equity,
        "pe_ratio": pe,
        "pe_note": pe_note,
        "dividend_yield_pct": div_yield,
        "share_price": share_price,
    }


def detect_flags(
    results: list[dict[str, Any]], ratios: dict[str, Any]
) -> list[str]:
    """Flag falling operating margin or rising net debt between comparable periods."""
    vals = _index_normalized(results)
    op_margins = ratios["operating_margin_pct"]
    flags: list[str] = []

    for prev, curr in PERIOD_COMPARISONS:
        if prev in op_margins and curr in op_margins and op_margins[curr] < op_margins[prev]:
            flags.append(
                f"FLAG: Falling operating margin ({curr} {op_margins[curr]:.2f}% "
                f"vs {prev} {op_margins[prev]:.2f}%)"
            )
        d_prev = vals.get(("net debt", prev))
        d_curr = vals.get(("net debt", curr))
        if d_prev is not None and d_curr is not None and d_curr > d_prev:
            flags.append(
                f"FLAG: Rising net debt ({curr} {d_curr:,.1f} EUR million "
                f"vs {prev} {d_prev:,.1f} EUR million)"
            )

    return flags


def _print_report(
    company: str,
    results: list[dict[str, Any]],
    ratios: dict[str, Any],
    flags: list[str],
) -> None:
    passed = [r for r in results if r["ok"] and not r["missing"]]
    missing = [r for r in results if r["missing"]]
    failed = [r for r in results if not r["ok"]]

    print(f"\n=== Verification Report: {company} ===")
    print(f"Passed: {len(passed)} | Missing: {len(missing)} | Failed: {len(failed)}")
    for item in failed:
        print(f"  [FAIL] {item['metric']} ({item['period']}): {'; '.join(item['errors'])}")

    print("\n=== Ratios (calculated in code) ===")
    if ratios["operating_margin_pct"]:
        print("Operating margin (%):")
        for period, val in ratios["operating_margin_pct"].items():
            print(f"  {period}: {val:.2f}%")
    if ratios["revenue_growth_pct"]:
        print("Revenue growth (%):")
        for label, val in ratios["revenue_growth_pct"].items():
            print(f"  {label}: {val:+.2f}%")
    if ratios["net_debt_to_equity"]:
        print("Net debt / equity:")
        for period, val in ratios["net_debt_to_equity"].items():
            print(f"  {period}: {val:.2f}x")
    if ratios["share_price"] is not None:
        print(f"Share price: {ratios['share_price']:.2f} EUR")
        if ratios["pe_ratio"] is not None:
            print(f"P/E (2025 EPS): {ratios['pe_ratio']:.2f}x")
        elif ratios["pe_note"]:
            print(f"P/E (2025 EPS): {ratios['pe_note']}")
        if ratios["dividend_yield_pct"] is not None:
            print(f"Dividend yield (2025 DPS): {ratios['dividend_yield_pct']:.2f}%")

    print("\n=== Flags ===")
    if flags:
        for flag in flags:
            print(f"  {flag}")
    else:
        print("  None")


def _prompt_share_price() -> float | None:
    raw = input("Enter current share price in EUR (or press Enter to skip): ").strip()
    if not raw:
        return None
    price = _parse_number(raw)
    if price is None or price <= 0:
        raise ValueError(f"Invalid share price: {raw!r}")
    return price


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify extracted figures, retry failures once, and compute ratios."
    )
    parser.add_argument("company", help="Folder name under reports/")
    parser.add_argument(
        "--price", type=float, default=None, help="Current share price in EUR"
    )
    parser.add_argument(
        "--model",
        default=agent.DEFAULT_MODEL,
        help=f"Gemini model for single retry (default: {agent.DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--no-retry",
        action="store_true",
        help="Skip sending failed figures back to the agent.",
    )
    args = parser.parse_args()

    results = check_company(args.company)
    if not results:
        raise SystemExit(f"No saved figures found in cache/figures.db for {args.company!r}.")

    failed = [r for r in results if not r["ok"]]
    if failed and not args.no_retry:
        print(f"{len(failed)} figure(s) failed checks. Retrying once with {args.model}...")
        try:
            retry_failed_once(args.company, failed, model=args.model)
        except (genai_errors.APIError, RuntimeError) as exc:
            print(
                f"Retry stopped early ({exc}). Continuing with saved figures.",
                file=sys.stderr,
            )
        results = check_company(args.company)

    share_price = args.price if args.price is not None else _prompt_share_price()
    ratios = calculate_ratios(results, share_price=share_price)
    flags = detect_flags(results, ratios)
    _print_report(args.company, results, ratios, flags)


if __name__ == "__main__":
    main()
