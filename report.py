import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

from google import genai
from google.genai import errors, types

import agent
import checks
import tools

OUTPUT_DIR = tools.BASE_DIR / "output"
PERIODS = ["2024", "2025", "Q1-Q3 2025", "Q1-Q3 2026"]
METRIC_ORDER = [
    "revenue",
    "reported operating profit",
    "comparable operating profit",
    "net profit",
    "net debt",
    "total equity",
    "EPS",
    "dividend per share",
    "orders received",
]
RISK_QUERIES = [
    "near-term risks and uncertainties",
    "short-term risks and uncertainties",
    "near-term risks",
    "risk factors",
    "business risks",
    "principal risks",
    "key risks",
    "risks and opportunities",
    "significant risks and uncertainties",
    "risks and uncertainties",
]
DRIVER_QUERIES = [
    "mainly due to",
    "increased due to",
    "decreased due to",
    "negatively impacted",
    "positively impacted",
    "impacted by",
    "driven by",
]
_FINANCIAL_DRIVER_CUE_RE = re.compile(
    r"(?i)\b(?:revenue|sales|profit|margin|ebit|ebita|ebitda|volume|price|demand|cost|eur|cash flow)\b"
)
MAX_RISK_EXCERPTS = 6
MAX_DRIVER_EXCERPTS = 4
MAX_PER_FILE = 2
MAX_RISK_PER_FILE = 3
RISK_EXCERPT_CHARS = 2200
DRIVER_EXCERPT_CHARS = 1800

_DISCLAIMER_PATTERNS = (
    "forward-looking statement",
    "forward looking statement",
    "undertake any obligation to update",
    "no obligation to update",
    "safe harbor",
    "not historical facts",
    "actual results may differ materially",
    "actual results could differ materially",
)
_AUDITOR_BOILERPLATE_PATTERNS = (
    "independent auditor's report",
    "independent auditors' report",
    "in its consolidated financial statements, as well as a description of the most significant risks",
)

COMMENTARY_SYSTEM_PROMPT = """You write concise, factual equity research findings from PDF report excerpts.

Return ONLY valid JSON with this exact shape:
{
  "drivers": [
    {
      "statement": "One concise sentence explaining what drove the change between periods (do NOT repeat the metrics table).",
      "file": "exact_filename.pdf",
      "page": 12,
      "quote": "exact verbatim 5-18 word phrase from that page supporting the statement"
    }
  ],
  "risks": [
    {
      "risk": "One concise concrete business risk named in the report.",
      "file": "exact_filename.pdf",
      "page": 42,
      "quote": "exact verbatim 5-18 word phrase from that page naming the risk"
    }
  ]
}

Strict rules:
1. For "drivers": write 2-4 sentences explaining what drove changes between periods using ONLY the provided driver excerpts. Do NOT repeat the metrics table.
2. For "risks": list 3-5 specific business risks from BOTH reports' risk/uncertainty excerpts. For each risk, state clearly what could happen and what it would affect (e.g. margins, cash flow, demand, operations, financial position). EXCLUDE forward-looking statement disclaimers and legal boilerplate. If fewer than 3-5 specific risks are supported by the excerpts, return fewer.
3. Every item's "quote" MUST be copied verbatim from the cited file and page so code can verify it. Do NOT cite anything not present in the excerpts.
4. Do NOT invent numbers and do NOT give any buy, sell, hold, or price-target recommendation.
"""


def _norm_quote(text: str) -> str:
    text = (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2212", "-")
    )
    return " ".join(text.split()).lower()


def _is_disclaimer(text: str) -> bool:
    low = _norm_quote(text)
    return any(pat in low for pat in _DISCLAIMER_PATTERNS)


def _is_auditor_boilerplate(text: str) -> bool:
    low = _norm_quote(text)
    return any(pat in low for pat in _AUDITOR_BOILERPLATE_PATTERNS)


_GENERIC_COMPARABLE_LABELS = {"operating profit", "operating result", "ebit"}


def _display_metric_name(metric: str, own_labels: dict[str, str]) -> str:
    if metric.lower() == "comparable operating profit":
        own = (own_labels.get(metric.lower()) or "").strip()
        if not own or _norm_quote(own) in _GENERIC_COMPARABLE_LABELS:
            return "Comparable operating profit"
        return f"Comparable measure ({own})"
    return metric


def _format_value(value: float | None, unit: str | None, decimals: int = 1) -> str:
    if value is None:
        return "—"
    if unit == "EUR":
        return f"{value:.2f}"
    if abs(value - round(value)) < 1e-6:
        return f"{round(value):,}"
    return f"{value:,.{decimals}f}"


def _row_decimals(entries: dict[str, dict[str, Any]], unit: str | None) -> int:
    """Choose consistent decimal precision for fractional values in a row."""
    if unit == "EUR":
        return 2
    for entry in entries.values():
        val = entry["value"]
        if abs(val - round(val)) >= 1e-6 and abs(val * 10 - round(val * 10)) >= 1e-6:
            return 2
    return 1


def _build_metrics_table(verified_rows: list[dict[str, Any]]) -> tuple[str, dict[str, str]]:
    """Build a Markdown metrics table purely from verified DB rows."""
    by_metric: dict[str, dict[str, dict[str, Any]]] = {}
    own_labels: dict[str, str] = {}
    units: dict[str, str] = {}
    has_dagger = False

    for row in verified_rows:
        norm_val, norm_unit, err = checks.normalize_unit_and_value(
            row["metric"], row.get("value"), row.get("unit")
        )
        if err or norm_val is None:
            continue
        m_key = row["metric"].strip().lower()
        col_unchecked = row.get("check_status") == "verified, column not checked"
        by_metric.setdefault(m_key, {})[row["period"].strip()] = {
            "value": norm_val,
            "unit": norm_unit,
            "file": row.get("file"),
            "page": row.get("page"),
            "col_unchecked": col_unchecked,
        }
        if norm_unit:
            units[m_key] = norm_unit
        if row.get("label"):
            own_labels[m_key] = row["label"].strip()

    ordered_keys = [m.lower() for m in METRIC_ORDER if m.lower() in by_metric]
    extra_keys = sorted(k for k in by_metric if k not in ordered_keys)
    all_keys = ordered_keys + extra_keys

    lines = [
        "| Metric | Unit | 2024 | 2025 | Q1-Q3 2025 | Q1-Q3 2026 | Sources |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for m_key in all_keys:
        # Preserve canonical display casing.
        display_base = next((m for m in METRIC_ORDER if m.lower() == m_key), m_key)
        display_name = _display_metric_name(display_base, own_labels)
        unit = units.get(m_key, "—")
        row_dec = _row_decimals(by_metric[m_key], units.get(m_key))
        cells = []
        sources: list[str] = []
        for period in PERIODS:
            entry = by_metric[m_key].get(period)
            if entry:
                formatted = _format_value(entry["value"], entry["unit"], decimals=row_dec)
                if entry["col_unchecked"]:
                    formatted += "†"
                    has_dagger = True
                cells.append(formatted)
                if entry.get("file") and entry.get("page"):
                    ref = f"{entry['file']} p.{entry['page']}"
                    if ref not in sources:
                        sources.append(ref)
            else:
                cells.append("—")
        lines.append(
            f"| {display_name} | {unit} | "
            + " | ".join(cells)
            + f" | {', '.join(sources) or '—'} |"
        )

    if len(lines) == 2:
        lines.append("| (no verified figures) | — | — | — | — | — | — |")

    if has_dagger:
        lines.append("")
        lines.append(
            "_† Row label and number were verified on the cited page, but column "
            "alignment could not be checked confidently. Any ratio using a † value "
            "is marked **(unconfirmed)**._"
        )

    return "\n".join(lines), own_labels


def _build_ratios_section(ratios: dict[str, Any]) -> str:
    unconfirmed = ratios.get("unconfirmed") or set()

    def _tag(key: str) -> str:
        return " **(unconfirmed)**" if key in unconfirmed else ""

    lines: list[str] = []
    if ratios["operating_margin_pct"]:
        lines.append("### Operating margin (%)")
        for period, val in ratios["operating_margin_pct"].items():
            lines.append(f"- {period}: {val:.2f}%{_tag(f'operating_margin_pct:{period}')}")
    if ratios["revenue_growth_pct"]:
        lines.append("### Revenue growth (%)")
        for label, val in ratios["revenue_growth_pct"].items():
            lines.append(f"- {label}: {val:+.2f}%{_tag(f'revenue_growth_pct:{label}')}")
    if ratios["net_debt_to_equity"]:
        lines.append("### Net debt / equity")
        for period, val in ratios["net_debt_to_equity"].items():
            lines.append(f"- {period}: {val:.2f}x{_tag(f'net_debt_to_equity:{period}')}")

    lines.append("### Valuation & per-share")
    if ratios["ltm_eps"] is not None:
        lines.append(
            f"- LTM EPS (FY 2025 + Q1-Q3 2026 - Q1-Q3 2025): "
            f"**{ratios['ltm_eps']:.2f} EUR**{_tag('ltm_eps')}"
        )
    if ratios["share_price"] is not None:
        lines.append(f"- Share price (user input): {ratios['share_price']:.2f} EUR")
        if ratios["pe_ltm_ratio"] is not None:
            lines.append(
                f"- **P/E (LTM EPS: FY 2025 + Q1-Q3 2026 - Q1-Q3 2025)**: "
                f"{ratios['pe_ltm_ratio']:.2f}x{_tag('pe_ltm_ratio')}"
            )
        elif ratios["pe_ltm_note"]:
            lines.append(
                f"- **P/E (LTM EPS: FY 2025 + Q1-Q3 2026 - Q1-Q3 2025)**: "
                f"{ratios['pe_ltm_note']}"
            )
        if ratios["pe_ratio"] is not None:
            lines.append(
                f"- **P/E (FY 2025 EPS)**: {ratios['pe_ratio']:.2f}x{_tag('pe_ratio')}"
            )
        elif ratios["pe_note"]:
            lines.append(f"- **P/E (FY 2025 EPS)**: {ratios['pe_note']}")
        if ratios["dividend_yield_pct"] is not None:
            lines.append(
                f"- Dividend yield (FY 2025 DPS): "
                f"{ratios['dividend_yield_pct']:.2f}%{_tag('dividend_yield_pct')}"
            )
    else:
        lines.append("- Share price not provided (P/E and dividend yield skipped).")

    return "\n".join(lines)


def _find_excerpts(
    company: str,
    queries: list[str],
    max_excerpts: int,
    excerpt_chars: int,
    skip_disclaimers: bool = False,
    require_financial_cue: bool = False,
    max_per_file: int = MAX_PER_FILE,
) -> list[dict[str, Any]]:
    """Locate relevant report excerpts from cached PDF text without calling the model."""
    seen: set[tuple[str, int]] = set()
    per_file: dict[str, int] = {}
    excerpts: list[dict[str, Any]] = []

    for query in queries:
        try:
            hits = tools.search_pages(company, query)
        except FileNotFoundError:
            return []
        for hit in hits:
            fname = hit["file"]
            key = (fname, hit["page"])
            if key in seen or per_file.get(fname, 0) >= max_per_file:
                continue
            try:
                text = tools.get_page_text(company, fname, hit["page"])
            except (FileNotFoundError, ValueError):
                continue
            normalized = " ".join(text.split())
            idx = normalized.lower().find(query.lower())
            start = max(0, idx - 80) if idx != -1 else 0
            snippet = normalized[start : start + excerpt_chars]
            if skip_disclaimers and (
                _is_disclaimer(snippet[:400]) or _is_auditor_boilerplate(normalized[:1200])
            ):
                continue
            if require_financial_cue and not _FINANCIAL_DRIVER_CUE_RE.search(snippet[:400]):
                continue
            seen.add(key)
            per_file[fname] = per_file.get(fname, 0) + 1
            excerpts.append(
                {
                    "file": fname,
                    "page": hit["page"],
                    "text": snippet,
                }
            )
            if len(excerpts) >= max_excerpts:
                return excerpts

    return excerpts


def _find_risk_excerpts(company: str) -> list[dict[str, Any]]:
    return _find_excerpts(
        company,
        RISK_QUERIES,
        MAX_RISK_EXCERPTS,
        RISK_EXCERPT_CHARS,
        skip_disclaimers=True,
        max_per_file=MAX_RISK_PER_FILE,
    )


def _find_driver_excerpts(company: str) -> list[dict[str, Any]]:
    return _find_excerpts(
        company,
        DRIVER_QUERIES,
        MAX_DRIVER_EXCERPTS,
        DRIVER_EXCERPT_CHARS,
        skip_disclaimers=True,
        require_financial_cue=True,
    )


def _quote_exists_on_page(company: str, file_name: str | None, page: Any, quote: str) -> bool:
    if not file_name or not page or not quote.strip():
        return False
    try:
        page_text = tools.get_page_text(company, file_name, int(page))
    except (FileNotFoundError, ValueError, TypeError):
        return False
    return _norm_quote(quote) in _norm_quote(page_text)


def _parse_json_response(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    data = json.loads(cleaned)
    return data if isinstance(data, dict) else {}


def _verify_and_format_findings(
    company: str, data: dict[str, Any]
) -> tuple[str, str, int]:
    """Keep only driver/risk statements whose quotes appear on the cited page."""
    dropped = 0
    verified_drivers: list[str] = []
    for item in data.get("drivers") or []:
        if not isinstance(item, dict):
            continue
        stmt = str(item.get("statement") or "").strip()
        file_name = item.get("file")
        page = item.get("page")
        quote = str(item.get("quote") or "").strip()
        if stmt and _quote_exists_on_page(company, file_name, page, quote):
            verified_drivers.append(f"- {stmt} (`{file_name}, p. {page}`)")
        else:
            dropped += 1

    verified_risks: list[str] = []
    for item in data.get("risks") or []:
        if not isinstance(item, dict):
            continue
        risk = str(item.get("risk") or "").strip()
        file_name = item.get("file")
        page = item.get("page")
        quote = str(item.get("quote") or "").strip()
        if _is_disclaimer(risk) or _is_disclaimer(quote):
            dropped += 1
            continue
        if risk and _quote_exists_on_page(company, file_name, page, quote):
            verified_risks.append(f"- {risk} (`{file_name}, p. {page}`)")
        else:
            dropped += 1

    summary_lines = ["## Summary", ""]
    if verified_drivers:
        summary_lines.extend(verified_drivers)
    else:
        summary_lines.append("No verified period-driver statements extracted.")

    risks_lines = ["## Key Risks Named in Reports", ""]
    if verified_risks:
        risks_lines.extend(verified_risks)
    else:
        risks_lines.append("No verified concrete business risks extracted.")

    return "\n".join(summary_lines), "\n".join(risks_lines), dropped


def _build_unverified_section(all_rows: list[dict[str, Any]]) -> str:
    failed = [r for r in all_rows if r.get("check_status") == "failed"]
    missing = [r for r in all_rows if r.get("check_status") == "missing"]
    unchecked = [
        r for r in all_rows if r.get("check_status") is None
    ]
    no_col = [
        r for r in all_rows if r.get("check_status") == "verified, column not checked"
    ]

    lines: list[str] = []
    if failed:
        lines.append("### Failed verification (excluded from table and ratios)")
        for r in failed:
            reason = r.get("check_reason") or "failed verification"
            lines.append(f"- **{r['metric']}** ({r['period']}): {reason}")
    if missing:
        lines.append("### Missing / not reported")
        for r in missing:
            lines.append(f"- **{r['metric']}** ({r['period']})")
    if unchecked:
        lines.append("### Not yet checked")
        for r in unchecked:
            lines.append(f"- **{r['metric']}** ({r['period']})")
    if no_col:
        lines.append(
            f"\n_Note: {len(no_col)} verified row(s) had label and number verified "
            "on the cited page, with column alignment not checked._"
        )
    if not lines:
        return "All saved rows passed verification."
    return "\n".join(lines)


def _generate_commentary(
    company: str,
    flags: list[str],
    driver_excerpts: list[dict[str, Any]],
    risk_excerpts: list[dict[str, Any]],
    model: str,
    client: genai.Client | None = None,
) -> str:
    if not driver_excerpts and not risk_excerpts:
        return (
            "## Summary\n\nNo driver excerpts found in the reports.\n\n"
            "## Key Risks Named in Reports\n\nNo risk-section excerpts found."
        )

    if client is None:
        if not os.environ.get("GEMINI_API_KEY"):
            raise RuntimeError("GEMINI_API_KEY environment variable is not set.")
        client = genai.Client(
            http_options=types.HttpOptions(timeout=agent.REQUEST_TIMEOUT_MS)
        )

    driver_block = "\n\n".join(
        f"[{ex['file']}, p. {ex['page']}]\n{ex['text']}" for ex in driver_excerpts
    ) or "(No driver excerpts found.)"
    risk_block = "\n\n".join(
        f"[{ex['file']}, p. {ex['page']}]\n{ex['text']}" for ex in risk_excerpts
    ) or "(No risk-section excerpts found.)"
    flags_block = "\n".join(f"- {f}" for f in flags) or "- None"

    prompt = (
        f"Company: {company}\n\n"
        f"FLAGS:\n{flags_block}\n\n"
        f"PERIOD-CHANGE DRIVER EXCERPTS:\n{driver_block}\n\n"
        f"RISK SECTION EXCERPTS:\n{risk_block}\n\n"
        "Return JSON with 'drivers' and 'risks'. Do NOT repeat the metrics table, "
        "exclude forward-looking statement disclaimers, cite exact verbatim quotes "
        "from the provided pages, and do NOT include any buy or sell recommendation."
    )
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]
    config = types.GenerateContentConfig(
        system_instruction=COMMENTARY_SYSTEM_PROMPT,
        temperature=0.0,
        response_mime_type="application/json",
    )
    pacer = agent._RatePacer(model)
    response = agent._generate_with_retry(client, model, contents, config, pacer)
    usage = agent._extract_token_usage(response)
    print(
        f"Report commentary tokens: {usage['total']:,} total "
        f"(prompt: {usage['prompt']:,}, output: {usage['output']:,}, "
        f"thoughts: {usage['thoughts']:,})."
    )
    try:
        parsed = _parse_json_response(response.text or "{}")
    except json.JSONDecodeError:
        return _fallback_commentary(driver_excerpts, risk_excerpts)

    summary_md, risks_md, dropped = _verify_and_format_findings(company, parsed)
    if dropped:
        print(
            f"Omitted {dropped} unverified or disclaimer statement(s) from report.",
            file=sys.stderr,
        )
    return f"{summary_md}\n\n{risks_md}"


def _fallback_commentary(
    driver_excerpts: list[dict[str, Any]],
    risk_excerpts: list[dict[str, Any]],
) -> str:
    lines = ["## Summary", ""]
    if driver_excerpts:
        for ex in driver_excerpts:
            lines.append(f"- `{ex['file']}, p. {ex['page']}`: {ex['text'][:240]}...")
    else:
        lines.append("No driver excerpts found.")

    lines.extend(["", "## Key Risks Named in Reports", ""])
    if risk_excerpts:
        for ex in risk_excerpts:
            lines.append(f"- `{ex['file']}, p. {ex['page']}`: {ex['text'][:240]}...")
    else:
        lines.append("No risk-section excerpts found.")
    return "\n".join(lines)


def write_report(
    company: str,
    share_price: float | None = None,
    model: str = agent.DEFAULT_MODEL,
    client: genai.Client | None = None,
    use_llm: bool = True,
) -> Path:
    """Write output/<company>.md using verified database rows only."""
    all_rows = checks.load_figures(company)
    if not all_rows:
        raise SystemExit(f"No figures found in cache/figures.db for {company!r}.")

    verified_rows = checks.load_verified_figures(company)
    # Attach normalized values using check_figure only for verified rows.
    check_items = [checks.check_figure(r) for r in verified_rows]
    for item, row in zip(check_items, verified_rows):
        item["check_status"] = row["check_status"]

    ratios = checks.calculate_ratios(check_items, share_price=share_price)
    flags = checks.detect_flags(check_items, ratios)

    metrics_md, _ = _build_metrics_table(verified_rows)
    ratios_md = _build_ratios_section(ratios)
    flags_md = "\n".join(f"- {f}" for f in flags) if flags else "- None"
    unverified_md = _build_unverified_section(all_rows)
    driver_excerpts = _find_driver_excerpts(company)
    risk_excerpts = _find_risk_excerpts(company)

    if use_llm:
        try:
            commentary_md = _generate_commentary(
                company, flags, driver_excerpts, risk_excerpts, model=model, client=client
            )
        except (errors.APIError, RuntimeError) as exc:
            print(
                f"Commentary generation skipped ({exc}). Writing report with excerpts only.",
                file=sys.stderr,
            )
            commentary_md = _fallback_commentary(driver_excerpts, risk_excerpts)
    else:
        commentary_md = _fallback_commentary(driver_excerpts, risk_excerpts)

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    parts = [
        f"# {company.upper()} — Company Research Report",
        "",
        f"_Generated {generated_at}. All numbers and ratios are computed in Python from verified database rows only. No buy or sell recommendation is provided._",
        "",
        "## Key Metrics (Verified Only)",
        "",
        metrics_md,
        "",
        "## Ratios",
        "",
        ratios_md,
        "",
        "## Flags",
        "",
        flags_md,
        "",
        commentary_md,
        "",
        "## What Could Not Be Verified",
        "",
        unverified_md,
        "",
    ]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"{company}.md"
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write output/<company>.md from verified figures and report excerpts."
    )
    parser.add_argument("company", help="Folder name under reports/")
    parser.add_argument(
        "--price", type=float, default=None, help="Current share price in EUR"
    )
    parser.add_argument(
        "--model",
        default=agent.DEFAULT_MODEL,
        help=f"Gemini model for commentary (default: {agent.DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip model commentary and write verified data + risk page references only.",
    )
    args = parser.parse_args()

    share_price = args.price if args.price is not None else checks._prompt_share_price()
    out_path = write_report(
        args.company,
        share_price=share_price,
        model=args.model,
        use_llm=not args.no_llm,
    )
    print(f"Wrote report: {out_path}")


if __name__ == "__main__":
    main()
