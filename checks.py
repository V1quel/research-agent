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
_Q1_Q3_RE = re.compile(r"^q1[-–]q3\s+(20\d{2})$", re.IGNORECASE)
_DISALLOWED_NET_DEBT_TERMS = (
    "financial net debt",
    "adjusted net debt",
    "comparable net debt",
)
_DISALLOWED_EQUITY_TERMS = (
    "attributable to owners",
    "attributable to equity holders",
    "owners of parent",
    "owners of the parent",
)
_HEADER_DATE_TOKEN_RE = re.compile(
    r"(?i)(?:30\s*sep(?:t(?:ember)?)?\.?|sep(?:t(?:ember)?)?\.?\s*30\.?|30\.0?9\.?|30/0?9|"
    r"31\s*dec(?:ember)?\.?|dec(?:ember)?\.?\s*31\.?|31\.12\.?|31/12|"
    r"30\s*jun(?:e)?\.?|jun(?:e)?\.?\s*30\.?|30\.0?6\.?|30/0?6|"
    r"31\s*mar(?:ch)?\.?|mar(?:ch)?\.?\s*31\.?|31\.0?3\.?|31/0?3)"
)
_YEAR_TOKEN_RE = re.compile(r"\b(20\d{2})\b")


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


_COL_HEADER_TOKEN_RE = re.compile(
    r"(?i)"
    r"(?:10[-–]12/(?:20)?\d{2})"
    r"|(?:7[-–]9/(?:20)?\d{2})"
    r"|(?:4[-–]6/(?:20)?\d{2})"
    r"|(?:1[-–]3/(?:20)?\d{2})"
    r"|(?:1[-–]9/(?:20)?\d{2})"
    r"|(?:1[-–]12/(?:20)?\d{2})"
    r"|(?:q[1-4][-–]q[1-4]\s*20\d{2})"
    r"|(?:q[1-4]\s*20\d{2})"
    r"|(?:9m\s*20\d{2})"
    r"|(?:fy\s*20\d{2})"
    r"|(?:30\s*sep(?:t(?:ember)?)?\.?\s*20\d{2})"
    r"|(?:sep(?:t(?:ember)?)?\.?\s*30,?\s*20\d{2})"
    r"|(?:31\s*dec(?:ember)?\.?\s*20\d{2})"
    r"|(?:dec(?:ember)?\.?\s*31,?\s*20\d{2})"
    r"|(?:30[./]0?9[./]20\d{2})"
    r"|(?:31[./]12[./]20\d{2})"
    r"|(?:change\s*%?)"
    r"|(?:\b20\d{2}\b)"
)


def _expand_year(yr: str) -> str:
    return f"20{yr}" if len(yr) == 2 else yr


def _canonical_col_token(token: str) -> str | None:
    """Normalize a column header token into a canonical period tag."""
    t = " ".join(token.replace("\u2013", "-").lower().split())
    if t.startswith("change"):
        return "change"
    m = re.fullmatch(r"1-9/(\d{2,4})", t)
    if m:
        return f"q1-q3 {_expand_year(m.group(1))}"
    m = re.fullmatch(r"q1-q3\s*(\d{4})", t) or re.fullmatch(r"9m\s*(\d{4})", t)
    if m:
        return f"q1-q3 {m.group(1)}"
    m = re.fullmatch(r"1-12/(\d{2,4})", t)
    if m:
        return f"fy {_expand_year(m.group(1))}"
    m = re.fullmatch(r"fy\s*(\d{4})", t)
    if m:
        return f"fy {m.group(1)}"
    m = re.search(r"(?:30\s*sep\w*\.?\s*|sep\w*\.?\s*30,?\s*|30[./]0?9[./])(\d{4})", t)
    if m:
        return f"sep30 {m.group(1)}"
    m = re.search(r"(?:31\s*dec\w*\.?\s*|dec\w*\.?\s*31,?\s*|31[./]12[./])(\d{4})", t)
    if m:
        return f"dec31 {m.group(1)}"
    m = re.fullmatch(r"(\d{4})", t)
    if m:
        return f"fy {m.group(1)}"
    # Other period columns (e.g. 7-9/26, 10-12/25, Q3 2026) keep positions aligned.
    if re.search(r"\d", t):
        return f"other:{t}"
    return None


def _col_matches_period(canonical: str, period: str, metric: str) -> bool:
    p = " ".join(period.replace("\u2013", "-").lower().split())
    is_bs = metric.strip().lower() in {"net debt", "total equity"}
    m_q = _Q1_Q3_RE.match(p)
    if m_q:
        yr = m_q.group(1)
        if canonical in {f"q1-q3 {yr}", f"sep30 {yr}"}:
            return True
        return False
    m_y = re.fullmatch(r"(20\d{2})", p)
    if m_y:
        yr = m_y.group(1)
        if canonical == f"fy {yr}":
            return True
        if is_bs and canonical == f"dec31 {yr}":
            return True
        return False
    return False


_FOOTNOTE_RE = re.compile(r"(?<!\()\b\d+\)|\[\d+\]|\*+")
_LEADING_NOTES_RE = re.compile(r"^[\s,;:]*\d+(?:\s*,\s*\d+)*\s+")


def _strip_footnote_marks(text: str) -> str:
    """Remove trailing footnote marks such as 1), 2), [1], *, ** without touching (95)."""
    return _FOOTNOTE_RE.sub("", text)


def _extract_row_numbers(tail: str, has_note_col: bool = False) -> list[str]:
    """Extract numeric column tokens after stripping footnote marks and optional Note refs."""
    cleaned = _strip_footnote_marks(tail.replace("\u2212", "-").replace("\u2013", "-"))
    if has_note_col:
        # Remove leading Note reference list (e.g. "1, 2, 3 " or "4 ") when header has a Note column.
        cleaned = _LEADING_NOTES_RE.sub("", cleaned.lstrip(), count=1)
    return _NUMBER_RE.findall(cleaned)


def _extract_header_columns(lines: list[str], row_idx: int) -> tuple[list[str], bool] | None:
    """Find the nearest multi-column header above row_idx.

    Returns (canonical_period_tags, has_note_col), or None if no clear header is found.
    """
    start = max(0, row_idx - 15)
    for idx in range(row_idx - 1, start - 1, -1):
        line = lines[idx]
        has_note = bool(re.search(r"\bnotes?\b", line, re.IGNORECASE))
        # 1. Check split two-line header (date on idx, year on idx + 1)
        if idx + 1 <= row_idx:
            date_tokens = _HEADER_DATE_TOKEN_RE.findall(line)
            year_tokens = _YEAR_TOKEN_RE.findall(lines[idx + 1])
            if len(date_tokens) >= 2 and len(date_tokens) == len(year_tokens):
                cols = [
                    _canonical_col_token(f"{d_tok} {y_tok}") or f"other:{d_tok} {y_tok}"
                    for d_tok, y_tok in zip(date_tokens, year_tokens)
                ]
                return cols, has_note

        # 2. Check single-line header with at least 2 period columns
        raw_tokens = _COL_HEADER_TOKEN_RE.findall(line)
        canonical = [c for t in raw_tokens if (c := _canonical_col_token(t)) is not None]
        period_like = [c for c in canonical if c != "change"]
        if len(period_like) >= 2:
            # Side-by-side tables repeat the same column headers twice on one line.
            if len(canonical) % 2 == 0:
                half = len(canonical) // 2
                if canonical[:half] == canonical[half:]:
                    return canonical[:half], has_note
            return canonical, has_note
    return None


_NEXT_ROW_SEGMENT_RE = re.compile(r"(?:\d[\d.,]*%?|\d\*+)\s+[a-z]")


def _is_sentence_quote(norm_label: str) -> bool:
    """Return True when quote is clearly a prose sentence rather than a short row label."""
    return len(norm_label.split()) >= 6


def _extract_row_tail(norm_label: str, norm_line: str) -> str | None:
    """Return the text after norm_label if it starts a line or a side-by-side row segment.

    A side-by-side row segment begins immediately after a numeric column from a
    left-hand table (e.g. '... 11.5 Net debt 14.3 40.6'). A word before the label
    (such as 'Diluted earnings per share') will NOT match 'Earnings per share'.
    """
    pattern = re.compile(
        rf"(?:^|(?:\d[\d.,]*%?|\d\*+)\s+){re.escape(norm_label)}(?![a-z0-9])"
    )
    match = pattern.search(norm_line)
    if not match:
        return None
    tail = norm_line[match.end() :].strip()
    # Stop at the start of another side-by-side table row on the same line.
    next_seg = _NEXT_ROW_SEGMENT_RE.search(tail)
    if next_seg:
        cut = next_seg.end() - 1
        tail = tail[:cut].strip()
    return tail


def _line_has_label_and_number(
    label: str,
    value: str,
    page_text: str,
    period: str = "",
    metric: str = "",
) -> tuple[bool, bool, bool, str | None]:
    """Verify row label starts a line/table-segment (up to 2 wrapped lines) and value matches.

    Returns (label_found, number_ok, column_checked, column_error).
    Only applies the column check when header and row column counts match exactly.
    """
    norm_label = _norm_text(label)
    if not norm_label:
        return False, False, False, None

    target = _parse_number(value)
    lines = page_text.splitlines()
    is_sentence = _is_sentence_quote(norm_label)
    label_found = False
    col_error: str | None = None

    for idx, line in enumerate(lines):
        norm_line = _norm_text(line)
        tail: str | None = None
        row_idx = idx
        matched_as_sentence = False

        tail = _extract_row_tail(norm_label, norm_line)
        if tail is None and idx + 1 < len(lines) and len(norm_label) > len(norm_line):
            next_norm = _norm_text(lines[idx + 1])
            combined = f"{norm_line} {next_norm}".strip()
            tail = _extract_row_tail(norm_label, combined)
            if tail is not None:
                row_idx = idx + 1

        # Prose sentences (e.g. dividend proposal) may start mid-line.
        if tail is None and is_sentence and norm_label in norm_line:
            label_found = True
            matched_as_sentence = True
            if _number_appears_on_page(value, _strip_footnote_marks(norm_line)):
                return True, True, False, None
            continue

        if tail is None:
            continue

        label_found = True

        # Must at least appear on this matched row.
        if not _number_appears_on_page(value, _strip_footnote_marks(tail)):
            continue

        # Only check column alignment when header & row have the exact same column count.
        if not matched_as_sentence and target is not None and period:
            header_info = _extract_header_columns(lines, row_idx)
            if header_info is not None:
                header_cols, has_note_col = header_info
                matching_indices = [
                    i
                    for i, col in enumerate(header_cols)
                    if _col_matches_period(col, period, metric)
                ]
                row_nums = _extract_row_numbers(tail, has_note_col=has_note_col)
                if len(matching_indices) == 1 and len(row_nums) == len(header_cols):
                    col_idx = matching_indices[0]
                    col_token = row_nums[col_idx]
                    col_val = _parse_number(col_token)
                    is_paren = col_token.strip().startswith("(") and col_token.strip().endswith(")")
                    matched_col = col_val is not None and (
                        abs(col_val - target) < 1e-6
                        or (is_paren and abs(-col_val - target) < 1e-6)
                    )
                    if not matched_col:
                        col_error = (
                            f"number {value!r} is not in the {period} column "
                            f"(found {col_token!r} in that column)"
                        )
                        continue
                    return True, True, True, None

        return True, True, False, None

    return label_found, False, False, col_error


def _is_sept30_token(token: str) -> bool:
    t = token.lower()
    return "sep" in t or "30.9" in t or "30.09" in t or "30/9" in t or "30/09" in t


def _has_sept30_date(page_text: str, year: str) -> bool:
    """Return True if page_text has a 30 September date for year."""
    inline_patterns = (
        rf"(?i)\b30\s*sep(?:t(?:ember)?)?\.?\s*{year}\b",
        rf"(?i)\bsep(?:t(?:ember)?)?\.?\s*30,?\s*{year}\b",
        rf"\b30[./]0?9[./]{year}\b",
        rf"\b1[-\u2013]9/{year}\b",
    )
    if any(re.search(pat, page_text) for pat in inline_patterns):
        return True

    # Handle split multi-line headers like:
    #   30 Sep  30 Sep  31 Dec
    #     2026    2025    2025
    lines = page_text.splitlines()
    for idx in range(len(lines) - 1):
        date_tokens = _HEADER_DATE_TOKEN_RE.findall(lines[idx])
        year_tokens = _YEAR_TOKEN_RE.findall(lines[idx + 1])
        if date_tokens and len(date_tokens) == len(year_tokens):
            for date_tok, yr_tok in zip(date_tokens, year_tokens):
                if yr_tok == year and _is_sept30_token(date_tok):
                    return True
    return False


def _normalize_line_label(row: dict[str, Any]) -> str:
    raw = (row.get("label") or row.get("quote") or "").strip()
    s = _norm_text(raw)
    s = re.sub(r"[*,;:]+", " ", s)
    s = re.sub(r"\b(?:eur\s+millions?|meur|eur)\b", "", s)
    return " ".join(s.split())


def _check_balance_sheet_rules(
    metric: str, period: str, label: str, quote: str, page_text: str | None, file_name: str | None, page_num: Any
) -> list[str]:
    errs: list[str] = []
    metric_lower = metric.strip().lower()
    combined = f"{_norm_text(label)} {_norm_text(quote)}"

    if metric_lower == "net debt":
        for term in _DISALLOWED_NET_DEBT_TERMS:
            if term in combined:
                errs.append(
                    f"use plain 'Net debt' or 'interest-bearing net debt', not {term!r}"
                )
                break

    if metric_lower == "total equity":
        for term in _DISALLOWED_EQUITY_TERMS:
            if term in combined:
                errs.append(
                    "must use 'Total equity' including non-controlling interests, "
                    "not equity attributable to owners"
                )
                break

    if metric_lower in {"net debt", "total equity"} and page_text is not None:
        m = _Q1_Q3_RE.match(period.strip())
        if m:
            year = m.group(1)
            if not _has_sept30_date(page_text, year):
                errs.append(
                    f"Q1-Q3 balance sheet figure must be as of 30 September {year}, "
                    f"but no 30 Sep {year} date header was found on {file_name} page {page_num}"
                )
    return errs


def load_figures(company: str) -> list[dict[str, Any]]:
    """Load saved figures for a company from cache/figures.db."""
    db_path = tools.CACHE_DIR / "figures.db"
    if not db_path.is_file():
        return []
    conn = agent._init_db()
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT company, metric, value, unit, period, file, page, quote, label,
                   status, check_status, check_reason
            FROM figures
            WHERE company = ?
            ORDER BY metric, period
            """,
            (company,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


VERIFIED_STATUSES = {"verified", "verified, column not checked"}


def load_verified_figures(company: str) -> list[dict[str, Any]]:
    """Load only verified figures for a company from cache/figures.db."""
    db_path = tools.CACHE_DIR / "figures.db"
    if not db_path.is_file():
        return []
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT company, metric, value, unit, period, file, page, quote, label,
                   status, check_status, check_reason
            FROM figures
            WHERE company = ? AND check_status IN ('verified', 'verified, column not checked')
            ORDER BY metric, period
            """,
            (company,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def save_check_results(results: list[dict[str, Any]]) -> None:
    """Persist check status and reason to SQLite."""
    if not results:
        return
    conn = agent._init_db()
    try:
        with conn:
            for item in results:
                status = item.get("check_status")
                if not status:
                    if item["missing"]:
                        status = "missing"
                    elif item["ok"]:
                        status = (
                            "verified"
                            if item.get("column_checked", True)
                            else "verified, column not checked"
                        )
                    else:
                        status = "failed"
                reason = None if status != "failed" else "; ".join(item["errors"])
                conn.execute(
                    """
                    UPDATE figures
                    SET check_status = ?, check_reason = ?
                    WHERE company = ? AND metric = ? AND period = ?
                    """,
                    (status, reason, item["company"], item["metric"], item["period"]),
                )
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
    page_text: str | None = None
    column_checked = False
    if not file_name or not page_num:
        errors.append("missing cited file or page")
    else:
        try:
            page_text = tools.get_page_text(row["company"], file_name, int(page_num))
        except (FileNotFoundError, ValueError) as exc:
            errors.append(f"cannot read cited page: {exc}")
        else:
            if not quote.strip():
                errors.append("quote (row label) is empty")
            else:
                label_found, number_on_line, column_checked, col_err = _line_has_label_and_number(
                    quote, row.get("value") or "", page_text, period=period, metric=metric
                )
                if not label_found:
                    errors.append(
                        f"row label {quote!r} not found at start of any line on "
                        f"{file_name} page {page_num}"
                    )
                elif col_err:
                    errors.append(f"{col_err} on {file_name} page {page_num}")
                elif not number_on_line:
                    errors.append(
                        f"number {row.get('value')!r} not found on the same line as "
                        f"{quote!r} on {file_name} page {page_num}"
                    )

            year_match = re.search(r"\b(20\d{2})\b", period)
            if year_match and year_match.group(1) not in page_text:
                errors.append(
                    f"period year {year_match.group(1)} not stated on {file_name} page {page_num}"
                )

    errors.extend(
        _check_balance_sheet_rules(
            metric, period, row.get("label") or "", quote, page_text, file_name, page_num
        )
    )

    return {
        "company": row["company"],
        "metric": metric,
        "period": period,
        "ok": not errors,
        "missing": False,
        "column_checked": column_checked,
        "errors": errors,
        "norm_value": norm_value,
        "norm_unit": norm_unit,
        "raw": row,
    }


def _check_net_debt_consistency(results: list[dict[str, Any]]) -> None:
    """Fail found net debt rows if they mix different line definitions across periods."""
    net_debt_items = [
        item
        for item in results
        if not item["missing"] and item["metric"].strip().lower() == "net debt"
    ]
    labels = sorted({_normalize_line_label(item["raw"]) for item in net_debt_items if _normalize_line_label(item["raw"])})
    if len(labels) > 1:
        msg = (
            "inconsistent net debt definition across periods: "
            + ", ".join(repr(lbl) for lbl in labels)
        )
        for item in net_debt_items:
            item["errors"].append(msg)
            item["ok"] = False


def check_company(company: str) -> list[dict[str, Any]]:
    results = [check_figure(row) for row in load_figures(company)]
    _check_net_debt_consistency(results)
    for item in results:
        if item["missing"]:
            item["check_status"] = "missing"
            item["check_reason"] = None
        elif item["ok"]:
            item["check_status"] = (
                "verified"
                if item.get("column_checked")
                else "verified, column not checked"
            )
            item["check_reason"] = None
        else:
            item["check_status"] = "failed"
            item["check_reason"] = "; ".join(item["errors"])
    return results


def retry_failed_once(
    company: str,
    failed: list[dict[str, Any]],
    model: str = agent.DEFAULT_MODEL,
    client: Any = None,
) -> str:
    """Send failed and missing figures back to the agent once to re-verify and re-save."""
    if not failed:
        return ""
    lines = [
        f"Company: {company}",
        f"Available PDF reports in reports/{company}/: {', '.join(tools.list_reports(company))}",
        "",
        "These previously saved figures failed automated verification or were marked missing. "
        "Re-read the report pages, fix each one, and call save_figure with ONLY the "
        "row label as quote, the exact printed number, valid unit, and the exact page "
        "where that number actually appears (never calculate or recall from memory). "
        "For a missing comparable operating profit, search for the company's own "
        "alternative performance measure (e.g. comparable EBITDA, EBITA, adjusted EBITA, "
        "comparable EBIT, adjusted operating profit). Keep value=None if a figure truly "
        "is not in the reports:",
    ]
    for item in failed:
        raw = item.get("raw") or {}
        if item.get("missing"):
            extra = (
                " Search alternative performance measures (e.g. comparable EBITDA, EBITA, "
                "adjusted EBITA, comparable EBIT)."
                if item["metric"].strip().lower() == "comparable operating profit"
                else " Try alternative line-item names."
            )
            lines.append(
                f"- {item['metric']} ({item['period']}): -> MISSING.{extra} "
                "Keep value=None if not reported."
            )
        else:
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
        status = item.get("check_status")
        is_verified = (
            (status in VERIFIED_STATUSES)
            if status is not None
            else (not item["missing"] and item["ok"])
        )
        if is_verified and item["norm_value"] is not None:
            key = (item["metric"].strip().lower(), item["period"].strip())
            index[key] = item["norm_value"]
    return index


def _index_unconfirmed(results: list[dict[str, Any]]) -> set[tuple[str, str]]:
    """Return (metric_lower, period) keys verified without a column check."""
    unconfirmed: set[tuple[str, str]] = set()
    for item in results:
        if item.get("check_status") == "verified, column not checked":
            unconfirmed.add((item["metric"].strip().lower(), item["period"].strip()))
    return unconfirmed


def calculate_ratios(
    results: list[dict[str, Any]], share_price: float | None = None
) -> dict[str, Any]:
    """Calculate financial ratios in plain Python from verified normalized figures."""
    vals = _index_normalized(results)
    no_col = _index_unconfirmed(results)
    unconfirmed: set[str] = set()

    op_margins: dict[str, float] = {}
    debt_to_equity: dict[str, float] = {}
    for period in ALL_PERIODS:
        rev = vals.get(("revenue", period))
        op = vals.get(("reported operating profit", period))
        if rev and op is not None:
            op_margins[period] = (op / rev) * 100.0
            if ("revenue", period) in no_col or ("reported operating profit", period) in no_col:
                unconfirmed.add(f"operating_margin_pct:{period}")

        debt = vals.get(("net debt", period))
        equity = vals.get(("total equity", period))
        if debt is not None and equity:
            debt_to_equity[period] = debt / equity
            if ("net debt", period) in no_col or ("total equity", period) in no_col:
                unconfirmed.add(f"net_debt_to_equity:{period}")

    rev_growth: dict[str, float] = {}
    for prev, curr in PERIOD_COMPARISONS:
        r_prev = vals.get(("revenue", prev))
        r_curr = vals.get(("revenue", curr))
        if r_prev and r_curr is not None:
            label = f"{curr} vs {prev}"
            rev_growth[label] = ((r_curr - r_prev) / abs(r_prev)) * 100.0
            if ("revenue", prev) in no_col or ("revenue", curr) in no_col:
                unconfirmed.add(f"revenue_growth_pct:{label}")

    ltm_eps: float | None = None
    pe_ltm: float | None = None
    pe_ltm_note: str | None = None
    pe: float | None = None
    pe_note: str | None = None
    div_yield: float | None = None

    eps_2025 = vals.get(("eps", "2025"))
    eps_q3_2026 = vals.get(("eps", "Q1-Q3 2026"))
    eps_q3_2025 = vals.get(("eps", "Q1-Q3 2025"))
    if eps_2025 is not None and eps_q3_2026 is not None and eps_q3_2025 is not None:
        ltm_eps = eps_2025 + eps_q3_2026 - eps_q3_2025
        if any(
            ("eps", p) in no_col for p in ("2025", "Q1-Q3 2026", "Q1-Q3 2025")
        ):
            unconfirmed.add("ltm_eps")

    if share_price is not None and share_price > 0:
        if ltm_eps is not None:
            if ltm_eps > 0:
                pe_ltm = share_price / ltm_eps
                if "ltm_eps" in unconfirmed:
                    unconfirmed.add("pe_ltm_ratio")
            else:
                pe_ltm_note = f"n/a (LTM EPS is {ltm_eps:.2f} EUR)"
        if eps_2025 is not None:
            if eps_2025 > 0:
                pe = share_price / eps_2025
                if ("eps", "2025") in no_col:
                    unconfirmed.add("pe_ratio")
            else:
                pe_note = f"n/a (FY 2025 EPS is {eps_2025:.2f} EUR)"
        dps_2025 = vals.get(("dividend per share", "2025"))
        if dps_2025 is not None:
            div_yield = (dps_2025 / share_price) * 100.0
            if ("dividend per share", "2025") in no_col:
                unconfirmed.add("dividend_yield_pct")

    return {
        "operating_margin_pct": op_margins,
        "revenue_growth_pct": rev_growth,
        "net_debt_to_equity": debt_to_equity,
        "ltm_eps": ltm_eps,
        "pe_ltm_ratio": pe_ltm,
        "pe_ltm_note": pe_ltm_note,
        "pe_ratio": pe,
        "pe_note": pe_note,
        "dividend_yield_pct": div_yield,
        "share_price": share_price,
        "unconfirmed": unconfirmed,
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
    verified_col = [r for r in results if r.get("check_status") == "verified"]
    verified_no_col = [
        r for r in results if r.get("check_status") == "verified, column not checked"
    ]
    missing = [r for r in results if r["missing"]]
    failed = [r for r in results if not r["ok"]]

    print(f"\n=== Verification Report: {company} ===")
    print(
        f"Verified: {len(verified_col)} | "
        f"Verified (column not checked): {len(verified_no_col)} | "
        f"Missing: {len(missing)} | Failed: {len(failed)}"
    )
    for item in failed:
        print(f"  [FAIL] {item['metric']} ({item['period']}): {'; '.join(item['errors'])}")

    unconfirmed = ratios.get("unconfirmed") or set()

    def _tag(key: str) -> str:
        return " (unconfirmed)" if key in unconfirmed else ""

    print("\n=== Ratios (verified rows only, calculated in code) ===")
    if ratios["operating_margin_pct"]:
        print("Operating margin (%):")
        for period, val in ratios["operating_margin_pct"].items():
            print(f"  {period}: {val:.2f}%{_tag(f'operating_margin_pct:{period}')}")
    if ratios["revenue_growth_pct"]:
        print("Revenue growth (%):")
        for label, val in ratios["revenue_growth_pct"].items():
            print(f"  {label}: {val:+.2f}%{_tag(f'revenue_growth_pct:{label}')}")
    if ratios["net_debt_to_equity"]:
        print("Net debt / equity:")
        for period, val in ratios["net_debt_to_equity"].items():
            print(f"  {period}: {val:.2f}x{_tag(f'net_debt_to_equity:{period}')}")
    if ratios["share_price"] is not None:
        print(f"Share price: {ratios['share_price']:.2f} EUR")
        if ratios["ltm_eps"] is not None:
            print(
                f"LTM EPS (FY 2025 + Q1-Q3 2026 - Q1-Q3 2025): "
                f"{ratios['ltm_eps']:.2f} EUR{_tag('ltm_eps')}"
            )
        if ratios["pe_ltm_ratio"] is not None:
            print(f"P/E (LTM EPS): {ratios['pe_ltm_ratio']:.2f}x{_tag('pe_ltm_ratio')}")
        elif ratios["pe_ltm_note"]:
            print(f"P/E (LTM EPS): {ratios['pe_ltm_note']}")
        if ratios["pe_ratio"] is not None:
            print(f"P/E (FY 2025 EPS): {ratios['pe_ratio']:.2f}x{_tag('pe_ratio')}")
        elif ratios["pe_note"]:
            print(f"P/E (FY 2025 EPS): {ratios['pe_note']}")
        if ratios["dividend_yield_pct"] is not None:
            print(
                f"Dividend yield (FY 2025 DPS): "
                f"{ratios['dividend_yield_pct']:.2f}%{_tag('dividend_yield_pct')}"
            )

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
    save_check_results(results)

    failed = [r for r in results if not r["ok"]]
    missing = [r for r in results if r["missing"]]
    to_retry = failed + missing
    if to_retry and not args.no_retry:
        print(
            f"{len(failed)} failed and {len(missing)} missing figure(s). "
            f"Retrying once with {args.model}..."
        )
        try:
            retry_failed_once(args.company, to_retry, model=args.model)
        except (genai_errors.APIError, RuntimeError) as exc:
            print(
                f"Retry stopped early ({exc}). Continuing with saved figures.",
                file=sys.stderr,
            )
        results = check_company(args.company)
        save_check_results(results)

    share_price = args.price if args.price is not None else _prompt_share_price()
    ratios = calculate_ratios(results, share_price=share_price)
    flags = detect_flags(results, ratios)
    _print_report(args.company, results, ratios, flags)


if __name__ == "__main__":
    main()
