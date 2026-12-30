"""Score the saved figures against a hand-made answer key (truth.csv).

Usage: python evaluate.py [--company NAME] [--out results.md]
"""
import argparse
import csv
import sqlite3
import sys

CATEGORIES = ["correct", "wrong", "missed", "correctly missing", "invented"]


def parse_value(text):
    """Return a float, or None for a missing value. Raise ValueError otherwise."""
    cleaned = str(text if text is not None else "").strip().replace(",", "")
    if cleaned.upper() in ("", "MISSING", "NONE"):
        return None
    return float(cleaned)


def key(company, metric, period):
    return (company.strip().lower(), metric.strip().lower(), period.strip())


def load_truth(path):
    truth = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = csv.reader(f)
        if next(rows, None) != ["company", "metric", "period", "value"]:
            sys.exit(f"{path}: first line must be company,metric,period,value")
        for number, row in enumerate(rows, start=2):
            if not row:
                continue
            if len(row) != 4 or not row[3].strip():
                sys.exit(f"{path} line {number}: expected 4 fields with a value: {row}")
            try:
                value = None if row[3].strip().upper() == "MISSING" else parse_value(row[3])
            except ValueError:
                sys.exit(f"{path} line {number}: not a number or MISSING: {row[3]!r}")
            k = key(*row[:3])
            if k in truth:
                sys.exit(f"{path} line {number}: duplicate row {row[:3]}")
            truth[k] = value
    return truth


def load_figures(path):
    """Latest row per (company, metric, period): (value text, check_status)."""
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT company, metric, period, value, check_status FROM figures "
            "ORDER BY updated_at, id"
        ).fetchall()
    finally:
        conn.close()
    return {key(c, m, p): (v, s or "") for c, m, p, v, s in rows}


def score(expected, saved):
    """Return (category, actual value, rejected value or None)."""
    text, status = saved if saved else (None, "")
    try:
        value = parse_value(text)
    except ValueError:
        value = text
    accepted = status.lower().startswith("verified")
    actual = value if accepted else None
    rejected = None if accepted else value

    if actual is None:
        category = "correctly missing" if expected is None else "missed"
    elif expected is None:
        category = "invented"
    elif isinstance(actual, float) and abs(actual - expected) < 1e-6:
        category = "correct"
    else:
        category = "wrong"
    return category, actual, rejected


def show(value):
    return "MISSING" if value is None else f"{value:g}" if isinstance(value, float) else str(value)


def evaluate(truth, figures):
    counts, mismatches, rejected_counts = {}, [], {}
    for k, expected in truth.items():
        company = k[0]
        category, actual, rejected = score(expected, figures.get(k))
        counts.setdefault(company, dict.fromkeys(CATEGORIES, 0))[category] += 1
        bucket = rejected_counts.setdefault(company, {"would be wrong": 0, "would be right": 0})
        if rejected is not None:
            right = expected is not None and rejected == expected
            bucket["would be right" if right else "would be wrong"] += 1
        if category not in ("correct", "correctly missing"):
            mismatches.append((k, category, expected, actual, rejected))
    return counts, mismatches, rejected_counts


def report(counts, mismatches, rejected_counts):
    header = ["company", *CATEGORIES, "score"]
    lines = ["# Evaluation results", "", "| " + " | ".join(header) + " |",
             "|" + " --- |" * len(header)]
    total = dict.fromkeys(CATEGORIES, 0)

    def row(name, c):
        good = c["correct"] + c["correctly missing"]
        return f"| {name} | " + " | ".join(str(c[x]) for x in CATEGORIES) + f" | {good}/{sum(c.values())} |"

    for company, c in counts.items():
        lines.append(row(company, c))
        for x in CATEGORIES:
            total[x] += c[x]
    lines.append(row("**total**", total))

    wrong = sum(r["would be wrong"] for r in rejected_counts.values())
    right = sum(r["would be right"] for r in rejected_counts.values())
    lines += ["", f"Rejected by the checker: {wrong} that would have been wrong, "
                  f"{right} that were actually right.", "", "## Mismatches", ""]
    if not mismatches:
        lines.append("None.")
    for (company, metric, period), category, expected, actual, rejected in mismatches:
        extra = f" (rejected value: {show(rejected)})" if rejected is not None else ""
        lines.append(f"- {company}, {metric}, {period}: **{category}**, "
                     f"expected {show(expected)}, got {show(actual)}{extra}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--company")
    parser.add_argument("--out")
    parser.add_argument("--truth", default="truth.csv")
    parser.add_argument("--db", default="cache/figures.db")
    args = parser.parse_args()

    truth = load_truth(args.truth)
    if args.company:
        truth = {k: v for k, v in truth.items() if k[0] == args.company.lower()}
        if not truth:
            sys.exit(f"No rows for company {args.company!r} in {args.truth}")
    text = report(*evaluate(truth, load_figures(args.db)))
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)


if __name__ == "__main__":
    main()
