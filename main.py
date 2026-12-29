import argparse
import sys

from google.genai import errors as genai_errors

import agent
import checks
import report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run extraction, verification, ratios, and markdown report generation."
    )
    parser.add_argument("company", help="Folder name under reports/")
    parser.add_argument(
        "--price", type=float, default=None, help="Current share price in EUR"
    )
    parser.add_argument(
        "--model",
        default=agent.DEFAULT_MODEL,
        help=f"Gemini model name (default: {agent.DEFAULT_MODEL})",
    )
    args = parser.parse_args()

    share_price = args.price if args.price is not None else checks._prompt_share_price()

    print(f"=== Step 1/3: Extracting figures for {args.company} ===")
    agent.run_agent(args.company, model=args.model)
    print(f"\n=== Saved Figures: {args.company} ===")
    print(agent.format_figures_table(args.company))

    print(f"\n=== Step 2/3: Verifying figures for {args.company} ===")
    results = checks.check_company(args.company)
    checks.save_check_results(results)
    failed = [r for r in results if not r["ok"]]
    missing = [r for r in results if r["missing"]]
    to_retry = failed + missing
    if to_retry:
        print(
            f"{len(failed)} failed and {len(missing)} missing figure(s). "
            f"Retrying once with {args.model}..."
        )
        try:
            checks.retry_failed_once(args.company, to_retry, model=args.model)
        except (genai_errors.APIError, RuntimeError) as exc:
            print(
                f"Retry stopped early ({exc}). Continuing with saved figures.",
                file=sys.stderr,
            )
        results = checks.check_company(args.company)
        checks.save_check_results(results)

    ratios = checks.calculate_ratios(results, share_price=share_price)
    flags = checks.detect_flags(results, ratios)
    checks._print_report(args.company, results, ratios, flags)

    print(f"\n=== Step 3/3: Writing report for {args.company} ===")
    out_path = report.write_report(
        args.company, share_price=share_price, model=args.model
    )
    print(f"Wrote report: {out_path}")


if __name__ == "__main__":
    main()
