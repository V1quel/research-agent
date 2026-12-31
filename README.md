# Company research agent

Pulls key figures from company reports (PDF), checks them in code and writes a short summary. Built for my own investing. No buy or sell advice.

I tested it on Vaisala, Neste and Fortum, using their 2025 annual reports and Q1–Q3 2026 interim reports.

## How it works

1. `gemini-3.5-flash-lite` searches the reports and saves each figure with its file, page and quote.
2. Python checks that the row and number are on that page. Failed and missing values get one retry.
3. Ratios are calculated in code, not by the model.
4. The report lands in `output/`. † means the column couldn't be confirmed, so check that one yourself.

## How well does it work?

I typed an answer key (`truth.csv`) from the reports and compared the agent against it with `evaluate.py`.

| Company | Score |
| --- | --- |
| Vaisala | 36/36 |
| Neste | 36/36 |
| Fortum | 31/36 |
| **Total** | **103/108** |

That includes 16 fields it correctly left empty, and it didn't invent any values.

All five mistakes were with Fortum. Three times it picked net profit including non-controlling interests when I wanted the owners' share, and the checker let it through. Twice it missed net debt. The full list is in `results.md`.

## Don't trust it too much

- The score is probably optimistic. I built the checks while looking at these same three companies, and this is one run.
- It doesn't behave the same every time. One Fortum run saved nothing at all, and the next one worked.
- A number can be on the right row and still be the wrong thing.
- The retry can lose a value and leave it as missing.
- The written summary isn't fully checked. A sentence can cite a real page and still draw the wrong conclusion.
- "Comparable profit" means something different at each company (EBITA at Vaisala, comparable EBITDA at Neste, comparable operating profit at Fortum), so don't compare those across companies.

## What I learned

**Saving tokens cost me accuracy.** I started trimming old pages from the model's memory, and wrong numbers began to appear. When I removed the trimming, they came back right.

**"Verified" has to mean something specific.** An early version accepted numbers from the right row but the wrong period. They looked completely convincing.

**Companies change definitions.** Fortum's 2025 annual report shows *financial net debt*, but its 2026 interim reports show *net debt*. I spent a while wondering why nothing matched.

For the answer key I used the owners' share of net profit, plain or interest-bearing net debt, and regular dividends without special ones.

## Try it

```bash
python -m venv .venv
source .venv/Scripts/activate      # Git Bash on Windows
pip install -r requirements.txt
export GEMINI_API_KEY="your key"
```

The reports aren't included. Download them from each company's investor pages and save them as `reports/<company>/annual_2025.pdf` and `q3_2026.pdf`. Then:

```bash
python main.py vaisala --price 61.9
python evaluate.py --out results.md
```

## How I built it

Coding agents and AI assistants (Google Antigravity and Claude) wrote the code. My job was to decide what to build, run it, check the results against the reports, find what was wrong and decide what to fix.
