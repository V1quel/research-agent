# Evaluation results

| company | correct | wrong | missed | correctly missing | invented | score |
| --- | --- | --- | --- | --- | --- | --- |
| vaisala | 34 | 0 | 0 | 2 | 0 | 36/36 |
| neste | 30 | 0 | 0 | 6 | 0 | 36/36 |
| fortum | 23 | 3 | 2 | 8 | 0 | 31/36 |
| **total** | 87 | 3 | 2 | 16 | 0 | 103/108 |

Rejected by the checker: 2 that would have been wrong, 0 that were actually right.

## Mismatches

- fortum, net profit, 2024: **wrong**, expected 1164, got 1160
- fortum, net profit, 2025: **wrong**, expected 765, got 763
- fortum, net profit, Q1-Q3 2025: **wrong**, expected 520, got 519
- fortum, net debt, 2025: **missed**, expected 1843, got MISSING (rejected value: 1479)
- fortum, net debt, Q1-Q3 2026: **missed**, expected 1811, got MISSING
