# Adaption Visualize on the v4 training data

Dataset: `data/visualize_v4.csv`, 2,298 rows. These are run 3's training rows, a superset of run 2a's v3 rows.
Facets: `family`, `data_version`, `kind`, `repair_family`, `source`, plus code features. The file is built
by `scripts/make_visualize_v4.py`. Charts were made in Adaption Visualize from plain-language questions on
2026-12-10. Claude checked every number against the CSV before keeping a chart.

| File | Question asked | Check against the CSV |
|---|---|---|
| `0_question_and_answer.png` | "Show a bar chart of the number of rows per family, stacked by data_version" (the full answer) | 2,298 rows, 10 families, 515 largest, 72 smallest: correct |
| `1_family_by_version.png` | same chart, downloaded | v3 = 162 array creation + 162 axis/reduction; boundary guards all v4: correct |
| `2_kind_by_version.png` | "Show a stacked bar chart of kind for each data_version" | v2 474/474/474/36/36, v3 108 each, v4 61/61/358: correct |
| `3_repair_family_by_version.png` | "Filter to rows where kind is repair or gold_repair. Make a new stacked bar chart with data_version on the x-axis and the bars split by repair_family" | v2 api 437 + boundary 73; v3 api 108; v4 api 50, forward 140, boundary 32, contract 61, dtype 50, hygiene 25: correct |
| `4_double_where_float_promotion_by_family.png` | "For each family, what percentage of rows have uses_double_where and float_promotion?" | e.g. boundary guards 51.1% / 100%, array creation 0% / 30.3%: correct |
| `5_completion_lines_by_kind.png` | "Show the distribution of completion_lines for each kind" | repair 34/52/13% for ≤9/10-14/15-19; gold 11/33/11/28/3/6/8%: correct |
| `6_boundary_repair_rows.png` | "Show me 2 rows where repair_family = boundary" | 105 rows (73 v2 single-where + 32 v4): correct |

What the charts show:
- **Growth by version:** v2 (1,494 rows) had thin array-creation and reduction coverage. v3 added 324 rows
  there. v4 added 480 rows, most of them repairs (358).
- **Kinds of repair:** v2/v3 repairs are mostly API mistakes. v4 adds wrong-formula, stability-guard, dtype
  and does-not-run repairs, each paired with the verifier's report.
- **Correctness habits:** float promotion is near-universal in the floating-point families. The double-`where`
  gradient guard is most common in boundary guards (51%) and special functions (39%), where the singular points are.
