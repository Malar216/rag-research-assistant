# QASPER exploratory data analysis

Source: `allenai/qasper@06806e4608976fc2fac0a090ac425d5b2b29caf4`. Tokens: `sentence-transformers/all-MiniLM-L6-v2` WordPiece without special tokens. **Over 256** means more than 254 content tokens, so the text no longer fits in 256 once [CLS] and [SEP] are added. *With prefix* adds the `title | section` header that every chunk will carry.

## Papers and questions per split

| split | papers | questions |
|---|---|---|
| train | 888 | 2,593 |
| validation | 281 | 1,005 |
| test | 416 | 1,451 |
| total | 1,585 | 5,049 |

![Papers and questions per split](figures/eda_splits.png)

## Sections per paper

QASPER flattens subsections into their own sections (`Parent ::: Child`). Sections per paper: median 13, p90 21, max 49. Papers with no body text (abstract only): 1801.07804.

![Sections per paper](figures/eda_sections_per_paper.png)

## Section and paragraph length (MiniLM tokens)

| level | count | p50 | p90 | p95 | p99 | max | share_over_256 | share_over_256_with_prefix | share_under_40 |
|---|---|---|---|---|---|---|---|---|---|
| paragraph | 79,965 | 88 | 205 | 250 | 369 | 4,920 | 4.6% | 6.4% | 22.1% |
| section | 21,861 | 272 | 806 | 1,039 | 1,735 | 12,109 | 52.7% | 56.5% | 4.4% |

![Length distributions](figures/eda_token_lengths.png)

### Does truncation at 256 lose answers?

- Text-evidence paragraphs of eligible questions: 7,594. 716 (9.4%) exceed the limit with prefix, vs 6.4% of all paragraphs.
- Highlighted answer spans inside those paragraphs: 1,087. **305 (28%) end after the cut** and would be lost by truncation. So chunks are built to fit 256 tokens instead of being truncated; Phase 2 compared seven chunkers and chose fixed-256.

## Top 30 section names

![Top section names](figures/eda_top_sections.png)

| section name | papers |
|---|---|
| introduction | 1,513 |
| conclusion | 823 |
| related work | 790 |
| experiments | 428 |
| acknowledgments | 376 |
| results | 337 |
| conclusions | 258 |
| acknowledgements | 215 |
| discussion | 173 |
| conclusion and future work | 167 |
| experimental setup | 132 |
| methodology | 129 |
| evaluation | 111 |
| datasets | 108 |
| model | 96 |
| dataset | 91 |
| data | 90 |
| results and discussion | 81 |
| conclusions and future work | 75 |
| methods | 75 |
| analysis | 67 |
| background | 66 |
| experimental results | 66 |
| method | 59 |
| acknowledgment | 51 |
| acknowledgement | 51 |
| experiment | 50 |
| related works | 48 |
| experiments and results | 48 |
| results and analysis | 47 |

## Questions excluded from passage-retrieval scoring

Rules from config: answerable rule `any` (any = at least one annotator answered; majority; all), heading evidence `exclude`. Evidence is the union over the annotators who answered. Only *eligible* questions are scored; the rest are excluded for the reason shown.

| category | questions | share |
|---|---|---|
| unanswerable | 410 | 8.1% |
| table/figure-only evidence | 216 | 4.3% |
| heading-only evidence | 8 | 0.2% |
| no evidence marked | 120 | 2.4% |
| eligible (scored) | 4,295 | 85.1% |

![Question categories](figures/eda_questions.png)

Evidence strings by type: text 8,605, table 770, heading 415, figure 131.
