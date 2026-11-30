# Chunking comparison

Task: within-paper passage retrieval on **validation** (888 eligible QASPER questions; rule `any`, heading evidence `exclude`). Each question ranks only its own paper's chunks. **R@k** = share of questions where one of the top-k *returned* units covers an evidence paragraph (any overlap counts). For parent-child chunkers the children are scored and the parents returned (a parent's score is its best child's). **Answer-span R@3** = the top-3 returned text contains a highlighted answer span (only questions whose span occurs in the paper text). **Lift over random** = model R@3 minus random-ranking R@3 for the same chunker; bigger or overlapping units raise the random floor. **Tokens in top-3** = context the summarizer would read. 95% bootstrap CIs over questions (1000 resamples). Models: off-the-shelf MiniLM (exact cosine), BM25 (bm25s, IDF within the paper), random.

## Results

| chunker | model | R@1 | R@3 | R@5 | answer-span R@3 | lift over random R@3 | tokens in top-3 | retrieval units/paper | returned units/paper |
|---|---|---|---|---|---|---|---|---|---|
| section-256 | minilm | 0.261 [0.233–0.289] | 0.475 [0.443–0.507] | 0.591 [0.557–0.625] | 0.450 [0.416–0.484] | +0.313 | 485 | 40.0 | 40.0 |
| section-256 | bm25 | 0.207 [0.181–0.234] | 0.430 [0.397–0.462] | 0.577 [0.546–0.614] | 0.423 [0.392–0.457] | +0.268 | 522 | 40.0 | 40.0 |
| section-256 | random | 0.057 [0.043–0.073] | 0.162 [0.140–0.189] | 0.250 [0.222–0.282] | 0.133 [0.111–0.156] | — | 467 | 40.0 | 40.0 |
| section-128 | minilm | 0.253 [0.225–0.280] | 0.449 [0.417–0.482] | 0.560 [0.525–0.592] | 0.342 [0.309–0.378] | +0.284 | 284 | 82.3 | 82.3 |
| section-128 | bm25 | 0.186 [0.160–0.212] | 0.375 [0.343–0.408] | 0.512 [0.482–0.545] | 0.296 [0.263–0.327] | +0.209 | 295 | 82.3 | 82.3 |
| section-128 | random | 0.051 [0.037–0.065] | 0.166 [0.143–0.190] | 0.235 [0.206–0.261] | 0.084 [0.066–0.104] | — | 287 | 82.3 | 82.3 |
| paragraph-256 | minilm | 0.256 [0.227–0.284] | 0.444 [0.410–0.476] | 0.564 [0.529–0.597] | 0.412 [0.381–0.447] | +0.297 | 412 | 50.9 | 50.9 |
| paragraph-256 | bm25 | 0.188 [0.162–0.215] | 0.408 [0.376–0.440] | 0.560 [0.528–0.595] | 0.383 [0.348–0.415] | +0.261 | 433 | 50.9 | 50.9 |
| paragraph-256 | random | 0.046 [0.033–0.061] | 0.146 [0.124–0.170] | 0.229 [0.202–0.258] | 0.119 [0.098–0.143] | — | 384 | 50.9 | 50.9 |
| paragraph-128 | minilm | 0.248 [0.221–0.275] | 0.444 [0.413–0.477] | 0.554 [0.519–0.587] | 0.331 [0.300–0.365] | +0.296 | 279 | 84.4 | 84.4 |
| paragraph-128 | bm25 | 0.184 [0.158–0.209] | 0.369 [0.338–0.402] | 0.515 [0.484–0.548] | 0.288 [0.255–0.322] | +0.222 | 290 | 84.4 | 84.4 |
| paragraph-128 | random | 0.052 [0.037–0.066] | 0.148 [0.125–0.170] | 0.223 [0.195–0.250] | 0.071 [0.054–0.089] | — | 280 | 84.4 | 84.4 |
| fixed-256 | minilm | 0.321 [0.291–0.350] | 0.608 [0.574–0.642] | 0.753 [0.724–0.783] | 0.501 [0.464–0.536] | +0.253 | 737 | 26.2 | 26.2 |
| fixed-256 | bm25 | 0.252 [0.223–0.282] | 0.535 [0.502–0.570] | 0.696 [0.667–0.729] | 0.417 [0.382–0.452] | +0.180 | 750 | 26.2 | 26.2 |
| fixed-256 | random | 0.114 [0.092–0.135] | 0.355 [0.323–0.386] | 0.497 [0.464–0.529] | 0.195 [0.168–0.222] | — | 746 | 26.2 | 26.2 |
| pc-paragraph-128-section-480 | minilm | 0.312 [0.282–0.342] | 0.557 [0.525–0.591] | 0.700 [0.668–0.730] | 0.555 [0.520–0.588] | +0.288 | 841 | 84.5 | 26.6 |
| pc-paragraph-128-section-480 | bm25 | 0.223 [0.195–0.249] | 0.499 [0.465–0.533] | 0.667 [0.634–0.700] | 0.499 [0.468–0.533] | +0.230 | 857 | 84.5 | 26.6 |
| pc-paragraph-128-section-480 | random | 0.083 [0.066–0.100] | 0.269 [0.241–0.296] | 0.416 [0.384–0.446] | 0.261 [0.231–0.291] | — | 903 | 84.5 | 26.6 |
| pc-paragraph-256-section-480 | minilm | 0.314 [0.283–0.343] | 0.552 [0.518–0.584] | 0.693 [0.660–0.723] | 0.548 [0.515–0.581] | +0.316 | 822 | 51.0 | 26.6 |
| pc-paragraph-256-section-480 | bm25 | 0.232 [0.204–0.258] | 0.528 [0.494–0.561] | 0.678 [0.647–0.709] | 0.526 [0.495–0.560] | +0.293 | 847 | 51.0 | 26.6 |
| pc-paragraph-256-section-480 | random | 0.092 [0.074–0.111] | 0.235 [0.209–0.267] | 0.386 [0.355–0.419] | 0.226 [0.198–0.255] | — | 842 | 51.0 | 26.6 |

![Chunking comparison](figures/chunking_comparison.png)

## Recommendation rules (in code: `evaluate.recommend_chunker`)

Each rule picks the best variant on its metric; a variant ties with the best when the paired-bootstrap 95% CI of the difference includes 0; among tied variants the one with the fewest returned units per paper wins, then the fewest retrieved units (fewer, larger chunks).

### Rule `chunking_primary`: minilm hit@3 → **`fixed-256`**

| variant | hit@3 | difference vs best [95% CI] | tied_with_best | parents_per_paper |
|---|---|---|---|---|
| fixed-256 | 0.608 | +0.000 [+0.000, +0.000] | 1 | 26.2 |
| pc-paragraph-128-section-480 | 0.557 | -0.051 [-0.087, -0.019] | 0 | 26.6 |
| pc-paragraph-256-section-480 | 0.552 | -0.056 [-0.090, -0.026] | 0 | 26.6 |
| section-256 | 0.475 | -0.133 [-0.167, -0.101] | 0 | 40.0 |
| section-128 | 0.449 | -0.159 [-0.195, -0.124] | 0 | 82.3 |
| paragraph-128 | 0.444 | -0.164 [-0.199, -0.130] | 0 | 84.4 |
| paragraph-256 | 0.444 | -0.164 [-0.200, -0.133] | 0 | 50.9 |

### Rule `chunking_secondary`: minilm span@3 → **`pc-paragraph-256-section-480`**

| variant | span@3 | difference vs best [95% CI] | tied_with_best | parents_per_paper |
|---|---|---|---|---|
| pc-paragraph-128-section-480 | 0.566 | +0.000 [+0.000, +0.000] | 1 | 26.6 |
| pc-paragraph-256-section-480 | 0.566 | +0.000 [-0.026, +0.028] | 1 | 26.6 |
| fixed-256 | 0.504 | -0.062 [-0.099, -0.028] | 0 | 26.2 |
| section-256 | 0.462 | -0.104 [-0.136, -0.071] | 0 | 40.0 |
| paragraph-256 | 0.432 | -0.134 [-0.166, -0.100] | 0 | 50.9 |
| section-128 | 0.349 | -0.217 [-0.247, -0.188] | 0 | 82.3 |
| paragraph-128 | 0.338 | -0.228 [-0.258, -0.200] | 0 | 84.4 |

## Chunk sizes (validation papers)

| chunker | chunks | chunks/paper | chunk tokens p5/p50/p95/max | parents/paper | parent tokens p5/p50/p95/max |
|---|---|---|---|---|---|
| section-256 | 11,234 | 40 | 32/170/248/254 | 40 | 32/170/248/254 |
| section-128 | 23,130 | 82.3 | 43/102/124/126 | 82.3 | 43/102/124/126 |
| paragraph-256 | 14,303 | 50.9 | 35/118/239/254 | 50.9 | 35/118/239/254 |
| paragraph-128 | 23,714 | 84.4 | 43/100/124/126 | 84.4 | 43/100/124/126 |
| fixed-256 | 7,357 | 26.2 | 244/253/254/254 | 26.2 | 244/253/254/254 |
| pc-paragraph-128-section-480 | 23,747 | 84.5 | 43/100/124/126 | 26.6 | 29/206/457/478 |
| pc-paragraph-256-section-480 | 14,336 | 51 | 35/118/239/254 | 26.6 | 29/206/457/478 |
