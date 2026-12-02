# BFCL V4 single-turn — full run (3,641 cases)

Prompting mode, official CLI + checker, all 13 single-turn categories at full size.
`runs/bfcl_full/` holds the raw generated report, score files and logs.

| | base | exp3 | Δ |
|---|---|---|---|
| overall | 2338/3641 (64.2%) | 2300/3641 (63.2%) | **−1.0** |
| non-live | 1030/1390 (74.1%) | 1018/1390 (73.2%) | −0.9 |
| live | 1308/2251 (58.1%) | 1282/2251 (57.0%) | −1.1 |
| macro over 13 categories | 63.5% | 61.8% | −1.7 |

Paired over cases: **51 fixed, 89 broken**, McNemar p=0.0017. The regression is
real at this sample size, not noise.

| category | base | exp3 | Δ |
|---|---|---|---|
| irrelevance | 157/240 | 152/240 | −2.1 |
| live_irrelevance | 516/884 | 493/884 | −2.6 |
| live_multiple | 596/1053 | 601/1053 | +0.5 |
| live_parallel | 7/16 | 6/16 | −6.2 |
| live_parallel_multiple | 6/24 | 6/24 | 0.0 |
| live_relevance | 14/16 | 14/16 | 0.0 |
| live_simple | 169/258 | 162/258 | −2.7 |
| multiple | 170/200 | 170/200 | 0.0 |
| parallel | 141/200 | 140/200 | −0.5 |
| parallel_multiple | 129/200 | 134/200 | +2.5 |
| simple_java | 55/100 | 51/100 | −4.0 |
| simple_javascript | 31/50 | 28/50 | −6.0 |
| simple_python | 347/400 | 343/400 | −1.0 |

## Reading

The loss is concentrated where the training data predicts it:

- **Restraint** (`irrelevance`, `live_irrelevance`): the corpus has 1,140 call turns
  to 43 prose turns, so the tuned model almost always acts. When the correct
  behavior is no call, acting is wrong.
- **Unseen tool names** (`simple_java`, `simple_javascript`): the corpus contains
  exactly one schema set for eight tools, so nothing in it teaches schema reading.

The categories that hold or improve (`multiple`, `parallel_multiple`, `simple_python`)
are the ones where a call is clearly required and the schemas are close to the
training vocabulary. That is the same pattern as the in-domain probes: emission
improves, selection and restraint do not.

The 456-case subsample used earlier showed −1.7 at p=0.077. The full run shows a
smaller gap (−1.0) that is nevertheless significant (p=0.0017). The subsample
overstated the effect size and understated the confidence.
