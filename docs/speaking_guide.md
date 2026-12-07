# Chronos — 20-minute speaking guide

Use the PDF in full-screen mode. The times below include a three-minute demonstration; no GPU is needed for the archived-results demonstration. Rehearse locally before presenting.

| Slide | Time | Speaking focus |
|---|---:|---|
| 1 | 0:20 | Introduce the reproduction and fixed-budget data-composition question. |
| 2 | 0:50 | Explain zero-shot forecasting and why testing data composition matters. |
| 3 | 1:10 | Walk through scaling, discretization, causal sampling and decoding; distinguish numerical forecasts from token probabilities. |
| 4 | 1:00 | Explain series-level 95/5 split, the 1% corpus scale and the 90/10 window sampling policy. |
| 5 | 1:20 | Explain Cholesky GP sampling, valid covariance sums/products, drift and missing-value filtering. Point to actual examples. |
| 6 | 1:20 | Use the numerical example to explain context-only scaling, shared scale for labels and discretization error. |
| 7 | 1:00 | Explain causal decoder, 8 blocks, untied embeddings and why similarly sized T5 is not architecturally equivalent. |
| 8 | 1:10 | Explain masked future-token likelihood, AdamW and the warmup/linear decay schedule. |
| 9 | 1:20 | Explain why 3e-4 and batch 32 were chosen; distinguish sampled windows, nonmasked tokens and wall time. |
| 10 | 1:10 | Contrast training and mixed validation; note the fixed 320-window validation sample and distribution shift. |
| 11 | 1:00 | Explain matched random cases, held-out horizons, median error scaled by seasonal history, pooled quantile loss and 80% coverage. |
| 12 | 1:30 | Point out public Mini's strong results, real-only proximity on four datasets, and the tourism gap; mention WQL winners. |
| 13 | 1:20 | Explain equal dataset weighting via geometric mean ratios. Mixed replaces real-derived exposure, rather than increasing total training. Single seed limits generalization. |
| 14 | 1:30 | Contrast successful ERCOT with missed growth/peaks in tourism. Coverage near 80% is desirable but not sufficient without interval width. |
| 15 | 1:00 | Explain full official results: 14,012 forecasts, dataset-dependent synthetic benefit. |
| 16 | 2:00 | Run tokenizer and local trained-model demonstration; use archived figures if necessary. |
| 17 | 1:00 | Summarize findings; acknowledge simplified generator, single seed and no overlap audit. |
| **Total** | **20:00** | |

## Demonstration checklist

From the extracted consolidated repository in WSL, activate the previously configured environment. Run `python review_results.py` first (archived results, standard Python). Then run `python project.py inspect` (requires installed project dependencies). Explain scale 18 and the decoded numerical values. Open the archived forecast figures if live inference is unavailable. With the recovered model weights, use the repository's documented demo command with a local trained checkpoint; otherwise do not present public-model or tiny smoke-model inference as a trained main model. The official smoke result is historical evidence, not a live run. Verify the demo commands on your laptop before the presentation.

## Likely questions

- **Why GPT instead of T5?** A compact decoder-only model compatible with the Chronos tokenizer and pipeline; not an exact architecture reproduction.
- **Why is synthetic-only training loss lower?** Its source distribution may be easier to model. Mixed validation is predominantly real-derived; this is not evidence of conventional overfitting by itself.
- **Why normalize by Seasonal Naive?** Equal-weight comparison of relative dataset errors rather than raw WQL magnitudes.
- **Why not use all benchmark series?** Custom evaluation uses a reproducible capped random sample. The official benchmark independently evaluates all 3,503 series for each foundation model.
- **Does synthetic data hurt universally?** No. This experiment measures substitution at one mixing ratio, one seed and one budget; Exchange Rate is a counterexample.
