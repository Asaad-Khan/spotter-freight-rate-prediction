# Pricing the fixed December load

The Lexington to Fort Wayne Dry Van load averages **$819.45** across December 2025. The lowest prediction is **$804.30 on December 1** and the highest is **$833.88 on December 25**. The supplied distance of 360 miles and weight of 32,000 lb stay fixed. Only the date changes across the 31 input rows.

## Reconstructing the missing features

**Coordinates.** I combined the pickup and delivery locations from training history and checked that each city maps to one coordinate pair. The supplied locations are internally consistent. I kept the dataset's own coordinates and the chart's specified mileage. There are 32 prior trips in this direction, including 21 Dry Van loads. The model pools route information across equipment and estimates equipment effects separately.

**Market index.** The chart has no index column. Following the [frozen ensemble's missing-index rule](model_selection.md), I used the mean observed market index among the supplied validation loads on the same date. This is a lookup by date. The aggregation uses only the date and index. The loader checks IDs separately. No quotes or validation prices enter the calculation.

This is a batch prediction that assumes same-day market information is available. All 31 dates had observations, with 159 to 221 indices per day and 6,030 in total. Without same-day observations, the fitted model uses the historical median for that weekday and then the overall training median. A forecast made before observing those daily indices would have different information available.

## Historical check

I trained through April to predict May–June, then through June to predict July–August. I reconstructed each load's coordinates using only earlier history. For each missing-index strategy I hid the load's own index. The same-day calculation removes the focal observation from both the daily sum and the count. If the value was already missing, all observed peers remain eligible.

| Available market information | May–June MAE | July–August MAE | Pooled MAE | Similar Dry Van MAE |
|---|---:|---:|---:|---:|
| Original inputs as supplied | $84.75 | $81.13 | $82.94 | $22.93 |
| Training weekday median | $140.77 | $97.28 | $119.05 | $33.85 |
| Other loads on the same date | $85.23 | $81.77 | $83.50 | $23.16 |

The original inputs provide a reference for the cost of missing information. The pooled result includes all 19,367 evaluation loads, each counted once. The similar-load column covers 753 Dry Van loads of 300–450 miles and 24,000–40,000 lb across routes. Same-day information reduced mean absolute error (MAE) by **29.9%** relative to the weekday fallback. These historical results test how the index is supplied. December prices are unknown.

## Reading the chart

I refitted the [selected model](model_selection.md) on January–October history after completing the backtests. Its training filter retained 47,323 of 48,000 rows. I made no adjustment based on the [October holdout errors](holdout_results.md). I rounded final dollar predictions to cents.

The daily market index carries a weekly pattern. Annual terms and the quarter-end pricing effect also vary by date. Holding the index constant at the training median reduced the range of predictions from $29.58 to $7.28. The model has no explicit Christmas surcharge. The December 25 peak coincides with a Thursday peak in the supplied index.

## Reproduction

Place the supplied scorer at the repository root and the three inputs in `data/` under the names `train_test.csv`, `validation.csv` and `december_chart_inputs.csv`. Use the existing Step 9 dependencies.

```bash
python -m unittest -v test_tuning test_ensemble test_holdout test_drift test_december
python predict_december.py
```

The script preserves the original template. It writes the completed seven-column CSV, a backtest table, daily coverage counts and a preview to `reports/december/`. The preview uses the supplied scorer's December validator and chart renderer. The final report should use `scorer_results/candidate_december.png` from the complete two-file scorer run.
