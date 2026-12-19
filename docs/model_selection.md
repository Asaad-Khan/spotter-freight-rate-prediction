# Choosing a freight rate model

The development comparison selected **Mixed city fallback**. Its mean absolute error (MAE) was **$82.94 per load**, down from **$85.89** for the tuned Ridge and histogram gradient boosting model. The comparison used posted rates from January through August 2025. The input stress test used the frequency of missing indices, missing weights and negative weights in the unlabeled November–December batch. We chose dollar MAE so each dollar of error carries the same weight. The assessment does not specify the hidden scoring metric.

## How the model makes a prediction

1. Keep the supplied market index whenever available. For a missing index, use the mean of observed index values in the same day's input batch. With no observations for that day, use the historical median for that weekday, then the overall historical median. Training and scoring batches are separate. Only the index and date enter this calculation.
2. Fit two models for log dollars per mile. One uses Ridge with cubic splines for weight and log mileage. It sums a shared spatial basis evaluated at pickup and delivery coordinates. The second uses the earlier Ridge model plus a 31-leaf LightGBM correction. Both use equipment and calendar information. They exclude load IDs and the unstable quote signal.
3. Learn a separate correction for each ordered route from the retained **training** residuals of each fitted model. For a route with `n` observations, multiply the predicted rate by `exp(mean_log_error × n / (n + penalty))`. The log error is the logarithm of the actual rate divided by the fitted rate. The penalty is the ratio of within-route variance to estimated between-route variance. If the data do not support a positive between-route variance, skip the correction. This shrinks sparse routes more strongly. A new route receives no correction. A reverse trip has its own history.
4. For two known cities, average the two adjusted dollar predictions equally. If either city is absent from retained training history, use the coordinate model alone.

**Availability assumption.** The challenge provides batches of dated loads. Score complete dates together. Other dates and their prices cannot fill a missing index. For live single-load quotes, call `predict(x, peers=False)` to use only historical fallback values. Among 154 development loads missing their index, MAE was $104.21 with same-day inputs and $136.27 with the historical fallback. This small subset includes extreme rates.

## Development results

| Comparison | May–June MAE | July–August MAE | Pooled MAE | Median absolute error | RMSE |
|---|---:|---:|---:|---:|---:|
| Tuned Ridge + histogram boosting | $87.43 | $84.36 | $85.89 | $22.15 | $623.30 |
| Equal mean of the two tuned boosters | $87.26 | $84.30 | $85.78 | $22.13 | $623.24 |
| Coordinate model with route correction | $85.21 | $81.06 | $83.14 | $20.22 | $623.64 |
| Ridge + LightGBM with route correction | $84.93 | $81.48 | $83.21 | $20.24 | $623.35 |
| **Selected ensemble** | **$84.75** | **$81.13** | **$82.94** | **$20.01** | **$623.47** |

The first fit used January–April to predict 9,696 May–June loads. The second used January–June to predict 9,671 July–August loads. Each of the 19,367 evaluation loads counts once. The training filter excludes rates per mile outside 0.5 to 2 times the median for peers with the same equipment and distance band. All evaluation loads remain in the metrics.

The route correction reduced pooled MAE by $3.86 for the coordinate model and $2.67 for the 31-leaf hybrid, holding index treatment fixed. Averaging added a smaller $0.20 gain over the better individual adjusted model. The final ensemble beat the tuned histogram model on MAE in each of the four months. RMSE increased by $0.17 relative to the previous leader, and mean predicted minus actual rate was −$35.02. Large errors remain a limitation.

## Selection and robustness

These windows informed feature development and model selection. The [September–October evaluation](holdout_results.md) used the configuration frozen after this comparison. Its MAE of **$114.56** is the estimate for the later, unseen period. The development MAE of $82.94 reflects repeated model selection on the same months.

- Compare 16 fixed recipes. Require MAE no higher than the tuned histogram model in each time window and across the damaged-input tests. Require the average held-city MAE to match or improve on the original LightGBM hybrid. If no model qualifies, keep the previous leader.
- Among qualifying models within $0.10 of the lowest pooled MAE, prefer fewer components, then lower pooled MAE, then lower held-city MAE. The two mixed variants tied on the ordinary windows. The new-city fallback broke the tie on six held-city tests, averaging $87.04 versus $87.18 without it.
- The damaged-input MAE fell from $86.39 to $83.16. A seeded simulation increased the counts of missing indices, missing weights and weight sign errors on originally clean development loads. The target frequencies came from the unlabeled submission inputs. Repeating selection without the damaged-input criterion chose the same configuration.
- After selection, hold out the remaining 52 cities in groups of four. Across 26 group-window tests the selected model averaged $87.22, compared with $87.96 without the fallback and $91.09 for the original LightGBM hybrid. These tests reuse development loads. They are reported separately and have no vote in the selection.
- Resampling matched seven-day blocks within each window 5,000 times produced a central 95% range of $2.68–$3.23 for the MAE reduction versus the previous leader. This describes variation within the available weeks and does not account for selection or future market changes.

## Reproduce

From the repository root with the Step 9 environment installed, run the following commands. The tests use synthetic data. The experiment requires `data/train_test.csv`.

```bash
python -m unittest -v test_tuning test_ensemble
python compare_ensembles.py --city-audit
```

The script writes aggregate CSVs and `selection.json` under `reports/ensemble/`. It refits the selected model through the original validation code and compares it with the shared comparison run. The tracked `configs/step10_model.json` records the choice without fitted weights or private load data. The script leaves this file unchanged. The [final inference script](final_predictions.md) uses `ensemble.frozen_model()` to construct a fresh estimator from the saved configuration.
