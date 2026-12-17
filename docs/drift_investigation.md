# Why October rates were underpredicted

**Decision — keep the Step 10 ensemble unchanged.** A richer calendar model saved $0.68 per load across the two original development windows but lost $12.76 and $1.75 per load when the forecast start moved one month earlier. The evidence does not support adding a price uplift based on October.

This investigation followed the [September–October evaluation](holdout_results.md). Only the original frozen model has that independent result. All model comparisons below use January–August 2025 prices. The assessment's November–December files remain outside the experiment.

## What the frozen model does when only the date changes

I refitted the original ensemble through August, then repriced the same 38,477 historical loads at three dates. I filled missing market indices on their original dates first and kept all other inputs fixed. August and October do not activate the quarter-end terms, so the only calendar features that change are the annual sine and cosine.

| Date compared with August 31 | Median prediction change | Mean dollar change |
|---|---:|---:|
| October 1 | −0.85% | −$20.12 |
| October 31 | −1.79% | −$42.21 |

The model projects a seasonal decline from less than a year of history. This exercise measures the model's behavior on fixed inputs. It cannot tell us how much of October's actual error was caused by the calendar. In particular, the change in the table and the holdout error use different denominators and populations.

## Did errors move when the market index changed?

For three nonoverlapping forecast periods, I located the largest absolute change between adjacent seven-day averages of the daily market index. The first column gives the start of the later week. For each week I averaged seven daily medians of 100 × (prediction / posted rate − 1). A negative error means the model priced too low.

| Later week starts | Index change | Earlier error | Later error | Change in percentage points |
|---|---:|---:|---:|---:|
| April 16 | +0.122 | +0.49% | −0.35% | −0.84 |
| July 25 | −0.187 | −0.28% | +0.67% | +0.94 |
| October 3 | +0.113 | −1.69% | −3.11% | −1.42 |

The model priced relatively lower after both rises and relatively higher after the drop. This is consistent with a weak response to market shifts. Three selected changes provide little evidence about how large a future adjustment should be. The October comparison also spans a quarter boundary. These retrospective events never enter any model. October errors come from Step 11's existing daily aggregates.

## Testing alternatives on earlier months

I compared the frozen ensemble against its smooth component alone and four variations of that component. The **annual** control uses the original yearly sine and cosine. **Trend** uses elapsed days. **Context** adds weekly sine and cosine terms and the mean observed index for that date alongside the individual index. This assumes complete same-day input batches. With no observed index, the training history supplies a weekday or overall median.

Each fit retains the original splines, equipment effects, quarter-end pricing, training filter and route shrinkage. The script verifies that the annual control reproduces the corresponding ensemble component. Comparisons between variants isolate calendar choices within this component. Comparisons to the ensemble also reflect removing the boosted component.

| Model | May–June MAE | July–August MAE | Pooled MAE | Damaged inputs MAE |
|---|---:|---:|---:|---:|
| Frozen ensemble | $84.75 | $81.13 | $82.94 | $83.16 |
| Annual | $85.21 | $81.06 | $83.14 | $83.36 |
| Trend | $85.19 | $90.91 | $88.05 | $88.28 |
| Annual + trend | $104.19 | $86.02 | $95.12 | $95.33 |
| Annual + context | $87.71 | $87.44 | $87.58 | $87.76 |
| Annual + trend + context | $84.24 | $80.27 | $82.26 | $82.48 |

The first fit used January–April and the second January–June. The pooled mean absolute error (MAE) counts each of the 19,367 evaluation loads once, including extreme rates. The stress test repeats the same loads with additional missing indices, missing weights and weight sign errors. The overlapping April–May and June–July checks use shorter histories and stay out of the pooled score.

For an alternative to advance, I required lower MAE in both main windows, no increase in second-month MAE or absolute median signed percentage error in either window, and no increase in pooled stress MAE. These are project criteria. Spotter has not disclosed its scoring formula.

Only the model with all three feature groups reduced both primary MAEs. Its June median signed error improved from −0.424% to −0.274%. In August the error moved from −0.027% to +0.047%, a small miss on the bias criterion. The larger concern is stability with a different forecast start. Its April–May MAE was $88.62 versus $75.86 for the ensemble, and June–July MAE was $90.43 versus $88.68. These windows overlap the primary periods and do not represent independent replications.

## Reproduce

Run from the repository root with the Step 9 environment and the earlier project files in place.

```bash
python -m unittest -v test_tuning test_ensemble test_holdout test_drift
python investigate_drift.py
```

The experiment reads development prices from `data/train_test.csv`. After comparisons finish, it reads only dates and market indices for the retrospective shift check. If `reports/holdout/holdout_daily.csv` is absent, the October error fields remain blank. All model comparisons still run. The outputs in `reports/drift/` contain only aggregates. Open `drift_backtests.png` for the four-window comparison. The script writes neither fitted models nor submission files.
