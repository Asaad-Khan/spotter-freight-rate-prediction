# September–October 2025 holdout

The frozen ensemble reduced mean absolute error (MAE) by **$42.49 per load**, or **27.1%**, compared with the original Ridge baseline. Its advantage narrowed from 47.5% in September to 5.8% in October. By October, 4,729 of 4,853 predictions were below the posted rate.

## Evaluation protocol

The first 38,477 loads, dated January 1 through August 31, supplied training history. The ensemble's training filter removed 533 unusual rates per mile from the regression fits. The fitted components and route corrections used the remaining 37,944 loads. The original Step 6 Ridge baseline used all 38,477 training loads with its original preprocessing.

The Step 10 model configuration was fixed before the evaluation. Both models were fitted once per run for the full 61-day forecast. October predictions had no access to September prices. All 9,523 reserved loads, including the 194 with a missing index, missing weight or nonpositive weight, contributed equally to MAE. Load IDs aligned forecasts with outcomes. Neither IDs nor the unstable quote signal were model features.

The ensemble assumes that other loads' observed market indices are available on the same date. It fills missing values using those indices, with a historical weekday median and then an overall median as fallbacks. It never uses prices for that calculation.

## Results

| Period | Loads | Ensemble MAE | Ridge MAE | Ensemble median absolute error | Ensemble mean signed error |
|---|---:|---:|---:|---:|---:|
| September | 4,670 | $85.90 | $163.49 | $22.48 | −$55.76 |
| October | 4,853 | $142.13 | $150.84 | $65.70 | −$116.31 |
| **Both months** | **9,523** | **$114.56** | **$157.04** | **$41.28** | **−$86.62** |

Signed error means predicted minus posted rate. The ensemble achieved 4.93% MAPE, 4.79% WAPE, $635.79 RMSE and 0.826 R². Of the 9,523 predictions, 8,615 (90.5%) were within 5% of the posted rate. The 96 largest absolute errors accounted for 45.4% of total absolute error and 97.1% of squared error. These observations explain how a relatively low median error can coexist with a high RMSE. All remain in the scores.

The ensemble had lower MAE in eight of nine weekly blocks. On October 27–31, the shortest and latest block, Ridge was ahead by $2.05 per load. In 5,000 paired resamples of the nine weeks, the middle 95% of MAE reductions ranged from $20.41 to $65.22. This range summarizes variation within these weeks. It cannot establish performance in a future market.

## Diagnosing the change over time

The holdout MAE was 38.1% higher than the $82.94 measured during model selection. The following checks describe the frozen forecasts after scoring.

- The median signed percentage error moved from −0.92% in September to −3.50% in October. The daily median was negative on all 61 days and reached −4.37% on October 31.
- In October, at least 97% of loads in each equipment category were underpredicted. Among loads with complete, positive inputs, 97.6% were underpredicted.
- Of 1,785 pickup-to-delivery routes present in both months, 1,629 had a lower median signed percentage error in October. The median change across those recurring routes was −2.62 percentage points. Changes in route mix alone are unlikely to explain the pattern.
- All holdout cities had prior data, and only 22 loads lacked a directional route in the filtered fit. This split provides limited evidence about new cities. See the [geographic tests](model_selection.md) for that risk.

The broad downward shift is a forecast risk. Its cause and persistence are uncertain. The reported results use the original settings and rates with no adjustment based on the observed errors. Any revision informed by these findings would require fresh data for an independent performance estimate. Spotter scores the separate November–December submission.

## Reproduction

From the project root with the Step 9 dependencies installed, run the following commands.

```bash
python -m unittest -v test_tuning test_ensemble test_holdout
python evaluate_holdout.py
```

The evaluator checks the Step 10 configuration, records a fingerprint of both sets of predictions before reading prices, and saves only aggregate results under `reports/holdout/`. Open `holdout_drift.png` for daily signed errors. The band shows the middle half of each day's load errors. Package versions and numeric libraries can affect the last digits of forecasts.
