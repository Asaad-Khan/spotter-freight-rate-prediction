# Freight rate prediction

**[Validation predictions (CSV)](validation_predictions.csv)** · 12,000 loads for November and December 2025, in template order.

A Ridge and LightGBM ensemble predicts the total freight rate for each truckload in US dollars. On **9,523 September–October 2025 loads**, its mean absolute error (MAE) was **$114.56 per load**, 27.1% lower than the Ridge baseline. I trained both models once on January–August data for this comparison.

The main risk was underpricing. In October, **97.4% of predictions** fell below the posted rate. I kept the [original configuration](configs/step10_model.json) because [calendar adjustments](docs/drift_investigation.md) gave inconsistent results on earlier months.

[Run the model](#reproduce-the-results) · [Review the split](#validation-design) · [Explore the model](#how-a-load-is-priced) · [December chart](#december-chart)

## Validation design

The [chronological splits](validation.py) mirror the two-month submission horizon. MAE gives each dollar of error equal weight. Every scheduled load contributes to its period’s score, including extreme rates.

| Purpose | Training history in 2025 | Prediction period | Loads predicted | MAE per load |
|---|---|---|---:|---:|
| Model selection | January–April | May–June | 9,696 | $84.75 |
| Model selection | January–June | July–August | 9,671 | $81.13 |
| **Frozen holdout** | **January–August** | **September–October** | **9,523** | **$114.56** |
| Final refit | January–October | November–December | 12,000 | Hidden |

The [holdout evaluator](evaluate_holdout.py) saves a fingerprint of both models’ predictions before reading outcomes. The Ridge baseline averaged $157.04 in absolute error. The ensemble’s 96 largest misses accounted for 45.4% of its total absolute error. The [holdout analysis](docs/holdout_results.md) compares errors by month and on recurring routes.

![Daily median percentage error stayed negative throughout the holdout and reached −4.37% on October 31.](docs/figures/holdout_drift.png)

## Reproduce the results

Use 64-bit Python 3.12 or 3.13. A CPU is sufficient. From the repository root, create `data/` and copy in the four files supplied by Spotter. Replace any hyphens in the filenames with underscores. The source data and local backups are excluded from the repository.

| Local path | Expected contents |
|---|---|
| `data/train_test.csv` | 48,000 labeled loads |
| `data/validation.csv` | 12,000 unlabeled loads |
| `data/validation_predictions_template.csv` | The same 12,000 IDs in submission order |
| `data/december_chart_inputs.csv` | One fixed shipment for each day in December |

Choose the block for your operating system. All 50 tests run without the CSVs. With the files in place, the last three commands audit the inputs, reproduce the holdout comparison and generate predictions. Skip `evaluate_holdout.py` for submission only.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-tuning.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -q

.\.venv\Scripts\python.exe audit_data.py
.\.venv\Scripts\python.exe evaluate_holdout.py
.\.venv\Scripts\python.exe predict_submission.py
```

**Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tuning.txt
python -m pip check
python -m unittest discover -q

python audit_data.py
python evaluate_holdout.py
python predict_submission.py
```

The [submission script](predict_submission.py) fits the selected model once, matches rates by ID and runs [Spotter’s scorer](score.py). It needs no saved weights, tuning runs or earlier reports. Before replacing a CSV, it saves the previous version in `reports/submission/backups/`. This preserves the blank December file.

| Generated file | What to check |
|---|---|
| `reports/holdout/holdout_summary.csv` | Metrics for both models on identical loads |
| `validation_predictions.csv` | Exactly `load_id,predicted_rate` and 12,000 positive rates in template order |
| `data/december_chart_inputs.csv` | All 31 rates filled in place with the other fields preserved |
| `scorer_results/candidate_december.png` | Official December chart for the report |
| `reports/submission/submission_audit.json` | Row counts, package versions and file hashes |

The scorer validates both files and draws the chart. **Only Spotter can measure November–December accuracy.** To recheck saved files without refitting, run this command in the active environment. In PowerShell, replace `python` with `.\.venv\Scripts\python.exe`.

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

## How a load is priced

Route history mattered more than averaging models. In the [development comparison](docs/model_selection.md), adjusting the coordinate model for route direction cut MAE by $3.86 per load. Averaging its estimates with the second model saved a further 20 cents per load.

- **Inputs.** The [quote audit](audit_quote_signal.py) found that the rank correlation between `quote_signal` and dollars per mile flipped from +0.96 in January to −0.96 in April. I excluded the signal and kept IDs out of the predictors. Negative weights become positive. Zero and missing weights use training medians.
- **Training.** Within each training window, the [rate filter](features.py) keeps loads priced between half and twice the median dollars per mile for their equipment and distance band. The final regression fits retained 47,323 of 48,000 loads.
- **Routes.** Two models estimate log dollars per mile. One uses Ridge with smooth curves for location, mileage and weight. The other uses LightGBM to correct Ridge errors. The [ensemble](ensemble.py) adjusts each price using past trips in that direction, gives less weight to routes with few trips and averages the two dollar amounts.
- **New cities.** For 1,447 submission loads with an unseen city, only the coordinate model supplies the price. The holdout had no new cities, so I [tested this choice separately](compare_ensembles.py) by withholding cities during development.

### December chart

The fixed Lexington to Fort Wayne shipment is a 32,000 lb Dry Van load traveling 360 miles. Only the date changes. The average predicted price is $819.45.

The chart input file omits the market index. As with missing indices in the submission, the model uses the mean observed index from other loads on the same date. This assumes same-day market data is available. Only the date and index enter the calculation. If a date lacks observations, the model falls back to historical weekday and then overall medians. See the [December backtest](docs/december_strategy.md) and [final output checks](docs/final_predictions.md).
