# Model Evaluation Metrics

A practical run-through of the metrics used to judge regression, binary classification, multi-class classification, and multi-label classification models — implemented on small Titanic-based examples so each metric has real numbers to look at, not just formulas.

## Regression metrics

Predicting `fare` from `age` alone (deliberately a weak model, to make the metrics' behavior obvious):

- **MSE** — penalizes large errors heavily, useful when big mistakes matter more than small ones
- **MAE** — the average absolute error, more robust to outliers than MSE since it doesn't square anything
- **MAPE** — expresses error as a percentage; it came out as `inf` here, which is itself a useful lesson — MAPE breaks down whenever the true value is 0 (division by zero), which happens with `fare`
- **R²** — came out at ~0.004, essentially no fit at all, which makes sense since age alone barely explains fare

## Classification metrics

**Binary** — predicting `survived` from age, sex, and class: precision, recall, and F1 computed and compared, with a note on what each one is actually answering (precision = "of what I predicted positive, how much was right", recall = "of what was actually positive, how much did I catch").

**Multi-class** — predicting passenger class (`pclass`) instead: precision and recall computed *per class*, since a model can be great at spotting 1st class passengers and terrible at 2nd class, and a single averaged number would hide that.

**Averaging strategies** — macro, micro, and weighted F1-score computed side by side on the same predictions, to show how differently they can read depending on class imbalance:
- Macro treats every class equally, regardless of size
- Micro aggregates globally across all predictions
- Weighted accounts for how many samples are actually in each class

**Multi-label** — a small synthetic example (players who may simultaneously be a national team member, have a heart condition, have a knee injury, and/or have been team captain) to show why standard accuracy doesn't work well once a single sample can belong to more than one label at once.

## Why this matters

Picking the wrong metric can make a bad model look good, or a good model look bad — R² near zero and MAPE blowing up to infinity in the same notebook are both good reminders that the metric has to fit the problem, not just be the first one that comes to mind.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook model_evaluation_metrics.ipynb
```

Dataset loads directly via `seaborn.load_dataset('titanic')` — no download needed.

## Stack

pandas, numpy, scikit-learn, seaborn
