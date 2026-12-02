# Turbofan Remaining Life

## Problem
This project builds a machine learning classifier to predict imminent engine failure using the NASA C-MAPSS turbofan dataset. The model analyzes multi-sensor telemetry from operating engines to identify those within 30 cycles of failure, so maintenance can be scheduled proactively rather than reactively.

## Dataset
NASA C-MAPSS (FD001 subset), covering the operational lifetime of 100 simulated turbofan engines.
Source: https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data

Note: the `data/` folder is gitignored, so it is not included in this repo. Download the dataset from the link above and place the `train_FD001.txt`, `test_FD001.txt`, and `RUL_FD001.txt` files in a `data/` folder at the project root.

## Setup
Requires pandas, numpy, scikit-learn, and matplotlib (see `requirements.txt`). Install with:

```
pip install -r requirements.txt
```

The notebooks must be run in order (`01`, `02`, `03`), as each one generates data that the next depends on.

## Approach
1. Explored the data and removed missing values and zero-variation sensors.
2. Labeled each cycle as failing if the engine had 30 or fewer cycles of remaining useful life (RUL), and healthy otherwise.
3. Split the data with GroupKFold to prevent leakage across engines.
4. Trained five models and tuned each with a grid search (`GridSearchCV`), comparing them on F2 score and tuning time.
5. Retrained the selected model on all 100 training engines and evaluated it once on NASA's held-out test set.

## Cross-Validation Results
All models were tuned by grid search with 5-fold GroupKFold, optimizing F2.

| Model                                  | F2 score | Spread (std) | Tuning time |
|----------------------------------------|----------|--------------|-------------|
| Logistic Regression                    | 0.8923   | 0.0103       | 45.6s       |
| K-Nearest Neighbors                    | 0.8449   | 0.0332       | 10.9s       |
| Support Vector Classifier (radial)     | 0.8978   | 0.0129       | 15m 50.6s   |
| Random Forest Classifier               | 0.8730   | 0.0238       | 5m 26.3s    |
| Histogram Gradient Boosting Classifier | 0.895    | 0.0185       | 1m 24.6s    |

There was a three-way tie between Logistic Regression, the Support Vector Classifier (SVC), and the Histogram Gradient Boosting Classifier. The differences between their scores were smaller than the fold-to-fold spread, so they were effectively tied. However, the SVC took significantly longer to tune than the other two, making Logistic Regression and Histogram Gradient Boosting the winning options. Histogram Gradient Boosting was carried forward as the final model.

Results were produced with scikit-learn 1.8.0 and NumPy 2.4.5, pinned in `requirements.txt` so they reproduce exactly.

## Test Set Results
The final Histogram Gradient Boosting model was retrained on all 100 training engines and scored once on NASA's held-out test set (`test_FD001.txt`). No tuning was done after seeing these results.

**Labeling the test set:** test engines are cut off before failure, so their RUL cannot be calculated from the cycle count alone. `RUL_FD001.txt` gives each engine's true RUL at its last recorded cycle, so each engine's failure cycle is its last recorded cycle plus that value. Each row's RUL is the failure cycle minus the current cycle, labeled with the same 30-cycle rule used in training.

**Rows scored:** every test row was scored, matching how cross-validation scored every row of the held-out engines.

| Metric                                    | Value  |
|-------------------------------------------|--------|
| F2 score                                  | 0.755  |
| Recall                                    | 0.834  |
| Precision                                 | 0.547  |
| Failing rows (prevalence)                 | 332 of 13,096 (2.5%) |
| Baseline F2 (flag every row as failing)   | 0.115  |

Confusion matrix:

|                      | Predicted healthy | Predicted failing |
|----------------------|-------------------|-------------------|
| **Actually healthy** | 12,535            | 229               |
| **Actually failing** | 55                | 277               |

**Where the errors fall:**
- **Missed failures (55):** all had at least 18 cycles of remaining life (median 27). No engine within 17 cycles of failure went unflagged.
- **False alarms (229):** median of 43 cycles remaining, so most were early warnings just outside the 30-cycle window. A small number were flagged much earlier, up to 126 cycles before failure.

**Why the test F2 is lower than cross-validation:** in training, every engine runs to failure, so about 15% of rows are failing. In the test set, engines are cut off early and only 2.5% of rows are failing. With failures that rare, the same false-alarm rate (1.8% of healthy rows) makes up a larger share of all flags, which lowers precision and therefore F2.

## Key Decisions
**GroupKFold over a standard train/test split:** because each engine is measured many times, an engine's measurements appearing in both training and validation data would be a form of leakage. GroupKFold avoids this by keeping all of an engine's measurements entirely in either training or validation.

**F2 score over F1:** identifying every failing engine matters more than avoiding the occasional false alarm, since a missed failure is far more dangerous than a false positive. Prioritizing recall over precision is captured by the F2 score (beta = 2), which weighs both recall and precision while favoring recall.

**Excluding SVC from the winners:** its small scoring advantage was within the fold-to-fold spread and not statistically meaningful, so it was not worth its dramatically longer runtime.

**Scoring the test set once:** the test set was used only for the final evaluation, after all model and hyperparameter choices were made, so the test score is an unbiased estimate of performance on unseen engines.

## Project Structure
```
├── data/                  (gitignored, add dataset here)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_labeling_and_baseline.ipynb
│   └── 03_models_and_tuning.ipynb
├── src/
│   └── model_selection.py
├── requirements.txt
└── README.md
```
