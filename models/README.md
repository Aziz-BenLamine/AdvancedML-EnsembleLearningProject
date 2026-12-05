# Saved models — plain-language guide

These `.joblib` files are **trained model packages**. They are binary files, not
Python code, so opening one in a text editor will look like random characters.
The app reads them with `joblib`—you normally do not open or edit them yourself.

## What is inside one file?

Each file contains one complete, already-trained **Stacking pipeline** for one
dataset. It includes the data-preparation steps and the model, so the app can
make a prediction without training it again every time.

Stacking means two models (a Random Forest and Gradient Boosting) make
predictions, then a Logistic Regression model combines those predictions.

## How to read a filename

For example, `D9_stacking.joblib` means:

- `D9`: dataset D9, the Pima diabetes dataset.
- `stacking`: the model method saved for that dataset.
- `.joblib`: the file format used to save and reload the trained Python model.

There is one file per dataset because each dataset has different input fields
and needs its own fitted pipeline.

## Why do all these filenames say `stacking`?

This folder contains models saved for making predictions; it is not a list of
all models used in the experiment. The comparison evaluates four methods:
Logistic Regression (baseline), Random Forest (bagging), Gradient Boosting
(boosting), and Stacking. Their comparison scores are in
`results/metrics_corrected.csv`.

The training command saves Stacking ahead of time because it is the app's
default prediction method. If you choose another method in the app, it trains
that method for the selected dataset and saves a file such as
`D9_random_forest.joblib`. So: **all four are compared; Stacking is just the
one pre-saved for every dataset.**

| File                  | Dataset                |
| --------------------- | ---------------------- |
| `D1_stacking.joblib`  | Heart comprehensive    |
| `D2_stacking.joblib`  | UCI Cleveland heart    |
| `D3_stacking.joblib`  | Heart disease          |
| `D4_stacking.joblib`  | Heart failure          |
| `D5_stacking.joblib`  | Liver disorders        |
| `D6_stacking.joblib`  | Indian liver patient   |
| `D8_stacking.joblib`  | Early-stage diabetes   |
| `D9_stacking.joblib`  | Pima diabetes          |
| `D10_stacking.joblib` | Diabetes 2019          |
| `D11_stacking.joblib` | Diabetic retinopathy   |
| `D12_stacking.joblib` | Chronic kidney         |
| `D13_stacking.joblib` | Chronic kidney numeric |
| `D14_stacking.joblib` | Kidney stone           |

There is no D7 model because that dataset is excluded from the default
comparison for a leakage review. D15 and D16 are multiclass datasets and are
not part of the app's default binary prediction models.

## When are they used?

The app loads the matching file when a dataset is selected. If that file is
missing, the app trains and saves it automatically. To train the full project
again yourself, run this from the project folder:

```bash
python -m src.train
```

These are educational research models, not clinically validated tools.
