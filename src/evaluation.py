"""Metrics and experiment orchestration."""

import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

from .config import CV_FOLDS, RANDOM_STATE, RESULT_DIR, TEST_SIZE
from .data_loading import SPECS, load_dataset
from .models import build_models, parameter_grids

METRICS = ["accuracy", "precision", "recall", "f1", "auc", "auprc"]


def metric_values(y, pred, proba):
    binary = len(np.unique(y)) == 2
    average = "binary" if binary else "macro"
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, average=average, zero_division=0),
        "recall": recall_score(y, pred, average=average, zero_division=0),
        "f1": f1_score(y, pred, average=average, zero_division=0),
        "auc": roc_auc_score(y, proba) if binary else np.nan,
        "auprc": average_precision_score(y, proba) if binary else np.nan,
    }


def _cv_scores(model, X, y, cv):
    values = {m: [] for m in METRICS}
    for train_idx, valid_idx in cv.split(X, y):
        fitted = clone(model).fit(X.iloc[train_idx], y.iloc[train_idx])
        pred = fitted.predict(X.iloc[valid_idx])
        proba = fitted.predict_proba(X.iloc[valid_idx])[:, 1]
        for key, value in metric_values(y.iloc[valid_idx], pred, proba).items():
            values[key].append(value)
    out = {}
    for key, vals in values.items():
        out[f"cv_{key}_mean"] = float(np.nanmean(vals))
        out[f"cv_{key}_std"] = float(np.nanstd(vals, ddof=1))
    return out


def evaluate_dataset(dataset_id, tune=True, corrected=True):
    """Compare models using training folds and one untouched test split.

    Grid search selects settings on the training folds; the held-out test is the
    independent final check of those selected settings.
    """
    X, y, spec = load_dataset(dataset_id, corrected=corrected)
    if not spec.binary or spec.status != "included":
        return pd.DataFrame()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, model in build_models(X).items():
        params = {}
        if tune:
            search = GridSearchCV(
                model,
                parameter_grids().get(name, {}),
                scoring="roc_auc",
                cv=cv,
                n_jobs=-1,
                refit=True,
            )
            search.fit(X_train, y_train)
            fitted = search.best_estimator_
            params = search.best_params_
        else:
            fitted = model.fit(X_train, y_train)
        # Summarize the selected settings, not the untuned defaults.
        cv_result = _cv_scores(fitted, X_train, y_train, cv)
        pred = fitted.predict(X_test)
        proba = fitted.predict_proba(X_test)[:, 1]
        test_values = metric_values(y_test, pred, proba)
        rows.append(
            {
                "dataset": dataset_id,
                "dataset_name": spec.name,
                "model": name,
                "rows": len(X),
                "features": X.shape[1],
                **cv_result,
                **{f"test_{k}": v for k, v in test_values.items()},
                "best_params": json.dumps(params, default=str),
            }
        )
    return pd.DataFrame(rows)


def best_counts(results, metric_prefix="test_"):
    """Count tied winners per metric and model across datasets."""
    rows = []
    for metric in METRICS:
        col = metric_prefix + metric
        pivot = results.pivot_table(
            index="dataset", columns="model", values=col, aggfunc="first"
        )
        winners = pivot.eq(pivot.max(axis=1), axis=0)
        counts = winners.sum().rename("best_count").reset_index()
        counts["metric"] = metric
        rows.append(counts)
    return pd.concat(rows, ignore_index=True)


def relative_performance_index(results, metric_prefix="test_"):
    """RPI as the normalized sum of distance above each dataset minimum.

    This preserves the paper's stated idea while making the scale explicit:
    100 means the model is best on every available dataset for that metric.
    """
    rows = []
    for metric in METRICS:
        col = metric_prefix + metric
        pivot = results.pivot_table(
            index="dataset", columns="model", values=col, aggfunc="first"
        )
        score = pivot.sub(pivot.min(axis=1), axis=0).sum(axis=0)
        denom = (pivot.max(axis=1) - pivot.min(axis=1)).sum()
        rpi = (score / denom * 100) if denom else score * 0
        rows.extend(
            {"metric": metric, "model": k, "rpi": float(v)} for k, v in rpi.items()
        )
    return pd.DataFrame(rows)


def run_all(tune=True, corrected=True, dataset_ids=None):
    ids = list(SPECS) if dataset_ids is None else dataset_ids
    frames = []
    for dataset_id in ids:
        print(f"Evaluating {dataset_id}...")
        try:
            frame = evaluate_dataset(dataset_id, tune=tune, corrected=corrected)
            if not frame.empty:
                frames.append(frame)
        except Exception as exc:
            print(f"Skipped {dataset_id}: {type(exc).__name__}: {exc}")
    result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    RESULT_DIR.mkdir(exist_ok=True)
    suffix = "corrected" if corrected else "uncorrected"
    result.to_csv(RESULT_DIR / f"metrics_{suffix}.csv", index=False)
    if not result.empty:
        best_counts(result).to_csv(
            RESULT_DIR / f"best_counts_{suffix}.csv", index=False
        )
        relative_performance_index(result).to_csv(
            RESULT_DIR / f"rpi_{suffix}.csv", index=False
        )
    return result
