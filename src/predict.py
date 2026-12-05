"""Train/load one saved model and produce a decision-support prediction."""

import argparse

import joblib

from .config import MODEL_DIR
from .data_loading import load_dataset
from .models import build_models


def train_and_save(dataset_id="D9", model_name="stacking"):
    X, y, _ = load_dataset(dataset_id)
    model = build_models(X)[model_name].fit(X, y)
    MODEL_DIR.mkdir(exist_ok=True)
    path = MODEL_DIR / f"{dataset_id}_{model_name}.joblib"
    joblib.dump(model, path)
    return path


def predict(dataset_id, values, model_name="stacking"):
    path = MODEL_DIR / f"{dataset_id}_{model_name}.joblib"
    if not path.exists():
        train_and_save(dataset_id, model_name)
    model = joblib.load(path)
    X, _, _ = load_dataset(dataset_id)
    frame = X.iloc[[0]].copy()
    for column in X.columns:
        frame[column] = values.get(column)
    probability = float(model.predict_proba(frame)[0, 1])
    level = (
        "low" if probability < 0.33 else "moderate" if probability < 0.66 else "high"
    )
    return {
        "probability": probability,
        "risk_level": level,
        "model": model_name,
        "dataset": dataset_id,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("--model", default="stacking")
    p.add_argument("--train", action="store_true")
    a = p.parse_args()
    if a.train:
        print(train_and_save(a.dataset, a.model))


if __name__ == "__main__":
    main()
