import numpy as np
import pandas as pd

from src import data_loading
from src.data_loading import dataset_inventory, load_dataset
from src.explain import patient_factors, top_factors
from src.models import build_models


def test_inventory_has_all_dataset_ids():
    inv = dataset_inventory()
    assert set(inv["dataset"]) == {f"D{i}" for i in range(1, 17)}


def test_inventory_duplicate_count_includes_target():
    X, y, _ = load_dataset("D10", corrected=False)
    expected = pd.concat([X, y.rename("target")], axis=1).duplicated().sum()
    inventory = dataset_inventory().set_index("dataset")
    assert inventory.loc["D10", "duplicates"] == expected


def test_missing_cleveland_target_is_dropped(monkeypatch):
    raw = pd.DataFrame({"num": [0, 1, None], "measurement": [10, 20, 30]})
    monkeypatch.setattr(data_loading, "_read", lambda dataset_id, spec: raw)

    X, y, _ = load_dataset("D2", corrected=False)

    assert X["measurement"].tolist() == [10, 20]
    assert y.tolist() == [0, 1]


def test_pipeline_fits_and_probability_is_valid():
    X, y, _ = load_dataset("D9")
    model = build_models(X)["stacking"].fit(X, y)
    p = model.predict_proba(X.iloc[:8])
    assert p.shape == (8, 2)
    assert np.all((p >= 0) & (p <= 1))
    assert np.allclose(p.sum(axis=1), 1)


def test_preprocessor_handles_unseen_categories():
    X, y, _ = load_dataset("D8")
    train_X = X.iloc[:-10].copy()
    test_X = X.iloc[-10:].copy()
    test_X.loc[test_X.index[0], "Gender"] = "unseen category"

    model = build_models(X)["logistic"].fit(train_X, y.iloc[:-10])
    probabilities = model.predict_proba(test_X)

    assert probabilities.shape == (10, 2)
    assert np.all((probabilities >= 0) & (probabilities <= 1))


def test_preprocessing_is_inside_pipeline():
    X, _, _ = load_dataset("D9")
    model = build_models(X)["random_forest"]
    assert "preprocess" in model.named_steps
    assert "model" in model.named_steps


def test_target_not_in_features():
    X, _, spec = load_dataset("D9")
    assert spec.target not in X.columns


def test_explanations_accept_read_only_cached_data():
    X, y, _ = load_dataset("D9")
    model = build_models(X)["logistic"].fit(X.iloc[:-60], y.iloc[:-60])
    test_X = X.iloc[-60:].copy()
    test_y = y.iloc[-60:].copy()
    patient = test_X.iloc[[0]].copy()
    test_X.to_numpy(copy=False).setflags(write=False)
    test_y.to_numpy(copy=False).setflags(write=False)
    patient.to_numpy(copy=False).setflags(write=False)

    global_factors = top_factors(model, test_X, test_y, n=3)
    personal_factors = patient_factors(model, test_X, patient, n=3)

    assert len(global_factors) == 3
    assert np.isfinite(global_factors["importance"]).all()
    assert len(personal_factors) == 3
