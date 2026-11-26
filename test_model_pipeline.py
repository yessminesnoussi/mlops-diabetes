"""Tests unitaires de model_pipeline.py."""

import numpy as np
import pandas as pd

from model_pipeline import (
    classify_icd9,
    load_model,
    predict_model,
    save_model,
    train_model,
)


def make_data(n=60):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    y = pd.Series(rng.integers(0, 3, size=n))
    return X, y


def test_classify_icd9_categories():
    assert classify_icd9("250.83") == 3
    assert classify_icd9("428") == 7
    assert classify_icd9("V57") == 18
    assert classify_icd9("E880") == 19
    assert classify_icd9(None) == 0
    assert classify_icd9("abc") == 0


def test_train_and_predict_shape():
    X, y = make_data()
    model = train_model(X, y, n_estimators=5)
    result = predict_model(model, X, n_rows=7)
    assert len(result) == 7
    assert set(result["prediction"]).issubset({0, 1, 2})


def test_save_and_load_roundtrip(tmp_path):
    X, y = make_data()
    model = train_model(X, y, n_estimators=5)
    path = tmp_path / "model.joblib"
    save_model(model, path)
    loaded = load_model(path)
    assert (loaded.predict(X) == model.predict(X)).all()
