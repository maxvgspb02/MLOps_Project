import os
import pickle

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("SKIP_MODEL_LOAD", "1")


@pytest.fixture
def small_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 30
    return pd.DataFrame({
        "listing_id": range(1, n + 1),
        "snapshot_date": ["2026-03-21"] * n,
        "latitude": rng.uniform(51.3, 51.6, n),
        "longitude": rng.uniform(-0.3, 0.2, n),
        "accommodates": rng.integers(1, 6, n),
        "bathrooms": rng.choice([1.0, 2.0], n),
        "bedrooms": rng.choice([1.0, 2.0, 3.0], n),
        "beds": rng.choice([1.0, 2.0, 3.0], n),
        "minimum_nights": rng.integers(1, 5, n),
        "neighbourhood_cleansed": rng.choice(["A", "B", "C"], n),
        "property_type": rng.choice(["Apartment", "House"], n),
        "room_type": rng.choice(["Entire home/apt", "Private room"], n),
        "price": rng.uniform(50, 500, n),
    })


@pytest.fixture
def trained_pipeline(small_df):
    from tests.helpers import build_pipeline, prepare_data
    X_train, X_test, y_train, y_test, y_test_raw = prepare_data(small_df)
    model = build_pipeline()
    model.fit(X_train, y_train)
    return model, X_test


@pytest.fixture
def tmp_model_pkl(tmp_path, trained_pipeline):
    model, _ = trained_pipeline
    path = tmp_path / "model.pkl"
    with open(path, "wb") as f:
        pickle.dump(model, f)
    return path
