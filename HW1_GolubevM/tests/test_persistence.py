import pickle
import numpy as np


def test_pickle_roundtrip(trained_pipeline, tmp_path):
    model, X_test = trained_pipeline
    path = tmp_path / "model.pkl"
    with open(path, "wb") as f:
        pickle.dump(model, f)

    with open(path, "rb") as f:
        loaded = pickle.load(f)

    preds_orig = model.predict(X_test)
    preds_loaded = loaded.predict(X_test)
    assert np.allclose(preds_orig, preds_loaded)
