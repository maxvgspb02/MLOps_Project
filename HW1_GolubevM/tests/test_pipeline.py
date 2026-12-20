import numpy as np

def test_pipeline_transformations(trained_pipeline):
    model, X_test = trained_pipeline
    transformed = model.named_steps["preprocessor"].transform(X_test)
    assert transformed.shape[0] == len(X_test)
    assert transformed.shape[1] > 0
    assert not np.isnan(transformed).all()


def test_pipeline_predictions_count(trained_pipeline):
    model, X_test = trained_pipeline
    preds = model.predict(X_test)
    assert preds.shape == (len(X_test),)
    assert not np.isnan(preds).any()


def test_pipeline_predict_single_row(trained_pipeline):
    model, X_test = trained_pipeline
    preds = model.predict(X_test.iloc[:1])
    assert preds.shape == (1,)
