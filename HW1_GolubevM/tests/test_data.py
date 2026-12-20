import pandas as pd

from tests.helpers import prepare_data, mock_s3_client

def test_prepare_data_shapes(small_df):
    X_train, X_test, y_train, y_test, y_test_raw = prepare_data(small_df)

    q99 = small_df["price"].quantile(0.99)
    n_after_filter = (small_df["price"] <= q99).sum()

    assert len(X_train) + len(X_test) == n_after_filter
    assert len(y_train) + len(y_test) == n_after_filter
    assert len(X_test) == len(y_test) == len(y_test_raw)

def test_prepare_data_features(small_df):
    X_train, X_test, y_train, y_test, y_test_raw = prepare_data(small_df)
    X = pd.concat([X_train, X_test])
    for col in ["lat", "lon", "bath_per_bed", "bed_per_accommodate",
                "rooms", "accommodates_squared"]:
        assert col in X.columns, f"Не найдена колонка {col}"


def test_prepare_data_target(small_df):
    _, _, _, _, y_test_raw = prepare_data(small_df)
    assert (y_test_raw > 0).all()
    assert y_test_raw.min() >= small_df["price"].min() - 1e-6
    assert y_test_raw.max() <= small_df["price"].max() + 1e-6


def test_mock_s3_read(small_df):
    s3 = mock_s3_client(small_df)
    response = s3.get_object(Bucket="b", Key="k")
    df = pd.read_csv(response["Body"])
    assert len(df) == len(small_df)
    assert list(df.columns) == list(small_df.columns)
