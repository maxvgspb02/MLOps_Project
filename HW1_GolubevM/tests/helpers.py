import io

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import GradientBoostingRegressor


NUMERIC_FEATURES = [
    "accommodates", "bathrooms", "bedrooms", "beds",
    "lat", "lon", "bath_per_bed", "bed_per_accommodate",
    "rooms", "accommodates_squared", "minimum_nights",
]
CATEGORICAL_FEATURES = [
    "neighbourhood_cleansed", "property_type", "room_type",
]


def prepare_data(df: pd.DataFrame):
    q99 = df["price"].quantile(0.99)
    df = df[df["price"] <= q99].reset_index(drop=True)

    df["lat"] = (df["latitude"] // 0.25 * 0.25).round(2)
    df["lon"] = (df["longitude"] // 0.25 * 0.25).round(2)
    df["bath_per_bed"] = df["bathrooms"] / df["bedrooms"].clip(lower=0.5)
    df["bed_per_accommodate"] = df["beds"] / df["accommodates"].clip(lower=1)
    df["rooms"] = df["bedrooms"] + df["bathrooms"]
    df["accommodates_squared"] = df["accommodates"] ** 2

    target = np.log1p(df["price"])
    feature_cols = [
        c for c in df.columns
        if c not in ["listing_id", "snapshot_date", "latitude", "longitude", "price"]
    ]
    X = df[feature_cols]
    y = target

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    y_test_raw = np.expm1(y_test)
    return X_train, X_test, y_train, y_test, y_test_raw


def build_pipeline(params: dict | None = None) -> Pipeline:
    params = params or dict(
        n_estimators=10, max_depth=3, learning_rate=0.1,
        min_samples_leaf=2, subsample=0.8, max_features="sqrt",
        random_state=42,
    )
    num_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop="if_binary")),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", num_transformer, NUMERIC_FEATURES),
        ("cat", cat_transformer, CATEGORICAL_FEATURES),
    ])
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", GradientBoostingRegressor(**params)),
    ])


def mock_s3_client(df: pd.DataFrame):
    class _FakeS3:
        def get_object(self, Bucket=None, Key=None):
            buf = io.StringIO()
            df.to_csv(buf, index=False)
            return {"Body": io.BytesIO(buf.getvalue().encode())}
    return _FakeS3()
