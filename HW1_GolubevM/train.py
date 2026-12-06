# train.py
import os
import pickle
import boto3
import pandas as pd
import numpy as np
from dotenv import load_dotenv

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def main():
    load_dotenv()
    
    s3 = boto3.client(
        "s3",
        endpoint_url = "https://storage.yandexcloud.net",
        aws_access_key_id = os.getenv("access_key"),
        aws_secret_access_key = os.getenv("secret_key"),
        region_name="ru-central1",
    )
    
    S3_BUCKET = "mlops26-course-bucket"
    S3_KEY = "prepared/train.csv"
    
    response = s3.get_object(Bucket=S3_BUCKET, Key=S3_KEY)
    df = pd.read_csv(response['Body'])

    q99 = df['price'].quantile(0.99)
    df = df[df['price'] <= q99].reset_index(drop=True)
    
    df['lat'] = (df['latitude'] // 0.25 * 0.25).round(2)
    df['lon'] = (df['longitude'] // 0.25 * 0.25).round(2)
    df['bath_per_bed'] = df['bathrooms'] / df['bedrooms'].clip(lower=0.5)
    df['bed_per_accommodate'] = df['beds'] / df['accommodates'].clip(lower=1)
    df['rooms'] = df['bedrooms'] + df['bathrooms']
    df['accommodates_squared'] = df['accommodates'] ** 2

    target = np.log1p(df['price'])
    feature_cols = [c for c in df.columns if c not in ['listing_id', 'snapshot_date', 'latitude', 'longitude', 'price']]
    X = df[feature_cols]
    y = target

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    y_test_raw = np.expm1(y_test)

    numeric_features = ['accommodates', 'bathrooms', 'bedrooms', 'beds',
                        'lat', 'lon', 'bath_per_bed', 'bed_per_accommodate',
                        'rooms', 'accommodates_squared', 'minimum_nights'] # Добавили сюда
    categorical_features = ['neighbourhood_cleansed', 'property_type', 'room_type']

    num_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])

    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False, drop='if_binary')),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', num_transformer, numeric_features),
        ('cat', cat_transformer, categorical_features),
    ])

    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', GradientBoostingRegressor(
            n_estimators=500, max_depth=4, learning_rate=0.03, min_samples_leaf=20,
            subsample=0.8, max_features='sqrt', random_state=42,
        ))
    ])

    model.fit(X_train, y_train)

    y_pred_log = model.predict(X_test)
    y_pred = np.expm1(y_pred_log)
    mae = mean_absolute_error(y_test_raw, y_pred)
    r2 = r2_score(y_test_raw, y_pred)
    print(f'MAE : {mae:.2f}')
    print(f'R2 : {r2:.4f}')

    os.makedirs('/app/models', exist_ok=True)
    model_path = '/app/models/model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Модель сохранена в {model_path}")

if __name__ == "__main__":
    main()