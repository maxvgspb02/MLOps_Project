from fastapi.testclient import TestClient
from app import create_app

def _payload():
    return {
        "accommodates": 2,
        "bathrooms": 1.0,
        "bedrooms": 1.0,
        "beds": 1.0,
        "minimum_nights": 1,
        "latitude": 51.434,
        "longitude": -0.161,
        "neighbourhood_cleansed": "Wandsworth",
        "property_type": "Entire serviced apartment",
        "room_type": "Entire home/apt",
    }


def test_root(tmp_model_pkl):
    app = create_app(model_path=str(tmp_model_pkl))
    client = TestClient(app)
    r = client.get("/")
    assert r.status_code == 200
    assert "message" in r.json()


def test_predict_ok(tmp_model_pkl):
    app = create_app(model_path=str(tmp_model_pkl))
    client = TestClient(app)
    r = client.post("/predict", json=_payload())
    assert r.status_code == 200
    body = r.json()
    assert "predicted_price" in body
    assert isinstance(body["predicted_price"], float)


def test_predict_invalid_payload(tmp_model_pkl):
    app = create_app(model_path=str(tmp_model_pkl))
    client = TestClient(app)
    r = client.post("/predict", json={"bad": "data"})
    assert r.status_code == 422
