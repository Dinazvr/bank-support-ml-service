import pytest
from fastapi.testclient import TestClient
from unittest.mock import Mock
from app.main import app

@pytest.fixture
def client(monkeypatch):
    model = Mock()
    model.predict.return_value = ["cards"]

    monkeypatch.setattr(
        "app.main.load_model",
        lambda: (model, "test-version")
    )

    with TestClient(app) as client:
        yield client

def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_version(client):
    response = client.get("/version")

    assert response.status_code == 200
    assert response.json() == {
        "model_version": "test-version"
    }

def test_predict(client):
    response = client.post(
        "/predict",
        json={"text": "Не работает банковская карта"}
    )

    assert response.status_code == 200

    result = response.json()

    assert result["category"] == "cards"
    assert result["model_version"] == "test-version"
    assert result["request_id"]

@pytest.mark.parametrize("data", [
    {"text": ""},
    {"text": "   "},
    {"text": "123456"},
    {"text": "*&%$#@"},
    {"text": None},
    {"text": 123},
    {},
])
def test_invalid_predict(client, data):
    response = client.post("/predict", json=data)

    assert response.status_code == 422

@pytest.mark.parametrize("data", [
    {"text": ""},
    {"text": "   "},
    {"text": "123456"},
    {"text": "*&%$#@"},
    {"text": None},
    {"text": 123},
    {},
    {"text": "а" * 501},
    {"text": "а" * 10000},
])
def test_invalid_predict(client, data):
    response = client.post("/predict", json=data)

    assert response.status_code == 422
    assert response.headers["X-Request-ID"]

    client.app.state.model.predict.assert_not_called()

def test_private_data_not_in_error(client):
    private_data = "TEST_PRIVATE_12345"
    response = client.post("/predict", json={"text": [private_data]})
    
    assert response.status_code == 422
    assert private_data not in response.text
    assert response.headers["X-Request-ID"]

    client.app.state.model.predict.assert_not_called()