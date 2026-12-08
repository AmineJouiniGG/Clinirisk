from io import BytesIO

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.routers import skin_cancer
from backend.app.security import get_current_user
from ml.skin_cancer import predict


def create_test_client() -> TestClient:
    app = FastAPI()
    app.include_router(skin_cancer.router, prefix="/api")
    app.dependency_overrides[get_current_user] = lambda: object()
    return TestClient(app)


def test_skin_cancer_upload_returns_model_probabilities(monkeypatch):
    seen = {}

    def fake_predict(image_bytes, config):
        seen["image_bytes"] = image_bytes
        seen["config"] = config
        return {
            "warning": "Research prototype only.",
            "selected_model": "stacking",
            "scores": {"mel": 0.7, "nv": 0.3},
        }

    monkeypatch.setattr(skin_cancer, "predict_image_bytes", fake_predict)

    with create_test_client() as client:
        response = client.post(
            "/api/skin-cancer/predict",
            files={"image": ("lesion.png", b"image bytes", "image/png")},
        )

    assert response.status_code == 200
    assert response.json()["scores"] == {"mel": 0.7, "nv": 0.3}
    assert seen["image_bytes"] == b"image bytes"
    assert seen["config"]["artifacts_dir"].endswith(
        "phase2_class_weights\\inverse_frequency_retry\\artifacts"
    )


def test_skin_cancer_upload_rejects_invalid_image_bytes():
    with create_test_client() as client:
        response = client.post(
            "/api/skin-cancer/predict",
            files={"image": ("lesion.png", b"not an image", "image/png")},
        )

    assert response.status_code == 422
    assert "valid supported image" in response.json()["detail"]


def test_skin_cancer_upload_requires_authentication():
    app = FastAPI()
    app.include_router(skin_cancer.router, prefix="/api")
    with TestClient(app) as client:
        response = client.post(
            "/api/skin-cancer/predict",
            files={"image": ("lesion.png", b"not an image", "image/png")},
        )

    assert response.status_code == 401


def test_predict_image_bytes_decodes_supported_images(monkeypatch):
    buffer = BytesIO()
    Image.new("RGB", (8, 6), color="red").save(buffer, format="PNG")
    monkeypatch.setattr(
        predict,
        "_predict_rgb_image",
        lambda image, config: {"mode": image.mode, "size": image.size},
    )

    result = predict.predict_image_bytes(buffer.getvalue(), {})

    assert result == {"mode": "RGB", "size": (8, 6)}
