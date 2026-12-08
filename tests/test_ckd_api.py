import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.testclient import TestClient

from backend.app.database import get_db
from backend.app.models import User
from backend.app.routers.ckd import (
    ckd_request_validation_exception_handler,
    get_ckd_research_service,
    router,
)
from backend.app.security import create_access_token, get_current_user
from backend.app.services.ckd_research_service import CKDResearchService, ckd_research_service
from backend.app.services.ml_service import ml_engine

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = (
    PROJECT_ROOT
    / "ml"
    / "ckd_research"
    / "examples"
    / "inference_sample.json"
)
ARTIFACT_PATH = (
    PROJECT_ROOT
    / "ml"
    / "artifacts"
    / "ckd_research"
    / "ckd_logistic_regression_v1.joblib"
)
MANIFEST_PATH = (
    PROJECT_ROOT / "ml" / "artifacts" / "ckd_research" / "manifest-v1.json"
)


class StubService:
    status = "ready"

    def readiness(self):
        return {
            "status": self.status,
            "ready": self.status == "ready",
            "model_version": "test-version" if self.status == "ready" else None,
            "schema_version": "ckd-uci-24-v1" if self.status == "ready" else None,
        }

    def predict(self, features):
        if self.status == "unavailable":
            raise RuntimeError("The route should return an unavailable error.")
        return {
            "predicted_class": "ckd",
            "ckd_probability": 0.75,
            "model_name": "Test CKD model",
            "model_version": "test-version",
            "schema_version": "ckd-uci-24-v1",
            "disclaimer": "Research model output; not a diagnosis.",
        }


def _sample():
    return json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))


def _client(service, *, authenticate=True):
    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.add_exception_handler(
        RequestValidationError,
        ckd_request_validation_exception_handler,
    )
    app.dependency_overrides[get_ckd_research_service] = lambda: service

    def empty_db():
        yield None

    app.dependency_overrides[get_db] = empty_db
    if authenticate:
        app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(
            id=1, username="test-clinician", is_active=True
        )
    return TestClient(app)


@pytest.mark.skipif(
    not ARTIFACT_PATH.is_file(),
    reason="The versioned CKD artifact must be provisioned for this integration test.",
)
def test_authenticated_api_uses_real_versioned_artifact_without_legacy_fallback(
    monkeypatch,
):
    service = CKDResearchService(ARTIFACT_PATH, MANIFEST_PATH)
    service.load()
    assert service.status == "ready", service.error
    monkeypatch.setattr(
        ml_engine,
        "_fallback_analytical_inference",
        lambda *args, **kwargs: pytest.fail("Legacy fallback must not be called."),
    )

    response = _client(service).post(
        "/api/ckd/predictions",
        json={"features": _sample()},
    )

    assert response.status_code == 200
    assert response.json() == {
        "predicted_class": "ckd",
        "ckd_probability": pytest.approx(0.9998109086801588),
        "model_name": "Logistic Regression",
        "model_version": "ckd-uci336-logistic-regression-v1",
        "schema_version": "ckd-uci-24-v1",
        "disclaimer": "Research model output; not a diagnosis.",
    }


@pytest.mark.parametrize(
    "mutate",
    [
        lambda features: features.pop("age"),
        lambda features: features.update({"extra": 1}),
        lambda features: features.update({"pc": "unknown"}),
        lambda features: features.update({"age": 48.5}),
        lambda features: features.update({"age": 0}),
        lambda features: features.update({"age": 121}),
        lambda features: features.update({"bp": 0}),
        lambda features: features.update({"bp": -1}),
        lambda features: features.update({"al": -1}),
        lambda features: features.update({"al": 6}),
        lambda features: features.update({"al": 1.5}),
        lambda features: features.update({"su": -1}),
        lambda features: features.update({"su": 6}),
        lambda features: features.update({"su": 1.5}),
        lambda features: features.update({"sod": float("inf")}),
        lambda features: features.update({"bgr": float("nan")}),
    ],
)
def test_prediction_api_returns_422_for_invalid_features(mutate):
    features = _sample()
    mutate(features)

    response = _client(StubService()).post(
        "/api/ckd/predictions",
        content=json.dumps({"features": features}, allow_nan=True),
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422


def test_prediction_api_accepts_al_and_su_zero_and_five():
    features = _sample()
    features.update({"al": 0, "su": 5})

    response = _client(StubService()).post(
        "/api/ckd/predictions",
        json={"features": features},
    )

    assert response.status_code == 200


def test_prediction_api_returns_401_without_authentication():
    response = _client(StubService(), authenticate=False).post(
        "/api/ckd/predictions",
        json={"features": _sample()},
    )

    assert response.status_code == 401


def test_prediction_api_preserves_inactive_user_forbidden_response():
    class InactiveUserQuery:
        def filter(self, _criteria):
            return self

        def first(self):
            return SimpleNamespace(is_active=False)

    class InactiveUserSession:
        def query(self, model):
            assert model is User
            return InactiveUserQuery()

    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.dependency_overrides[get_ckd_research_service] = lambda: StubService()

    def inactive_db():
        yield InactiveUserSession()

    app.dependency_overrides[get_db] = inactive_db
    token = create_access_token({"sub": "inactive-user"})

    response = TestClient(app).post(
        "/api/ckd/predictions",
        headers={"Authorization": f"Bearer {token}"},
        json={"features": _sample()},
    )

    assert response.status_code == 403


@pytest.mark.parametrize(
    ("state", "expected_status"),
    [("unavailable", "unavailable"), ("incompatible", "incompatible")],
)
def test_readiness_distinguishes_unavailable_and_incompatible(
    state, expected_status
):
    service = StubService()
    service.status = state

    response = _client(service).get("/api/ckd/readiness")

    assert response.status_code == 200
    assert response.json()["status"] == expected_status
    assert response.json()["ready"] is False


def test_unavailable_model_returns_503_and_does_not_use_legacy_fallback(
    monkeypatch, tmp_path
):
    service = CKDResearchService(
        tmp_path / "missing.joblib",
        tmp_path / "manifest.json",
    )
    service.load()
    monkeypatch.setattr(
        ml_engine,
        "_fallback_analytical_inference",
        lambda *args, **kwargs: pytest.fail("Legacy fallback must not be called."),
    )

    response = _client(service).post(
        "/api/ckd/predictions",
        json={"features": _sample()},
    )

    assert response.status_code == 503


def test_incompatible_manifest_returns_503_without_legacy_fallback(
    monkeypatch, tmp_path
):
    artifact = tmp_path / ARTIFACT_PATH.name
    artifact.write_bytes(b"not a model; schema validation must fail first")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest["feature_names"][0] = "unexpected"
    manifest_path = tmp_path / "manifest-v1.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    service = CKDResearchService(artifact, manifest_path)
    service.load()
    monkeypatch.setattr(
        ml_engine,
        "_fallback_analytical_inference",
        lambda *args, **kwargs: pytest.fail("Legacy fallback must not be called."),
    )

    response = _client(service).post(
        "/api/ckd/predictions",
        json={"features": _sample()},
    )

    assert response.status_code == 503


def test_unexpected_inference_error_returns_generic_500():
    class FailingService(StubService):
        def predict(self, features):
            raise RuntimeError("internal detail must not be exposed")

    response = _client(FailingService()).post(
        "/api/ckd/predictions",
        json={"features": _sample()},
    )

    assert response.status_code == 500
    assert "internal detail" not in response.text


def test_ckd_router_is_registered_on_application():
    from backend.app.main import app

    paths = set(app.openapi()["paths"])
    assert "/api/ckd/predictions" in paths
    assert "/api/ckd/readiness" in paths
