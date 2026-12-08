import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pytest

from backend.app.services.ckd_research_service import (
    CKDInputError,
    CKDModelIncompatibleError,
    CKDModelUnavailableError,
    CKDResearchService,
)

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


def _sample():
    return json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))


def _loaded_service():
    service = CKDResearchService(ARTIFACT_PATH, MANIFEST_PATH)
    service.load()
    assert service.status == "ready", service.error
    return service


class StubEstimator:
    classes_ = np.array([0, 1])

    def predict(self, features):
        return np.ones(len(features), dtype=int)

    def predict_proba(self, features):
        return np.tile([0.1, 0.9], (len(features), 1))


def _ready_service():
    service = CKDResearchService(ARTIFACT_PATH, MANIFEST_PATH)
    service.status = "ready"
    service.model = StubEstimator()
    service.manifest = {
        "model_name": "Test CKD model",
        "model_version": "test-version",
        "schema_version": "ckd-uci-24-v1",
    }
    return service


def _write_manifest_case(tmp_path, mutate=None):
    artifact = tmp_path / ARTIFACT_PATH.name
    artifact.write_bytes(b"test artifact")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest["artifact_file"] = artifact.name
    manifest["artifact_sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    if mutate:
        mutate(manifest)
    manifest_path = tmp_path / "manifest-v1.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return artifact, manifest_path


@pytest.mark.skipif(
    not ARTIFACT_PATH.is_file(),
    reason="The versioned CKD artifact must be provisioned for this integration test.",
)
def test_versioned_artifact_loads_and_predicts_ckd_positive_probability():
    service = _loaded_service()

    result = service.predict(_sample())

    assert result["predicted_class"] == "ckd"
    assert result["ckd_probability"] == pytest.approx(0.9998109086801588)
    assert result["model_name"] == "Logistic Regression"
    assert result["model_version"] == "ckd-uci336-logistic-regression-v1"
    assert result["schema_version"] == "ckd-uci-24-v1"


def test_feature_order_is_preserved_independent_of_request_mapping_order():
    service = _ready_service()
    sample = _sample()

    ordered = service.predict(sample)
    reversed_input = service.predict(dict(reversed(list(sample.items()))))

    assert reversed_input == ordered


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda data: data.pop("pcv"), "missing predictors"),
        (lambda data: data.update({"unexpected": 1}), "unexpected fields"),
        (lambda data: data.update({"rbc": "unknown"}), "Invalid category"),
        (lambda data: data.update({"sod": float("inf")}), "finite"),
    ],
)
def test_service_rejects_invalid_predictors(mutate, message):
    service = _ready_service()
    features = _sample()
    mutate(features)

    with pytest.raises(CKDInputError, match=message):
        service.predict(features)


def test_missing_artifact_is_unavailable_and_does_not_predict(tmp_path):
    service = CKDResearchService(
        tmp_path / "missing.joblib",
        tmp_path / "manifest-v1.json",
    )
    service.load()

    assert service.readiness() == {
        "status": "unavailable",
        "ready": False,
        "model_version": None,
        "schema_version": None,
    }
    with pytest.raises(CKDModelUnavailableError):
        service.predict(_sample())


def test_missing_manifest_is_incompatible_without_loading_artifact(
    tmp_path, monkeypatch
):
    artifact = tmp_path / ARTIFACT_PATH.name
    artifact.write_bytes(b"not a model")
    service = CKDResearchService(artifact, tmp_path / "missing-manifest.json")
    monkeypatch.setattr(
        "backend.app.services.ckd_research_service.joblib.load",
        lambda *_args, **_kwargs: pytest.fail("The artifact must not be loaded."),
    )

    service.load()

    assert service.readiness()["status"] == "incompatible"


def test_invalid_manifest_is_incompatible_and_artifact_is_not_loaded(
    tmp_path, monkeypatch
):
    artifact, manifest_path = _write_manifest_case(
        tmp_path,
        lambda manifest: manifest["feature_names"].__setitem__(0, "not_age"),
    )
    service = CKDResearchService(artifact, manifest_path)
    monkeypatch.setattr(
        "backend.app.services.ckd_research_service.joblib.load",
        lambda *_args, **_kwargs: pytest.fail("The artifact must not be loaded."),
    )

    service.load()

    assert service.readiness()["status"] == "incompatible"
    with pytest.raises(CKDModelIncompatibleError):
        service.predict(_sample())


def test_unsupported_schema_version_is_incompatible(tmp_path):
    artifact, manifest_path = _write_manifest_case(
        tmp_path, lambda manifest: manifest.update({"schema_version": "unsupported"})
    )
    service = CKDResearchService(artifact, manifest_path)

    service.load()

    assert service.readiness()["status"] == "incompatible"


def test_artifact_checksum_mismatch_is_incompatible(tmp_path):
    artifact, manifest_path = _write_manifest_case(
        tmp_path, lambda manifest: manifest.update({"artifact_sha256": "0" * 64})
    )
    service = CKDResearchService(artifact, manifest_path)

    service.load()

    assert service.readiness()["status"] == "incompatible"


def test_package_version_mismatch_is_incompatible(tmp_path):
    runtime_key = ".".join(platform.python_version_tuple()[:2])

    def mismatch_package_version(manifest):
        manifest["compatible_runtimes"][runtime_key]["packages"]["numpy"] = (
            "deliberately-incompatible"
        )

    artifact, manifest_path = _write_manifest_case(
        tmp_path, mismatch_package_version
    )
    service = CKDResearchService(artifact, manifest_path)

    service.load()

    assert service.readiness()["status"] == "incompatible"


def test_unsupported_python_version_is_incompatible(tmp_path, monkeypatch):
    artifact, manifest_path = _write_manifest_case(tmp_path)
    service = CKDResearchService(artifact, manifest_path)
    monkeypatch.setattr(
        "backend.app.services.ckd_research_service.platform.python_version_tuple",
        lambda: ("9", "9", "0"),
    )

    service.load()

    assert service.readiness()["status"] == "incompatible"
