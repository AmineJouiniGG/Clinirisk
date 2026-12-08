"""Load and serve the versioned CKD research inference pipeline."""

import hashlib
import json
import logging
import math
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np

from backend.app.config import settings
from ckd.data_loader import FEATURE_COLUMNS
from ckd.evaluate import positive_probability
from ckd.inference import validate_record

logger = logging.getLogger(__name__)
RESEARCH_DISCLAIMER = "Research model output; not a diagnosis."
SUPPORTED_SCHEMA_VERSION = "ckd-uci-24-v1"
REQUIRED_RUNTIME_PACKAGES = {
    "joblib",
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
    "threadpoolctl",
}


class CKDInputError(ValueError):
    """The supplied predictors do not match the CKD model input contract."""


class CKDModelUnavailableError(RuntimeError):
    """No CKD research artifact is configured or available."""


class CKDModelIncompatibleError(RuntimeError):
    """The CKD artifact or manifest is incompatible with this runtime."""


class CKDResearchService:
    def __init__(
        self,
        artifact_path: str | Path = settings.CKD_RESEARCH_ARTIFACT_PATH,
        manifest_path: str | Path = settings.CKD_RESEARCH_MANIFEST_PATH,
    ) -> None:
        self.artifact_path = Path(artifact_path)
        self.manifest_path = Path(manifest_path)
        self.status = "unavailable"
        self.model: Any | None = None
        self.manifest: dict[str, Any] | None = None
        self.error: str | None = None

    def load(self) -> None:
        self.model = None
        self.manifest = None
        self.error = None
        self.status = "unavailable"

        if not self.artifact_path.is_file():
            self.error = "Configured CKD artifact is missing."
            logger.warning("%s Path: %s", self.error, self.artifact_path)
            return
        if not self.manifest_path.is_file():
            self.status = "incompatible"
            self.error = "CKD artifact manifest is missing."
            logger.error("%s Path: %s", self.error, self.manifest_path)
            return

        try:
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            self._validate_manifest(manifest)
            model = joblib.load(self.artifact_path)
            self._validate_model(model, manifest)
        except Exception as error:
            # CKD loading is isolated so an optional model cannot stop other services.
            self.status = "incompatible"
            self.error = str(error)
            logger.exception("CKD research artifact is incompatible.")
            return

        self.manifest = manifest
        self.model = model
        self.status = "ready"
        logger.info(
            "Loaded CKD research model %s (%s).",
            manifest["model_name"],
            manifest["model_version"],
        )

    def readiness(self) -> dict[str, Any]:
        ready = self.status == "ready"
        return {
            "status": self.status,
            "ready": ready,
            "model_version": self.manifest["model_version"] if ready else None,
            "schema_version": self.manifest["schema_version"] if ready else None,
        }

    def predict(self, predictors: Mapping[str, Any]) -> dict[str, Any]:
        if self.status == "unavailable":
            raise CKDModelUnavailableError("CKD research model is unavailable.")
        if self.status != "ready" or self.model is None or self.manifest is None:
            raise CKDModelIncompatibleError("CKD research model is incompatible.")

        try:
            features = validate_record(predictors)
        except (TypeError, ValueError) as error:
            raise CKDInputError(str(error)) from error

        predicted_label = int(self.model.predict(features)[0])
        if predicted_label not in (0, 1):
            raise RuntimeError("CKD estimator returned an unsupported class.")
        probability = float(positive_probability(self.model, features)[0])
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise RuntimeError("CKD estimator returned an invalid probability.")

        return {
            "predicted_class": "ckd" if predicted_label == 1 else "notckd",
            "ckd_probability": probability,
            "model_name": self.manifest["model_name"],
            "model_version": self.manifest["model_version"],
            "schema_version": self.manifest["schema_version"],
            "disclaimer": RESEARCH_DISCLAIMER,
        }

    def _validate_manifest(self, manifest: Any) -> None:
        if not isinstance(manifest, dict):
            raise ValueError("CKD manifest must be a JSON object.")
        if manifest.get("manifest_version") != 1:
            raise ValueError("Unsupported CKD manifest version.")
        if manifest.get("model_format") != "scikit-learn-pipeline-joblib":
            raise ValueError("Unsupported CKD model artifact format.")
        if manifest.get("schema_version") != SUPPORTED_SCHEMA_VERSION:
            raise ValueError("Unsupported CKD feature schema version.")
        if manifest.get("feature_names") != FEATURE_COLUMNS:
            raise ValueError("CKD manifest feature schema or order is invalid.")
        if manifest.get("positive_class") != {"name": "ckd", "label": 1}:
            raise ValueError("CKD manifest positive-class mapping is invalid.")
        if manifest.get("classes") != [0, 1]:
            raise ValueError("CKD manifest class order is invalid.")
        if not all(
            isinstance(manifest.get(name), str) and manifest[name]
            for name in ("model_name", "model_version", "schema_version")
        ):
            raise ValueError("CKD manifest is missing model or schema version.")

        artifact_file = manifest.get("artifact_file")
        if (
            not isinstance(artifact_file, str)
            or Path(artifact_file).name != artifact_file
            or artifact_file != self.artifact_path.name
        ):
            raise ValueError("CKD manifest artifact filename does not match configuration.")

        expected_hash = manifest.get("artifact_sha256")
        if (
            not isinstance(expected_hash, str)
            or len(expected_hash) != 64
            or any(character not in "0123456789abcdef" for character in expected_hash)
        ):
            raise ValueError("CKD manifest artifact checksum is invalid.")
        actual_hash = hashlib.sha256(self.artifact_path.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise ValueError("CKD artifact checksum does not match its manifest.")

        runtime_key = ".".join(platform.python_version_tuple()[:2])
        runtime = manifest.get("compatible_runtimes", {}).get(runtime_key)
        if not isinstance(runtime, dict) or runtime.get("python") != runtime_key:
            raise ValueError(f"CKD artifact is not compatible with Python {runtime_key}.")
        package_versions = runtime.get("packages")
        if not isinstance(package_versions, dict) or set(package_versions) != REQUIRED_RUNTIME_PACKAGES:
            raise ValueError("CKD runtime package manifest is incomplete.")
        for package_name, expected_version in package_versions.items():
            try:
                actual_version = version(package_name)
            except PackageNotFoundError as error:
                raise ValueError(
                    f"Required CKD runtime package {package_name!r} is missing."
                ) from error
            if actual_version != expected_version:
                raise ValueError(
                    f"CKD runtime package {package_name!r} must be "
                    f"{expected_version}, found {actual_version}."
                )

    @staticmethod
    def _validate_model(model: Any, manifest: dict[str, Any]) -> None:
        if not callable(getattr(model, "predict", None)) or not callable(
            getattr(model, "predict_proba", None)
        ):
            raise ValueError("CKD artifact is not a fitted probabilistic estimator.")
        if list(getattr(model, "feature_names_in_", [])) != manifest["feature_names"]:
            raise ValueError("CKD estimator feature names/order differ from its manifest.")
        if int(getattr(model, "n_features_in_", -1)) != len(FEATURE_COLUMNS):
            raise ValueError("CKD estimator does not contain 24 fitted features.")
        classes = [int(label) for label in getattr(model, "classes_", [])]
        if classes != manifest["classes"]:
            raise ValueError("CKD estimator classes differ from its manifest.")


ckd_research_service = CKDResearchService()
