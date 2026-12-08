import os
import secrets
from pathlib import Path
from urllib.parse import urlparse

from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENVIRONMENT = os.getenv("ENVIRONMENT", "development").strip().lower()
PRODUCTION_ENVIRONMENTS = {"production", "prod"}
TEST_ENVIRONMENTS = {"test", "testing"}


def _validate_runtime_configuration() -> tuple[str, str]:
    secret_key = os.getenv("SECRET_KEY")
    database_url = os.getenv("DATABASE_URL")

    if ENVIRONMENT in PRODUCTION_ENVIRONMENTS:
        missing = [
            name
            for name, value in (
                ("SECRET_KEY", secret_key),
                ("DATABASE_URL", database_url),
            )
            if not value
        ]
        if missing:
            raise RuntimeError(
                "Missing required production configuration: " + ", ".join(missing)
            )
        if len(secret_key) < 32:
            raise RuntimeError(
                "Invalid production configuration: SECRET_KEY must contain at least "
                "32 characters."
            )

        parsed_database = urlparse(database_url)
        if parsed_database.scheme not in {"postgres", "postgresql"}:
            raise RuntimeError(
                "Invalid production configuration: DATABASE_URL must use PostgreSQL."
            )
        if not parsed_database.username or not parsed_database.password:
            raise RuntimeError(
                "Invalid production configuration: DATABASE_URL must include "
                "database credentials."
            )
        return secret_key, database_url

    if ENVIRONMENT in TEST_ENVIRONMENTS:
        return secret_key or "test-only-jwt-secret-not-for-deployment", (
            database_url or "sqlite:///:memory:"
        )

    return secret_key or secrets.token_urlsafe(48), (
        database_url or "sqlite:///./clinirisk.db"
    )


class Settings(BaseModel):
    PROJECT_NAME: str = "Clinirisk API"
    VERSION: str = "1.0.0"
    API_PREFIX: str = "/api"
    ENVIRONMENT: str = ENVIRONMENT
    SECRET_KEY: str
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "120"))
    DATABASE_URL: str
    CORS_ORIGINS: list[str] = ["*"]
    DEMO_ADMIN_USERNAME: str | None = os.getenv("DEMO_ADMIN_USERNAME")
    DEMO_ADMIN_PASSWORD: str | None = os.getenv("DEMO_ADMIN_PASSWORD")
    CKD_RESEARCH_ARTIFACT_PATH: str = os.getenv(
        "CKD_RESEARCH_ARTIFACT_PATH",
        str(
            PROJECT_ROOT
            / "ml"
            / "artifacts"
            / "ckd_research"
            / "ckd_logistic_regression_v1.joblib"
        ),
    )
    CKD_RESEARCH_MANIFEST_PATH: str = os.getenv(
        "CKD_RESEARCH_MANIFEST_PATH",
        str(
            PROJECT_ROOT
            / "ml"
            / "artifacts"
            / "ckd_research"
            / "manifest-v1.json"
        ),
    )
    LEGAL_DISCLAIMER: str = (
        "Prototype académique - Ne constitue pas un dispositif médical (Loi tunisienne 2004-63 / INPDP)"
    )


_runtime_secret, _runtime_database_url = _validate_runtime_configuration()
settings = Settings(
    SECRET_KEY=_runtime_secret,
    DATABASE_URL=_runtime_database_url,
)
