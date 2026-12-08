import os
from pydantic import BaseModel


class Settings(BaseModel):
    PROJECT_NAME: str = "Clinirisk API"
    VERSION: str = "1.0.0"
    API_PREFIX: str = "/api"
    SECRET_KEY: str = os.getenv("SECRET_KEY", "clinirisk-super-secret-key-medical-prototype-2026")
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "120"))
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./clinirisk.db")
    CORS_ORIGINS: list[str] = ["*"]
    LEGAL_DISCLAIMER: str = (
        "Prototype académique - Ne constitue pas un dispositif médical (Loi tunisienne 2004-63 / INPDP)"
    )


settings = Settings()
