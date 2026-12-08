import os
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from backend.app.security import get_current_user
from ml.skin_cancer.predict import predict_image_bytes

router = APIRouter(
    prefix="/skin-cancer",
    tags=["Skin Cancer Research Prototype"],
)

ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_ARTIFACTS_DIR = (
    ROOT_DIR
    / "ml"
    / "skin_cancer"
    / "artifacts"
    / "experiments"
    / "phase2_class_weights"
    / "inverse_frequency_retry"
    / "artifacts"
)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


@router.post(
    "/predict",
    dependencies=[Depends(get_current_user)],
)
async def predict_skin_cancer_image(
    image: Annotated[UploadFile, File(...)],
) -> dict:
    content = await image.read(MAX_UPLOAD_BYTES + 1)
    await image.close()
    if not content:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="An image file is required.",
        )
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Image uploads must be 10 MiB or smaller.",
        )

    artifacts_dir = Path(os.environ.get(
        "CLINIRISK_SKIN_CANCER_ARTIFACTS_DIR",
        str(DEFAULT_ARTIFACTS_DIR),
    ))
    try:
        return predict_image_bytes(
            content,
            {"artifacts_dir": str(artifacts_dir)},
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Skin-cancer model artifacts are unavailable.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
