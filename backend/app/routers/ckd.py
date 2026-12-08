"""Authenticated CKD research prediction and public readiness endpoints."""

import logging

from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import JSONResponse
from starlette.requests import Request

from backend.app.models import User
from backend.app.schemas import (
    CKDResearchPrediction,
    CKDResearchPredictionRequest,
    CKDResearchReadiness,
)
from backend.app.security import get_current_user
from backend.app.services.ckd_research_service import (
    CKDInputError,
    CKDModelIncompatibleError,
    CKDModelUnavailableError,
    CKDResearchService,
    ckd_research_service,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/ckd", tags=["CKD research"])


async def ckd_request_validation_exception_handler(
    request: Request,
    error: RequestValidationError,
):
    if not request.url.path.endswith("/ckd/predictions"):
        return await request_validation_exception_handler(request, error)

    details = [
        {key: item[key] for key in ("loc", "msg", "type") if key in item}
        for item in error.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": details})


def get_ckd_research_service() -> CKDResearchService:
    return ckd_research_service


@router.get("/readiness", response_model=CKDResearchReadiness)
def get_ckd_readiness(
    service: CKDResearchService = Depends(get_ckd_research_service),
) -> CKDResearchReadiness:
    return CKDResearchReadiness(**service.readiness())


@router.post(
    "/predictions",
    response_model=CKDResearchPrediction,
    status_code=status.HTTP_200_OK,
)
def predict_ckd_research(
    request: CKDResearchPredictionRequest,
    _current_user: User = Depends(get_current_user),
    service: CKDResearchService = Depends(get_ckd_research_service),
) -> CKDResearchPrediction:
    try:
        result = service.predict(request.features.model_dump(mode="python"))
    except CKDInputError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"code": "invalid_ckd_input", "message": str(error)},
        ) from error
    except CKDModelUnavailableError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="CKD research model is unavailable.",
        ) from error
    except CKDModelIncompatibleError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="CKD research model is incompatible.",
        ) from error
    except Exception as error:
        logger.exception("Unexpected CKD research inference failure.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="CKD research inference failed.",
        ) from error
    return CKDResearchPrediction(**result)
