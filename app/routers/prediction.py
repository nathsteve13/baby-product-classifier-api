from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from app.schemas.prediction import PredictionResponse
from app.services.model_service import InvalidImageError

router = APIRouter()

ALLOWED_TYPES = {"image/jpeg", "image/jpg", "image/png"}


@router.post("/predict", response_model=PredictionResponse)
async def predict(request: Request, file: UploadFile = File(...)):
    """Upload a JPG or PNG product photo and get the predicted category."""
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=400, detail="Only JPG and PNG images are allowed")

    model_service = request.app.state.model_service
    try:
        result = model_service.predict(await file.read())
    except InvalidImageError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return PredictionResponse(success=True, filename=file.filename, **result)
