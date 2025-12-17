from fastapi import APIRouter, UploadFile, File, HTTPException
from app.services.model_service import ModelService
from app.schemas.prediction import PredictionResponse
import io

router = APIRouter()

# Initialize model service
model_service = ModelService()


@router.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    """
    Endpoint untuk melakukan prediksi gambar.
    
    - **file**: File gambar (format: jpg, jpeg, png)
    
    Returns:
        Hasil prediksi dengan confidence score
    """
    # Validate file type
    allowed_types = ["image/jpeg", "image/png", "image/jpg"]
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"File type not allowed. Allowed types: {allowed_types}"
        )
    
    try:
        # Read image file
        image_bytes = await file.read()
        
        # Get prediction
        result = model_service.predict(image_bytes)
        
        return PredictionResponse(
            success=True,
            filename=file.filename,
            prediction=result["prediction"],
            confidence=result["confidence"],
            all_predictions=result.get("all_predictions", None)
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error during prediction: {str(e)}"
        )
