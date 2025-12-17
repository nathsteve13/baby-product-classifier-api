from pydantic import BaseModel
from typing import Optional, Dict


class PredictionResponse(BaseModel):
    success: bool
    filename: str
    prediction: str
    confidence: float
    all_predictions: Optional[Dict[str, float]] = None
    
    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "filename": "test_image.jpg",
                "prediction": "class_name",
                "confidence": 0.95,
                "all_predictions": {
                    "class_1": 0.95,
                    "class_2": 0.03,
                    "class_3": 0.02
                }
            }
        }
