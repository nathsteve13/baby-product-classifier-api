from typing import Dict

from pydantic import BaseModel, ConfigDict


class PredictionResponse(BaseModel):
    success: bool
    filename: str
    prediction: str
    confidence: float
    all_predictions: Dict[str, float]

    model_config = ConfigDict(json_schema_extra={
        "example": {
            "success": True,
            "filename": "red-hat.jpg",
            "prediction": "hat",
            "confidence": 0.93,
            "all_predictions": {"hat": 0.93, "backpack": 0.04, "shoes": 0.03},
        }
    })
