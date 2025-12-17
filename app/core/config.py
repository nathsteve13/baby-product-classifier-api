from typing import List, Tuple
import os


class Settings:
    # Model configuration
    MODEL_PATH: str = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "MobileNetV2_best.keras")
    
    # Image preprocessing settings
    IMAGE_SIZE: Tuple[int, int] = (256, 256)
    
    CLASS_NAMES: List[str] = ['backpack', 'bnp', 'boy16y', 'boy36m', 'girl16y', 'girl36m', 'hat', 'shoes', 'socks', 'stroller', 'swimsuit']

    
    # API settings
    API_TITLE: str = "MobileNetV2 Prediction API"
    API_VERSION: str = "1.0.0"


settings = Settings()
