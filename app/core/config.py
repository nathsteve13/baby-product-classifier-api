import os
from pathlib import Path
from typing import List, Tuple

ROOT_DIR = Path(__file__).resolve().parents[2]


class Settings:
    MODEL_PATH: str = os.getenv("MODEL_PATH", str(ROOT_DIR / "models" / "mobilenetv2_best.keras"))
    IMAGE_SIZE: Tuple[int, int] = (256, 256)
    CLASS_NAMES: List[str] = [
        "backpack", "bnp", "boy16y", "boy36m", "girl16y", "girl36m",
        "hat", "shoes", "socks", "stroller", "swimsuit",
    ]

    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8002"))
    RELOAD: bool = os.getenv("RELOAD", "false").lower() == "true"

    API_TITLE: str = "Baby Product Classifier API"
    API_VERSION: str = "1.1.0"


settings = Settings()
