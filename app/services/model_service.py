import io

import numpy as np
from PIL import Image, UnidentifiedImageError

from app.core.config import settings


class InvalidImageError(ValueError):
    """The uploaded file could not be read as an image."""


class ModelService:
    def __init__(self, model_path: str = settings.MODEL_PATH, class_names=None):
        self.model_path = model_path
        self.class_names = class_names or settings.CLASS_NAMES
        self.model = None

    def load(self):
        # imported here so the API (and tests) can start without loading TensorFlow
        from tensorflow import keras

        self.model = keras.models.load_model(self.model_path)
        return self

    @staticmethod
    def preprocess(image_bytes: bytes) -> np.ndarray:
        """Resize to 256x256 and scale pixels to [-1, 1], the range MobileNetV2 expects."""
        try:
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except (UnidentifiedImageError, OSError) as e:
            raise InvalidImageError("Could not read the image") from e

        image = image.resize(settings.IMAGE_SIZE)
        array = np.asarray(image, dtype="float32")[None, ...]
        return array / 127.5 - 1.0

    def predict(self, image_bytes: bytes) -> dict:
        probs = self.model.predict(self.preprocess(image_bytes), verbose=0)[0]
        best = int(np.argmax(probs))
        return {
            "prediction": self.class_names[best],
            "confidence": float(probs[best]),
            "all_predictions": {name: float(p) for name, p in zip(self.class_names, probs)},
        }
