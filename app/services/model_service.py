import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
import io
from app.core.config import settings


class ModelService:
    def __init__(self):
        self.model = None
        self.class_names = settings.CLASS_NAMES
        self.load_model()
    
    def load_model(self):
        """Load the Keras model"""
        try:
            self.model = keras.models.load_model(settings.MODEL_PATH)
            print(f"Model loaded successfully from {settings.MODEL_PATH}")
        except Exception as e:
            print(f"Error loading model: {str(e)}")
            raise e
    
    def preprocess_image(self, image_bytes: bytes) -> np.ndarray:
        """
        Preprocess image for MobileNetV2.
        
        Args:
            image_bytes: Raw image bytes
            
        Returns:
            Preprocessed image array
        """
        # Open image from bytes
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convert to RGB if necessary
        if image.mode != "RGB":
            image = image.convert("RGB")
        
        # Resize to model input size (MobileNetV2 default is 224x224)
        image = image.resize(settings.IMAGE_SIZE)
        
        # Convert to numpy array
        image_array = np.array(image)
        
        # Expand dimensions to create batch
        image_array = np.expand_dims(image_array, axis=0)
        
        # Preprocess for MobileNetV2 (scale to [-1, 1])
        image_array = image_array.astype('float32')
        image_array = (image_array / 127.5) - 1.0
        
        return image_array
    
    def predict(self, image_bytes: bytes) -> dict:
        """
        Make prediction on image.
        
        Args:
            image_bytes: Raw image bytes
            
        Returns:
            Dictionary with prediction results
        """
        # Preprocess image
        processed_image = self.preprocess_image(image_bytes)
        
        # Make prediction
        predictions = self.model.predict(processed_image)
        
        # Get predicted class index and confidence
        predicted_index = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_index])
        
        # Get class name
        if self.class_names and predicted_index < len(self.class_names):
            predicted_class = self.class_names[predicted_index]
        else:
            predicted_class = f"class_{predicted_index}"
        
        # Create all predictions dictionary
        all_predictions = {}
        for i, prob in enumerate(predictions[0]):
            class_name = self.class_names[i] if self.class_names and i < len(self.class_names) else f"class_{i}"
            all_predictions[class_name] = float(prob)
        
        return {
            "prediction": predicted_class,
            "confidence": confidence,
            "all_predictions": all_predictions
        }
