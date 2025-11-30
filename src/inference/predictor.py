"""
Inference module for making predictions on new audio files
"""

import os
import numpy as np
import tensorflow as tf
import joblib
from typing import Dict, Tuple
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import config
from src.utils.audio_utils import load_and_preprocess_audio, extract_mel_spectrogram
from src.utils.file_utils import setup_logger


logger = setup_logger('inference')


class CardioPredictor:
    """Predictor for heart sound classification"""
    
    def __init__(self, model_path: str = config.CARDIO_MODEL_PATH,
                 encoder_path: str = config.CARDIO_ENCODER_PATH):
        self.model_path = model_path
        self.encoder_path = encoder_path
        self.model = None
        self.label_encoder = None
        self.load_model()
    
    def load_model(self) -> None:
        """Load trained model and label encoder"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found at {self.model_path}")
        if not os.path.exists(self.encoder_path):
            raise FileNotFoundError(f"Label encoder not found at {self.encoder_path}")
        
        logger.info(f"Loading cardio model from {self.model_path}")
        self.model = tf.keras.models.load_model(self.model_path)
        self.label_encoder = joblib.load(self.encoder_path)
        logger.info("Cardio model loaded successfully")
    
    def preprocess_audio(self, audio_path: str) -> np.ndarray:
        """
        Preprocess audio file for prediction
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Preprocessed spectrogram ready for model input
        """
        # Load audio
        audio, sr = load_and_preprocess_audio(audio_path)
        
        # Extract mel spectrogram
        mel_spec = extract_mel_spectrogram(audio, sr)
        
        # Convert to RGB (3 channels)
        mel_spec_rgb = np.repeat(mel_spec[..., np.newaxis], 3, axis=-1)
        
        # Normalize
        mel_spec_rgb = mel_spec_rgb.astype('float32') / 255.0
        
        # Add batch dimension
        mel_spec_rgb = np.expand_dims(mel_spec_rgb, axis=0)
        
        return mel_spec_rgb
    
    def predict(self, audio_path: str) -> Dict:
        """
        Make prediction on audio file
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Dictionary containing prediction results
        """
        try:
            # Preprocess
            features = self.preprocess_audio(audio_path)
            
            # Predict
            predictions = self.model.predict(features, verbose=0)[0]
            
            # Get top prediction
            predicted_class_idx = np.argmax(predictions)
            predicted_class = self.label_encoder.classes_[predicted_class_idx]
            confidence = float(predictions[predicted_class_idx])
            
            # Get all class probabilities
            class_probabilities = {
                self.label_encoder.classes_[i]: float(predictions[i])
                for i in range(len(predictions))
            }
            
            # Sort by confidence
            sorted_predictions = sorted(
                class_probabilities.items(),
                key=lambda x: x[1],
                reverse=True
            )
            
            result = {
                'predicted_class': predicted_class,
                'confidence': confidence,
                'all_predictions': class_probabilities,
                'top_3_predictions': sorted_predictions[:3],
                'disease_info': config.CARDIO_DISEASE_INFO.get(
                    predicted_class,
                    config.CARDIO_DISEASE_INFO.get('normal')
                )
            }
            
            logger.info(f"Cardio prediction: {predicted_class} ({confidence:.2%})")
            return result
            
        except Exception as e:
            logger.error(f"Error making cardio prediction: {str(e)}")
            raise


class LungPredictor:
    """Predictor for lung/respiratory sound classification"""
    
    def __init__(self, model_path: str = config.LUNG_MODEL_PATH,
                 encoder_path: str = config.LUNG_ENCODER_PATH):
        self.model_path = model_path
        self.encoder_path = encoder_path
        self.model = None
        self.label_encoder = None
        self.load_model()
    
    def load_model(self) -> None:
        """Load trained model and label encoder"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found at {self.model_path}")
        if not os.path.exists(self.encoder_path):
            raise FileNotFoundError(f"Label encoder not found at {self.encoder_path}")
        
        logger.info(f"Loading lung model from {self.model_path}")
        self.model = tf.keras.models.load_model(self.model_path)
        self.label_encoder = joblib.load(self.encoder_path)
        logger.info("Lung model loaded successfully")
    
    def preprocess_audio(self, audio_path: str) -> np.ndarray:
        """
        Preprocess audio file for prediction
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Preprocessed spectrogram ready for model input
        """
        # Load audio
        audio, sr = load_and_preprocess_audio(audio_path)
        
        # Extract mel spectrogram
        mel_spec = extract_mel_spectrogram(audio, sr)
        
        # Add channel dimension
        mel_spec = mel_spec[..., np.newaxis]
        
        # Normalize
        mel_spec = mel_spec.astype('float32')
        mel_spec = (mel_spec - mel_spec.min()) / (mel_spec.max() - mel_spec.min())
        
        # Add batch dimension
        mel_spec = np.expand_dims(mel_spec, axis=0)
        
        return mel_spec
    
    def predict(self, audio_path: str) -> Dict:
        """
        Make prediction on audio file
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Dictionary containing prediction results
        """
        try:
            # Preprocess
            features = self.preprocess_audio(audio_path)
            
            # Predict
            predictions = self.model.predict(features, verbose=0)[0]
            
            # Get top prediction
            predicted_class_idx = np.argmax(predictions)
            predicted_class = self.label_encoder.classes_[predicted_class_idx]
            confidence = float(predictions[predicted_class_idx])
            
            # Get all class probabilities
            class_probabilities = {
                self.label_encoder.classes_[i]: float(predictions[i])
                for i in range(len(predictions))
            }
            
            # Sort by confidence
            sorted_predictions = sorted(
                class_probabilities.items(),
                key=lambda x: x[1],
                reverse=True
            )
            
            result = {
                'predicted_class': predicted_class,
                'confidence': confidence,
                'all_predictions': class_probabilities,
                'top_3_predictions': sorted_predictions[:3],
                'disease_info': config.LUNG_DISEASE_INFO.get(
                    predicted_class,
                    config.LUNG_DISEASE_INFO.get('Normal')
                )
            }
            
            logger.info(f"Lung prediction: {predicted_class} ({confidence:.2%})")
            return result
            
        except Exception as e:
            logger.error(f"Error making lung prediction: {str(e)}")
            raise


def predict_audio(audio_path: str, model_type: str) -> Dict:
    """
    Convenience function to make predictions
    
    Args:
        audio_path: Path to audio file
        model_type: 'cardio' or 'lung'
        
    Returns:
        Prediction results dictionary
    """
    if model_type.lower() == 'cardio':
        predictor = CardioPredictor()
    elif model_type.lower() == 'lung':
        predictor = LungPredictor()
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return predictor.predict(audio_path)
