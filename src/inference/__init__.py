"""
__init__.py for inference module
"""

from .predictor import CardioPredictor, LungPredictor, predict_audio
from .llm_assistant import LLMAssistant, get_llm_assistant

__all__ = [
    'CardioPredictor',
    'LungPredictor',
    'predict_audio',
    'LLMAssistant',
    'get_llm_assistant'
]
