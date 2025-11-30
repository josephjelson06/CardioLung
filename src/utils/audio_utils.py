"""
Audio processing utilities for CardioLung AI Analyzer
"""

import numpy as np
import librosa
import soundfile as sf
from typing import Tuple, Optional
import config


def load_and_preprocess_audio(
    file_path: str,
    target_sr: int = config.TARGET_SAMPLE_RATE,
    target_samples: int = config.TARGET_SAMPLES
) -> Tuple[np.ndarray, int]:
    """
    Load and preprocess audio file to standard format
    
    Args:
        file_path: Path to audio file
        target_sr: Target sample rate
        target_samples: Target number of samples
        
    Returns:
        Tuple of (audio_array, sample_rate)
    """
    try:
        # Load audio file
        audio, sr = librosa.load(file_path, sr=target_sr)
        
        # Normalize audio
        audio = normalize_audio(audio)
        
        # Standardize length
        audio = standardize_length(audio, target_samples)
        
        return audio, sr
    except Exception as e:
        raise ValueError(f"Error loading audio file: {str(e)}")


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """
    Normalize audio to [-1, 1] range
    
    Args:
        audio: Input audio array
        
    Returns:
        Normalized audio array
    """
    if np.max(np.abs(audio)) > 0:
        audio = audio / np.max(np.abs(audio))
    return audio


def standardize_length(
    audio: np.ndarray,
    target_samples: int
) -> np.ndarray:
    """
    Pad or trim audio to target length
    
    Args:
        audio: Input audio array
        target_samples: Target number of samples
        
    Returns:
        Standardized audio array
    """
    if len(audio) < target_samples:
        # Pad with zeros
        padding = target_samples - len(audio)
        audio = np.pad(audio, (0, padding), mode='constant')
    elif len(audio) > target_samples:
        # Trim to target length
        audio = audio[:target_samples]
    
    return audio


def extract_mel_spectrogram(
    audio: np.ndarray,
    sr: int = config.TARGET_SAMPLE_RATE,
    n_mels: int = config.N_MELS,
    n_fft: int = config.N_FFT,
    hop_length: int = config.HOP_LENGTH
) -> np.ndarray:
    """
    Extract mel spectrogram from audio
    
    Args:
        audio: Input audio array
        sr: Sample rate
        n_mels: Number of mel bands
        n_fft: FFT window size
        hop_length: Hop length for STFT
        
    Returns:
        Mel spectrogram in dB scale
    """
    # Compute mel spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length
    )
    
    # Convert to dB scale
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    return mel_spec_db


def extract_mfcc(
    audio: np.ndarray,
    sr: int = config.TARGET_SAMPLE_RATE,
    n_mfcc: int = 40
) -> np.ndarray:
    """
    Extract MFCC features from audio
    
    Args:
        audio: Input audio array
        sr: Sample rate
        n_mfcc: Number of MFCC coefficients
        
    Returns:
        MFCC features
    """
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    return mfcc


def augment_audio(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Apply random augmentation to audio
    
    Args:
        audio: Input audio array
        sr: Sample rate
        
    Returns:
        Augmented audio array
    """
    # Random time stretch
    if np.random.random() < 0.5:
        rate = np.random.uniform(0.9, 1.1)
        audio = librosa.effects.time_stretch(audio, rate=rate)
    
    # Random pitch shift
    if np.random.random() < 0.5:
        n_steps = np.random.randint(-2, 3)
        audio = librosa.effects.pitch_shift(audio, sr=sr, n_steps=n_steps)
    
    # Add random noise
    if np.random.random() < 0.5:
        noise = np.random.randn(len(audio)) * 0.005
        audio = audio + noise
    
    # Standardize length after augmentation
    audio = standardize_length(audio, config.TARGET_SAMPLES)
    
    return audio


def save_audio(audio: np.ndarray, sr: int, output_path: str) -> None:
    """
    Save audio to file
    
    Args:
        audio: Audio array to save
        sr: Sample rate
        output_path: Output file path
    """
    sf.write(output_path, audio, sr)


def convert_to_wav(input_path: str, output_path: str) -> None:
    """
    Convert audio file to WAV format
    
    Args:
        input_path: Input file path
        output_path: Output WAV file path
    """
    audio, sr = librosa.load(input_path, sr=None)
    save_audio(audio, sr, output_path)
