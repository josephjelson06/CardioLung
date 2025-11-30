"""
Utility functions for file operations and logging
"""

import os
import logging
from typing import List, Optional
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import config


def setup_logger(name: str, log_file: Optional[str] = None) -> logging.Logger:
    """
    Set up logger with console and file handlers
    
    Args:
        name: Logger name
        log_file: Optional log file path
        
    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (optional)
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def get_file_extension(filename: str) -> str:
    """Get file extension in lowercase"""
    return os.path.splitext(filename)[1].lower()


def is_valid_audio_file(filename: str) -> bool:
    """
    Check if file is a valid audio file
    
    Args:
        filename: File name to check
        
    Returns:
        True if valid audio file
    """
    ext = get_file_extension(filename)
    return ext in config.ALLOWED_EXTENSIONS


def ensure_dir(directory: str) -> None:
    """
    Create directory if it doesn't exist
    
    Args:
        directory: Directory path
    """
    os.makedirs(directory, exist_ok=True)


def get_all_files(directory: str, extension: str = None) -> List[str]:
    """
    Get all files in directory, optionally filtered by extension
    
    Args:
        directory: Directory path
        extension: Optional file extension filter (e.g., '.wav')
        
    Returns:
        List of file paths
    """
    files = []
    for root, _, filenames in os.walk(directory):
        for filename in filenames:
            if extension is None or filename.endswith(extension):
                files.append(os.path.join(root, filename))
    return files
