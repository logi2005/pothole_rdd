"""
Helper utility functions for file paths, logging, and common operations.
"""

import os
import logging
from pathlib import Path
from typing import List, Tuple


def setup_logging(log_dir: str = "results/logs", log_level: int = logging.INFO) -> logging.Logger:
    """
    Set up logging configuration.
    
    Args:
        log_dir: Directory to save log files
        log_level: Logging level (default: INFO)
    
    Returns:
        Configured logger instance
    """
    os.makedirs(log_dir, exist_ok=True)
    
    log_file = os.path.join(log_dir, "pothole_detection.log")
    
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__)


def get_image_paths(images_dir: str) -> List[str]:
    """
    Get all image file paths from a directory.
    
    Args:
        images_dir: Directory containing images
    
    Returns:
        List of image file paths
    """
    image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']
    image_paths = []
    
    if not os.path.exists(images_dir):
        return image_paths
    
    for file in os.listdir(images_dir):
        if any(file.lower().endswith(ext) for ext in image_extensions):
            image_paths.append(os.path.join(images_dir, file))
    
    return sorted(image_paths)


def get_label_path(image_path: str, labels_dir: str, extension: str = '.txt') -> str:
    """
    Get corresponding label file path for an image.
    
    Args:
        image_path: Path to image file
        labels_dir: Directory containing label files
        extension: Label file extension (default: .txt)
    
    Returns:
        Path to label file
    """
    image_name = Path(image_path).stem
    return os.path.join(labels_dir, f"{image_name}{extension}")


def ensure_dir(directory: str) -> None:
    """
    Ensure a directory exists, create if it doesn't.
    
    Args:
        directory: Directory path to ensure
    """
    os.makedirs(directory, exist_ok=True)


def get_project_root() -> str:
    """
    Get the project root directory.
    
    Returns:
        Project root path
    """
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def validate_path(path: str, is_file: bool = False) -> bool:
    """
    Validate if a path exists.
    
    Args:
        path: Path to validate
        is_file: If True, check if it's a file; if False, check if it's a directory
    
    Returns:
        True if path exists, False otherwise
    """
    if is_file:
        return os.path.isfile(path)
    return os.path.isdir(path)

