"""
Preprocessing utilities for image normalization and resizing.
"""

import cv2
import numpy as np
from typing import Tuple, Optional


def resize_image(image: np.ndarray, target_size: Tuple[int, int], keep_aspect: bool = True) -> np.ndarray:
    """
    Resize an image to target dimensions.
    
    Args:
        image: Input image as numpy array
        target_size: Target (width, height)
        keep_aspect: If True, maintain aspect ratio with padding
    
    Returns:
        Resized image
    """
    if not keep_aspect:
        return cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)
    
    h, w = image.shape[:2]
    target_w, target_h = target_size
    
    # Calculate scaling factor
    scale = min(target_w / w, target_h / h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    # Resize image
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    # Create padded image
    padded = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    y_offset = (target_h - new_h) // 2
    x_offset = (target_w - new_w) // 2
    padded[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    
    return padded


def normalize_image(image: np.ndarray, mean: Optional[np.ndarray] = None, 
                   std: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Normalize image pixel values.
    
    Args:
        image: Input image (0-255 range)
        mean: Mean values for normalization (default: ImageNet mean)
        std: Standard deviation values (default: ImageNet std)
    
    Returns:
        Normalized image (0-1 range)
    """
    if mean is None:
        mean = np.array([0.485, 0.456, 0.406])
    if std is None:
        std = np.array([0.229, 0.224, 0.225])
    
    # Convert to float and normalize
    image_float = image.astype(np.float32) / 255.0
    
    # Apply normalization
    normalized = (image_float - mean) / std
    
    return normalized


def augment_image(image: np.ndarray, flip_horizontal: bool = False, 
                 flip_vertical: bool = False) -> np.ndarray:
    """
    Apply basic augmentation to image.
    
    Args:
        image: Input image
        flip_horizontal: Flip horizontally
        flip_vertical: Flip vertically
    
    Returns:
        Augmented image
    """
    if flip_horizontal:
        image = cv2.flip(image, 1)
    if flip_vertical:
        image = cv2.flip(image, 0)
    
    return image


def convert_bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """
    Convert BGR image to RGB.
    
    Args:
        image: BGR image
    
    Returns:
        RGB image
    """
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def convert_rgb_to_bgr(image: np.ndarray) -> np.ndarray:
    """
    Convert RGB image to BGR.
    
    Args:
        image: RGB image
    
    Returns:
        BGR image
    """
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

