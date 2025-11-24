"""
Custom drawing functions for visualizing bounding boxes and detections.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional


def draw_bbox(image: np.ndarray, bbox: Tuple[int, int, int, int], 
              label: str = "", color: Tuple[int, int, int] = (0, 255, 0),
              thickness: int = 2, font_scale: float = 0.6) -> np.ndarray:
    """
    Draw a single bounding box on image.
    
    Args:
        image: Input image
        bbox: Bounding box as (x1, y1, x2, y2)
        label: Optional label text
        color: Box color (BGR format)
        thickness: Line thickness
        font_scale: Font scale for label
    
    Returns:
        Image with drawn bounding box
    """
    x1, y1, x2, y2 = bbox
    image = image.copy()
    
    # Draw rectangle
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    
    # Draw label if provided
    if label:
        # Calculate text size
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )
        
        # Draw label background
        cv2.rectangle(
            image,
            (x1, y1 - text_height - baseline - 5),
            (x1 + text_width, y1),
            color,
            -1
        )
        
        # Draw label text
        cv2.putText(
            image,
            label,
            (x1, y1 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            thickness
        )
    
    return image


def draw_multiple_bboxes(image: np.ndarray, bboxes: List[Tuple[int, int, int, int]],
                        labels: Optional[List[str]] = None,
                        scores: Optional[List[float]] = None,
                        colors: Optional[List[Tuple[int, int, int]]] = None) -> np.ndarray:
    """
    Draw multiple bounding boxes on image.
    
    Args:
        image: Input image
        bboxes: List of bounding boxes as (x1, y1, x2, y2)
        labels: Optional list of labels
        scores: Optional list of confidence scores
        colors: Optional list of colors for each box
    
    Returns:
        Image with drawn bounding boxes
    """
    image = image.copy()
    
    if colors is None:
        colors = [(0, 255, 0)] * len(bboxes)
    
    for i, bbox in enumerate(bboxes):
        label = ""
        if labels and i < len(labels):
            label = labels[i]
        if scores and i < len(scores):
            label = f"{label} {scores[i]:.2f}" if label else f"{scores[i]:.2f}"
        
        color = colors[i] if i < len(colors) else (0, 255, 0)
        image = draw_bbox(image, bbox, label, color)
    
    return image


def draw_yolo_boxes(image: np.ndarray, boxes: np.ndarray, 
                   class_names: Optional[List[str]] = None,
                   confidences: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Draw YOLO format boxes (normalized center x, center y, width, height).
    
    Args:
        image: Input image
        boxes: YOLO format boxes [class, x_center, y_center, width, height]
        class_names: List of class names
        confidences: Optional confidence scores
    
    Returns:
        Image with drawn boxes
    """
    h, w = image.shape[:2]
    image = image.copy()
    
    # Color palette for different classes
    colors = [
        (0, 255, 0),    # Green
        (255, 0, 0),    # Blue
        (0, 0, 255),    # Red
        (255, 255, 0),  # Cyan
        (255, 0, 255),  # Magenta
        (0, 255, 255),  # Yellow
    ]
    
    for i, box in enumerate(boxes):
        if len(box) < 5:
            continue
        
        class_id = int(box[0])
        x_center, y_center, width, height = box[1:5]
        
        # Convert to absolute coordinates
        x_center *= w
        y_center *= h
        width *= w
        height *= h
        
        # Convert to (x1, y1, x2, y2)
        x1 = int(x_center - width / 2)
        y1 = int(y_center - height / 2)
        x2 = int(x_center + width / 2)
        y2 = int(y_center + height / 2)
        
        # Get label
        label = ""
        if class_names and class_id < len(class_names):
            label = class_names[class_id]
        if confidences is not None and i < len(confidences):
            label = f"{label} {confidences[i]:.2f}" if label else f"{confidences[i]:.2f}"
        
        color = colors[class_id % len(colors)]
        image = draw_bbox(image, (x1, y1, x2, y2), label, color)
    
    return image


def draw_detection_results(image: np.ndarray, results, 
                          class_names: Optional[List[str]] = None,
                          conf_threshold: float = 0.5) -> np.ndarray:
    """
    Draw Ultralytics YOLO detection results.
    
    Args:
        image: Input image
        results: Ultralytics results object
        class_names: List of class names
        conf_threshold: Confidence threshold
    
    Returns:
        Image with drawn detections
    """
    image = image.copy()
    
    if results.boxes is None or len(results.boxes) == 0:
        return image
    
    # Extract boxes, scores, and class IDs
    boxes = results.boxes.xyxy.cpu().numpy()
    scores = results.boxes.conf.cpu().numpy()
    class_ids = results.boxes.cls.cpu().numpy().astype(int)
    
    # Filter by confidence
    mask = scores >= conf_threshold
    boxes = boxes[mask]
    scores = scores[mask]
    class_ids = class_ids[mask]
    
    # Color palette
    colors = [
        (0, 255, 0),    # Green
        (255, 0, 0),    # Blue
        (0, 0, 255),    # Red
        (255, 255, 0),  # Cyan
        (255, 0, 255),  # Magenta
    ]
    
    for i, (box, score, class_id) in enumerate(zip(boxes, scores, class_ids)):
        x1, y1, x2, y2 = map(int, box)
        
        # Get label
        label = ""
        if class_names and class_id < len(class_names):
            label = class_names[class_id]
        label = f"{label} {score:.2f}" if label else f"{score:.2f}"
        
        color = colors[class_id % len(colors)]
        image = draw_bbox(image, (x1, y1, x2, y2), label, color)
    
    return image

