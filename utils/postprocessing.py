"""
Post-processing utilities for NMS, filtering, and confidence thresholding.
"""

import numpy as np
from typing import List, Tuple, Optional


def apply_nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.5) -> np.ndarray:
    """
    Apply Non-Maximum Suppression to remove overlapping boxes.
    
    Args:
        boxes: Bounding boxes in format [x1, y1, x2, y2]
        scores: Confidence scores for each box
        iou_threshold: IoU threshold for NMS
    
    Returns:
        Indices of boxes to keep
    """
    if len(boxes) == 0:
        return np.array([], dtype=np.int32)
    
    # Calculate areas
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    
    # Sort by scores (descending)
    order = scores.argsort()[::-1]
    
    keep = []
    while len(order) > 0:
        # Take the box with highest score
        i = order[0]
        keep.append(i)
        
        if len(order) == 1:
            break
        
        # Calculate IoU with remaining boxes
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        
        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        intersection = w * h
        
        union = areas[i] + areas[order[1:]] - intersection
        iou = intersection / union
        
        # Keep boxes with IoU below threshold
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    
    return np.array(keep, dtype=np.int32)


def filter_by_confidence(scores: np.ndarray, confidence_threshold: float = 0.5) -> np.ndarray:
    """
    Filter detections by confidence threshold.
    
    Args:
        scores: Confidence scores
        confidence_threshold: Minimum confidence score
    
    Returns:
        Indices of detections above threshold
    """
    return np.where(scores >= confidence_threshold)[0]


def filter_by_size(boxes: np.ndarray, min_width: int = 10, min_height: int = 10) -> np.ndarray:
    """
    Filter boxes by minimum size.
    
    Args:
        boxes: Bounding boxes in format [x1, y1, x2, y2]
        min_width: Minimum box width
        min_height: Minimum box height
    
    Returns:
        Indices of boxes that meet size requirements
    """
    widths = boxes[:, 2] - boxes[:, 0]
    heights = boxes[:, 3] - boxes[:, 1]
    
    valid = (widths >= min_width) & (heights >= min_height)
    return np.where(valid)[0]


def clip_boxes(boxes: np.ndarray, img_width: int, img_height: int) -> np.ndarray:
    """
    Clip bounding boxes to image boundaries.
    
    Args:
        boxes: Bounding boxes in format [x1, y1, x2, y2]
        img_width: Image width
        img_height: Image height
    
    Returns:
        Clipped boxes
    """
    boxes = boxes.copy()
    boxes[:, 0] = np.clip(boxes[:, 0], 0, img_width)
    boxes[:, 1] = np.clip(boxes[:, 1], 0, img_height)
    boxes[:, 2] = np.clip(boxes[:, 2], 0, img_width)
    boxes[:, 3] = np.clip(boxes[:, 3], 0, img_height)
    return boxes


def process_detections(boxes: np.ndarray, scores: np.ndarray, 
                      confidence_threshold: float = 0.5,
                      nms_threshold: float = 0.5,
                      min_size: Optional[Tuple[int, int]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Complete post-processing pipeline: confidence filtering, NMS, size filtering.
    
    Args:
        boxes: Bounding boxes
        scores: Confidence scores
        confidence_threshold: Confidence threshold
        nms_threshold: NMS IoU threshold
        min_size: Minimum (width, height) for boxes
    
    Returns:
        Filtered boxes and scores
    """
    # Filter by confidence
    conf_indices = filter_by_confidence(scores, confidence_threshold)
    if len(conf_indices) == 0:
        return np.array([]), np.array([])
    
    boxes = boxes[conf_indices]
    scores = scores[conf_indices]
    
    # Filter by size if specified
    if min_size is not None:
        size_indices = filter_by_size(boxes, min_size[0], min_size[1])
        if len(size_indices) == 0:
            return np.array([]), np.array([])
        boxes = boxes[size_indices]
        scores = scores[size_indices]
    
    # Apply NMS
    nms_indices = apply_nms(boxes, scores, nms_threshold)
    
    return boxes[nms_indices], scores[nms_indices]

