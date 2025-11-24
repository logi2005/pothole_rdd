"""
Run pothole detection on a single image.
Loads trained model and saves annotated result to results/detections/.
"""

import os
import sys
import cv2
from pathlib import Path
import argparse

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ultralytics import YOLO
from utils.helpers import ensure_dir, setup_logging, validate_path
from utils.draw_boxes import draw_detection_results


def detect_potholes_in_image(image_path: str, model_path: str = "models/best.pt",
                            conf_threshold: float = 0.5, save_output: bool = True,
                            output_dir: str = "results/detections") -> dict:
    """
    Detect potholes in a single image.
    
    Args:
        image_path: Path to input image
        model_path: Path to trained YOLO model
        conf_threshold: Confidence threshold for detections
        save_output: Whether to save annotated output image
        output_dir: Directory to save output images
    
    Returns:
        Dictionary containing detection results
    """
    # Setup logging
    logger = setup_logging()
    
    # Validate inputs
    if not validate_path(image_path, is_file=True):
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    if not validate_path(model_path, is_file=True):
        raise FileNotFoundError(f"Model not found: {model_path}. Please train the model first!")
    
    logger.info(f"Loading model from: {model_path}")
    
    # Load model
    try:
        model = YOLO(model_path)
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise
    
    # Load image
    logger.info(f"Processing image: {image_path}")
    image = cv2.imread(image_path)
    
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")
    
    # Run inference
    results = model(image, conf=conf_threshold)
    
    # Extract detection information
    detections = []
    if results[0].boxes is not None and len(results[0].boxes) > 0:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        scores = results[0].boxes.conf.cpu().numpy()
        class_ids = results[0].boxes.cls.cpu().numpy().astype(int)
        
        for box, score, class_id in zip(boxes, scores, class_ids):
            x1, y1, x2, y2 = map(int, box)
            detections.append({
                'bbox': [x1, y1, x2, y2],
                'confidence': float(score),
                'class_id': int(class_id),
                'class_name': 'pothole'
            })
    
    logger.info(f"Found {len(detections)} pothole(s)")
    
    # Draw detections on image
    annotated_image = draw_detection_results(
        image, results[0], class_names=['pothole'], conf_threshold=conf_threshold
    )
    
    # Save output if requested
    if save_output:
        ensure_dir(output_dir)
        image_name = Path(image_path).stem
        output_path = os.path.join(output_dir, f"{image_name}_detected.jpg")
        cv2.imwrite(output_path, annotated_image)
        logger.info(f"Annotated image saved to: {output_path}")
        print(f"Annotated image saved to: {output_path}")
    
    return {
        'image_path': image_path,
        'num_detections': len(detections),
        'detections': detections,
        'annotated_image': annotated_image
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detect potholes in an image")
    parser.add_argument("image", type=str, help="Path to input image")
    parser.add_argument("--model", type=str, default="models/best.pt",
                       help="Path to trained model")
    parser.add_argument("--conf", type=float, default=0.5,
                       help="Confidence threshold")
    parser.add_argument("--output-dir", type=str, default="results/detections",
                       help="Output directory for annotated images")
    parser.add_argument("--no-save", action="store_true",
                       help="Don't save output image")
    
    args = parser.parse_args()
    
    try:
        results = detect_potholes_in_image(
            image_path=args.image,
            model_path=args.model,
            conf_threshold=args.conf,
            save_output=not args.no_save,
            output_dir=args.output_dir
        )
        
        print(f"\nDetection Results:")
        print(f"  Image: {results['image_path']}")
        print(f"  Potholes detected: {results['num_detections']}")
        
        if results['num_detections'] > 0:
            print(f"\n  Detections:")
            for i, det in enumerate(results['detections'], 1):
                bbox = det['bbox']
                print(f"    {i}. Confidence: {det['confidence']:.2f}, "
                      f"BBox: ({bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]})")
        
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

