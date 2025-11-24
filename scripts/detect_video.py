"""
Run pothole detection on video files.
Processes video frame-by-frame and saves output video with detections.
"""

import os
import sys
import cv2
import argparse
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ultralytics import YOLO
from utils.helpers import ensure_dir, setup_logging, validate_path
from utils.draw_boxes import draw_detection_results


def detect_potholes_in_video(video_path: str, model_path: str = "models/best.pt",
                            conf_threshold: float = 0.5, output_path: str = None,
                            show_preview: bool = False) -> None:
    """
    Detect potholes in a video file.
    
    Args:
        video_path: Path to input video file
        model_path: Path to trained YOLO model
        conf_threshold: Confidence threshold for detections
        output_path: Path to save output video (auto-generated if None)
        show_preview: Whether to show live preview during processing
    """
    # Setup logging
    logger = setup_logging()
    
    # Validate inputs
    if not validate_path(video_path, is_file=True):
        raise FileNotFoundError(f"Video not found: {video_path}")
    
    if not validate_path(model_path, is_file=True):
        raise FileNotFoundError(f"Model not found: {model_path}. Please train the model first!")
    
    logger.info(f"Loading model from: {model_path}")
    
    # Load model
    try:
        model = YOLO(model_path)
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise
    
    # Open video
    logger.info(f"Opening video: {video_path}")
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"Failed to open video: {video_path}")
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    logger.info(f"Video properties: {width}x{height}, {fps} FPS, {total_frames} frames")
    
    # Setup output video
    if output_path is None:
        video_name = Path(video_path).stem
        output_path = os.path.join("results", "detections", f"{video_name}_detected.mp4")
    
    ensure_dir(os.path.dirname(output_path))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    if not out.isOpened():
        raise ValueError(f"Failed to create output video: {output_path}")
    
    logger.info(f"Output video: {output_path}")
    
    # Process frames
    frame_count = 0
    total_detections = 0
    
    print("Processing video...")
    print("Press 'q' to quit (if preview is enabled)")
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        frame_count += 1
        
        # Run inference
        results = model(frame, conf=conf_threshold, verbose=False)
        
        # Count detections
        if results[0].boxes is not None and len(results[0].boxes) > 0:
            num_detections = len(results[0].boxes)
            total_detections += num_detections
        else:
            num_detections = 0
        
        # Draw detections
        annotated_frame = draw_detection_results(
            frame, results[0], class_names=['pothole'], conf_threshold=conf_threshold
        )
        
        # Add frame counter
        cv2.putText(annotated_frame, f"Frame: {frame_count}/{total_frames} | Detections: {num_detections}",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Write frame to output video
        out.write(annotated_frame)
        
        # Show preview if requested
        if show_preview:
            cv2.imshow('Pothole Detection', annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Progress update
        if frame_count % 30 == 0:
            progress = (frame_count / total_frames) * 100
            print(f"Progress: {progress:.1f}% ({frame_count}/{total_frames} frames)")
    
    # Cleanup
    cap.release()
    out.release()
    
    if show_preview:
        cv2.destroyAllWindows()
    
    logger.info(f"Video processing complete!")
    logger.info(f"  Total frames: {frame_count}")
    logger.info(f"  Total detections: {total_detections}")
    logger.info(f"  Average detections per frame: {total_detections / frame_count:.2f}")
    logger.info(f"  Output saved to: {output_path}")
    
    print(f"\nVideo processing complete!")
    print(f"  Processed {frame_count} frames")
    print(f"  Total detections: {total_detections}")
    print(f"  Output saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detect potholes in a video")
    parser.add_argument("video", type=str, help="Path to input video file")
    parser.add_argument("--model", type=str, default="models/best.pt",
                       help="Path to trained model")
    parser.add_argument("--conf", type=float, default=0.5,
                       help="Confidence threshold")
    parser.add_argument("--output", type=str, default=None,
                       help="Output video path (auto-generated if not specified)")
    parser.add_argument("--preview", action="store_true",
                       help="Show live preview during processing")
    
    args = parser.parse_args()
    
    try:
        detect_potholes_in_video(
            video_path=args.video,
            model_path=args.model,
            conf_threshold=args.conf,
            output_path=args.output,
            show_preview=args.preview
        )
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

