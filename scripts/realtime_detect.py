"""
Real-time pothole detection using webcam or CCTV input.
Shows live bounding boxes and optionally speaks "Pothole detected!" using pyttsx3.
"""

import os
import sys
import cv2
import argparse
import time

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ultralytics import YOLO
from utils.helpers import setup_logging, validate_path
from utils.draw_boxes import draw_detection_results

# Try to import pyttsx3 for text-to-speech
try:
    import pyttsx3
    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False
    print("Warning: pyttsx3 not available. Text-to-speech will be disabled.")


class RealtimePotholeDetector:
    """Real-time pothole detection using webcam."""
    
    def __init__(self, model_path: str = "models/best.pt", conf_threshold: float = 0.5,
                 camera_id: int = 0, use_tts: bool = False):
        """
        Initialize real-time detector.
        
        Args:
            model_path: Path to trained YOLO model
            conf_threshold: Confidence threshold for detections
            camera_id: Camera device ID (0 for default webcam)
            use_tts: Whether to use text-to-speech alerts
        """
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.camera_id = camera_id
        self.use_tts = use_tts and TTS_AVAILABLE
        
        # Load model
        if not validate_path(model_path, is_file=True):
            raise FileNotFoundError(f"Model not found: {model_path}. Please train the model first!")
        
        print(f"Loading model from: {model_path}")
        self.model = YOLO(model_path)
        
        # Initialize text-to-speech if requested
        if self.use_tts:
            try:
                self.tts_engine = pyttsx3.init()
                self.tts_engine.setProperty('rate', 150)
                self.last_alert_time = 0
                self.alert_cooldown = 3.0  # Seconds between alerts
            except Exception as e:
                print(f"Warning: Failed to initialize TTS: {e}")
                self.use_tts = False
        
        # Statistics
        self.frame_count = 0
        self.total_detections = 0
        self.start_time = time.time()
    
    def speak_alert(self):
        """Speak 'Pothole detected!' alert."""
        if not self.use_tts:
            return
        
        current_time = time.time()
        if current_time - self.last_alert_time > self.alert_cooldown:
            try:
                self.tts_engine.say("Pothole detected!")
                self.tts_engine.runAndWait()
                self.last_alert_time = current_time
            except Exception as e:
                print(f"TTS error: {e}")
    
    def run(self):
        """Run real-time detection loop."""
        # Open camera
        print(f"Opening camera {self.camera_id}...")
        cap = cv2.VideoCapture(self.camera_id)
        
        if not cap.isOpened():
            raise ValueError(f"Failed to open camera {self.camera_id}")
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        print("\nReal-time pothole detection started!")
        print("Press 'q' to quit")
        print("Press 't' to toggle text-to-speech")
        
        tts_enabled = self.use_tts
        
        try:
            while True:
                ret, frame = cap.read()
                
                if not ret:
                    print("Failed to read frame from camera")
                    break
                
                self.frame_count += 1
                
                # Run inference
                results = self.model(frame, conf=self.conf_threshold, verbose=False)
                
                # Count detections
                num_detections = 0
                if results[0].boxes is not None and len(results[0].boxes) > 0:
                    num_detections = len(results[0].boxes)
                    self.total_detections += num_detections
                    
                    # Speak alert if enabled
                    if tts_enabled and num_detections > 0:
                        self.speak_alert()
                
                # Draw detections
                annotated_frame = draw_detection_results(
                    frame, results[0], class_names=['pothole'], conf_threshold=self.conf_threshold
                )
                
                # Add statistics overlay
                elapsed_time = time.time() - self.start_time
                fps = self.frame_count / elapsed_time if elapsed_time > 0 else 0
                
                stats_text = [
                    f"FPS: {fps:.1f}",
                    f"Detections: {num_detections}",
                    f"Total: {self.total_detections}",
                    f"TTS: {'ON' if tts_enabled else 'OFF'}"
                ]
                
                y_offset = 30
                for i, text in enumerate(stats_text):
                    cv2.putText(annotated_frame, text, (10, y_offset + i * 25),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                # Display frame
                cv2.imshow('Real-time Pothole Detection', annotated_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('t'):
                    tts_enabled = not tts_enabled
                    print(f"Text-to-speech: {'ENABLED' if tts_enabled else 'DISABLED'}")
        
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        
        finally:
            # Cleanup
            cap.release()
            cv2.destroyAllWindows()
            
            # Print statistics
            elapsed_time = time.time() - self.start_time
            avg_fps = self.frame_count / elapsed_time if elapsed_time > 0 else 0
            
            print(f"\nSession Statistics:")
            print(f"  Frames processed: {self.frame_count}")
            print(f"  Total detections: {self.total_detections}")
            print(f"  Average FPS: {avg_fps:.2f}")
            print(f"  Duration: {elapsed_time:.1f} seconds")


def main():
    parser = argparse.ArgumentParser(description="Real-time pothole detection using webcam")
    parser.add_argument("--model", type=str, default="models/best.pt",
                       help="Path to trained model")
    parser.add_argument("--conf", type=float, default=0.5,
                       help="Confidence threshold")
    parser.add_argument("--camera", type=int, default=0,
                       help="Camera device ID")
    parser.add_argument("--tts", action="store_true",
                       help="Enable text-to-speech alerts")
    
    args = parser.parse_args()
    
    try:
        detector = RealtimePotholeDetector(
            model_path=args.model,
            conf_threshold=args.conf,
            camera_id=args.camera,
            use_tts=args.tts
        )
        detector.run()
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

