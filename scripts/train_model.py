"""
Train YOLOv8 model on pothole detection dataset.
Saves best weights to models/best.pt and logs metrics to results/metrics/.
"""

import os
import sys
from pathlib import Path
from ultralytics import YOLO
import yaml
import torch

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.helpers import ensure_dir, setup_logging, validate_path


def train_yolo_model(data_yaml: str = "dataset/data.yaml",
                     model_size: str = "n",
                     epochs: int = 100,
                     imgsz: int = 640,
                     batch: int = 16,
                     device: str = "auto",
                     project: str = "results",
                     name: str = "pothole_detection") -> None:
    """
    Train YOLOv8 model on pothole detection dataset.
    
    Args:
        data_yaml: Path to data.yaml configuration file
        model_size: YOLOv8 model size (n, s, m, l, x)
        epochs: Number of training epochs
        imgsz: Image size for training
        batch: Batch size
        device: GPU index or 'cpu' or 'auto'
        project: Project directory name
        name: Experiment folder name
    """

    # Auto-detect GPU
    if device == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"

    # Setup logging
    logger = setup_logging()
    logger.info("Starting YOLOv8 training...")

    # Validate data.yaml exists
    if not validate_path(data_yaml, is_file=True):
        raise FileNotFoundError(f"Data configuration file not found: {data_yaml}")

    # Ensure output directories exist
    ensure_dir("models")
    ensure_dir("results/metrics")
    ensure_dir("results/logs")

    # Load and validate data.yaml
    with open(data_yaml, 'r') as f:
        data_config = yaml.safe_load(f)

    logger.info("Dataset configuration:")
    logger.info(f"  Classes: {data_config.get('nc', 'N/A')}")
    logger.info(f"  Class names: {data_config.get('names', 'N/A')}")

    # Initialize YOLO model
    model_name = f"yolov8{model_size}.pt"
    logger.info(f"Loading model: {model_name}")

    try:
        model = YOLO(model_name)
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise

    logger.info("Training parameters:")
    logger.info(f"  Epochs: {epochs}")
    logger.info(f"  Image size: {imgsz}")
    logger.info(f"  Batch size: {batch}")
    logger.info(f"  Device: {device}")

    # Train the model
    try:
        results = model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            project=project,
            name=name,
            save=True,
            save_period=10,
            val=True,
            plots=True,
            verbose=True
        )

        logger.info("Training completed successfully!")

        # Copy best model to /models/
        best_model_path = os.path.join(project, name, "weights", "best.pt")
        if os.path.exists(best_model_path):
            import shutil
            dest_path = os.path.join("models", "best.pt")
            shutil.copy2(best_model_path, dest_path)
            logger.info(f"Best model saved to: {dest_path}")
            print(f"\nBest model saved to: {dest_path}")

        # Print training summary
        print("\n" + "="*60)
        print("TRAINING SUMMARY")
        print("="*60)
        print(f"Results saved to: {os.path.join(project, name)}")
        print("Best model saved to: models/best.pt")
        print("Metrics saved to: results/metrics/")

    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train YOLOv8 model for pothole detection")
    parser.add_argument("--data", type=str, default="dataset/data.yaml",
                       help="Path to data.yaml file")
    parser.add_argument("--model", type=str, default="n", choices=['n', 's', 'm', 'l', 'x'],
                       help="YOLOv8 model size")
    parser.add_argument("--epochs", type=int, default=100,
                       help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=640,
                       help="Image size")
    parser.add_argument("--batch", type=int, default=16,
                       help="Batch size")
    parser.add_argument("--device", type=str, default="auto",
                       help="Device: 'auto', 'cpu', or GPU index like '0'")

    args = parser.parse_args()

    # Validate data.yaml path
    if not os.path.exists(args.data):
        print(f"Error: Data configuration file not found: {args.data}")
        sys.exit(1)

    # Start training
    try:
        train_yolo_model(
            data_yaml=args.data,
            model_size=args.model,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device
        )
        print("\nTraining completed successfully!")
    except Exception as e:
        print(f"Error during training: {e}")
        sys.exit(1)
