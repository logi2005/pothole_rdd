"""
Evaluate trained YOLO model on test set.
Produces confusion matrix, precision-recall curves, F1 scores, and other metrics.
"""

import os
import sys
import yaml
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_curve
import seaborn as sns
import numpy as np

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ultralytics import YOLO
from utils.helpers import ensure_dir, setup_logging, validate_path


def evaluate_model(model_path: str = "models/best.pt",
                  data_yaml: str = "dataset/data.yaml",
                  conf_threshold: float = 0.5,
                  iou_threshold: float = 0.5,
                  output_dir: str = "results/metrics") -> dict:
    """
    Evaluate YOLO model on test set.
    
    Args:
        model_path: Path to trained model
        data_yaml: Path to data.yaml configuration
        conf_threshold: Confidence threshold for evaluation
        iou_threshold: IoU threshold for mAP calculation
        output_dir: Directory to save evaluation metrics
    
    Returns:
        Dictionary containing evaluation metrics
    """
    # Setup logging
    logger = setup_logging()
    logger.info("Starting model evaluation...")
    
    # Validate inputs
    if not validate_path(model_path, is_file=True):
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    if not validate_path(data_yaml, is_file=True):
        raise FileNotFoundError(f"Data configuration not found: {data_yaml}")
    
    # Load model
    logger.info(f"Loading model from: {model_path}")
    model = YOLO(model_path)
    
    # Load data configuration
    with open(data_yaml, 'r') as f:
        data_config = yaml.safe_load(f)
    
    test_path = data_config.get('test', None)
    if not test_path or not validate_path(test_path):
        logger.warning("Test path not found in data.yaml, using validation set")
        test_path = data_config.get('val', None)
    
    if not test_path or not validate_path(test_path):
        raise ValueError("No valid test or validation path found")
    
    logger.info(f"Evaluating on: {test_path}")
    
    # Run validation
    logger.info("Running validation...")
    results = model.val(
        data=data_yaml,
        conf=conf_threshold,
        iou=iou_threshold,
        plots=True,
        save_json=True
    )
    
    # Extract metrics
    metrics = {
        'mAP50': float(results.box.map50) if hasattr(results.box, 'map50') else 0.0,
        'mAP50-95': float(results.box.map) if hasattr(results.box, 'map') else 0.0,
        'precision': float(results.box.mp) if hasattr(results.box, 'mp') else 0.0,
        'recall': float(results.box.mr) if hasattr(results.box, 'mr') else 0.0,
        'f1_score': 0.0
    }
    
    # Calculate F1 score
    if metrics['precision'] + metrics['recall'] > 0:
        metrics['f1_score'] = 2 * (metrics['precision'] * metrics['recall']) / (metrics['precision'] + metrics['recall'])
    
    logger.info("Evaluation metrics:")
    logger.info(f"  mAP@0.5: {metrics['mAP50']:.4f}")
    logger.info(f"  mAP@0.5:0.95: {metrics['mAP50-95']:.4f}")
    logger.info(f"  Precision: {metrics['precision']:.4f}")
    logger.info(f"  Recall: {metrics['recall']:.4f}")
    logger.info(f"  F1 Score: {metrics['f1_score']:.4f}")
    
    # Save metrics to file
    ensure_dir(output_dir)
    metrics_file = os.path.join(output_dir, "evaluation_metrics.txt")
    
    with open(metrics_file, 'w') as f:
        f.write("Model Evaluation Metrics\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Model: {model_path}\n")
        f.write(f"Test Data: {test_path}\n")
        f.write(f"Confidence Threshold: {conf_threshold}\n")
        f.write(f"IoU Threshold: {iou_threshold}\n\n")
        f.write("Metrics:\n")
        f.write(f"  mAP@0.5: {metrics['mAP50']:.4f}\n")
        f.write(f"  mAP@0.5:0.95: {metrics['mAP50-95']:.4f}\n")
        f.write(f"  Precision: {metrics['precision']:.4f}\n")
        f.write(f"  Recall: {metrics['recall']:.4f}\n")
        f.write(f"  F1 Score: {metrics['f1_score']:.4f}\n")
    
    logger.info(f"Metrics saved to: {metrics_file}")
    
    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"mAP@0.5:      {metrics['mAP50']:.4f}")
    print(f"mAP@0.5:0.95: {metrics['mAP50-95']:.4f}")
    print(f"Precision:    {metrics['precision']:.4f}")
    print(f"Recall:       {metrics['recall']:.4f}")
    print(f"F1 Score:     {metrics['f1_score']:.4f}")
    print(f"\nDetailed metrics saved to: {metrics_file}")
    print(f"Plots saved to: {os.path.dirname(results.save_dir)}")
    
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained YOLO model")
    parser.add_argument("--model", type=str, default="models/best.pt",
                       help="Path to trained model")
    parser.add_argument("--data", type=str, default="dataset/data.yaml",
                       help="Path to data.yaml file")
    parser.add_argument("--conf", type=float, default=0.5,
                       help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.5,
                       help="IoU threshold for mAP")
    parser.add_argument("--output-dir", type=str, default="results/metrics",
                       help="Output directory for metrics")
    
    args = parser.parse_args()
    
    try:
        metrics = evaluate_model(
            model_path=args.model,
            data_yaml=args.data,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            output_dir=args.output_dir
        )
        print("\nEvaluation completed successfully!")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

