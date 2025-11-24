"""
Visualize random samples from the dataset with bounding boxes.
Useful for reporting, presentations, and dataset validation.
"""

import os
import sys
import cv2
import random
import argparse
import matplotlib.pyplot as plt
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.helpers import get_image_paths, setup_logging, validate_path, ensure_dir
from utils.draw_boxes import draw_yolo_boxes


def load_yolo_label(label_path: str) -> list:
    """
    Load YOLO format label file.
    
    Args:
        label_path: Path to label file
    
    Returns:
        List of annotations [class_id, x_center, y_center, width, height]
    """
    annotations = []
    
    if not os.path.exists(label_path):
        return annotations
    
    with open(label_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split()
            if len(parts) >= 5:
                class_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])
                annotations.append([class_id, x_center, y_center, width, height])
    
    return annotations


def visualize_samples(images_dir: str, labels_dir: str, num_samples: int = 9,
                      output_path: str = None, random_seed: int = None) -> None:
    """
    Visualize random samples from dataset with bounding boxes.
    
    Args:
        images_dir: Directory containing images
        labels_dir: Directory containing YOLO format labels
        num_samples: Number of samples to visualize
        output_path: Path to save visualization (None to display only)
        random_seed: Random seed for reproducibility
    """
    # Setup logging
    logger = setup_logging()
    
    # Validate directories
    if not validate_path(images_dir):
        raise ValueError(f"Images directory not found: {images_dir}")
    
    if not validate_path(labels_dir):
        raise ValueError(f"Labels directory not found: {labels_dir}")
    
    # Get all images
    image_paths = get_image_paths(images_dir)
    
    if len(image_paths) == 0:
        raise ValueError(f"No images found in {images_dir}")
    
    logger.info(f"Found {len(image_paths)} images")
    
    # Select random samples
    if random_seed is not None:
        random.seed(random_seed)
    
    num_samples = min(num_samples, len(image_paths))
    selected_images = random.sample(image_paths, num_samples)
    
    logger.info(f"Visualizing {num_samples} random samples")
    
    # Create subplot grid
    cols = 3
    rows = (num_samples + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    if num_samples == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    class_names = ['pothole']
    
    # Process each sample
    for idx, image_path in enumerate(selected_images):
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            logger.warning(f"Failed to load image: {image_path}")
            continue
        
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load labels
        image_name = Path(image_path).stem
        label_path = os.path.join(labels_dir, f"{image_name}.txt")
        annotations = load_yolo_label(label_path)
        
        # Draw bounding boxes
        if len(annotations) > 0:
            boxes = [[ann[0], ann[1], ann[2], ann[3], ann[4]] for ann in annotations]
            image_rgb = draw_yolo_boxes(image_rgb, boxes, class_names)
        
        # Display image
        ax = axes[idx]
        ax.imshow(image_rgb)
        ax.axis('off')
        
        # Add title
        title = f"{Path(image_path).name}\n({len(annotations)} pothole(s))"
        ax.set_title(title, fontsize=10)
    
    # Hide unused subplots
    for idx in range(num_samples, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    # Save or display
    if output_path:
        ensure_dir(os.path.dirname(output_path))
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Visualization saved to: {output_path}")
        print(f"Visualization saved to: {output_path}")
    else:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize dataset samples with bounding boxes")
    parser.add_argument("--images", type=str, default="dataset/images",
                       help="Directory containing images")
    parser.add_argument("--labels", type=str, default="dataset/labels_yolo",
                       help="Directory containing YOLO format labels")
    parser.add_argument("--num-samples", type=int, default=9,
                       help="Number of samples to visualize")
    parser.add_argument("--output", type=str, default=None,
                       help="Output path for visualization (display if not specified)")
    parser.add_argument("--seed", type=int, default=None,
                       help="Random seed for reproducibility")
    
    args = parser.parse_args()
    
    try:
        visualize_samples(
            images_dir=args.images,
            labels_dir=args.labels,
            num_samples=args.num_samples,
            output_path=args.output,
            random_seed=args.seed
        )
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

