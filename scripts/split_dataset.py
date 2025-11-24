"""
Split dataset into train/validation/test sets.
Maintains image-label pairing and uses 70% train, 20% valid, 10% test split.
"""

import os
import shutil
import random
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.helpers import ensure_dir, setup_logging, get_image_paths


def split_dataset(images_dir: str, labels_dir: str, 
                 train_ratio: float = 0.7, valid_ratio: float = 0.2, 
                 test_ratio: float = 0.1, seed: int = 42) -> None:
    """
    Split dataset into train/validation/test sets.
    
    Args:
        images_dir: Directory containing images
        labels_dir: Directory containing YOLO format labels
        train_ratio: Ratio for training set (default: 0.7)
        valid_ratio: Ratio for validation set (default: 0.2)
        test_ratio: Ratio for test set (default: 0.1)
        seed: Random seed for reproducibility
    """
    # Validate ratios
    if abs(train_ratio + valid_ratio + test_ratio - 1.0) > 0.01:
        raise ValueError("Ratios must sum to 1.0")
    
    # Setup logging
    logger = setup_logging()
    logger.info("Starting dataset split...")
    
    # Set random seed
    random.seed(seed)
    
    # Get all image files
    image_paths = get_image_paths(images_dir)
    
    if len(image_paths) == 0:
        raise ValueError(f"No images found in {images_dir}")
    
    logger.info(f"Found {len(image_paths)} images")
    
    # Shuffle images
    random.shuffle(image_paths)
    
    # Calculate split indices
    total = len(image_paths)
    train_end = int(total * train_ratio)
    valid_end = train_end + int(total * valid_ratio)
    
    # Split into sets
    train_images = image_paths[:train_end]
    valid_images = image_paths[train_end:valid_end]
    test_images = image_paths[valid_end:]
    
    logger.info(f"Split: Train={len(train_images)}, Valid={len(valid_images)}, Test={len(test_images)}")
    
    # Define output directories
    splits = {
        'train': {
            'images': os.path.join('dataset', 'train', 'images'),
            'labels': os.path.join('dataset', 'train', 'labels'),
            'data': train_images
        },
        'valid': {
            'images': os.path.join('dataset', 'valid', 'images'),
            'labels': os.path.join('dataset', 'valid', 'labels'),
            'data': valid_images
        },
        'test': {
            'images': os.path.join('dataset', 'test', 'images'),
            'labels': os.path.join('dataset', 'test', 'labels'),
            'data': test_images
        }
    }
    
    # Create directories and copy files
    for split_name, split_info in splits.items():
        ensure_dir(split_info['images'])
        ensure_dir(split_info['labels'])
        
        copied_images = 0
        copied_labels = 0
        
        for image_path in split_info['data']:
            # Get image filename
            image_filename = os.path.basename(image_path)
            
            # Get corresponding label filename
            label_filename = Path(image_filename).stem + '.txt'
            label_path = os.path.join(labels_dir, label_filename)
            
            # Copy image
            dest_image = os.path.join(split_info['images'], image_filename)
            shutil.copy2(image_path, dest_image)
            copied_images += 1
            
            # Copy label if it exists
            if os.path.exists(label_path):
                dest_label = os.path.join(split_info['labels'], label_filename)
                shutil.copy2(label_path, dest_label)
                copied_labels += 1
            else:
                logger.warning(f"Label not found for {image_filename}")
        
        logger.info(f"{split_name.capitalize()}: {copied_images} images, {copied_labels} labels")
        print(f"{split_name.capitalize()}: {copied_images} images, {copied_labels} labels")
    
    print(f"\nDataset split complete!")
    print(f"  Train: {len(train_images)} images")
    print(f"  Valid: {len(valid_images)} images")
    print(f"  Test: {len(test_images)} images")


if __name__ == "__main__":
    # Define paths
    images_dir = os.path.join("dataset", "images")
    labels_dir = os.path.join("dataset", "labels_yolo")
    
    # Validate directories exist
    if not os.path.exists(images_dir):
        print(f"Error: Images directory not found: {images_dir}")
        sys.exit(1)
    
    if not os.path.exists(labels_dir):
        print(f"Error: Labels directory not found: {labels_dir}")
        print("Please run convert_xml_to_yolo.py first!")
        sys.exit(1)
    
    # Split dataset
    try:
        split_dataset(images_dir, labels_dir, train_ratio=0.7, valid_ratio=0.2, test_ratio=0.1)
        print("\nDataset successfully split into train/valid/test folders!")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

