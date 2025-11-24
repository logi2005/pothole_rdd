"""
Convert Pascal-VOC XML annotations to YOLO format.
Converts XML files from dataset/annotations/ to YOLO TXT format in dataset/labels_yolo/.
"""

import os
import xml.etree.ElementTree as ET
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.helpers import ensure_dir, setup_logging


def convert_bbox_to_yolo(xmin: int, ymin: int, xmax: int, ymax: int, 
                         img_width: int, img_height: int) -> tuple:
    """
    Convert Pascal-VOC bounding box to YOLO format.
    
    Args:
        xmin, ymin, xmax, ymax: Pascal-VOC coordinates
        img_width, img_height: Image dimensions
    
    Returns:
        Tuple of (x_center, y_center, width, height) normalized to [0, 1]
    """
    # Calculate center coordinates
    x_center = (xmin + xmax) / 2.0
    y_center = (ymin + ymax) / 2.0
    
    # Calculate width and height
    width = xmax - xmin
    height = ymax - ymin
    
    # Normalize to [0, 1]
    x_center /= img_width
    y_center /= img_height
    width /= img_width
    height /= img_height
    
    return x_center, y_center, width, height


def parse_xml_annotation(xml_path: str, class_mapping: dict) -> list:
    """
    Parse XML annotation file and extract bounding boxes.
    
    Args:
        xml_path: Path to XML annotation file
        class_mapping: Dictionary mapping class names to class IDs
    
    Returns:
        List of tuples (class_id, x_center, y_center, width, height)
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    # Get image dimensions
    size = root.find('size')
    img_width = int(size.find('width').text)
    img_height = int(size.find('height').text)
    
    # Validate dimensions
    if img_width <= 0 or img_height <= 0:
        raise ValueError(f"Invalid image dimensions: {img_width}x{img_height}")
    
    annotations = []
    
    # Extract all objects
    for obj in root.findall('object'):
        class_name = obj.find('name').text.lower()
        
        # Map class name to class ID
        if class_name not in class_mapping:
            continue  # Skip unknown classes
        
        class_id = class_mapping[class_name]
        
        # Get bounding box
        bndbox = obj.find('bndbox')
        xmin = int(float(bndbox.find('xmin').text))
        ymin = int(float(bndbox.find('ymin').text))
        xmax = int(float(bndbox.find('xmax').text))
        ymax = int(float(bndbox.find('ymax').text))
        
        # Validate bounding box
        if xmin >= xmax or ymin >= ymax:
            continue  # Skip invalid boxes
        
        if xmin < 0 or ymin < 0 or xmax > img_width or ymax > img_height:
            # Clip to image boundaries
            xmin = max(0, min(xmin, img_width))
            ymin = max(0, min(ymin, img_height))
            xmax = max(0, min(xmax, img_width))
            ymax = max(0, min(ymax, img_height))
        
        # Convert to YOLO format
        x_center, y_center, width, height = convert_bbox_to_yolo(
            xmin, ymin, xmax, ymax, img_width, img_height
        )
        
        # Validate normalized coordinates
        if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and 
                0 < width <= 1 and 0 < height <= 1):
            continue  # Skip invalid normalized boxes
        
        annotations.append((class_id, x_center, y_center, width, height))
    
    return annotations


def convert_xml_to_yolo(xml_path: str, output_path: str, class_mapping: dict) -> bool:
    """
    Convert a single XML file to YOLO format.
    
    Args:
        xml_path: Path to input XML file
        output_path: Path to output TXT file
        class_mapping: Dictionary mapping class names to class IDs
    
    Returns:
        True if conversion successful, False otherwise
    """
    try:
        annotations = parse_xml_annotation(xml_path, class_mapping)
        
        if len(annotations) == 0:
            # Create empty file if no annotations
            with open(output_path, 'w') as f:
                pass
            return True
        
        # Write YOLO format (class_id x_center y_center width height)
        with open(output_path, 'w') as f:
            for class_id, x_center, y_center, width, height in annotations:
                f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
        
        return True
    
    except Exception as e:
        print(f"Error converting {xml_path}: {e}")
        return False


def convert_all_xml_to_yolo(annotations_dir: str, output_dir: str, 
                           class_mapping: dict = None) -> None:
    """
    Convert all XML files in a directory to YOLO format.
    
    Args:
        annotations_dir: Directory containing XML annotation files
        output_dir: Directory to save YOLO format TXT files
        class_mapping: Dictionary mapping class names to class IDs
    """
    if class_mapping is None:
        class_mapping = {'pothole': 0}
    
    # Setup logging
    logger = setup_logging()
    logger.info(f"Starting XML to YOLO conversion...")
    logger.info(f"Input directory: {annotations_dir}")
    logger.info(f"Output directory: {output_dir}")
    
    # Ensure output directory exists
    ensure_dir(output_dir)
    
    # Get all XML files
    xml_files = [f for f in os.listdir(annotations_dir) if f.endswith('.xml')]
    xml_files.sort()
    
    logger.info(f"Found {len(xml_files)} XML files to convert")
    
    converted = 0
    failed = 0
    
    for xml_file in xml_files:
        xml_path = os.path.join(annotations_dir, xml_file)
        
        # Create output filename (replace .xml with .txt)
        txt_file = Path(xml_file).stem + '.txt'
        output_path = os.path.join(output_dir, txt_file)
        
        if convert_xml_to_yolo(xml_path, output_path, class_mapping):
            converted += 1
        else:
            failed += 1
    
    logger.info(f"Conversion complete: {converted} successful, {failed} failed")
    print(f"\nConversion Summary:")
    print(f"  Total files: {len(xml_files)}")
    print(f"  Converted: {converted}")
    print(f"  Failed: {failed}")


if __name__ == "__main__":
    # Define paths
    annotations_dir = os.path.join("dataset", "annotations")
    output_dir = os.path.join("dataset", "labels_yolo")
    
    # Class mapping (pothole = class 0)
    class_mapping = {'pothole': 0}
    
    # Validate input directory
    if not os.path.exists(annotations_dir):
        print(f"Error: Annotations directory not found: {annotations_dir}")
        sys.exit(1)
    
    # Convert all XML files
    convert_all_xml_to_yolo(annotations_dir, output_dir, class_mapping)
    print(f"\nYOLO labels saved to: {output_dir}")

