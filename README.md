# Pothole Road Damage Detection

A complete end-to-end AI project for detecting potholes and road damage using YOLOv8 deep learning model. This project provides a comprehensive solution from dataset preparation to real-time detection and web dashboard.

## 📋 Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Dataset Preparation](#dataset-preparation)
- [Usage](#usage)
- [Training](#training)
- [Detection](#detection)
- [Dashboard](#dashboard)
- [Results](#results)

## ✨ Features

- **YOLOv8 Integration**: State-of-the-art object detection using Ultralytics YOLOv8
- **Complete Pipeline**: From dataset conversion to model deployment
- **Multiple Detection Modes**:
  - Single image detection
  - Video file processing
  - Real-time webcam detection
  - Web dashboard interface
- **Comprehensive Evaluation**: Metrics, confusion matrix, precision-recall curves
- **Clean Architecture**: Modular, well-documented codebase

## 📁 Project Structure

```
Pothole-Road-Damage-Detection/
│
├── dataset/
│   ├── images/                # PNG images (user provided)
│   ├── annotations/           # XML annotation files
│   ├── labels_yolo/           # Generated YOLO-format labels
│   ├── train/                 # Training set (70%)
│   │   ├── images/
│   │   └── labels/
│   ├── valid/                 # Validation set (20%)
│   │   ├── images/
│   │   └── labels/
│   ├── test/                  # Test set (10%)
│   │   ├── images/
│   │   └── labels/
│   └── data.yaml              # Dataset configuration
│
├── scripts/
│   ├── convert_xml_to_yolo.py    # Convert XML to YOLO format
│   ├── split_dataset.py           # Split dataset into train/valid/test
│   ├── train_model.py             # Train YOLOv8 model
│   ├── detect_image.py            # Single image detection
│   ├── detect_video.py             # Video detection
│   ├── realtime_detect.py          # Real-time webcam detection
│   ├── visualize_samples.py       # Visualize dataset samples
│   └── evaluate_model.py           # Model evaluation
│
├── app/
│   ├── dashboard.py           # Streamlit web dashboard
│   └── README.md
│
├── utils/
│   ├── preprocessing.py       # Image preprocessing utilities
│   ├── postprocessing.py       # NMS and filtering
│   ├── draw_boxes.py           # Bounding box visualization
│   └── helpers.py              # Helper functions
│
├── models/                     # Trained model weights
│
├── results/
│   ├── detections/            # Detection output images/videos
│   ├── metrics/                # Evaluation metrics
│   └── logs/                   # Training logs
│
├── requirements.txt
└── README.md
```

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended) or CPU
- Windows/Linux/macOS

### Setup

1. **Clone or download the project**

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Verify installation**:
```bash
python -c "from ultralytics import YOLO; print('YOLO installed successfully')"
```

## 📊 Dataset Preparation

### Step 1: Convert XML to YOLO Format

Convert Pascal-VOC XML annotations to YOLO format:

```bash
python scripts/convert_xml_to_yolo.py
```

This will:
- Read all XML files from `dataset/annotations/`
- Convert bounding boxes to YOLO format (normalized coordinates)
- Save TXT files to `dataset/labels_yolo/`

### Step 2: Split Dataset

Split the dataset into train/validation/test sets:

```bash
python scripts/split_dataset.py
```

This creates:
- **70%** training set → `dataset/train/`
- **20%** validation set → `dataset/valid/`
- **10%** test set → `dataset/test/`

### Step 3: Verify Dataset

Visualize random samples with bounding boxes:

```bash
python scripts/visualize_samples.py
```

Optional: Save visualization to file:
```bash
python scripts/visualize_samples.py --output results/samples.png
```

## 🎯 Training

### Basic Training

Train YOLOv8n (nano) model with default settings:

```bash
python scripts/train_model.py
```

### Advanced Training Options

```bash
python scripts/train_model.py \
    --model s \              # Model size: n, s, m, l, x
    --epochs 200 \           # Number of epochs
    --batch 32 \             # Batch size
    --imgsz 640 \            # Image size
    --device 0               # GPU device (0) or 'cpu'
```

### Training Parameters

- **Model sizes**: `n` (nano), `s` (small), `m` (medium), `l` (large), `x` (xlarge)
- **Epochs**: Number of training iterations (default: 100)
- **Batch size**: Adjust based on GPU memory (default: 16)
- **Image size**: Input image resolution (default: 640)

### Training Output

After training, you'll find:
- **Best model**: `models/best.pt`
- **Training logs**: `results/logs/pothole_detection.log`
- **Metrics and plots**: `results/pothole_detection/`

## 🔍 Detection

### Single Image Detection

Detect potholes in a single image:

```bash
python scripts/detect_image.py path/to/image.jpg
```

Options:
```bash
python scripts/detect_image.py image.jpg \
    --model models/best.pt \
    --conf 0.5 \
    --output-dir results/detections
```

### Video Detection

Process a video file:

```bash
python scripts/detect_video.py path/to/video.mp4
```

Options:
```bash
python scripts/detect_video.py video.mp4 \
    --model models/best.pt \
    --conf 0.5 \
    --preview              # Show live preview
```

### Real-Time Detection

Use webcam for real-time detection:

```bash
python scripts/realtime_detect.py
```

Options:
```bash
python scripts/realtime_detect.py \
    --camera 0 \           # Camera device ID
    --conf 0.5 \
    --tts                  # Enable text-to-speech alerts
```

**Controls**:
- Press `q` to quit
- Press `t` to toggle text-to-speech

## 📊 Evaluation

Evaluate trained model on test set:

```bash
python scripts/evaluate_model.py
```

This generates:
- **mAP metrics** (mAP@0.5, mAP@0.5:0.95)
- **Precision, Recall, F1 Score**
- **Confusion matrix**
- **Precision-Recall curves**
- **Detailed metrics file**: `results/metrics/evaluation_metrics.txt`

Options:
```bash
python scripts/evaluate_model.py \
    --model models/best.pt \
    --conf 0.5 \
    --iou 0.5
```

## 🌐 Dashboard

Launch the Streamlit web dashboard:

```bash
streamlit run app/dashboard.py
```

The dashboard provides:
- **Image upload** interface
- **Real-time detection** results
- **Adjustable confidence threshold**
- **Detailed statistics** and bounding boxes
- **Clean, user-friendly UI**

Access the dashboard at `http://localhost:8501`

## 📈 Results

### Expected Performance

With a well-trained model on a good dataset, you can expect:
- **mAP@0.5**: > 0.80
- **Precision**: > 0.85
- **Recall**: > 0.75
- **F1 Score**: > 0.80

### Output Locations

- **Detected images**: `results/detections/`
- **Evaluation metrics**: `results/metrics/`
- **Training logs**: `results/logs/`
- **Model weights**: `models/best.pt`

## 🔧 Configuration

### Dataset Configuration (`dataset/data.yaml`)

```yaml
train: dataset/train/images
val: dataset/valid/images
test: dataset/test/images
nc: 1
names: ['pothole']
```

### Model Configuration

Edit training parameters in `scripts/train_model.py` or use command-line arguments.

## 📝 Usage Examples

### Complete Workflow

```bash
# 1. Convert annotations
python scripts/convert_xml_to_yolo.py

# 2. Split dataset
python scripts/split_dataset.py

# 3. Visualize samples
python scripts/visualize_samples.py

# 4. Train model
python scripts/train_model.py --epochs 100

# 5. Evaluate model
python scripts/evaluate_model.py

# 6. Detect in image
python scripts/detect_image.py test_image.jpg

# 7. Launch dashboard
streamlit run app/dashboard.py
```

## 🛠️ Troubleshooting

### Common Issues

1. **Model not found**
   - Ensure you've trained the model first
   - Check that `models/best.pt` exists

2. **CUDA out of memory**
   - Reduce batch size: `--batch 8`
   - Use smaller model: `--model n`
   - Reduce image size: `--imgsz 416`

3. **No detections**
   - Lower confidence threshold: `--conf 0.3`
   - Check if model is properly trained
   - Verify dataset quality

4. **Import errors**
   - Install all requirements: `pip install -r requirements.txt`
   - Check Python version (3.8+)

## 📚 Additional Resources

- [Ultralytics YOLOv8 Documentation](https://docs.ultralytics.com/)
- [YOLO Format Specification](https://docs.ultralytics.com/datasets/)
- [Streamlit Documentation](https://docs.streamlit.io/)

## 🤝 Contributing

This is a complete, production-ready project. Feel free to:
- Modify training parameters
- Add new features
- Improve visualization
- Optimize performance

## 📄 License

This project is provided as-is for educational and research purposes.

## 🙏 Acknowledgments

- Ultralytics for YOLOv8
- OpenCV for computer vision utilities
- Streamlit for web dashboard framework

---

**Ready to detect potholes!** 🕳️🚗

