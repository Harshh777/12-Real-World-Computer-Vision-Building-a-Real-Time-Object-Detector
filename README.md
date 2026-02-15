# Real-Time Object Detection with YOLO

A comprehensive computer vision project implementing real-time object detection using YOLO (You Only Look Once) and Haar Cascades. This notebook demonstrates multiple detection techniques for images, videos, and live webcam feeds.

## Overview

This project explores object detection using two main approaches:

1. **Haar Cascades**: Classical computer vision approach for face and feature detection
2. **YOLO v26**: State-of-the-art deep learning model for real-time object detection and segmentation

## Features

- Face detection using Haar Cascade classifiers
- Real-time object detection with YOLO v26
- Instance segmentation with YOLO v26-seg
- Video processing capabilities
- Live webcam detection (Google Colab compatible)
- Support for multiple object classes (80+ COCO dataset categories)

## Requirements
```
opencv-python
ultralytics
numpy
PIL
```

## Installation
```bash
pip install opencv-python ultralytics pillow numpy
```

## Usage

### 1. Haar Cascade Face Detection

The notebook includes face detection using OpenCV's pre-trained Haar Cascade classifiers:
```python
import cv2

# Load the cascade classifier
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Detect faces in an image
faces = face_cascade.detectMultiScale(gray_image, scaleFactor=1.1, minNeighbors=5)
```

### 2. YOLO Object Detection

Basic object detection on images:
```python
from ultralytics import YOLO

# Load model
model = YOLO("yolo26n.pt")

# Predict on image
results = model("path/to/image.jpg")

# Access detection results
for result in results:
    boxes = result.boxes.xyxy  # bounding box coordinates
    classes = result.boxes.cls  # class IDs
    confidences = result.boxes.conf  # confidence scores
    names = [result.names[cls.item()] for cls in result.boxes.cls.int()]
```

### 3. Video Processing

Process video files or YouTube streams:
```bash
yolo predict model=yolo26n-seg.pt source='video.mp4' imgsz=320
```

Or directly from YouTube:
```bash
yolo predict model=yolo26n-seg.pt source='https://youtu.be/VIDEO_ID' imgsz=320
```

### 4. Webcam Detection

Real-time object detection from webcam (optimized for Google Colab):
```python
# The notebook includes a complete webcam implementation
# with frame capture and real-time visualization
```

## Model Variants

- **yolo26n.pt**: Nano model - fastest, smallest
- **yolo26n-seg.pt**: Nano segmentation model - includes instance segmentation masks
- **yolo26s.pt**: Small model - balanced speed and accuracy
- **yolo26m.pt**: Medium model - higher accuracy
- **yolo26l.pt**: Large model - best accuracy

## Detection Capabilities

The YOLO model can detect 80 different object classes from the COCO dataset, including:

- People
- Vehicles (car, bus, truck, motorcycle, bicycle)
- Animals (cat, dog, bird, horse, etc.)
- Common objects (chair, table, laptop, phone, etc.)
- And many more

## Output Format

Detection results include:
- **Bounding boxes**: Coordinates (x1, y1, x2, y2)
- **Class labels**: Object category names
- **Confidence scores**: Detection certainty (0-1)
- **Segmentation masks**: Pixel-level object boundaries (seg models only)

## Performance

The notebook demonstrates real-time performance metrics:
- Preprocessing: ~8ms per frame
- Inference: ~50-300ms per frame (depending on hardware)
- Postprocessing: <1ms per frame

## Project Structure
```
.
├── 12_Real_World_Computer_Vision_Building_a_Real_Time_Object_Detector__1_.ipynb
├── README.md
└── requirements.txt
```

## Key Concepts Covered

1. **Object Detection Pipeline**
   - Image preprocessing
   - Model inference
   - Post-processing and visualization

2. **Haar Cascades**
   - Classical feature-based detection
   - Face and feature detection

3. **YOLO Architecture**
   - Single-stage detection
   - Real-time performance
   - Multiple object detection in one pass

4. **Segmentation**
   - Instance segmentation
   - Pixel-level object masks

## Google Colab Support

This notebook is designed to run in Google Colab with:
- GPU acceleration support
- Webcam integration using JavaScript
- IPython display utilities

## Tips for Best Results

1. **Model Selection**: Use nano models for real-time applications, larger models for accuracy
2. **Image Size**: Smaller sizes (320-640) for speed, larger for accuracy
3. **Confidence Threshold**: Adjust based on your use case (default: 0.25)
4. **NMS Threshold**: Control overlapping detections (default: 0.45)

## Example Applications

- Security and surveillance systems
- Traffic monitoring
- Crowd counting
- Retail analytics
- Sports analysis
- Autonomous vehicles

## Limitations

- Performance depends on hardware capabilities
- Accuracy may vary with lighting conditions
- Small object detection can be challenging
- Real-time processing requires adequate GPU resources

## Contributing

Feel free to fork this project and submit pull requests for improvements.

## Acknowledgments

- Ultralytics YOLO implementation
- OpenCV community
- COCO dataset

## References

- [Ultralytics YOLOv8 Documentation](https://docs.ultralytics.com/)
- [OpenCV Documentation](https://docs.opencv.org/)
- [COCO Dataset](https://cocodataset.org/)

## Contact

For questions or suggestions, please open an issue in the repository.
