# YOLOv8 Self-Driving Car Detection Model

## Model Information
- Architecture: YOLOv8n (Nano)
- Task: Object Detection
- Dataset: Self-Driving Cars (Udacity)
- Classes: car, truck, pedestrian, bicyclist, light

## Performance Metrics
- mAP@0.5: 0.5212
- mAP@0.5:0.95: 0.2615

## Files
- `best_model.pt`: PyTorch model (recommended)
- `best_model.onnx`: ONNX format (for deployment)
- `data_config.yaml`: Dataset configuration
- `class_mapping.json`: Class name to index mapping
- `model_metadata.json`: Complete model metadata

## Usage

### Python (PyTorch)
```python
from ultralytics import YOLO

# Load model
model = YOLO('best_model.pt')

# Predict on image
results = model.predict('image.jpg', conf=0.3)

# Predict on video
results = model.predict('video.mp4', conf=0.3, save=True)
```

### ONNX Runtime
```python
import onnxruntime as ort

# Load ONNX model
session = ort.InferenceSession('best_model.onnx')

# Run inference
outputs = session.run(None, {input_name: input_data})
```

## Recommended Settings
- Confidence Threshold: 0.3
- NMS IoU Threshold: 0.45
- Input Size: 640x640

## Class Mapping
- 0: car
- 1: truck
- 2: pedestrian
- 3: bicyclist
- 4: light
