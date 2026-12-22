
# Landmine Detection using Thermal Images

## 1. Project Overview
YOLO-based object detection system designed to
identify landmine-like targets in thermal images.

## 2. Model Information
- Model: YOLO
- Weights: model/best.pt
- Detection Class: Landmine
- Input: Thermal images/video

## 3. Installation

Install Python and required dependencies.

```bash
pip install -r requirements.txt
```

## 4. Run Image Detection

```bash
python detection/image_detection.py
```

## 5. Run Live Detection

```bash
python detection/live_detection.py
```

## 6. Training

Refer to training/train.py and training/data.yaml.

## 7. Dataset

Refer to dataset/DATASET_INFO.md.

## 8. Model Performance

Refer to MODEL_REPORT.md.

## 9. Limitations

This is an experimental detection model.
It is not independently validated for operational
landmine clearance or safety-critical decisions.
