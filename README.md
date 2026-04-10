# Lab Assignment 3 — Multi-Task Vision System using YOLO
---

## Group Members

| Name | Roll Number | Part |
|------|-------------|------|
| Vaishnavi Thorave | 202301040261 | Part A — Object Detection |
| Preeti Koli | 202301040213 | Part B — Image Classification |
| Sakshi Bhingarkar | 202301040260 | Part C — Pose Estimation |
| Kulshree Sanjay Nakshane | 202301040299 | Part D — Oriented Bounding Box (OBB) |

---

## Objective

Design and implement a multi-task computer vision system using modern YOLO models (v8 and beyond) to perform:

- Object Detection
- Image Classification
- Pose Estimation
- Oriented Bounding Box (OBB) Detection

---

## Framework

- **Ultralytics YOLO** (v8 / v9 / v10 / v11)
- All work done on **local machines** (no cloud platforms)

---

## Repository Structure

```
Lab-Assignment-3-YOLO/
│
├── PartA_ObjectDetection/
│   └── ...                        # Vaishnavi Thorave
│
├── PartB_Classification/
│   └── ...                        # Preeti Koli
│
├── PartC_PoseEstimation/
│   └── ...                        # Sakshi Bhingarkar
│
├── PartD_OBB/
│   ├── yolo_obb_train.py          # Full training pipeline
│   ├── test_obb_model.py          # Model testing & verification
│   └── README_PartD.md            # Part D specific notes
│
└── README.md
```

---

## Part A — Object Detection

**Assigned to:** Vaishnavi Thorave (202301040261)

- Model: YOLOv8 Nano / Small
- Dataset: Roboflow detection dataset
- Task: Train and evaluate standard object detection

---

## Part B — Image Classification

**Assigned to:** Preeti Koli (202301040213)

- Model: YOLO classification model
- Dataset: Roboflow classification dataset
- Task: Train and evaluate image classification

---

## Part C — Pose Estimation

**Assigned to:** Sakshi Bhingarkar (202301040260)

- Model: YOLO pose model
- Dataset: Roboflow / COCO format
- Task: Train and evaluate human pose estimation

---

## Part D — Oriented Bounding Box (OBB)

**Assigned to:** Kulshree Sanjay Nakshane (202301040299)

- **Model:** YOLOv8n-OBB (Nano)
- **Dataset:** DOTA — Roboflow v6 ([Dataset Link](https://universe.roboflow.com/object-detection-dota/object-detector-with-dota-dataset))
- **Classes (10):** armored-vehicle, bridge, harbor, helicopter, large-vehicle, plane, roundabout, ship, small-vehicle, storage-tank

### Scripts

| File | Description |
|------|-------------|
| `yolo_obb_train.py` | Dataset extraction, YAML fixing, training, evaluation, inference |
| `test_obb_model.py` | Model loading, inference, OBB visualisation, rotation angle proof, metrics |

### Setup & Run

```bash
# Install dependencies
pip install ultralytics opencv-python matplotlib pyyaml numpy

# Train the model
python yolo_obb_train.py

# Test the trained model
python test_obb_model.py
```

### Training Config

| Parameter | Value |
|-----------|-------|
| Model | yolov8n-obb.pt |
| Epochs | 30 |
| Image Size | 640 |
| Batch Size | 4 |
| Device | CPU |
| Learning Rate | 0.01 |

## Dataset Links

| Part | Dataset |
| Part D | [DOTA Object Detector v6](https://universe.roboflow.com/object-detection-dota/object-detector-with-dota-dataset) |
