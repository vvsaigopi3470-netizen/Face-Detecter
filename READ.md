# Implementation Plan - Face Recognition System

This project aims to build a CNN-based face recognition system that identifies individuals in real-time using a webcam.

## 1. Project Structure
```
/
├── data/
│   └── registered_faces/      # Training images (joshna, kanoj, lalitha, sowmya)
├── models/
│   └── face_model.keras       # Saved CNN model
├── label_map.json             # Class mapping (indices to names)
├── train_model.py             # Script to build and train the CNN
└── recognize_faces.py         # Real-time recognition using webcam
```

## 2. Methodology

### Phase 1: Data Preprocessing
- Traverse `data/registered_faces`.
- Use OpenCV's Haar Cascade to detect faces in each image to ensure we only train on face features.
- Resize faces to 224x224.
- Data Augmentaton to handle small dataset.

### Phase 2: Model Architecture
- Use **MobileNetV2** as a base (pre-trained on ImageNet).
- Add custom Dense layers for classifying 4 people.

### Phase 3: Training
- Train for 20-30 epochs.
- Save the model as `models/face_model.keras`.

### Phase 4: Real-time Recognition
- Use OpenCV to capture video.
- Detect faces, predict using the CNN, and overlay names.
