# Face Recognition System - Project Completed

I have implemented the Face Recognition System using a CNN (MobileNetV2 Transfer Learning). The system can now recognize the people whose images were provided in the `data` directory.

## Project Files
- **`train_model.py`**: Prepares the dataset, applies data augmentation, and trains a CNN model.
- **`recognize_faces.py`**: Captures video from the webcam, detects faces, and uses the trained model to display names.
- **`models/face_model.keras`**: The trained CNN model.
- **`label_map.json`**: Mapping of model indices to names.

## How it Works
1. **Model**: I used **MobileNetV2** as a feature extractor. It is a state-of-the-art CNN architecture that is lightweight and efficient for real-time applications.
2. **Preprocessing**: The images were resized to 224x224 and normalized. I also added data augmentation to make the model more robust.
3. **Detection**: I used OpenCV's Haar Cascade classifier to quickly locate faces.

## How to Run
1. **Ensure your webcam is connected.**
2. **Run the recognition script**:
   ```powershell
   python recognize_faces.py
   ```
3. **To Exit**: Press the **'q'** key on your keyboard while the camera window is focused.
