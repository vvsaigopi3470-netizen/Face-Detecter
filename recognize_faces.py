import cv2
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

from gender_predictor import predict_gender

# Configuration
MODEL_PATH = "models/face_model.keras"
LABEL_MAP_PATH = "label_map.json"
IMG_SIZE = (224, 224)
THRESHOLD = 0.5  # Confidence threshold

def recognize():
    # Load model and labels
    if not os.path.exists(MODEL_PATH) or not os.path.exists(LABEL_MAP_PATH):
        print("Model or Label Map not found. Please run train_model.py first.")
        return

    print("Loading model...")
    model = load_model(MODEL_PATH)
    
    with open(LABEL_MAP_PATH, 'r') as f:
        label_map = json.load(f)
    
    # Load Haar Cascade for face detection
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    # Initialize webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Starting webcam... Press 'q' to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert to grayscale for detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            # Tighten the crop to focus on the face only (reduce background)
            # Crop 10% from the edges
            y_start = y + int(h * 0.1)
            y_end = y + h - int(h * 0.1)
            x_start = x + int(w * 0.1)
            x_end = x + w - int(w * 0.1)
            
            face_img = frame[y_start:y_end, x_start:x_end]
            
            if face_img.size == 0:
                continue

            # Preprocess face for model
            face_img_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            face_img_resized = cv2.resize(face_img_rgb, IMG_SIZE)
            face_img_array = tf.keras.preprocessing.image.img_to_array(face_img_resized)
            face_img_array = np.expand_dims(face_img_array, axis=0)
            
            # Predict
            predictions = model.predict(face_img_array, verbose=0)
            score = np.max(predictions)
            class_idx = np.argmax(predictions)
            
            # Debug: Print all scores to console to see if names are changing
            probs_str = ", ".join([f"{label_map[str(i)]}: {p:.2f}" for i, p in enumerate(predictions[0])])
            print(f"Scores -> {probs_str}")

            name = "Unknown"
            if score > THRESHOLD:
                name = label_map[str(class_idx)]
                color = (0, 255, 0) # Green for high confidence
            elif score > 0.3:
                name = "Low Confidence"
                color = (0, 255, 255) # Yellow for low confidence
            else:
                name = "Unknown"
                color = (0, 0, 255) # Red for unknown
            
            # Draw bounding box and labels (name + gender)
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            label = f"{name} ({score*100:.1f}%)"
            gender_label = predict_gender(face_img, name)
            cv2.putText(frame, label, (x, y - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(frame, gender_label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

        # Display the result
        cv2.imshow('Face Recognition', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    import os
    recognize()
print("Prediction:", prediction)
print("Class ID:", class_id)
print("Person:", person)
   