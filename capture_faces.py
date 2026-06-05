import cv2
import os
import time

def capture_faces(person_name, num_images=50):
    save_path = f"data/registered_faces/{person_name}"
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    cap = cv2.VideoCapture(0)
    
    print(f"Capturing faces for {person_name}. Please look at the camera and move slowly...")
    count = 0
    while count < num_images:
        ret, frame = cap.read()
        if not ret:
            break
            
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        for (x, y, w, h) in faces:
            face = frame[y:y+h, x:x+w]
            # Save the face image
            file_name = f"{save_path}/face_{int(time.time()*1000000)}.jpg"
            cv2.imwrite(file_name, face)
            count += 1
            
            # Draw on frame for feedback
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.putText(frame, f"Captured: {count}/{num_images}", (x, y-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            
        cv2.imshow('Face Capture', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()
    print(f"Successfully captured {count} images for {person_name}.")
    print("Please run train_model.py to retrain the model with new data.")

if __name__ == "__main__":
    name = input("Enter the name of the person: ")
    capture_faces(name)
