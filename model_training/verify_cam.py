import cv2
import numpy as np
import tensorflow as tf
import argparse

def verify_cam(age_model_path, gender_model_path):
    # Load Models
    print("Loading models...")
    try:
        age_model = tf.keras.models.load_model(age_model_path)
        gender_model = tf.keras.models.load_model(gender_model_path)
        print("Models loaded successfully.")
    except Exception as e:
        print(f"Error loading models: {e}")
        return

    # Initialize Webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    # Face Detection (Haar Cascade)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    print("Starting webcam... Press 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            # Extract Face
            face_img = frame[y:y+h, x:x+w]
            
            # Preprocess for Model
            try:
                face_input = cv2.resize(face_img, (128, 128))
                face_input = cv2.cvtColor(face_input, cv2.COLOR_BGR2RGB)
                face_input = face_input / 255.0
                face_input = np.expand_dims(face_input, axis=0)

                # Predict
                predicted_age = age_model.predict(face_input, verbose=0)[0][0]
                predicted_gender_prob = gender_model.predict(face_input, verbose=0)[0][0]
                
                gender_label = "Female" if predicted_gender_prob > 0.5 else "Male"
                
                # Draw Box and Label
                label = f"{gender_label}, {int(predicted_age)}"
                color = (0, 255, 0) if gender_label == "Male" else (255, 0, 255)
                
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            except Exception as e:
                print(f"Prediction error: {e}")

        cv2.imshow('AI Facial Age & Gender Estimator', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--age_model', type=str, default='age_model.h5', help='Path to age model')
    parser.add_argument('--gender_model', type=str, default='gender_model.h5', help='Path to gender model')
    
    args = parser.parse_args()
    
    verify_cam(args.age_model, args.gender_model)
