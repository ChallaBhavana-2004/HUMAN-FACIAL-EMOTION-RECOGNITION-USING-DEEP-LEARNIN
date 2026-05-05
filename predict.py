import cv2
import numpy as np
import os
import argparse
from tensorflow.keras.models import load_model

# Mapping class indices to emotion labels
emotion_dict = {0: "Angry", 1: "Disgust", 2: "Fear", 3: "Happy", 4: "Neutral", 5: "Sad", 6: "Surprise"}

def predict_emotion():
    parser = argparse.ArgumentParser(description="Predict facial emotions from live webcam or an image file.")
    parser.add_argument('--image', type=str, help="Path to input image. If omitted, starts webcam.")
    args = parser.parse_args()

    model_path = 'emotion_model.h5'
    cascade_path = 'haarcascade_frontalface_default.xml'

    if not os.path.exists(model_path):
        print(f"Error: Model file '{model_path}' not found. Please run train.py first.")
        return
    if not os.path.exists(cascade_path):
        print(f"Error: Cascade file '{cascade_path}' not found. Please run download_haarcascade.py first.")
        return

    # Load model and cascade
    model = load_model(model_path)
    face_cascade = cv2.CascadeClassifier(cascade_path)

    # Function to process frame and draw bounding box
    def process_frame(frame):
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.3, minNeighbors=5)

        for (x, y, w, h) in faces:
            # Draw rectangle around the face
            cv2.rectangle(frame, (x, y - 50), (x + w, y + h + 10), (255, 0, 0), 2)
            
            # Extract Region of Interest for the internal Face
            roi_gray = gray_frame[y:y + h, x:x + w]
            cropped_img = np.expand_dims(np.expand_dims(cv2.resize(roi_gray, (48, 48)), -1), 0)
            
            # Predict the emotion
            prediction = model.predict(cropped_img)
            maxindex = int(np.argmax(prediction))
            emotion = emotion_dict[maxindex]
            
            # Print the text on top
            cv2.putText(frame, emotion, (x + 20, y - 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
            
        return frame

    if args.image:
        if not os.path.exists(args.image):
            print(f"Error: Image '{args.image}' not found.")
            return
        frame = cv2.imread(args.image)
        frame = process_frame(frame)
        cv2.imshow('Facial Emotion Recognition', frame)
        cv2.waitKey(0) # Wait for any key to close
        cv2.destroyAllWindows()
    else:
        # Start Webcam
        cap = cv2.VideoCapture(0)
        print("Started webcam. Press 'q' while focused on the video window to quit.")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            frame = process_frame(frame)
            cv2.imshow('Facial Emotion Recognition - Video', cv2.resize(frame, (1200, 860)))
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
        cap.release()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    predict_emotion()
