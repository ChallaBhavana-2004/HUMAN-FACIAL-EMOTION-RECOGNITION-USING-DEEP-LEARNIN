from deepface import DeepFace
import urllib.request
import os
import cv2

def main():
    print("Downloading a sample image for testing...")
    image_url = "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/lena.jpg"
    image_path = "sample_face.jpg"
    
    if not os.path.exists(image_path):
        urllib.request.urlretrieve(image_url, image_path)
    
    print("Analyzing image with DeepFace pre-trained models (this will download model weights on first run)...")
    try:
        # DeepFace analyze extracts faces and predicts emotion, age, gender, race by default. We specify only 'emotion'.
        results = DeepFace.analyze(img_path=image_path, actions=['emotion'], enforce_detection=False)
        
        # DeepFace can return a list if multiple faces are found
        if isinstance(results, list):
            result = results[0]
        else:
            result = results
            
        print("\n" + "="*40)
        print("ANALYSIS COMPLETE")
        print("="*40)
        print(f"File Processed: {image_path}")
        print(f"Dominant Emotion Predicted: {result['dominant_emotion'].upper()}")
        print("-" * 40)
        print("Confidence Scores across all emotions:")
        for emotion, score in result['emotion'].items():
            print(f"  - {emotion.capitalize()}: {score:.2f}%")
        print("="*40)
        
    except Exception as e:
        print(f"DeepFace encountered an error: {e}")

if __name__ == "__main__":
    main()
