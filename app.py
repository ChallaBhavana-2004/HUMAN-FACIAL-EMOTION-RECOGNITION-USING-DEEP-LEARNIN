import streamlit as st
from deepface import DeepFace
import cv2
import numpy as np
from PIL import Image

def main():
    st.set_page_config(page_title="Facial Emotion Detection", page_icon="😊", layout="centered")
    
    st.title("😊 Facial Emotion Detection")
    st.markdown("Upload an image and the app will detect the dominant facial emotion along with confidence scores for other emotions using DeepFace.")
    
    uploaded_file = st.file_uploader("Choose an image file...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        # Load the image using PIL
        try:
            image = Image.open(uploaded_file)
            st.image(image, caption='Uploaded Image', use_container_width=True)
            
            # Convert PIL image to OpenCV format (numpy array)
            img_array = np.array(image)
            
            # Convert RGB to BGR if it's a color image
            if len(img_array.shape) == 3 and img_array.shape[2] == 3:
                img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            else:
                img_bgr = img_array
                
            with st.spinner("Analyzing facial emotions..."):
                try:
                    # DeepFace analyze extracts faces and predicts emotions
                    results = DeepFace.analyze(img_path=img_bgr, actions=['emotion'], enforce_detection=False)
                    
                    # DeepFace can return a list if multiple faces are found
                    if isinstance(results, list):
                        result = results[0]
                    else:
                        result = results
                        
                    dominant_emotion = result['dominant_emotion']
                    emotion_scores = result['emotion']
                    
                    # Display the most dominant emotion as text
                    st.success(f"### Dominant Emotion: {dominant_emotion.capitalize()}")
                    
                    # Output a bar chart showing emotion probabilities
                    st.write("#### Emotion Probabilities")
                    
                    # Streamlit natively supports rendering dictionaries as bar charts
                    st.bar_chart(emotion_scores)
                    
                except Exception as e:
                    st.error(f"DeepFace encountered an error during analysis: {e}")
                    
        except Exception as e:
            st.error(f"Error reading image file: {e}")

if __name__ == "__main__":
    main()
