import streamlit as st
from deepface import DeepFace
import numpy as np
from PIL import Image
import cv2

st.set_page_config(page_title="Face Emotion Detector", page_icon="😊")
st.title("😊 Face Emotion Detector")
st.write("Upload a face photo to detect emotions!")

uploaded_file = st.file_uploader("Upload a face image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", width=300)
    
    with st.spinner("Analyzing emotion..."):
        try:
            img_array = np.array(image.convert("RGB"))
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            
            result = DeepFace.analyze(
                img_path=img_bgr,
                actions=['emotion'],
                enforce_detection=False
            )
            
            emotion = result[0]['dominant_emotion']
            all_emotions = result[0]['emotion']
            
            emoji_map = {
                'happy': '😄',
                'sad': '😢',
                'angry': '😠',
                'surprise': '😲',
                'fear': '😨',
                'disgust': '🤢',
                'neutral': '😐'
            }
            
            emoji = emoji_map.get(emotion, '😊')
            
            st.success(f"Detected Emotion: {emoji} **{emotion.upper()}**")
            
            st.subheader("Emotion Breakdown:")
            for em, score in sorted(all_emotions.items(), 
                                   key=lambda x: x[1], reverse=True):
                st.progress(int(score), text=f"{em}: {score:.1f}%")
                
        except Exception as e:
            st.error(f"Error: {str(e)}")