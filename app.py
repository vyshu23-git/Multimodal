import streamlit as st

from text_detector import detect_text_emotion
from face_detector import detect_face_emotion
from speech_detector import detect_speech_emotion

st.set_page_config(page_title="Emotional Sense AI", layout="wide")

st.title("🧠 Emotional Sense AI")
st.subheader("Multimodal Emotion Detection & Mood Assistant")

left, right = st.columns(2)

face_emotion = None
speech_emotion = None
text_emotion = None

with left:

    st.header("Emotion Detection")

    st.subheader("Face Detection")
    img = st.camera_input("Capture your face")

    if img:
        face_emotion, face_score = detect_face_emotion(img)

    st.subheader("Speech Detection")
    if st.button("🎤 Analyze Speech"):
        speech_emotion, speech_score = detect_speech_emotion(None)

    st.subheader("Text Input")
    text = st.text_area("How are you feeling today?")

    if text:
        text_emotion, text_score = detect_text_emotion(text)

with right:

    st.header("Mood Booster")

    if st.button("🎵 Music"):
        st.write("Try listening to uplifting music!")

    if st.button("🧩 Riddles / Quiz"):
        st.write("What has keys but can't open locks? A piano.")

    if st.button("💬 Quotes"):
        st.write("Your emotions are valid signals, not enemies.")

    if st.button("😂 Jokes"):
        st.write("Why did the neural network break up? Too many layers of issues.")

st.divider()

st.subheader("Result Card")

st.write("Face Emotion:", face_emotion)
st.write("Speech Emotion:", speech_emotion)
st.write("Text Emotion:", text_emotion)

if face_emotion or speech_emotion or text_emotion:
    st.success("Mood analysis completed!")