import streamlit as st
import librosa
import numpy as np
import joblib

# Load trained model + encoder
model = joblib.load("model.pkl")
le = joblib.load("label_encoder.pkl")

st.title("🎙 Voice Driven Feedback Analysis")

st.write("Upload a voice/audio file (.wav) to analyze feedback")

# Upload audio file
uploaded_file = st.file_uploader("Choose a WAV file", type=["wav"])

if uploaded_file is not None:

    # Save file temporarily
    with open("temp.wav", "wb") as f:
        f.write(uploaded_file.read())

    st.audio("temp.wav")  # ▶ Play audio

    # Load audio
    audio, sr = librosa.load("temp.wav", sr=None)

    # Extract MFCC features
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    mfcc = np.mean(mfcc.T, axis=0)

    # Prediction
    prediction = model.predict([mfcc])
    label = le.inverse_transform(prediction)

    st.success(f"🧠 Predicted Feedback: {label[0]}")