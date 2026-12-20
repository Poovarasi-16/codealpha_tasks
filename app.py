import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load saved model and scaler
model = joblib.load("best_disease_prediction_model.pkl")
scaler = joblib.load("scaler.pkl")

# Page configuration
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

# Title
st.title("❤️ Heart Disease Prediction")
st.write("Enter patient details to predict heart disease.")

st.divider()

# Patient inputs
st.subheader("Patient Details")

age = st.number_input("Age", 29, 77, 45)

sex = st.selectbox("Sex", [0, 1],
                   format_func=lambda x: "Female" if x == 0 else "Male")

cp = st.selectbox("Chest Pain Type (cp)", [0, 1, 2, 3])

trestbps = st.number_input("Resting Blood Pressure", 94, 200, 120)

chol = st.number_input("Cholesterol", 126, 564, 200)

fbs = st.selectbox("Fasting Blood Sugar (fbs)", [0, 1])

restecg = st.selectbox("Resting ECG (restecg)", [0, 1, 2])

thalach = st.number_input("Maximum Heart Rate", 71, 202, 150)

exang = st.selectbox("Exercise Induced Angina", [0, 1])

oldpeak = st.number_input("Oldpeak", 0.0, 6.2, 1.0, step=0.1)

slope = st.selectbox("Slope", [0, 1, 2])

ca = st.selectbox("Major Vessels (ca)", [0, 1, 2, 3, 4])

thal = st.selectbox("Thal", [0, 1, 2, 3])

st.divider()

# Prediction button
if st.button("Predict Heart Disease", type="primary"):

    input_data = pd.DataFrame([[
        age, sex, cp, trestbps, chol,
        fbs, restecg, thalach, exang,
        oldpeak, slope, ca, thal
    ]], columns=[
        'age', 'sex', 'cp', 'trestbps', 'chol',
        'fbs', 'restecg', 'thalach', 'exang',
        'oldpeak', 'slope', 'ca', 'thal'
    ])

    scaled_data = scaler.transform(input_data)

    prediction = model.predict(scaled_data)

    st.subheader("Prediction Result")

    if prediction[0] == 1:
        st.error("Heart Disease Risk Detected")
    else:
        st.success("No Heart Disease Detected")

    st.info("This is an ML model prediction, not a medical diagnosis. Please consult a qualified doctor.")