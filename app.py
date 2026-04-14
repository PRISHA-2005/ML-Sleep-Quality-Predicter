import streamlit as st
import pandas as pd
import joblib


model = joblib.load("sleep_model.pkl")

st.title("Sleep Quality Prediction App")

st.write("Enter your details below:")

gender = st.selectbox("Gender", ["Female", "Male"])
age = st.slider("Age", 18, 60)
sleep_duration = st.slider("Sleep Duration", 3.0, 10.0)
physical = st.slider("Physical Activity Level", 10, 100)
stress = st.slider("Stress Level", 1, 10)
bmi = st.selectbox("BMI Category", ["Normal", "Overweight", "Obese"])
heart = st.slider("Heart Rate", 50, 120)
steps = st.slider("Daily Steps", 1000, 15000)
disorder = st.selectbox("Sleep Disorder", ["None", "Insomnia", "Sleep Apnea"])



gender = 1 if gender == "Male" else 0

bmi_dict = {
    "Normal":0,
    "Overweight":1,
    "Obese":2
}

bmi = bmi_dict[bmi]

disorder_dict = {
    "None":0,
    "Insomnia":1,
    "Sleep Apnea":2
}

disorder = disorder_dict[disorder]


if st.button("Predict Sleep Quality"):

    user_data = pd.DataFrame({
        'Gender':[gender],
        'Age':[age],
        'Sleep Duration':[sleep_duration],
        'Physical Activity Level':[physical],
        'Stress Level':[stress],
        'BMI Category':[bmi],
        'Heart Rate':[heart],
        'Daily Steps':[steps],
        'Sleep Disorder':[disorder]
    })

    prediction = model.predict(user_data)

    sleep_score = prediction[0] * 10

    st.success(f"Predicted Sleep Quality: {prediction[0]}")
    st.success(f"Sleep Score: {sleep_score}")


    if sleep_score >= 80:
        st.success("Excellent Sleep 😴")

    elif sleep_score >= 60:
        st.info("Good Sleep 🙂")

    elif sleep_score >= 40:
        st.warning("Poor Sleep 😐")

    else:
        st.error("Very Poor Sleep 😞")