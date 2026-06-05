import streamlit  as st
import pandas as pd
from predict import predict_single,load_model

st.set_page_config(page_title="Bike Demand Predictor")
st.title("Bike Demand Predictor")
st.write("Fill in the details below to predict bike rental demand.")
hr = st.slider("Hour of the day", 0, 23, 12)
atemp = st.slider("Feels-like temperature (normalized)", 0.0, 1.0, 0.5)
windspeed = st.slider("Wind speed (normalized)", 0.0, 1.0, 0.2)

holiday = st.selectbox("Is it a holiday?", ["No", "Yes"])
workingday = st.selectbox("Is it a working day?", ["Not a Working Day", "Working Day"])
weathersit = st.selectbox("Weather condition", [
    "Clear",
    "Mist",
    "Light Snow or Rain"
])

if st.button("Predict Demand"):
    input_dict = {
        "hr": [hr],
        "holiday": [holiday],
        "workingday": [workingday],
        "atemp": [atemp],
        "windspeed": [windspeed],
        "weathersit": [weathersit]
    }
    input_df = pd.DataFrame(input_dict)
    model = load_model()
    result = predict_single(model, input_df, from_app=True)
    st.success(f"Predicted bike demand: **{int(result[0])}** rentals")