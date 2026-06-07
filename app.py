import streamlit as st
import numpy as np
import joblib

# Load model and encoders
model    = joblib.load("xgb_model.pkl")
encoders = joblib.load("encoders.pkl")

st.title("🚗 Used Car Price Prediction System")
st.write("Enter car details below:")

# Helper: selectbox that returns encoded int
def encoded_selectbox(label, col):
    enc = encoders[col]
    options = list(enc.classes_)                          # actual labels e.g. ['Toyota', 'Honda', ...]
    choice = st.selectbox(label, options)
    return int(enc.transform([choice])[0])                # encode behind the scenes

# ── Categorical fields (dropdowns with real labels) ──────────────────────────
brand        = encoded_selectbox("Brand",              'brand')
fuel_type    = encoded_selectbox("Fuel Type",          'fuel_type')
transmission = encoded_selectbox("Transmission Type",  'transmission_type')
accident     = encoded_selectbox("Accident History",   'accident')
clean_title  = encoded_selectbox("Clean Title",        'clean_title')
ext_col      = encoded_selectbox("Exterior Color",     'ext_col')
int_col      = encoded_selectbox("Interior Color",     'int_col')

# ── Numeric fields ────────────────────────────────────────────────────────────
model_year   = st.number_input("Model Year",    min_value=1970, max_value=2025, value=2018)
car_age      = 2025 - model_year                          # auto-computed, not shown to user
milage       = st.number_input("Mileage (miles)", min_value=0, value=30000)
horsepower   = st.number_input("Horsepower",    min_value=0, value=150)
engine_size  = st.number_input("Engine Size (L)", min_value=0.0, value=2.0, step=0.1)

# ── Prediction ────────────────────────────────────────────────────────────────
if st.button("Predict Price"):
    features = np.array([[
        brand, model_year, car_age, milage,
        fuel_type, transmission, accident, clean_title,
        horsepower, engine_size, ext_col, int_col
    ]])

    prediction = model.predict(features)
    st.success(f"Estimated Car Price: **${prediction[0]:,.2f}**")