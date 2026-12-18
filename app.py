
import streamlit as st
import pandas as pd
import joblib

# Load trained machine learning model
model = joblib.load("crop_model.pkl")

# Page configuration
st.set_page_config(
    page_title="SMART CROP AI",
    page_icon="🌱",
    layout="centered"
)

# Application heading
st.title("🌱 SMART CROP AI")
st.subheader("Intelligent Crop Recommendation System")

st.write(
    "Enter your soil and weather details "
    "to find a suitable crop recommendation."
)

st.divider()

# Input section
st.header("Enter Agricultural Details")

col1, col2 = st.columns(2)

with col1:
    N = st.number_input("Nitrogen (N)", min_value=0.0, value=90.0)
    P = st.number_input("Phosphorus (P)", min_value=0.0, value=42.0)
    K = st.number_input("Potassium (K)", min_value=0.0, value=43.0)
    temperature = st.number_input(
        "Temperature (°C)", value=25.0
    )

with col2:
    humidity = st.number_input(
        "Humidity (%)", min_value=0.0,
        max_value=100.0, value=80.0
    )
    ph = st.number_input(
        "Soil pH", min_value=0.0,
        max_value=14.0, value=6.5
    )
    rainfall = st.number_input(
        "Rainfall (mm)", min_value=0.0, value=200.0
    )

st.divider()

# Prediction
if st.button("🌾 Predict Suitable Crop", use_container_width=True):

    input_data = pd.DataFrame([{
        "N": N,
        "P": P,
        "K": K,
        "temperature": temperature,
        "humidity": humidity,
        "ph": ph,
        "rainfall": rainfall
    }])

    prediction = model.predict(input_data)[0]

    st.success("Crop Recommendation Generated!")

    st.markdown("### 🌱 Recommended Crop")
    st.title(prediction.capitalize())

    # Show top 3 model predictions
    probabilities = model.predict_proba(input_data)[0]

    results = pd.DataFrame({
        "Crop": model.classes_,
        "Model Score": probabilities
    })

    results = results.sort_values(
        by="Model Score", ascending=False
    ).head(3)

    st.markdown("### Top 3 Model Predictions")

    for _, row in results.iterrows():
        st.write(
            f"**{row['Crop'].capitalize()}** – "
            f"{row['Model Score'] * 100:.2f}%"
        )
        st.progress(float(row["Model Score"]))

    st.caption(
        "Scores represent the model's prediction probabilities "
        "for this dataset. They are not guarantees of crop success."
    )

st.divider()

st.caption("SMART CROP AI | Doomsnight 2K26 ML Sprint")
