# 🌱 SMART CROP AI

### An Intelligent Crop Recommendation System Using Soil and Weather Analysis

## About the Project
SMART CROP AI is a machine learning-based crop recommendation system that predicts suitable crops using soil nutrient values and weather conditions.

## Features
- Crop prediction using seven agricultural parameters.
- Random Forest classification model.
- Top three crop predictions with model scores.
- Interactive Streamlit web application.

## Input Parameters
- Nitrogen (N)
- Phosphorus (P)
- Potassium (K)
- Temperature
- Humidity
- Soil pH
- Rainfall

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib

## Machine Learning Model
Random Forest Classifier.

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the application:

```bash
streamlit run app.py
```

## Model Evaluation
The model achieved 100% accuracy on the reported 440-row held-out test split. This is dataset-specific evaluation and does not establish real-world agricultural performance.

## Project
Doomsnight 2K26 ML Sprint

## Author
SMART CROP AI Project Team
