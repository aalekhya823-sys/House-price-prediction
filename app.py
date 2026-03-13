import streamlit as st
import pickle
import numpy as np

st.title("🏠 USA House Price Prediction")

# Model selection
model_name = st.selectbox(
    "Select Model",
    (
        "LinearRegression",
        "RobustRegression",
        "RidgeRegression",
        "LassoRegression",
        "ElasticNet",
        "PolynomialRegression",
        "SGDRegressor",
        "ANN",
        "RandomForest",
        "SVM",
        "LGBM",
        "XGBoost",
        "KNN"
    )
)

# Load selected model
model = pickle.load(open(f"{model_name}.pkl","rb"))

# User Inputs
income = st.number_input("Average Area Income")
age = st.number_input("Average Area House Age")
rooms = st.number_input("Average Area Number of Rooms")
bedrooms = st.number_input("Average Area Number of Bedrooms")
population = st.number_input("Area Population")

# Prediction
if st.button("Predict Price"):

    input_data = np.array([[income, age, rooms, bedrooms, population]])

    prediction = model.predict(input_data)

    st.success(f"Predicted House Price: ${prediction[0]:,.2f}")