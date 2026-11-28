import streamlit as st
import joblib
import pandas as pd

model = joblib.load("iris_model.pkl")

st.title("Iris Flower Prediction")

sepal_length = st.slider("Sepal length (cm)", 4.0, 8.0, 5.8)
sepal_width = st.slider("Sepal width (cm)", 2.0, 4.5, 3.0)
petal_length = st.slider("Petal length (cm)", 1.0, 7.0, 4.3)
petal_width = st.slider("Petal width (cm)", 0.1, 2.5, 1.3)

if st.button("Prediction"):
    data = pd.DataFrame(
        [[sepal_length, sepal_width, petal_length, petal_width]],
        columns=["sepal_length", "sepal_width", "petal_length", "petal_width"],
    )
    result = model.predict(data)[0]
    st.success(f"Predicted Iris Species: {result}")