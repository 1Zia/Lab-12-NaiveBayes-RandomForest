import streamlit as st
import numpy as np
from models.random_forest import train_random_forest

st.title("Random Forest Classifier – Lab 12")

rf_model, _, _ = train_random_forest()

sl = st.slider("Sepal Length", 4.0, 8.0)
sw = st.slider("Sepal Width", 2.0, 4.5)
pl = st.slider("Petal Length", 1.0, 7.0)
pw = st.slider("Petal Width", 0.1, 2.5)

input_data = np.array([[sl, sw, pl, pw]])

prediction = rf_model.predict(input_data)
st.success(f"Predicted Class: {prediction[0]}")
