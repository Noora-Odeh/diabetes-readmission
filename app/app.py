import joblib
import streamlit as st

st.title("Diabetes 30-Day Readmission Risk")

bundle = joblib.load("model.joblib")

st.success("Model loaded successfully")
st.write("Number of input features:",
         len(bundle["numeric_cols"]) + len(bundle["categorical_cols"]))