import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Readmission Risk")
st.title("Diabetes 30-Day Readmission Risk")
st.caption("Decision support for the hospital follow-up team. Not a medical diagnosis.")


@st.cache_resource
def load_bundle():
    return joblib.load("model.joblib")


bundle = load_bundle()
model = bundle["model"]
defaults = bundle["defaults"]
THRESHOLD = bundle["threshold"]

DISCHARGE = {
    "Home": "1",
    "Home with home health service": "6",
    "Skilled nursing facility": "3",
    "Another short-term hospital": "2",
    "Rehabilitation facility": "22",
}

st.subheader("Patient information")
col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 5, 95, int(defaults["age"]), step=10)
    time_in_hospital = st.number_input("Days in hospital", 1, 14, int(defaults["time_in_hospital"]))
    num_medications = st.number_input("Number of medications", 1, 81, int(defaults["num_medications"]))
    number_diagnoses = st.number_input("Number of diagnoses", 1, 16, int(defaults["number_diagnoses"]))
    discharge = st.selectbox("Discharged to", list(DISCHARGE.keys()))

with col2:
    number_inpatient = st.number_input("Inpatient admissions in the past year", 0, 21, 0)
    number_emergency = st.number_input("Emergency visits in the past year", 0, 76, 0)
    number_outpatient = st.number_input("Outpatient visits in the past year", 0, 42, 0)
    insulin = st.selectbox("Insulin", ["No", "Steady", "Up", "Down"])
    max_glu = st.selectbox("Max glucose serum test", ["None", "Norm", ">200", ">300"])

if st.button("Predict risk", type="primary"):
    patient = dict(defaults)
    patient.update({
        "age": age,
        "time_in_hospital": time_in_hospital,
        "num_medications": num_medications,
        "number_diagnoses": number_diagnoses,
        "discharge_disposition_id": DISCHARGE[discharge],
        "number_inpatient": number_inpatient,
        "number_emergency": number_emergency,
        "number_outpatient": number_outpatient,
        "insulin": insulin,
        "max_glu_serum": max_glu,
    })

    X = pd.DataFrame([patient])[bundle["numeric_cols"] + bundle["categorical_cols"]]
    score = model.predict_proba(X)[0, 1]

    if score >= THRESHOLD:
        st.error("HIGH RISK: recommend follow-up after discharge")
    else:
        st.success("LOW RISK: standard discharge")

    st.metric("Risk score", f"{score:.1%}",
              help="Average readmission rate in the data is about 11.4%")

    st.info(
        f"Model: {bundle['model_name']}. Decision threshold: {THRESHOLD:.0%}, chosen on validation data "
        "so that missing a readmission costs 5x more than an unnecessary follow-up.\n\n"
        "Limitations: the risk score is the model's raw output and is NOT a calibrated probability. "
        "Fields not shown here are filled with the most common values from the training data. "
        "On validation data the model detected about 37% of readmissions, so it supports, "
        "but does not replace, clinical judgement."
    )
