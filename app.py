"""Streamlit interface for the saved Titanic survival model."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from clean import prepare_features


MODEL_PATH = Path(__file__).resolve().parent / "models" / "titanic_model.joblib"

st.set_page_config(page_title="Titanic Survival Predictor")
st.title("Titanic Survival Predictor")
st.write("Enter passenger details to estimate the chance of survival.")

if not MODEL_PATH.exists():
    st.warning("The model has not been trained yet. Add dataset/train.csv and run `python train.py` first.")
    st.stop()

model = joblib.load(MODEL_PATH)
with st.form("passenger_form"):
    col1, col2 = st.columns(2)
    with col1:
        pclass = st.selectbox("Passenger class", [1, 2, 3], index=2)
        sex = st.selectbox("Sex", ["female", "male"])
        age = st.number_input("Age", min_value=0.0, max_value=100.0, value=29.0)
        fare = st.number_input("Fare", min_value=0.0, value=32.0)
    with col2:
        siblings_spouses = st.number_input("Siblings / spouses aboard", min_value=0, max_value=10, value=0)
        parents_children = st.number_input("Parents / children aboard", min_value=0, max_value=10, value=0)
        embarked = st.selectbox("Port of embarkation", ["S", "C", "Q"], format_func={"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}.get)
    submitted = st.form_submit_button("Predict survival")

if submitted:
    passenger = pd.DataFrame(
        [{
            "Pclass": pclass,
            "Sex": sex,
            "Age": age,
            "SibSp": siblings_spouses,
            "Parch": parents_children,
            "Fare": fare,
            "Embarked": embarked,
        }]
    )
    prepared = prepare_features(passenger)
    survival_probability = float(model.predict_proba(prepared)[0][1])
    st.metric("Estimated survival chance", f"{survival_probability:.1%}")
    if survival_probability >= 0.5:
        st.success("The model predicts this passenger would survive.")
    else:
        st.info("The model predicts this passenger would not survive.")
