"""Streamlit app for interactive Iris flower predictions."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "iris_model.joblib"

st.set_page_config(page_title="Iris Flower Predictor", page_icon="🌸", layout="centered")

@st.cache_resource
def load_artifact():
    if not MODEL_FILE.exists():
        st.error("Model file not found. Run `python train_model.py` first.")
        st.stop()
    return joblib.load(MODEL_FILE)

artifact = load_artifact()
model = artifact["model"]
feature_names = artifact["feature_names"]
target_names = artifact["target_names"]
ranges = artifact["feature_ranges"]

st.title("🌸 Iris Flower Prediction App")
st.write("Adjust the flower measurements and get an instant prediction from a trained machine-learning model.")

with st.sidebar:
    st.header("Flower measurements")
    values = []
    defaults = [5.1, 3.5, 1.4, 0.2]
    for i, feature in enumerate(feature_names):
        low, high = ranges[feature]
        # Use a practical slider precision for the measurements.
        value = st.slider(
            feature.replace(" (cm)", "").title() + " (cm)",
            min_value=float(low),
            max_value=float(high),
            value=float(defaults[i]),
            step=0.1,
        )
        values.append(value)
    st.caption("Move the sliders to change the input values.")

input_df = pd.DataFrame([values], columns=feature_names)
prediction = int(model.predict(input_df)[0])
probabilities = model.predict_proba(input_df)[0]
predicted_name = target_names[prediction]

st.subheader("Prediction result")
st.success(f"Predicted Iris species: **{predicted_name.title()}**")
st.metric("Model test accuracy", f"{artifact['accuracy']:.1%}")

st.write("**Input measurements**")
st.dataframe(input_df.rename(columns=lambda x: x.replace(" (cm)", " (cm)").title()), use_container_width=True, hide_index=True)

st.write("**Prediction confidence by species**")
prob_df = pd.DataFrame({
    "Species": [name.title() for name in target_names],
    "Probability": probabilities,
}).sort_values("Probability", ascending=False)
st.bar_chart(prob_df.set_index("Species"))

st.info("This is a portfolio/demo application using the public Iris dataset. Predictions are model estimates, not botanical advice.")

with st.expander("About this project"):
    st.write(
        "A Decision Tree classifier is trained on the Iris dataset. "
        "The trained preprocessing + model pipeline is saved with joblib and loaded by this Streamlit app."
    )
