import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

# Auto-detect project root: if running from app/ dir, go up one level
APP_DIR = Path(__file__).parent
PROJECT_ROOT = APP_DIR.parent
MODEL_PATH = PROJECT_ROOT / "models" / "lightgbm_pipeline.pkl"

st.set_page_config(
    page_title="Predictive Maintenance Demo",
    page_icon="🛠️",
    layout="centered",
)

st.title("Industrial Predictive Maintenance")
st.write(
    "Use sensor telemetry and machine metadata to estimate failure risk for a single machine configuration. "
    "This dashboard demonstrates an interview-ready inference interface for production ML deployment."
)

if not MODEL_PATH.exists():
    st.error(
        f"Model not found at: {MODEL_PATH}\n\n"
        f"Please run the notebook first to train and save the model:\n"
        f"`jupyter notebook notebooks/predictive_maintenance.ipynb`"
    )
    st.stop()

model = joblib.load(MODEL_PATH)

st.sidebar.header("Machine input")
product_category = st.sidebar.selectbox("Product category", ["L", "M", "H"])
machine_type = st.sidebar.selectbox("Machine type", [1, 2, 3])
air_temp = st.sidebar.slider("Air temperature [K]", 250.0, 340.0, 293.0)
process_temp = st.sidebar.slider("Process temperature [K]", 250.0, 340.0, 293.0)
rotational_speed = st.sidebar.slider("Rotational speed [rpm]", 1000.0, 4000.0, 2200.0)
torque = st.sidebar.slider("Torque [Nm]", 5.0, 80.0, 30.0)
tool_wear = st.sidebar.slider("Tool wear [min]", 0.0, 300.0, 130.0)

input_data = pd.DataFrame([
    {
        "Type": machine_type,
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear,
        "Product_Category": product_category,
    }
])

if st.button("Predict failure risk"):
    proba = model.predict_proba(input_data)[0, 1]
    prediction = model.predict(input_data)[0]
    st.metric("Failure probability", f"{proba:.2%}")
    st.markdown(
        f"**Prediction:** {'Failure likely' if prediction == 1 else 'No failure expected'}"
    )
    st.info(
        "This prediction is based on the trained LightGBM pipeline. For production use, calibrate thresholds "
        "with business-specific tolerance for false alarms and missed failures."
    )

st.markdown("---")
st.write(
    "This demo shows how a trained model can be exposed to plant engineers through a lightweight inference app. "
    "Use it to prototype feature inputs and understand the decision boundary for maintenance interventions."
)
