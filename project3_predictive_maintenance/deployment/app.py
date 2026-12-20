import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Configure Streamlit page layout and theme
st.set_page_config(
    page_title="Predictive Maintenance Dashboard",
    page_icon="⚙️",
    layout="centered"
)

# Safely load artifacts from the deployment directory relative to this script
@st.cache_resource
def load_artifacts():
    current_dir = os.path.dirname(__file__)
    preprocessor_path = os.path.join(current_dir, "preprocessor.joblib")
    model_path = os.path.join(current_dir, "best_model.joblib")

    preprocessor = joblib.load(preprocessor_path)
    model = joblib.load(model_path)
    return preprocessor, model

try:
    preprocessor, model = load_artifacts()
    artifacts_loaded = True
except Exception as e:
    st.error(f"Error loading serialized assets: {e}")
    artifacts_loaded = False

# App Headers
st.title("⚙️ Engine Predictive Maintenance")
st.markdown("""
This tool uses our production **Gradient Boosting Classifier** to evaluate whether an engine requires maintenance based on real-time sensor parameters.
""")

if artifacts_loaded:
    st.subheader("Engine Physical Telemetry Input")
    col1, col2 = st.columns(2)

    with col1:
        rpm = st.number_input("Engine speed (RPM)", min_value=0.0, max_value=15000.0, value=1855.0, step=50.0)
        lub_oil_pressure = st.number_input("Lub oil pressure (bar)", min_value=0.0, max_value=15.0, value=3.9, step=0.1)
        fuel_pressure = st.number_input("Fuel pressure (bar)", min_value=0.0, max_value=15.0, value=5.0, step=0.1)

    with col2:
        coolant_pressure = st.number_input("Coolant pressure (bar)", min_value=0.0, max_value=15.0, value=2.3, step=0.1)
        lub_oil_temp = st.number_input("Lub oil temp (°C)", min_value=0.0, max_value=150.0, value=77.1, step=0.5)
        coolant_temp = st.number_input("Coolant temp (°C)", min_value=0.0, max_value=150.0, value=78.4, step=0.5)

    # Assemble input into the exact dataframe schema
    input_dict = {
        'Engine rpm': float(rpm),
        'Lub oil pressure': float(lub_oil_pressure),
        'Fuel pressure': float(fuel_pressure),
        'Coolant pressure': float(coolant_pressure),
        'lub oil temp': float(lub_oil_temp),
        'Coolant temp': float(coolant_temp)
    }

    input_df = pd.DataFrame([input_dict])

    st.markdown("---")

    # Trigger prediction
    if st.button("Evaluate Engine Condition", use_container_width=True):
        try:
            transformed_features = preprocessor.transform(input_df)
            feature_names = preprocessor.get_feature_names_out()
            X_processed = pd.DataFrame(transformed_features, columns=feature_names)

            proba = model.predict_proba(X_processed)[0][1]
            prediction = model.predict(X_processed)[0]

            st.subheader("Analysis and Prediction")
            m1, m2 = st.columns(2)
            m1.metric(label="Failure Probability", value=f"{proba*100:.2f}%")

            if prediction == 1:
                m2.metric(label="Recommendation", value="⚠️ MAINTENANCE REQUIRED")
                st.error("**Anomaly Detected!** The engine metrics match historical failure states. Flagging for immediate maintenance intervention.")
            else:
                m2.metric(label="Recommendation", value="✅ NORMAL OPERATION")
                st.success("**Engine Healthy.** All sensor parameters lie within standard reliable mechanical tolerances.")

        except Exception as e:
            st.error(f"An error occurred during inference execution: {e}")
else:
    st.warning("Waiting for production models to be successfully loaded...")
