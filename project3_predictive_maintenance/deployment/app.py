# =====================================================================
# PRODUCTION STREAMLIT SERVING UTILITY
# =====================================================================
# This file acts as the primary user interface for our predictive maintenance app.
# It imports raw physical parameters, scales them, and runs model predictions.

import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Configure global Streamlit viewport properties to display centered and with a cog icon
st.set_page_config(
    page_title="Predictive Maintenance Dashboard",
    page_icon="⚙️",
    layout="centered"
)

st.markdown(
    """
    <style>
    [data-testid="stMetricValue"] {
        font-size: 1.6rem !important; /* Reduces the default font size to make long strings fit */
    }
    </style>
    """,
    unsafe_allow_html=True
)

# cache_resource saves memory by keeping model assets permanently loaded in background memory
# This avoids slow reloading processes during subsequent user browser requests
@st.cache_resource
def load_artifacts():
    # Resolve paths relative to where this app.py file is run to prevent execution path mismatch
    current_dir = os.path.dirname(__file__)
    preprocessor_path = os.path.join(current_dir, "preprocessor.joblib")
    model_path = os.path.join(current_dir, "best_model.joblib")

    # Deserialize both the ColumnTransformer standard-scaler and the champion GradientBoosting model
    preprocessor = joblib.load(preprocessor_path)
    model = joblib.load(model_path)
    return preprocessor, model

try:
    # Execute the cached asset load sequence
    preprocessor, model = load_artifacts()
    artifacts_loaded = True
    # Success print statement confirming complete execution of Step 2 (Artifact Deserialization)
    print("\n[DEPLOYMENT - STEP 2] ✓ Success : Serialized artifacts (preprocessor.joblib and best_model.joblib) loaded and synchronized successfully.\n")
except Exception as e:
    # Present diagnostic errors if artifacts are missing or corrupted (e.g. version mismatches)
    st.error(f"Error loading serialized assets: {e}")
    artifacts_loaded = False
    # Failure print statement confirming complete failure of Step 2
    print(f"\n[DEPLOYMENT - STEP 2] ✗ Failure : Failed to load serialized assets (preprocessor.joblib or best_model.joblib). Error details: {e}\n")

# Display main header text and telemetry guide
st.title("⚙️ Engine Predictive Maintenance")
st.markdown("""
This tool uses our production **Gradient Boosting Classifier** to evaluate whether an engine requires maintenance based on real-time sensor parameters.
""")

if artifacts_loaded:
    try:
        st.subheader("Engine Physical Telemetry Input")
        col1, col2 = st.columns(2)

        # Column 1: Speed and physical liquid pressures
        with col1:
            rpm = st.number_input("Engine speed (RPM)", min_value=0.0, max_value=15000.0, value=1855.0, step=50.0)
            lub_oil_pressure = st.number_input("Lub oil pressure (bar)", min_value=0.0, max_value=15.0, value=3.9, step=0.1)
            fuel_pressure = st.number_input("Fuel pressure (bar)", min_value=0.0, max_value=15.0, value=5.0, step=0.1)

        # Column 2: Cooling loops, thermodynamic temperatures, and coolant pressure
        with col2:
            coolant_pressure = st.number_input("Coolant pressure (bar)", min_value=0.0, max_value=15.0, value=2.3, step=0.1)
            lub_oil_temp = st.number_input("Lub oil temp (°C)", min_value=0.0, max_value=150.0, value=77.1, step=0.5)
            coolant_temp = st.number_input("Coolant temp (°C)", min_value=0.0, max_value=150.0, value=78.4, step=0.5)

        # Gather current inputs into a structured dictionary matching the training dataset's exact column format
        input_dict = {
            'Engine rpm': float(rpm),
            'Lub oil pressure': float(lub_oil_pressure),
            'Fuel pressure': float(fuel_pressure),
            'Coolant pressure': float(coolant_pressure),
            'lub oil temp': float(lub_oil_temp),
            'Coolant temp': float(coolant_temp)
        }

        # Convert standard Python types to a structured single-row Pandas DataFrame
        input_df = pd.DataFrame([input_dict])

        # Success print statement confirming complete configuration and initialization of UI layouts
        print("[DEPLOYMENT - STEP 3] ✓ Success : Streamlit application interface components and form containers built successfully.")
        ui_built = True

    except Exception as e:
        st.error(f"Error building Streamlit user interface: {e}")
        print(f"[DEPLOYMENT - STEP 3] ✗ Failure : Failed to build Streamlit user interface widgets or form containers. Error details: {e}")
        ui_built = False

    if ui_built:
        st.markdown("---")

        # Evaluate current sensor status on-click
        if st.button("Evaluate Engine Condition", use_container_width=True):
            try:
                # Apply the pre-fitted scaler parameters to incoming user values to avoid input bias
                transformed_features = preprocessor.transform(input_df)
                feature_names = preprocessor.get_feature_names_out()
                X_processed = pd.DataFrame(transformed_features, columns=feature_names)

                # Retrieve the probability of class 1 (Failure state)
                proba = model.predict_proba(X_processed)[0][1]
                prediction = model.predict(X_processed)[0]

                st.subheader("Analysis and Prediction")
                m1, m2 = st.columns(2)
                m1.metric(label="Failure Probability", value=f"{proba*100:.2f}%")

                # Switch banners visually based on predictions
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
