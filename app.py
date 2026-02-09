import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib

# 1. PAGE CONFIGURATION
st.set_page_config(
    page_title="SafeRoad AI",
    page_icon="🚦",
    layout="centered",
    initial_sidebar_state="expanded"
)

# 2. LOAD THE INTELLIGENCE
# We use @st.cache to load the model only once (makes the app fast)


@st.cache_resource
def load_artifacts():
    try:
        model = tf.keras.models.load_model('accident_model.keras')
        preprocessor = joblib.load('preprocessor.pkl')
        return model, preprocessor
    except FileNotFoundError:
        st.error("❌ Error: Model files not found! Please make sure 'accident_model.keras' and 'preprocessor.pkl' are in the same folder.")
        return None, None


model, preprocessor = load_artifacts()

# 3. TITLE AND HEADER
st.title("🚦 Road Accident Risk Predictor")
st.markdown("""
<style>
.big-font { font-size:18px !important; }
</style>
<p class="big-font">
Artificial Intelligence System for Road Safety Analysis.<br>
Adjust the parameters in the sidebar to simulate road conditions.
</p>
""", unsafe_allow_html=True)

# 4. SIDEBAR INPUTS (User Controls)
st.sidebar.header("⚙️ Simulation Parameters")

st.sidebar.subheader("Environmental Factors")
weather = st.sidebar.selectbox(
    "Weather Condition", ['Clear', 'Rainy', 'Foggy', 'Snowy'])
lighting = st.sidebar.selectbox(
    "Lighting Condition", ['Daylight', 'Night', 'Darkness'])

st.sidebar.subheader("Road Infrastructure")
speed = st.sidebar.slider("Speed Limit (mph)", 20, 80, 45)
curvature = st.sidebar.slider(
    "Road Curvature (0=Straight, 1=Twisty)", 0.0, 1.0, 0.2)
road_type = st.sidebar.selectbox("Road Type", ['Highway', 'Urban', 'Rural'])
num_lanes = st.sidebar.radio("Number of Lanes", [1, 2, 3, 4], horizontal=True)

# 5. PREDICTION LOGIC
if st.button("Analyze Risk Level", type="primary", use_container_width=True):
    if model is not None:
        # Create a DataFrame matching the model's training shape
        input_data = pd.DataFrame({
            'road_type': [road_type.lower()],
            'num_lanes': [num_lanes],
            'curvature': [curvature],
            'speed_limit': [speed],
            'lighting': [lighting.lower()],
            'weather': [weather.lower()],
            'road_signs_present': [True],   # Default assumption
            'public_road': [True],          # Default assumption
            'time_of_day': ['Day' if lighting == 'Daylight' else 'Night'],
            'holiday': [False],
            'school_season': [False],
            'num_reported_accidents': [1]   # Baseline
        })

        # Progress Bar Animation
        with st.spinner('AI is calculating risk probabilities...'):
            # Preprocess and Predict
            processed_input = preprocessor.transform(input_data)
            prediction = model.predict(processed_input)[0][0]

        # 6. DISPLAY RESULTS
        st.divider()
        st.subheader("⚠️ Risk Assessment")

        # Create 3 Columns for Metrics
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Risk Probability", f"{prediction:.2%}")

        with col2:
            st.metric("Speed Factor", f"{speed} mph")

        with col3:
            if prediction < 0.3:
                st.markdown("### ✅ LOW")
            elif prediction < 0.6:
                st.markdown("### ⚠️ MEDIUM")
            else:
                st.markdown("### 🚨 HIGH")

        # Visual Gauge (Progress Bar)
        bar_color = "green"
        if prediction > 0.3:
            bar_color = "orange"
        if prediction > 0.6:
            bar_color = "red"

        st.progress(float(prediction))

        # Explanation
        if prediction > 0.6:
            st.error(
                f"DANGER: The combination of {weather} weather and high speed ({speed}mph) dramatically increases accident probability.")
        else:
            st.success("Conditions appear safe. Drive carefully.")

else:
    st.info("👈 Use the sidebar menu to change road conditions.")
