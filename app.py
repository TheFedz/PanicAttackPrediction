import streamlit as st
import joblib
import pandas as pd
import numpy as np

st.set_page_config(
    page_title="NeuroGuard AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_resource
def load_tools():
    try:
        model = joblib.load('panic_model.pkl')
        scaler = joblib.load('scaler.pkl')
        return model, scaler
    except FileNotFoundError:
        st.error("Error: Model files not found.")
        st.stop()

model, scaler = load_tools()

st.sidebar.title("🩺 Patient Vitals")

with st.sidebar.expander("📝 Psychometric Scores", expanded=True):
    gad7_ref = st.slider("GAD-7 (Reference Only)", 0, 21, 5)
    phq9 = st.slider("PHQ-9 Score", 0, 27, 2)
    stress_today = st.slider("Stress Level (0-10)", 0, 10, 3)
    fatigue_today = st.slider("Fatigue Level (0-10)", 0, 10, 2)

with st.sidebar.expander("❤️ Biological Markers", expanded=True):
    hrv = st.number_input("HRV (ms)", value=45, min_value=10, max_value=150)
    bpm = st.number_input("Heart Rate (BPM)", value=70, min_value=40, max_value=180)
    caffeine = st.number_input("Caffeine (mg)", value=100, step=50)

with st.sidebar.expander("🧬 History & Lifestyle", expanded=False):
    avg_sleep = st.number_input("Avg Sleep (Hours)", value=7.0, step=0.5)
    sleep_last = st.number_input("Sleep Last Night", value=6.5, step=0.5)
    exercise = st.slider("Exercise Days/Week", 0, 7, 3)
    activity = st.select_slider("Activity Level", options=[1, 2, 3, 4, 5], value=3)
    
    family_hist_label = st.radio("Family History?", ["No", "Yes"])
    family = 1 if family_hist_label == "Yes" else 0
    
    prev_diag_label = st.radio("Previous Diagnosis?", ["No", "Yes"])
    prev_diag = 1 if prev_diag_label == "Yes" else 0

st.title("🧠 NeuroGuard Analysis System")
st.divider()

if st.button("Run Diagnostic Analysis", type="primary"):
    
    sleep_deficit = avg_sleep - sleep_last
    stress_index = bpm / (hrv + 1)

    input_data = pd.DataFrame({
        'phq9_score': [phq9],
        'family_history': [family],
        'previous_diagnosis': [prev_diag],
        'avg_sleep_hours': [avg_sleep],
        'exercise_days': [exercise],
        'current_heart_rate': [bpm],
        'HRV': [hrv],
        'sleep_last_night': [sleep_last],
        'stress_today': [stress_today],
        'fatigue_today': [fatigue_today],
        'caffeine_today': [caffeine],
        'activity_level': [activity],
        'sleep_deficit': [sleep_deficit],
        'stress_index': [stress_index]
    })

    try:
        input_scaled = scaler.transform(input_data)
    except Exception as e:
        st.error(f"Scaling Error: {e}")
        st.stop()

    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    st.subheader("Diagnostic Results")
    
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Risk Probability**")
        st.metric(label="Likelihood", value=f"{probability:.1%}")

    with col2:
        st.markdown("**Clinical Status**")
        if prediction == 1:
            st.error("⚠️ HIGH RISK DETECTED")
        else:
            st.success("✅ STABLE")

    with col3:
        st.markdown("**Key Physiological Driver**")
        if stress_index > 2.5:
            st.warning(f"High Stress Index: {stress_index:.2f}")
        elif sleep_deficit > 2.0:
            st.warning(f"Sleep Debt: {sleep_deficit} hrs")
        else:
            st.info("Vitals within normal range")

    st.progress(int(probability * 100))

    if prediction == 1:
        st.markdown("### 🔍 Analysis")
        st.write("The model has flagged this patient as **High Risk**.")
        st.markdown(f"""
        * **Physiological Stress:** Heart Rate is high relative to HRV (Index: {stress_index:.2f}).
        * **Sleep Pattern:** Gap between average and last night's sleep is {sleep_deficit:.1f} hours.
        * **Recommendation:** Immediate clinical evaluation suggested.
        """)