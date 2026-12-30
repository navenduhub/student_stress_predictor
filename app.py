from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Student stress check", page_icon="📚", layout="centered")

HERE = Path(__file__).parent
STUDENT_TYPE = {"School": 0, "College": 1, "Working student": 2}

st.markdown(
    """
    <style>
    .block-container {max-width: 760px; padding-top: 3rem;}
    .result {border-radius: 14px; padding: 1.5rem 1.75rem; margin-top: 1rem; color: #1F2440;}
    .result .level {font-size: 2.2rem; font-weight: 700; line-height: 1.3;}
    .low {background: #DDF1E8; border-left: 8px solid #2E8B6A;}
    .high {background: #FCE9D9; border-left: 8px solid #C4621C;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_files():
    model = joblib.load(HERE / "student_stress_level.pkl")
    scaler = joblib.load(HERE / "scaler.pkl")
    return model, scaler


model, scaler = load_files()

st.title("Student stress check")
st.write("Tell us about a typical day to see the stress level the model predicts.")

with st.form("student"):
    student_type = st.radio("I am a", list(STUDENT_TYPE), horizontal=True)

    st.subheader("Daily routine")
    sleep = st.slider("Sleep (hours a day)", 2.0, 10.0, 6.5, 0.5)
    study = st.slider("Study (hours a day)", 0.0, 16.0, 4.5, 0.5)
    social = st.slider("Social media (hours a day)", 0.0, 10.0, 3.5, 0.5)

    st.subheader("Studies and support")
    attendance = st.slider("Attendance (%)", 0, 100, 80)
    pressure = st.slider("Exam pressure (1 is low, 10 is high)", 1, 10, 5)
    support = st.slider("Family support (1 is low, 10 is high)", 1, 10, 6)

    submitted = st.form_submit_button("Check stress level", type="primary", width="stretch")

if submitted:
    row = pd.DataFrame([{
        "Student_Type": STUDENT_TYPE[student_type],
        "Sleep_Hours": sleep,
        "Study_Hours": study,
        "Social_Media_Hours": social,
        "Attendance": attendance,
        "Exam_Pressure": pressure,
        "Family_Support": support,
    }])
    row = row[list(scaler.feature_names_in_)]
    scaled = pd.DataFrame(scaler.transform(row), columns=row.columns)

    prediction = int(model.predict(scaled)[0])
    chance = float(model.predict_proba(scaled)[0, list(model.classes_).index(1)])

    label, style = ("High stress", "high") if prediction == 1 else ("Low stress", "low")
    st.markdown(
        f"""
        <div class="result {style}">
          <div class="level">{label}</div>
          <div>Model's estimated chance of high stress: {chance:.0%}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(chance)
    if prediction == 1:
        st.write(
            "If stress has been feeling heavy, talk to someone you trust, "
            "such as a family member, teacher or counsellor."
        )

st.caption("This is a student project estimate, not a medical assessment.")
