
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "dropout_model.joblib"

st.set_page_config(
    page_title="Student Dropout Risk Checker",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# =========================================================
# 2. CUSTOM LIGHT THEME
# =========================================================

st.markdown(
    """
    <style>

    /* Main application background */
    .stApp {
        background-color: #F5F6FB;
        color: #263653;
    }

    /* Main content spacing */
    .block-container {
        max-width: 1200px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* General text */
    h1, h2, h3, h4 {
        color: #34466B !important;
    }

    p, label, .stMarkdown {
        color: #52617A;
    }

    /* Hero section */
    .hero {
        background: linear-gradient(
            120deg,
            #E8EDFA,
            #F0EAF9
        );
        border: 1px solid #E0E5F2;
        border-radius: 22px;
        padding: 32px;
        margin-bottom: 25px;
    }

    .hero-tag {
        display: inline-block;
        background: #FFFFFF;
        color: #6B70A5;
        padding: 7px 14px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.7px;
        margin-bottom: 12px;
    }

    .hero h1 {
        color: #34466B !important;
        font-size: 34px;
        font-weight: 800;
        margin: 0 0 10px 0;
    }

    .hero p {
        color: #68758D;
        font-size: 15px;
        line-height: 1.7;
        margin: 0;
    }

    /* Information cards */
    .section-card {
        background: #FFFFFF;
        border: 1px solid #E7EAF2;
        border-radius: 17px;
        padding: 20px;
        margin-bottom: 16px;
    }

    .section-heading {
        color: #34466B;
        font-size: 18px;
        font-weight: 750;
        margin-bottom: 5px;
    }

    .section-description {
        color: #8993A7;
        font-size: 13px;
        margin-bottom: 15px;
    }

    /* Form inputs */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {
        background-color: #FBFCFF;
        border-radius: 9px;
    }

    /* Buttons */
    div.stFormSubmitButton > button {
        background: #667DAE;
        color: white;
        border: none;
        border-radius: 11px;
        padding: 13px 20px;
        font-weight: 700;
        min-height: 48px;
    }

    div.stFormSubmitButton > button:hover {
        background: #536B9D;
        color: white;
    }

    /* Result card */
    .result-card {
        background: #FFFFFF;
        border: 1px solid #E5E9F2;
        border-radius: 22px;
        padding: 30px;
        margin-top: 15px;
        box-shadow: 0 8px 25px rgba(45, 60, 90, 0.05);
    }

    .result-title {
        color: #34466B;
        font-size: 24px;
        font-weight: 800;
        margin-bottom: 5px;
    }

    .result-subtitle {
        color: #8993A7;
        font-size: 14px;
        margin-bottom: 25px;
    }

    /* Risk status pill */
    .status-pill {
        display: inline-block;
        padding: 9px 17px;
        border-radius: 30px;
        font-size: 13px;
        font-weight: 750;
        margin-bottom: 15px;
    }

    /* Circular gauge */
    .gauge-wrapper {
        display: flex;
        justify-content: center;
        align-items: center;
        padding: 20px 0;
    }

    .gauge {
        width: 220px;
        height: 220px;
        border-radius: 50%;
        display: flex;
        justify-content: center;
        align-items: center;
        position: relative;
    }

    .gauge-inner {
        width: 178px;
        height: 178px;
        background: #FFFFFF;
        border-radius: 50%;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        box-shadow: 0 3px 15px rgba(45, 60, 90, 0.06);
    }

    .gauge-number {
        font-size: 43px;
        font-weight: 850;
        color: #34466B;
        line-height: 1.2;
    }

    .gauge-label {
        color: #8993A7;
        font-size: 12px;
        margin-top: 5px;
    }

    /* Recommendation card */
    .recommendation {
        background: #F2F5FC;
        border-left: 5px solid #A8B9DC;
        border-radius: 12px;
        padding: 20px;
        margin-top: 20px;
    }

    .recommendation h4 {
        color: #34466B !important;
        font-size: 16px;
        margin: 0 0 8px 0;
    }

    .recommendation p {
        color: #68758D;
        font-size: 14px;
        line-height: 1.7;
        margin: 0;
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #9AA3B4;
        font-size: 12px;
        padding-top: 25px;
        margin-top: 30px;
        border-top: 1px solid #E5E9F2;
    }

    /* Hide default Streamlit footer */
    footer {
        visibility: hidden;
    }

    @media (max-width: 700px) {
        .hero h1 {
            font-size: 26px;
        }

        .hero {
            padding: 23px;
        }

        .gauge {
            width: 190px;
            height: 190px;
        }

        .gauge-inner {
            width: 152px;
            height: 152px;
        }
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 3. LOAD TRAINED MODEL
# =========================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error(
        "Trained model not found. "
        "Please make sure models/dropout_model.joblib exists."
    )
    st.stop()

try:
    model = load_model()
except Exception as error:
    st.error(f"Unable to load the trained model: {error}")
    st.stop()


# =========================================================
# 4. HERO SECTION
# =========================================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-tag">EARLY WARNING SYSTEM</div>
        <h1>🎓 Student Dropout Risk Checker</h1>
        <p>
            An intelligent early-warning prototype that estimates
            student dropout risk using academic, demographic,
            application and financial information.
            <br>
            Designed to support timely student guidance and intervention.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 5. INFORMATION NOTICE
# =========================================================

st.info(
    "This application provides an estimated risk score to support "
    "early intervention. It should not be used as the sole basis "
    "for decisions about students."
)

st.markdown("## Student Assessment")
st.caption(
    "Enter the student's information below to generate an estimated "
    "dropout-risk assessment."
)


# =========================================================
# 6. STUDENT INFORMATION FORM
# =========================================================

with st.form("student_form"):

    # -----------------------------------------------------
    # PERSONAL AND APPLICATION INFORMATION
    # -----------------------------------------------------

    st.markdown(
        """
        <div class="section-card">
            <div class="section-heading">👤 Personal & Application Information</div>
            <div class="section-description">
                Basic student details and application information
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        marital_status = st.selectbox(
            "Marital status",
            options=[1, 2, 3, 4, 5, 6],
            format_func=lambda x: {
                1: "Single",
                2: "Married",
                3: "Widower",
                4: "Divorced",
                5: "Facto union",
                6: "Legally separated",
            }[x],
        )

        application_mode = st.number_input(
            "Application mode (dataset code)",
            min_value=1,
            max_value=57,
            value=1,
        )

        application_order = st.number_input(
            "Application order",
            min_value=0,
            max_value=9,
            value=1,
        )

    with col2:
        course = st.number_input(
            "Course (dataset code)",
            min_value=1,
            max_value=9999,
            value=9773,
        )

        daytime_attendance = st.selectbox(
            "Attendance",
            options=[1, 0],
            format_func=lambda x: "Daytime" if x == 1 else "Evening",
        )

        previous_qualification = st.number_input(
            "Previous qualification (dataset code)",
            min_value=1,
            max_value=99,
            value=1,
        )

    with col3:
        previous_grade = st.number_input(
            "Previous qualification grade",
            min_value=0.0,
            max_value=200.0,
            value=120.0,
        )

        admission_grade = st.number_input(
            "Admission grade",
            min_value=0.0,
            max_value=200.0,
            value=130.0,
        )

        age = st.number_input(
            "Age at enrollment",
            min_value=15,
            max_value=100,
            value=20,
        )

    st.divider()

    # -----------------------------------------------------
    # FINANCIAL AND PERSONAL CIRCUMSTANCES
    # -----------------------------------------------------

    st.markdown(
        """
        <div class="section-card">
            <div class="section-heading">💳 Financial & Personal Circumstances</div>
            <div class="section-description">
                Student circumstances that may be relevant to academic continuity
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        displaced = st.selectbox(
            "Displaced",
            options=[1, 0],
            format_func=lambda x: "Yes" if x == 1 else "No",
        )

        special_needs = st.selectbox(
            "Educational special needs",
            options=[0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No",
        )

    with col2:
        debtor = st.selectbox(
            "Debtor",
            options=[0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No",
        )

        tuition_up_to_date = st.selectbox(
            "Tuition fees up to date",
            options=[1, 0],
            format_func=lambda x: "Yes" if x == 1 else "No",
        )

    with col3:
        gender = st.selectbox(
            "Gender (dataset code)",
            options=[1, 0],
        )

        scholarship = st.selectbox(
            "Scholarship holder",
            options=[0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No",
        )

    st.divider()

    # -----------------------------------------------------
    # FIRST SEMESTER ACADEMIC INFORMATION
    # -----------------------------------------------------

    st.markdown(
        """
        <div class="section-card">
            <div class="section-heading">📚 First-Semester Academic Performance</div>
            <div class="section-description">
                Academic progress recorded during the first semester
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        enrolled_units = st.number_input(
            "Units enrolled",
            min_value=0,
            max_value=100,
            value=6,
        )

        evaluated_units = st.number_input(
            "Units evaluated",
            min_value=0,
            max_value=100,
            value=6,
        )

    with col2:
        approved_units = st.number_input(
            "Units approved",
            min_value=0,
            max_value=100,
            value=5,
        )

        credited_units = st.number_input(
            "Units credited",
            min_value=0,
            max_value=100,
            value=0,
        )

    with col3:
        first_semester_grade = st.number_input(
            "First-semester average grade",
            min_value=0.0,
            max_value=20.0,
            value=12.0,
        )

        without_evaluations = st.number_input(
            "Units without evaluations",
            min_value=0,
            max_value=100,
            value=0,
        )

    st.divider()

    # -----------------------------------------------------
    # ECONOMIC INDICATORS
    # -----------------------------------------------------

    st.markdown(
        """
        <div class="section-card">
            <div class="section-heading">📊 Economic Indicators</div>
            <div class="section-description">
                Economic conditions represented in the original dataset
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        unemployment_rate = st.number_input(
            "Unemployment rate",
            value=10.0,
            min_value=-100.0,
            max_value=100.0,
        )

    with col2:
        inflation_rate = st.number_input(
            "Inflation rate",
            value=1.0,
            min_value=-100.0,
            max_value=100.0,
        )

    with col3:
        gdp = st.number_input(
            "GDP indicator",
            value=1.0,
            min_value=-100.0,
            max_value=100.0,
        )

    st.markdown("")

    submit = st.form_submit_button(
        "✨  Generate Risk Assessment",
        type="primary",
        use_container_width=True,
    )


# =========================================================
# 7. VALIDATION AND PREDICTION
# =========================================================

if submit:

    if evaluated_units > enrolled_units:
        st.error(
            "Invalid academic information: evaluated units "
            "cannot exceed enrolled units."
        )

    elif approved_units > evaluated_units:
        st.error(
            "Invalid academic information: approved units "
            "cannot exceed evaluated units."
        )

    elif approved_units > enrolled_units:
        st.error(
            "Approved units cannot exceed enrolled units."
        )

    elif credited_units > enrolled_units:
        st.error(
            "Credited units cannot exceed enrolled units."
        )

    elif without_evaluations > enrolled_units:
        st.error(
            "Units without evaluations cannot exceed enrolled units."
        )

    else:

        # -------------------------------------------------
        # CREATE INPUT DATAFRAME
        # -------------------------------------------------

        student = pd.DataFrame([{

            "Marital status": marital_status,
            "Application mode": application_mode,
            "Application order": application_order,
            "Course": course,
            "Daytime/evening attendance": daytime_attendance,
            "Previous qualification": previous_qualification,
            "Previous qualification (grade)": previous_grade,

            "Nacionality": 1,
            "Mother's qualification": 1,
            "Father's qualification": 1,
            "Mother's occupation": 0,
            "Father's occupation": 0,

            "Admission grade": admission_grade,
            "Displaced": displaced,
            "Educational special needs": special_needs,
            "Debtor": debtor,
            "Tuition fees up to date": tuition_up_to_date,
            "Gender": gender,
            "Scholarship holder": scholarship,
            "Age at enrollment": age,
            "International": 0,

            "Curricular units 1st sem (credited)": credited_units,
            "Curricular units 1st sem (enrolled)": enrolled_units,
            "Curricular units 1st sem (evaluations)": evaluated_units,
            "Curricular units 1st sem (approved)": approved_units,
            "Curricular units 1st sem (grade)": first_semester_grade,
            "Curricular units 1st sem (without evaluations)": without_evaluations,

            "Unemployment rate": unemployment_rate,
            "Inflation rate": inflation_rate,
            "GDP": gdp,

        }])

        # -------------------------------------------------
        # MODEL PREDICTION
        # -------------------------------------------------

        try:
            probability = float(
                model.predict_proba(student)[0, 1]
            )

            prediction = int(probability >= 0.5)

        except Exception as error:
            st.error(
                f"Prediction could not be completed: {error}"
            )
            st.stop()

        # -------------------------------------------------
        # DETERMINE RESULT STYLE
        # -------------------------------------------------

        risk_percent = probability * 100

        if prediction == 1:

            status = "Higher Estimated Risk"
            status_color = "#526B9A"
            status_background = "#E8EFFD"
            status_icon = "⚠️"

            recommendation = (
                "Consider arranging a supportive check-in with this "
                "student. Explore whether academic guidance, financial "
                "assistance, or additional student support could be helpful."
            )

        else:

            status = "Lower Estimated Risk"
            status_color = "#78639E"
            status_background = "#F0EAF9"
            status_icon = "✓"

            recommendation = (
                "The model estimates a lower dropout risk for this student. "
                "Continue monitoring academic progress and provide support "
                "whenever necessary."
            )

        # -------------------------------------------------
        # DISPLAY RESULT
        # -------------------------------------------------

        st.divider()

        st.markdown(
            """
            <div style="text-align:center; padding-top:15px;">
                <div class="result-title">Risk Assessment Result</div>
                <div class="result-subtitle">
                    Model-generated estimate based on the submitted information
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Status
        st.markdown(
            f"""
            <div style="text-align:center;">
                <span class="status-pill"
                    style="
                        color:{status_color};
                        background:{status_background};
                    ">
                    {status_icon} {status}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Circular gauge
        st.markdown(
            f"""
            <div class="gauge-wrapper">
                <div class="gauge"
                    style="
                        background: conic-gradient(
                            {status_color} {risk_percent * 3.6:.2f}deg,
                            #E9EDF5 0deg
                        );
                    ">
                    <div class="gauge-inner">
                        <div class="gauge-number">
                            {risk_percent:.1f}%
                        </div>
                        <div class="gauge-label">
                            Estimated dropout risk
                        </div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Result details
        st.markdown(
            f"""
            <div class="result-card">
                <div style="
                    color:#34466B;
                    font-size:17px;
                    font-weight:750;
                    margin-bottom:8px;
                ">
                    Assessment Summary
                </div>

                <p style="
                    color:#68758D;
                    font-size:14px;
                    line-height:1.7;
                    margin-bottom:12px;
                ">
                    The model estimates a
                    <strong style="color:{status_color};">
                        {risk_percent:.1f}% probability
                    </strong>
                    of dropout for the submitted student information.
                </p>

                <div style="
                    background:#EEF1F8;
                    border-radius:10px;
                    padding:12px 15px;
                    color:#52617A;
                    font-size:13px;
                ">
                    Prediction threshold: 50%
                    <span style="float:right; font-weight:700;">
                        {"Higher risk" if prediction == 1 else "Lower risk"}
                    </span>
                </div>

                <div class="recommendation">
                    <h4>💡 Suggested Next Step</h4>
                    <p>{recommendation}</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption(
            "Note: This is a model-generated estimate, not a certainty "
            "about the student's future. The result should be interpreted "
            "alongside individual circumstances and human assessment."
        )


# =========================================================
# 8. FOOTER
# =========================================================

st.markdown(
    """
    <div class="footer">
        Student Dropout Risk Checker
        <br>
        Applied Machine Learning Project
        <br><br>
        Designed to support early identification and student intervention.
    </div>
    """,
    unsafe_allow_html=True,
)
