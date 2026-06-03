import joblib
import numpy as np
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Student Pass/Fail Prediction",
    page_icon="🎓",
    layout="wide"
)
model = joblib.load("models/logistic_model.pkl")
df = pd.read_csv("data/processed/encoded_data.csv")
scaler = joblib.load("models/scaler.pkl")

# ====================================
# SIDEBAR
# ====================================

st.sidebar.title("🎓 Navigation")

page = st.sidebar.radio(
    "Go To",
    [
    "Dashboard",
    "Prediction",
    "Analytics",
    "Model Performance",
    "About Project"
]
)

# ====================================
# DASHBOARD PAGE
# ====================================

if page == "Dashboard":

    st.title("📊 Student Performance Analytics Dashboard")

    st.markdown(
        """
        This dashboard analyzes student academic performance
        and predicts PASS/FAIL outcomes using Machine Learning.
        """
    )

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Students",
        "10,000"
    )

    col2.metric(
        "Features Used",
        "19"
    )

    col3.metric(
        "Best Accuracy",
        "94.65%"
    )

    col4.metric(
        "Best Model",
        "Logistic Regression"
    )

    st.divider()

    st.subheader("Project Objective")

    st.write(
        """
        The objective of this project is to predict whether
        a student will PASS or FAIL based on academic,
        behavioral and socio-economic factors.

        The system uses:

        • Logistic Regression

        • Decision Tree Classifier

        and compares their performance.
        """
    )

# ====================================
# PREDICTION MODULE
# ====================================

elif page == "Prediction":

    st.title("🎯 Student Result Prediction")

    st.info(
        "Prediction module will use the saved Logistic Regression model."
    )

    # ====================================
    # MAIN INPUTS
    # ====================================

    st.subheader("📊 Academic Information")

    col1, col2 = st.columns(2)

    with col1:

        hours_studied = st.number_input(
            "Hours Studied",
            min_value=0,
            max_value=24,
            value=5
        )

        attendance = st.number_input(
            "Attendance %",
            min_value=0,
            max_value=100,
            value=75
        )

        previous_scores = st.number_input(
            "Previous Scores",
            min_value=0,
            max_value=100,
            value=60
        )

    with col2:

        sleep_hours = st.number_input(
            "Sleep Hours",
            min_value=0,
            max_value=12,
            value=7
        )

        tutoring_sessions = st.number_input(
            "Tutoring Sessions",
            min_value=0,
            max_value=20,
            value=2
        )

        physical_activity = st.number_input(
            "Physical Activity",
            min_value=0,
            max_value=10,
            value=2
        )

    st.divider()

    # ====================================
    # ADDITIONAL FEATURES
    # ====================================

    st.subheader("⚙️ Additional Factors")

    c1, c2, c3 = st.columns(3)

    # =========================
    # MAPPINGS
    # =========================

    level_map = {
        "Low": 0,
        "Medium": 1,
        "High": 2
    }

    yes_no_map = {
        "No": 0,
        "Yes": 1
    }

    school_map = {
        "Public": 0,
        "Private": 1
    }

    gender_map = {
        "Male": 0,
        "Female": 1
    }

    # =========================
    # COLUMN 1
    # =========================

    with c1:

        parental_involvement_label = st.selectbox(
            "Parental Involvement",
            list(level_map.keys()),
            index=2
        )
        parental_involvement = level_map[parental_involvement_label]

        motivation_level_label = st.selectbox(
            "Motivation Level",
            list(level_map.keys()),
            index=2
        )
        motivation_level = level_map[motivation_level_label]

        family_income_label = st.selectbox(
            "Family Income",
            list(level_map.keys()),
            index=2
        )
        family_income = level_map[family_income_label]

        peer_influence_label = st.selectbox(
            "Peer Influence",
            list(level_map.keys()),
            index=2
        )
        peer_influence = level_map[peer_influence_label]

        parental_education_level_label = st.selectbox(
            "Parental Education Level",
            list(level_map.keys()),
            index=2
        )
        parental_education_level = level_map[
            parental_education_level_label
        ]

    # =========================
    # COLUMN 2
    # =========================

    with c2:

        access_to_resources_label = st.selectbox(
            "Access To Resources",
            list(level_map.keys()),
            index=2
        )
        access_to_resources = level_map[
            access_to_resources_label
        ]

        internet_access_label = st.selectbox(
            "Internet Access",
            list(yes_no_map.keys()),
            index=1
        )
        internet_access = yes_no_map[
            internet_access_label
        ]

        teacher_quality_label = st.selectbox(
            "Teacher Quality",
            list(level_map.keys()),
            index=2
        )
        teacher_quality = level_map[
            teacher_quality_label
        ]

        learning_disabilities_label = st.selectbox(
            "Learning Disabilities",
            list(yes_no_map.keys()),
            index=0
        )
        learning_disabilities = yes_no_map[
            learning_disabilities_label
        ]

        distance_from_home_label = st.selectbox(
            "Distance From Home",
            list(level_map.keys()),
            index=2
        )
        distance_from_home = level_map[
            distance_from_home_label
        ]

    # =========================
    # COLUMN 3
    # =========================

    with c3:

        extracurricular_activities_label = st.selectbox(
            "Extracurricular Activities",
            list(yes_no_map.keys()),
            index=1
        )
        extracurricular_activities = yes_no_map[
            extracurricular_activities_label
        ]

        school_type_label = st.selectbox(
            "School Type",
            list(school_map.keys()),
            index=1
        )
        school_type = school_map[
            school_type_label
        ]

        gender_label = st.selectbox(
            "Gender",
            list(gender_map.keys()),
            index=1
        )
        gender = gender_map[
            gender_label
        ]

    st.divider()

        # =========================
        # PREDICTION BUTTON
        # =========================

    predict_btn = st.button(
        "🎯 Predict Student Result",
        use_container_width=True,
        type="primary"
    )

        # =========================
        # PREDICTION LOGIC
        # =========================

    if predict_btn:

        input_data = np.array([[
            hours_studied,
            attendance,

                parental_involvement,
                access_to_resources,
                extracurricular_activities,

                sleep_hours,

                previous_scores,

                motivation_level,
                internet_access,

                tutoring_sessions,

                family_income,
                teacher_quality,
                school_type,
                peer_influence,

            physical_activity,

            learning_disabilities,
            parental_education_level,
            distance_from_home,
            gender
        ]])

        scaled_data = scaler.transform(input_data)

        prediction = model.predict(
                scaled_data
        )[0]

        probability = model.predict_proba(
                scaled_data
        )[0]

        confidence = max(probability) * 100

        if prediction == 1:

            st.success("✅ PASS")

            st.metric(
                    "Confidence",
                f"{confidence:.2f}%"
            )

        else:

            st.error("❌ FAIL")

            st.metric(
                    "Confidence",
                    f"{confidence:.2f}%"
            )


# ====================================
# ANALYTICS PAGE
# ====================================

elif page == "Analytics":

    st.title("📈 Student Performance Analytics")

    st.subheader("Pass / Fail Distribution")

    fig, ax = plt.subplots(figsize=(6,4))

    sns.countplot(
        x="Pass_Fail",
        data=df,
        ax=ax
    )

    st.pyplot(fig)

    st.subheader("Study Hours Distribution")

    fig, ax = plt.subplots(figsize=(8,4))

    sns.histplot(
        df["Hours_Studied"],
        bins=20,
        kde=True,
        ax=ax
    )

    st.pyplot(fig)

    st.subheader("Attendance Distribution")

    fig, ax = plt.subplots(figsize=(8,4))

    sns.histplot(
        df["Attendance"],
        bins=20,
        kde=True,
        ax=ax
    )

    st.pyplot(fig)
    st.subheader("Feature Correlation Heatmap")

    fig, ax = plt.subplots(figsize=(12,8))

    sns.heatmap(
        df.corr(),
        cmap="coolwarm",
        ax=ax
    )

    st.pyplot(fig)




elif page == "Model Performance":

    comparison_df = pd.DataFrame({
        "Model": [
            "Decision Tree",
            "Logistic Regression"
        ],
        "Accuracy": [
            85.95,
            94.65
        ]
    })

    st.title("🤖 Model Evaluation")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Logistic Regression",
            "94.65%"
        )

    with col2:

        st.metric(
            "Decision Tree",
            "85.95%"
        )

    st.divider()

    st.subheader("Model Comparison")

    fig, ax = plt.subplots(figsize=(8,5))

    sns.barplot(
        data=comparison_df,
        x="Model",
        y="Accuracy",
            ax=ax
        )

    ax.set_ylim(80,100)

    st.pyplot(fig)

    st.bar_chart(
        comparison_df.set_index("Model")
    )

    st.subheader("Confusion Matrix")

    cm = np.array([
        [1458, 41],
        [66, 435]
    ])

    fig, ax = plt.subplots()

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        ax=ax
    )

    st.pyplot(fig)

    st.divider()

    st.subheader("🏆 Best Performing Model")

    st.success("""
    Logistic Regression achieved the highest accuracy of 94.65%.

    Therefore Logistic Regression is selected as the final deployed model.
    """)


elif page == "About Project":

    st.title("ℹ️ About Project")

    st.markdown("""
# Student Pass/Fail Prediction System

## Project Objective

The aim of this project is to predict whether a student
will PASS or FAIL based on academic, behavioral and
socio-economic factors.

---

## Dataset Information

Total Records: 10,000

Features Used: 19

Target Variable:
- Pass_Fail

Dataset contains:

- Study Hours
- Attendance
- Previous Scores
- Sleep Hours
- Family Income
- Teacher Quality
- Motivation Level
- Internet Access
- Physical Activity
- and more

---

## Machine Learning Models

1. Logistic Regression

Accuracy: 94.65%

2. Decision Tree Classifier

Accuracy: 85.95%

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn
- Streamlit

---

## Conclusion

The Logistic Regression model achieved the highest
accuracy and was deployed in the prediction dashboard.

This system can help identify students who may be
at academic risk and require additional support.
""")