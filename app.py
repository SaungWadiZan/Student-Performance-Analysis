
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import joblib
import os

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="University Student Analytics",
    page_icon="🎓",
    layout="wide"
)

# ==========================================
# 2. COLUMN DEFINITIONS
# ==========================================

cgpa_col = "What is your current CGPA?"
sgpa_col = "What was your previous SGPA?"
study_col = "How many hour do you study daily?"
attendance_col = "Average attendance on class"

semester_col = "Current Semester"

credit_col = "How many Credit did you have completed?"

skill_col = (
    "How many hour do you spent daily "
    "on their skill development?"
)

# Correct the feature name to match the dataset
skill_col = (
    "How many hour do you spent daily "
    "on your skill development?"
)

# ==========================================
# 3. LOAD DATASET
# ==========================================

data_path = "data/Students_Performance_data_set.xlsx"

if not os.path.exists(data_path):
    st.error("Dataset not found in the data folder.")
    st.stop()

df = pd.read_excel(data_path)

# Convert numerical columns

numeric_columns = [
    cgpa_col,
    sgpa_col,
    study_col,
    attendance_col,
    semester_col,
    credit_col,
    skill_col
]

for column in numeric_columns:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

original_count = len(df)

df = df.dropna(
    subset=numeric_columns
)

if df.empty:
    st.error("No usable student records found.")
    st.stop()

# ==========================================
# 4. LOAD MACHINE LEARNING MODEL
# ==========================================

model_path = "models/cgpa_model.pkl"
features_path = "models/model_features.pkl"

if not os.path.exists(model_path):
    st.error("Trained model not found. Run train_model.py first.")
    st.stop()

if not os.path.exists(features_path):
    st.error("Model feature file not found.")
    st.stop()

model = joblib.load(model_path)

features = joblib.load(features_path)

# ==========================================
# 5. CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>

.main-title {
    font-size: 34px;
    font-weight: 700;
}

.subtitle {
    color: gray;
    font-size: 16px;
    margin-bottom: 20px;
}

div[data-testid="stMetric"] {
    background-color: rgba(128, 128, 128, 0.08);
    padding: 16px;
    border-radius: 12px;
    border: 1px solid rgba(128, 128, 128, 0.15);
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 6. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🎓 Student Analytics")

st.sidebar.write("University Academic Performance System")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "CGPA Prediction",
        "Model Insights"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Individual Machine Learning Project"
)

# ==========================================
# 7. DASHBOARD PAGE
# ==========================================

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">'
        'University Student Academic Performance'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Explore academic performance, study habits '
        'and student learning patterns.'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    # Filters

    st.sidebar.subheader("Dashboard Filters")

    semesters = sorted(
        df[semester_col].unique().tolist()
    )

    selected_semester = st.sidebar.selectbox(
        "Current Semester",
        ["All Semesters"] + semesters
    )

    study_hours = sorted(
        df[study_col].unique().tolist()
    )

    selected_study = st.sidebar.selectbox(
        "Daily Study Hours",
        ["All"] + study_hours
    )

    filtered_df = df.copy()

    if selected_semester != "All Semesters":

        filtered_df = filtered_df[
            filtered_df[semester_col] == selected_semester
        ]

    if selected_study != "All":

        filtered_df = filtered_df[
            filtered_df[study_col] == selected_study
        ]

    if filtered_df.empty:

        st.warning("No matching student records found.")
        st.stop()

    # Overview

    st.header("Student Overview")

    col1, col2, col3, col4 = st.columns(4)

    average_cgpa = filtered_df[cgpa_col].mean()

    average_sgpa = filtered_df[sgpa_col].mean()

    average_study = filtered_df[study_col].mean()

    col1.metric(
        "Total Students",
        f"{len(filtered_df):,}"
    )

    col2.metric(
        "Average CGPA",
        f"{average_cgpa:.2f} / 4.00"
    )

    col3.metric(
        "Average Previous SGPA",
        f"{average_sgpa:.2f} / 4.00"
    )

    col4.metric(
        "Average Study Hours",
        f"{average_study:.1f} hrs"
    )

    # CGPA Distribution

    st.divider()

    st.header("Academic Performance Analysis")

    left, right = st.columns(2)

    with left:

        st.subheader("CGPA Distribution")

        fig1, ax1 = plt.subplots(figsize=(7, 4))

        ax1.hist(
            filtered_df[cgpa_col],
            bins=15,
            edgecolor="white"
        )

        ax1.set_xlabel("Current CGPA")
        ax1.set_ylabel("Number of Students")
        ax1.set_title("Student CGPA Distribution")

        ax1.grid(axis="y", alpha=0.2)

        fig1.tight_layout()

        st.pyplot(fig1)

        plt.close(fig1)

    with right:

        st.subheader("Study Hours vs CGPA")

        study_average = filtered_df.groupby(
            study_col
        )[cgpa_col].mean()

        fig2, ax2 = plt.subplots(figsize=(7, 4))

        ax2.bar(
            study_average.index.astype(str),
            study_average.values
        )

        ax2.set_xlabel("Daily Study Hours")
        ax2.set_ylabel("Average CGPA")
        ax2.set_title("Study Hours and Academic Performance")

        ax2.grid(axis="y", alpha=0.2)

        fig2.tight_layout()

        st.pyplot(fig2)

        plt.close(fig2)

    # Relationships

    st.divider()

    st.header("Academic Relationships")

    left, right = st.columns(2)

    with left:

        st.subheader("Previous SGPA vs Current CGPA")

        fig3, ax3 = plt.subplots(figsize=(7, 4))

        ax3.scatter(
            filtered_df[sgpa_col],
            filtered_df[cgpa_col],
            alpha=0.5
        )

        ax3.set_xlabel("Previous SGPA")
        ax3.set_ylabel("Current CGPA")

        ax3.grid(alpha=0.2)

        fig3.tight_layout()

        st.pyplot(fig3)

        plt.close(fig3)

    with right:

        st.subheader("Attendance vs CGPA")

        fig4, ax4 = plt.subplots(figsize=(7, 4))

        ax4.scatter(
            filtered_df[attendance_col],
            filtered_df[cgpa_col],
            alpha=0.5
        )

        ax4.set_xlabel("Class Attendance")
        ax4.set_ylabel("Current CGPA")

        ax4.grid(alpha=0.2)

        fig4.tight_layout()

        st.pyplot(fig4)

        plt.close(fig4)

    # Correlation

    st.divider()

    st.header("Correlation Analysis")

    study_corr = filtered_df[study_col].corr(
        filtered_df[cgpa_col]
    )

    attendance_corr = filtered_df[attendance_col].corr(
        filtered_df[cgpa_col]
    )

    sgpa_corr = filtered_df[sgpa_col].corr(
        filtered_df[cgpa_col]
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Study Hours",
        f"{study_corr:.2f}"
    )

    col2.metric(
        "Attendance",
        f"{attendance_corr:.2f}"
    )

    col3.metric(
        "Previous SGPA",
        f"{sgpa_corr:.2f}"
    )

    st.info(
        "Correlation describes relationships between variables. "
        "It does not prove cause and effect."
    )

    # Dataset Explorer

    st.divider()

    st.header("Student Data Explorer")

    display_columns = [
        semester_col,
        study_col,
        attendance_col,
        sgpa_col,
        cgpa_col
    ]

    with st.expander("View Student Records"):

        st.dataframe(
            filtered_df[display_columns],
            width="stretch"
        )

    st.caption(
        f"Showing {len(filtered_df):,} students "
        f"from {len(df):,} usable records."
    )

# ==========================================
# 8. CGPA PREDICTION PAGE
# ==========================================

elif page == "CGPA Prediction":

    st.title("🎓 Student CGPA Prediction")

    st.write(
        "Enter student academic information to estimate "
        "their current CGPA using our trained Random Forest model."
    )

    st.info(
        "This is an experimental estimate based on patterns "
        "in the available university student dataset. "
        "It is not an official academic result."
    )

    st.divider()

    st.subheader("Student Academic Information")

    col1, col2 = st.columns(2)

    # Previous SGPA

    with col1:

        previous_sgpa = st.number_input(
            "Previous SGPA",
            min_value=0.0,
            max_value=4.0,
            value=3.0,
            step=0.01
        )

        daily_study = st.number_input(
            "Daily Study Hours",
            min_value=0,
            max_value=24,
            value=3
        )

        attendance = st.number_input(
            "Average Class Attendance",
            min_value=0.0,
            max_value=100.0,
            value=80.0,
            step=1.0
        )

    with col2:

        semester = st.number_input(
            "Current Semester",
            min_value=1,
            max_value=20,
            value=4
        )

        credits = st.number_input(
            "Completed Credits",
            min_value=0,
            max_value=300,
            value=60
        )

        skill_hours = st.number_input(
            "Daily Skill Development Hours",
            min_value=0,
            max_value=24,
            value=1
        )

    st.divider()

    # Prediction

    if st.button(
        "Predict CGPA",
        type="primary",
        width="stretch"
    ):

        input_data = pd.DataFrame(
            [[
                previous_sgpa,
                daily_study,
                attendance,
                semester,
                credits,
                skill_hours
            ]],
            columns=features
        )

        prediction = model.predict(input_data)[0]

        prediction = max(0, min(4, prediction))

        st.success("Prediction completed!")

        st.subheader("Estimated Current CGPA")

        st.metric(
            "Predicted CGPA",
            f"{prediction:.2f} / 4.00"
        )

        st.progress(
            float(prediction / 4)
        )

        st.caption(
            "The prediction is an estimate, not a guaranteed result."
        )

# ==========================================
# 9. MODEL INSIGHTS PAGE
# ==========================================

elif page == "Model Insights":

    st.title("Machine Learning Model Insights")

    st.write(
        "Understand how our Random Forest model "
        "uses academic information to estimate CGPA."
    )

    st.divider()

    st.header("Model Evaluation")

    col1, col2, col3 = st.columns(3)

    col1.metric("MAE", "0.159")

    col2.metric("RMSE", "0.245")

    col3.metric("R² Score", "0.855")

    st.caption(
        "These are the evaluation results from the "
        "current training run. Recalculate them whenever "
        "the model is retrained."
    )

    st.divider()

    st.header("Feature Importance")

    importance = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=True
    )

    fig5, ax5 = plt.subplots(figsize=(9, 5))

    ax5.barh(
        importance["Feature"],
        importance["Importance"]
    )

    ax5.set_xlabel("Importance Score")

    ax5.set_title(
        "Factors Used by the Random Forest Model"
    )

    fig5.tight_layout()

    st.pyplot(fig5)

    plt.close(fig5)

    st.dataframe(
        importance.sort_values(
            by="Importance",
            ascending=False
        ),
        width="stretch"
    )

    st.info(
        "Feature importance measures how much a feature "
        "contributes to the model's predictions. "
        "It does not establish causation."
    )

# ==========================================
# 10. FOOTER
# ==========================================

st.divider()

st.caption(
    "University Student Analytics | "
    "Individual Machine Learning Project"
)

st.caption(
    "Built with Python, Pandas, Scikit-learn, "
    "Matplotlib and Streamlit."
)
