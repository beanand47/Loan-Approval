from __future__ import annotations

from pathlib import Path
import __main__
import sys

import joblib
import pandas as pd
import streamlit as st


HOME_OWNERSHIP_OPTIONS = ["RENT", "MORTGAGE", "OWN", "OTHER"]
LOAN_INTENT_OPTIONS = [
    "EDUCATION",
    "MEDICAL",
    "VENTURE",
    "PERSONAL",
    "DEBTCONSOLIDATION",
    "HOMEIMPROVEMENT",
]
LOAN_GRADE_OPTIONS = ["A", "B", "C", "D", "E", "F", "G"]
DEFAULT_OPTIONS = ["N", "Y"]


@st.cache_resource
def load_model(model_path: Path):
    try:
        from train_model import LoanApprovalModel, TrainingArtifacts
    except ModuleNotFoundError as exc:
        missing_package = exc.name or "a required dependency"
        raise RuntimeError(
            f"Missing dependency: {missing_package}. "
            "Run the app with the project virtualenv so the trained model dependencies are available."
        ) from exc

    # The saved pickle references classes from the training script's __main__ module.
    __main__.LoanApprovalModel = LoanApprovalModel
    __main__.TrainingArtifacts = TrainingArtifacts
    return joblib.load(model_path)


def build_input_frame(
    person_age: int,
    person_income: float,
    person_home_ownership: str,
    person_emp_length: float,
    loan_intent: str,
    loan_grade: str,
    loan_amnt: float,
    loan_int_rate: float,
    loan_percent_income: float,
    cb_person_default_on_file: str,
    cb_person_cred_hist_length: int,
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "person_age": person_age,
                "person_income": person_income,
                "person_home_ownership": person_home_ownership,
                "person_emp_length": person_emp_length,
                "loan_intent": loan_intent,
                "loan_grade": loan_grade,
                "loan_amnt": loan_amnt,
                "loan_int_rate": loan_int_rate,
                "loan_percent_income": loan_percent_income,
                "cb_person_default_on_file": cb_person_default_on_file,
                "cb_person_cred_hist_length": cb_person_cred_hist_length,
            }
        ]
    )


def main() -> None:
    st.set_page_config(page_title="Loan Approval Predictor", page_icon=":bar_chart:", layout="centered")
    st.title("Loan Approval Predictor")
    st.write("Enter applicant and loan details to estimate approval and probability from the trained ensemble model.")

    project_root = Path(__file__).resolve().parent
    model_path = project_root / "model.pkl"
    try:
        model = load_model(model_path)
    except RuntimeError as exc:
        st.error(str(exc))
        st.code(
            r"venv\Scripts\streamlit.exe run app.py",
            language="powershell",
        )
        st.caption(f"Current Python executable: {sys.executable}")
        st.stop()

    with st.form("loan_form"):
        col1, col2 = st.columns(2)

        with col1:
            person_age = st.number_input("Person age", min_value=18, max_value=100, value=32, step=1)
            person_income = st.number_input("Annual income", min_value=1000.0, value=72000.0, step=1000.0)
            person_home_ownership = st.selectbox("Home ownership", HOME_OWNERSHIP_OPTIONS, index=0)
            person_emp_length = st.number_input("Employment length (years)", min_value=0.0, max_value=100.0, value=6.0, step=0.5)
            loan_intent = st.selectbox("Loan intent", LOAN_INTENT_OPTIONS, index=0)
            loan_grade = st.selectbox("Loan grade", LOAN_GRADE_OPTIONS, index=1)

        with col2:
            loan_amnt = st.number_input("Loan amount", min_value=500.0, value=12000.0, step=500.0)
            loan_int_rate = st.number_input("Interest rate", min_value=0.0, max_value=100.0, value=11.5, step=0.1)
            loan_percent_income = st.number_input(
                "Loan percent of income",
                min_value=0.0,
                max_value=1.0,
                value=0.17,
                step=0.01,
                help="Use decimal form, for example 0.17 for 17%.",
            )
            cb_person_default_on_file = st.selectbox("Historical default on file", DEFAULT_OPTIONS, index=0)
            cb_person_cred_hist_length = st.number_input(
                "Credit history length",
                min_value=1,
                max_value=50,
                value=8,
                step=1,
            )

        submitted = st.form_submit_button("Predict loan approval")

    if submitted:
        sample = build_input_frame(
            person_age=person_age,
            person_income=person_income,
            person_home_ownership=person_home_ownership,
            person_emp_length=person_emp_length,
            loan_intent=loan_intent,
            loan_grade=loan_grade,
            loan_amnt=loan_amnt,
            loan_int_rate=loan_int_rate,
            loan_percent_income=loan_percent_income,
            cb_person_default_on_file=cb_person_default_on_file,
            cb_person_cred_hist_length=cb_person_cred_hist_length,
        )

        prediction = int(model.predict(sample)[0])
        probability = float(model.predict_proba(sample)[0, 1])
        label = "Approved" if prediction == 1 else "Rejected"

        if prediction == 1:
            st.success(f"Predicted loan status: {label}")
        else:
            st.error(f"Predicted loan status: {label}")

        st.metric("Approval probability", f"{probability:.2%}")
        st.subheader("Submitted features")
        st.dataframe(sample, use_container_width=True)


if __name__ == "__main__":
    main()
