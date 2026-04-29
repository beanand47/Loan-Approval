from __future__ import annotations

from pathlib import Path
import __main__

import joblib
import pandas as pd
from train_model import LoanApprovalModel, TrainingArtifacts


def load_model(model_path: Path):
    # The saved pickle references classes from the training script's __main__ module.
    __main__.LoanApprovalModel = LoanApprovalModel
    __main__.TrainingArtifacts = TrainingArtifacts
    return joblib.load(model_path)


def build_sample_input() -> pd.DataFrame:
    sample = {
        "person_age": 32,
        "person_income": 72000,
        "person_home_ownership": "RENT",
        "person_emp_length": 6.0,
        "loan_intent": "EDUCATION",
        "loan_grade": "B",
        "loan_amnt": 12000,
        "loan_int_rate": 11.5,
        "loan_percent_income": 0.17,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 8,
    }
    return pd.DataFrame([sample])


def main() -> None:
    project_root = Path(__file__).resolve().parent
    model_path = project_root / "model.pkl"

    model = load_model(model_path)
    sample_input = build_sample_input()

    prediction = model.predict(sample_input)[0]
    probability = model.predict_proba(sample_input)[0, 1]

    label = "Approved" if int(prediction) == 1 else "Rejected"

    print("Sample input:")
    print(sample_input.to_string(index=False))
    print()
    print(f"Predicted loan status: {label} ({int(prediction)})")
    print(f"Approval probability: {probability:.4f}")


if __name__ == "__main__":
    main()
