from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import StackingClassifier
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier


TARGET = "loan_status"
SELECTED_FEATURES = [
    "person_income",
    "loan_to_income_error",
    "person_home_ownership",
    "loan_intent",
    "loan_int_rate",
    "loan_grade",
    "loan_percent_income",
    "loan_to_income",
    "person_age",
    "loan_home_ownership_ratio",
    "intent_loan_ratio",
    "loan_to_employment",
    "credit_rate_ratio",
    "loan_grade_ratio",
    "stability_score",
    "person_emp_length",
    "age_to_employment",
    "credit_utilization",
    "employment_to_history",
    "personal_creditscore",
    "loan_amnt",
    "age_to_history",
    "interest_rate_spread",
    "cred_hist_to_age_ratio",
    "cb_person_cred_hist_length",
    "monthly_income",
]
OWNERSHIP_MAPPING = {"OWN": 0, "RENT": 1, "MORTGAGE": 2, "OTHER": 3}
OUTLIER_FILTERS = {
    "person_age": 100,
    "person_income": 2_000_000,
    "person_emp_length": 100,
}
CLIP_MULTIPLIER = 2.5


@dataclass
class TrainingArtifacts:
    category_maps: dict[str, dict[object, int]]
    clip_bounds: dict[str, tuple[float, float]]
    imputer_columns: list[str]
    train_columns: list[str]


class LoanApprovalModel(BaseEstimator, ClassifierMixin):
    def __init__(self) -> None:
        self.model = StackingClassifier(
            estimators=[
                ("lgb", LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=63, random_state=42)),
                (
                    "xgb",
                    XGBClassifier(
                        n_estimators=200,
                        learning_rate=0.05,
                        max_depth=6,
                        eval_metric="logloss",
                        random_state=42,
                    ),
                ),
                ("cat", CatBoostClassifier(iterations=200, learning_rate=0.05, depth=6, verbose=0, random_state=42)),
            ],
            final_estimator=LogisticRegression(max_iter=1000),
            cv=3,
        )
        self.artifacts_: TrainingArtifacts | None = None
        self.imputer_: KNNImputer | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LoanApprovalModel":
        train_df = X.copy()
        train_df[TARGET] = y.to_numpy()

        processed_df = train_df.copy()
        processed_df = self._apply_row_filters(processed_df)

        processed_features = processed_df.drop(columns=[TARGET])
        processed_target = processed_df[TARGET]

        processed_features, category_maps = self._encode_categoricals_fit(processed_features)
        processed_features, clip_bounds = self._clip_outliers_fit(processed_features)
        processed_features = self._impute_fit(processed_features)
        processed_features = self._engineer_features(processed_features)
        processed_features = processed_features[SELECTED_FEATURES]

        self.artifacts_ = TrainingArtifacts(
            category_maps=category_maps,
            clip_bounds=clip_bounds,
            imputer_columns=["person_emp_length", "loan_int_rate"],
            train_columns=list(X.columns),
        )

        self.model.fit(processed_features, processed_target)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(self._prepare_features(X))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self._prepare_features(X))

    def _prepare_features(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.artifacts_ is None or self.imputer_ is None:
            raise ValueError("The model must be fitted before prediction.")

        processed = X.copy()
        processed = processed[self.artifacts_.train_columns]
        processed = self._encode_categoricals_transform(processed, self.artifacts_.category_maps)
        processed = self._clip_outliers_transform(processed, self.artifacts_.clip_bounds)
        processed = self._impute_transform(processed)
        processed = self._engineer_features(processed)
        return processed[SELECTED_FEATURES]

    def _apply_row_filters(self, df: pd.DataFrame) -> pd.DataFrame:
        filtered = df.copy()
        for column, upper_limit in OUTLIER_FILTERS.items():
            filtered = filtered[filtered[column] <= upper_limit]
        return filtered.reset_index(drop=True)

    def _encode_categoricals_fit(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[object, int]]]:
        encoded = df.copy()
        category_maps: dict[str, dict[object, int]] = {}

        categorical_columns = encoded.select_dtypes(include=["object", "string"]).columns
        for column in categorical_columns:
            if column == "person_home_ownership":
                category_maps[column] = OWNERSHIP_MAPPING.copy()
            else:
                values = sorted(encoded[column].dropna().astype(str).unique().tolist())
                category_maps[column] = {value: index for index, value in enumerate(values)}

            encoded[column] = encoded[column].map(category_maps[column]).fillna(-1).astype(int)

        return encoded, category_maps

    def _encode_categoricals_transform(
        self, df: pd.DataFrame, category_maps: dict[str, dict[object, int]]
    ) -> pd.DataFrame:
        encoded = df.copy()
        for column, mapping in category_maps.items():
            encoded[column] = encoded[column].map(mapping).fillna(-1).astype(int)
        return encoded

    def _clip_outliers_fit(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, tuple[float, float]]]:
        clipped = df.copy()
        clip_bounds: dict[str, tuple[float, float]] = {}

        for column in clipped.select_dtypes(include=["float64", "int64"]).columns:
            q1 = clipped[column].quantile(0.25)
            q3 = clipped[column].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - (CLIP_MULTIPLIER * iqr)
            upper = q3 + (CLIP_MULTIPLIER * iqr)
            clip_bounds[column] = (lower, upper)
            if column != TARGET:
                clipped[column] = clipped[column].clip(lower=lower, upper=upper)

        return clipped, clip_bounds

    def _clip_outliers_transform(self, df: pd.DataFrame, clip_bounds: dict[str, tuple[float, float]]) -> pd.DataFrame:
        clipped = df.copy()
        for column, (lower, upper) in clip_bounds.items():
            if column in clipped.columns:
                clipped[column] = clipped[column].clip(lower=lower, upper=upper)
        return clipped

    def _impute_fit(self, df: pd.DataFrame) -> pd.DataFrame:
        self.imputer_ = KNNImputer(n_neighbors=5)
        df = df.copy()
        df[["person_emp_length", "loan_int_rate"]] = self.imputer_.fit_transform(
            df[["person_emp_length", "loan_int_rate"]]
        )
        return df

    def _impute_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        transformed = df.copy()
        transformed[["person_emp_length", "loan_int_rate"]] = self.imputer_.transform(
            transformed[["person_emp_length", "loan_int_rate"]]
        )
        return transformed

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        engineered = df.copy()

        income_60th_percentile = engineered["person_income"].quantile(0.6)
        income_90th_percentile = engineered["person_income"].quantile(0.9)

        def assign_income_level_numeric(income: float) -> int:
            if income < income_60th_percentile:
                return 1
            if income < income_90th_percentile:
                return 2
            return 3

        def categorize_past_loans_numeric(history_length: float) -> int:
            if history_length < 5:
                return 1
            if history_length <= 10:
                return 2
            return 3

        def assign_employment_stability_numeric(emp_length: float) -> int:
            if emp_length <= 1:
                return 1
            if emp_length <= 5:
                return 2
            return 3

        engineered["income_level_numeric"] = engineered["person_income"].apply(assign_income_level_numeric)
        engineered["loan_to_income"] = engineered["loan_amnt"] / engineered["person_income"]
        engineered["loan_to_income_error"] = (
            engineered["loan_amnt"] / engineered["person_income"] - engineered["loan_percent_income"]
        ) * 100
        engineered["loan_percent_income"] = engineered["loan_percent_income"] * 100
        engineered["monthly_income"] = np.log(engineered["person_income"] / 12)
        engineered["person_income"] = np.log(engineered["person_income"])

        engineered["loan_history_category_numeric"] = engineered["cb_person_cred_hist_length"].apply(
            categorize_past_loans_numeric
        )
        engineered["is_new_credit_user"] = (engineered["cb_person_cred_hist_length"] < 2).astype(int)
        engineered["age_to_history"] = engineered["person_age"] / (engineered["cb_person_cred_hist_length"] + 1)

        engineered["credit_utilization"] = engineered["loan_amnt"] / engineered["cb_person_cred_hist_length"]
        engineered["personal_creditscore"] = engineered["loan_grade"] * engineered["cb_person_cred_hist_length"]
        engineered["loan_grade_ratio"] = engineered["loan_amnt"] / (engineered["loan_grade"] + 1)
        engineered["cred_hist_to_age_ratio"] = engineered["cb_person_cred_hist_length"] / engineered["person_age"]

        engineered["loan_home_ownership_ratio"] = engineered["loan_amnt"] / (engineered["person_home_ownership"] + 1)
        engineered["employment_stability_numeric"] = engineered["person_emp_length"].apply(
            assign_employment_stability_numeric
        )
        engineered["loan_to_employment"] = engineered["loan_amnt"] / (engineered["person_emp_length"] + 1)
        engineered["age_to_employment"] = engineered["person_age"] / (engineered["person_emp_length"] + 1)
        engineered["employment_to_history"] = engineered["person_emp_length"] / (
            engineered["cb_person_cred_hist_length"] + 1
        )
        engineered["stability_score"] = (
            engineered["person_emp_length"] * engineered["person_income"]
        ) / (engineered["loan_amnt"] * (engineered["cb_person_cred_hist_length"] + 1))

        engineered["intent_loan_ratio"] = engineered["loan_amnt"] / (engineered["loan_intent"] + 1)
        engineered["credit_rate_ratio"] = engineered["loan_int_rate"] / engineered["cb_person_cred_hist_length"]
        engineered["interest_rate_spread"] = engineered["loan_int_rate"] - engineered["loan_int_rate"].mean()
        engineered["high_interest_loan"] = (
            engineered["loan_int_rate"] > engineered["loan_int_rate"].quantile(0.75)
        ).astype(int)

        return engineered


def load_training_data(data_dir: Path) -> tuple[pd.DataFrame, pd.Series]:
    train = pd.read_csv(data_dir / "train.csv", index_col=0)
    original = pd.read_csv(data_dir / "credit_risk_dataset.csv")
    df = pd.concat([train, original], ignore_index=True)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return X, y


def main() -> None:
    project_root = Path(__file__).resolve().parent
    data_dir = project_root / "data"
    model_path = project_root / "model.pkl"

    X, y = load_training_data(data_dir)
    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = LoanApprovalModel()
    model.fit(X_train, y_train)

    valid_scores = model.predict_proba(X_valid)[:, 1]
    valid_auc = roc_auc_score(y_valid, valid_scores)
    print(f"Validation ROC AUC: {valid_auc:.4f}")

    joblib.dump(model, model_path)
    print(f"Saved trained model to {model_path}")


if __name__ == "__main__":
    main()
