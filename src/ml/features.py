"""Module 2 shared features: data loading, engineered features and leakage-free preprocessors.
- Everything that learns from data (imputers, encoders, scalers) sits INSIDE the Pipeline,
  so it is fitted on the training split only.
- Engineered features are row-wise (no statistics from other rows), so they cannot leak.
- 2026 order activity is excluded: it happens after/with churn and would leak the label."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "customer_features.csv"
MODELS, REPORTS = ROOT / "models", ROOT / "reports"
CHARTS = REPORTS / "charts"
REF_DATE = pd.Timestamp("2026-11-30")        # fixed "today" of the dataset, not learned from data

CATEGORICAL = ["region", "segment", "payment_method"]
ORDINAL = ["contract_type"]
CONTRACT_ORDER = [["Monthly", "Annual", "Two-year"]]
BASE_NUMERIC = ["tenure_months", "support_calls", "manager_rating", "ticket_count",
                "negative_ticket_share", "revenue_2025", "orders_2025"]
DATE_FEATURES = ["signup_year", "signup_month", "days_since_signup", "calls_per_tenure_year"]
CHARGE_FEATURES = ["monthly_charges", "log_monthly_charges", "charges_x_tenure"]
RAW_INPUTS = CATEGORICAL + ORDINAL + BASE_NUMERIC + ["signup_date", "monthly_charges"]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Date, log and interaction features. Stateless: fit() learns nothing."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        d = pd.to_datetime(X["signup_date"], errors="coerce")
        X["signup_year"] = d.dt.year
        X["signup_month"] = d.dt.month
        X["days_since_signup"] = (REF_DATE - d).dt.days
        X["calls_per_tenure_year"] = X["support_calls"] / (X["tenure_months"] / 12 + 1)
        if "monthly_charges" in X:
            X["log_monthly_charges"] = np.log1p(X["monthly_charges"])
            X["charges_x_tenure"] = X["monthly_charges"] * X["tenure_months"]
        return X.drop(columns=["signup_date"])


def build_preprocessor(numeric, kind="linear"):
    """linear: KNN imputation + standard scaling + one-hot. tree: median imputation + min-max scaling."""
    if kind == "linear":
        num = Pipeline([("impute", KNNImputer(n_neighbors=5)), ("scale", StandardScaler())])
    else:
        num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", MinMaxScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    ordn = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                     ("ordinal", OrdinalEncoder(categories=CONTRACT_ORDER, handle_unknown="use_encoded_value",
                                                unknown_value=-1))])
    return ColumnTransformer([("num", num, numeric), ("cat", cat, CATEGORICAL), ("ord", ordn, ORDINAL)])


def make_pipeline(model, numeric, kind="linear"):
    return Pipeline([("features", FeatureEngineer()), ("prep", build_preprocessor(numeric, kind)),
                     ("model", model)])


def load_data():
    df = pd.read_csv(DATA)
    for d in (MODELS, CHARTS):
        d.mkdir(parents=True, exist_ok=True)
    return df


def check_no_leakage(feature_cols, target):
    banned = {target, "churn", "revenue_2026", "orders_2026", "customer_id", "name", "email"}
    leaks = banned & set(feature_cols)
    if leaks:
        raise ValueError(f"leakage: {leaks} must not be used as features")
    return True


if __name__ == "__main__":
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    df = load_data()
    X, y = df[RAW_INPUTS], df["churn"]
    check_no_leakage(X.columns, "churn")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
    pipe = make_pipeline(LogisticRegression(max_iter=2000), BASE_NUMERIC + DATE_FEATURES + CHARGE_FEATURES)
    pipe.fit(X_tr, y_tr)                                  # every learned step sees TRAINING rows only
    print(f"rows: train {len(X_tr)}, test {len(X_te)} | churn rate train {y_tr.mean():.1%}, test {y_te.mean():.1%}")
    print("features after preprocessing:", pipe[:-1].transform(X_tr.head(3)).shape[1])
    print("engineered sample:\n", FeatureEngineer().transform(X_tr.head(3))[DATE_FEATURES + CHARGE_FEATURES[1:]].round(2))
    print("quick test accuracy:", round(pipe.score(X_te, y_te), 3))