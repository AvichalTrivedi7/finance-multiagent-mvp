"""
Trains the credit-risk model on synthetic-but-realistic loan data.
IMPORTANT: This model is trained on SYNTHETIC data. See Section 6.1 of BUILD_PLAN.md.
The fraud model (train_fraud.py) uses the real Kaggle dataset.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
import config


def generate_synthetic_data(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    """
    Generates synthetic loan applicant data with a realistic default labelling rule.
    Features mirror what would be available in a real lending underwriting system.
    """
    rng = np.random.default_rng(seed)

    income = rng.lognormal(mean=11.0, sigma=0.5, size=n_samples).clip(15000, 500000)
    existing_debt = rng.uniform(0, income * 6, size=n_samples)
    employment_years = rng.exponential(scale=5, size=n_samples).clip(0, 35)
    past_defaults = rng.choice([0, 1, 2, 3], size=n_samples, p=[0.70, 0.18, 0.08, 0.04])
    months_with_bank = rng.uniform(1, 240, size=n_samples)
    requested_amount = rng.uniform(50000, 2000000, size=n_samples)

    # Derived features
    dti = (existing_debt / 12) / income.clip(min=1)
    loan_to_income = requested_amount / income.clip(min=1)

    # Default probability: high DTI, past defaults, short employment, high loan-to-income
    default_prob = (
        0.03
        + 0.25 * (dti > 0.5).astype(float)
        + 0.35 * (past_defaults >= 2).astype(float)
        + 0.15 * (past_defaults == 1).astype(float)
        + 0.10 * (employment_years < 1).astype(float)
        + 0.12 * (loan_to_income > 5).astype(float)
        - 0.08 * (months_with_bank > 60).astype(float)
    ).clip(0.01, 0.97)

    noise = rng.uniform(-0.05, 0.05, size=n_samples)
    default_prob = (default_prob + noise).clip(0.01, 0.97)
    default_label = (rng.uniform(size=n_samples) < default_prob).astype(int)

    return pd.DataFrame({
        "income_monthly_inr": income,
        "existing_debt_inr": existing_debt,
        "employment_years": employment_years,
        "past_defaults": past_defaults.astype(float),
        "months_with_bank": months_with_bank,
        "requested_amount": requested_amount,
        "dti_ratio": dti,
        "loan_to_income_ratio": loan_to_income,
        "default": default_label,
    })


FEATURE_COLS = [
    "income_monthly_inr",
    "existing_debt_inr",
    "employment_years",
    "past_defaults",
    "months_with_bank",
    "requested_amount",
    "dti_ratio",
    "loan_to_income_ratio",
]


def train():
    print("=" * 60)
    print("Credit Risk Model Training")
    print("DATA SOURCE: SYNTHETIC (not real lending data)")
    print("=" * 60)

    df = generate_synthetic_data(n_samples=5000)
    print(f"Generated {len(df)} synthetic samples. Default rate: {df['default'].mean():.1%}")

    X = df[FEATURE_COLS]
    y = df["default"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = GradientBoostingClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        random_state=42,
    )
    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)
    y_prob = model.predict_proba(X_test_s)[:, 1]
    auc = roc_auc_score(y_test, y_prob)

    print("\nTest-set performance:")
    print(classification_report(y_test, y_pred, target_names=["No Default", "Default"]))
    print(f"ROC-AUC: {auc:.4f}")

    config.ML_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.RISK_MODEL_PATH)
    joblib.dump(scaler, config.RISK_SCALER_PATH)
    joblib.dump(FEATURE_COLS, config.ML_MODELS_DIR / "risk_feature_cols.pkl")
    print(f"\nModel saved to: {config.RISK_MODEL_PATH}")
    print(f"Scaler saved to: {config.RISK_SCALER_PATH}")
    return auc


if __name__ == "__main__":
    train()
