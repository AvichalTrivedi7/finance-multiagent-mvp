"""
Trains the fraud detection model on the real Kaggle credit-card dataset.
DATA SOURCE: Real data — MLG-ULB Credit Card Fraud Detection
(https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The model is an IsolationForest trained on PCA-transformed transaction features.
The LLM only narrates the anomaly score; it never produces the number.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
import config


FEATURE_COLS = [f"V{i}" for i in range(1, 29)] + ["Amount"]


def train():
    print("=" * 60)
    print("Fraud Detection Model Training")
    print("DATA SOURCE: Real Kaggle Credit Card Fraud dataset")
    print("=" * 60)

    csv_path = config.CREDITCARD_CSV
    if not csv_path.exists():
        print(f"\nERROR: Dataset not found at {csv_path}")
        print("\nTo download:")
        print("1. Go to https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")
        print("2. Click 'Download' (you need a free Kaggle account)")
        print(f"3. Place the file at: {csv_path}")
        print("\nThen re-run: python src/ml/train_fraud.py")
        sys.exit(1)

    print(f"Loading dataset from {csv_path}...")
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df):,} transactions. Fraud rate: {df['Class'].mean():.4%}")

    X = df[FEATURE_COLS]
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # Use the known fraud rate as contamination parameter
    fraud_rate = y_train.mean()
    print(f"\nTraining IsolationForest (contamination={fraud_rate:.4f})...")
    model = IsolationForest(
        n_estimators=200,
        contamination=float(fraud_rate),
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train_s)

    # IsolationForest returns -1 for anomaly, 1 for normal
    raw_preds = model.predict(X_test_s)
    y_pred = (raw_preds == -1).astype(int)

    # Anomaly scores (lower = more anomalous); invert for "fraud probability"
    raw_scores = model.score_samples(X_test_s)
    fraud_scores = -raw_scores   # higher = more anomalous

    auc = roc_auc_score(y_test, fraud_scores)

    print("\nTest-set performance (IsolationForest predictions):")
    print(classification_report(y_test, y_pred, target_names=["Normal", "Fraud"]))
    print("Confusion matrix:")
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"  True Negatives: {tn:,}  |  False Positives: {fp:,}")
    print(f"  False Negatives: {fn:,} |  True Positives:  {tp:,}")
    print(f"\nROC-AUC: {auc:.4f}")
    print(f"Note: IsolationForest is unsupervised; AUROC reflects anomaly-score quality.")

    config.ML_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.FRAUD_MODEL_PATH)
    joblib.dump(scaler, config.FRAUD_SCALER_PATH)
    joblib.dump(FEATURE_COLS, config.ML_MODELS_DIR / "fraud_feature_cols.pkl")
    print(f"\nModel saved to: {config.FRAUD_MODEL_PATH}")
    print(f"Scaler saved to: {config.FRAUD_SCALER_PATH}")
    return auc


if __name__ == "__main__":
    train()
