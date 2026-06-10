"""
setup_data.py — Verifies dataset presence and trains both ML models.
Run this after installing requirements and setting GEMINI_API_KEY.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config


def check_creditcard_csv():
    path = config.CREDITCARD_CSV
    if path.exists():
        import pandas as pd
        df = pd.read_csv(path, nrows=5)
        print(f"creditcard.csv found. Columns: {list(df.columns)[:6]}...")
        return True
    else:
        print(f"\nERROR: creditcard.csv not found at {path}")
        print("\nTo download the Kaggle Credit Card Fraud dataset:")
        print("1. Go to: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")
        print("2. Sign in to your Kaggle account (free)")
        print("3. Click the 'Download' button")
        print(f"4. Extract and place creditcard.csv at: {path}")
        print("\nAlternatively, use the Kaggle CLI:")
        print("   pip install kaggle")
        print("   kaggle datasets download -d mlg-ulb/creditcardfraud")
        print(f"   # Then move the CSV to {path}")
        return False


def main():
    print("=" * 60)
    print("Data Setup & Model Training")
    print("=" * 60)

    # Step 1: Verify synthetic data exists
    print("\n[1/3] Checking synthetic loan requests...")
    if config.LOAN_REQUESTS_PATH.exists():
        import json
        with open(config.LOAN_REQUESTS_PATH) as f:
            reqs = json.load(f)
        print(f"  ✓ Found {len(reqs)} synthetic loan requests.")
        conflict_cases = [r for r in reqs if "conflict" in r.get("label", "")]
        print(f"  ✓ Conflict test cases: {len(conflict_cases)}")
    else:
        print(f"  ERROR: {config.LOAN_REQUESTS_PATH} not found. Run from project root.")
        sys.exit(1)

    # Step 2: Train risk model (always works — synthetic data)
    print("\n[2/3] Training credit risk model (synthetic data)...")
    from src.ml.train_risk import train as train_risk
    auc = train_risk()
    print(f"  ✓ Risk model trained. ROC-AUC: {auc:.4f}")

    # Step 3: Train fraud model (needs Kaggle CSV)
    print("\n[3/3] Training fraud detection model (real Kaggle data)...")
    if check_creditcard_csv():
        from src.ml.train_fraud import train as train_fraud
        auc = train_fraud()
        print(f"  ✓ Fraud model trained. ROC-AUC: {auc:.4f}")
    else:
        print("\n  Skipping fraud model training until creditcard.csv is available.")
        print("  The pipeline will fail at the FraudAgent step until this is trained.")
        print("  Once you have the CSV, run: python src/ml/train_fraud.py")

    print("\n" + "=" * 60)
    print("Setup complete! Next steps:")
    print("  1. Add your GEMINI_API_KEY to .env")
    print("  2. Run: python scripts/smoke_test.py")
    print("  3. Launch UI: streamlit run app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
