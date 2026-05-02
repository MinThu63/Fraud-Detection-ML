"""
End-to-End Fraud Detection Pipeline.

This is the main entry point that ties everything together:
1. Generate data (if needed)
2. Load into SQL database
3. Clean and preprocess with Pandas
4. Train ML model
5. Make predictions on new transactions

Run: python src/predict.py
"""

import sys
import os
import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.database import load_csv_to_mysql, query_fraud_summary
from src.preprocessing import prepare_for_model
from src.model import train_model, load_model, MODEL_PATH


def run_pipeline():
    """Execute the full fraud detection pipeline."""
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    csv_path = os.path.join(data_dir, "transactions.csv")

    # Step 1: Generate data if not exists
    if not os.path.exists(csv_path):
        print("📊 Step 1: Generating synthetic transaction data...")
        from data.generate_data import generate_transactions
        df = generate_transactions()
        df.to_csv(csv_path, index=False)
        print(f"   Generated {len(df)} transactions\n")
    else:
        print("📊 Step 1: Loading existing transaction data...")
        df = pd.read_csv(csv_path)
        print(f"   Loaded {len(df)} transactions\n")

    # Step 2: Load into MySQL database
    print("🗄️  Step 2: Loading data into MySQL database...")
    load_csv_to_mysql(csv_path)

    print("\n   Fraud by category (SQL query):")
    summary = query_fraud_summary()
    print(summary.to_string(index=False))
    print()

    # Step 3: Preprocess with Pandas
    print("🧹 Step 3: Cleaning and engineering features...")
    X, y, feature_names = prepare_for_model(df)
    print()

    # Step 4: Train model
    print("🤖 Step 4: Training fraud detection model...")
    print("-" * 50)
    results = train_model(X, y, feature_names)
    print()

    # Step 5: Predict on sample transactions
    print("=" * 50)
    print("🔍 Step 5: Predicting on sample transactions")
    print("=" * 50)
    predict_samples(results["model"], feature_names, df)


def predict_samples(model, feature_names, df):
    """Show predictions on a few sample transactions."""
    from src.preprocessing import clean_data, engineer_features, get_feature_columns

    # Get a few examples
    df_clean = clean_data(df)
    df_feat = engineer_features(df_clean)

    # Pick some interesting samples
    fraud_samples = df_feat[df_feat["is_fraud"] == 1].head(3)
    normal_samples = df_feat[df_feat["is_fraud"] == 0].head(3)
    samples = pd.concat([fraud_samples, normal_samples])

    feature_cols = get_feature_columns(df_feat)
    X_samples = samples[feature_cols].values
    probabilities = model.predict_proba(X_samples)[:, 1]

    print("\n  Transaction Details → Model Prediction")
    print("  " + "-" * 60)

    for i, (_, row) in enumerate(samples.iterrows()):
        prob = probabilities[i]
        actual = "FRAUD" if row["is_fraud"] == 1 else "Normal"
        predicted = "🚨 FRAUD" if prob > 0.5 else "✅ Normal"
        confidence = prob if prob > 0.5 else (1 - prob)

        print(f"\n  Transaction #{int(row['transaction_id'])}:")
        print(f"    Amount: ${row['amount']:.2f}")
        print(f"    Hour: {int(row['hour'])}:00")
        print(f"    Category: {row['merchant_category']}")
        print(f"    International: {'Yes' if row['is_international'] else 'No'}")
        print(f"    Actual:    {actual}")
        print(f"    Predicted: {predicted} (confidence: {confidence:.1%})")

    print("\n" + "=" * 50)
    print("✓ Pipeline complete!")
    print(f"  Model ROC-AUC: {results['roc_auc']:.4f}" 
          if 'results' in dir() else "")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(__file__)))
    run_pipeline()
