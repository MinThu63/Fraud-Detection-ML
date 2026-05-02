"""
Data Preprocessing with Pandas.

Demonstrates:
- Handling missing values
- Feature engineering
- Data transformation for ML
"""

import pandas as pd
import numpy as np


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean raw transaction data.
    
    Steps:
    1. Handle missing amounts (fill with median)
    2. Handle missing merchant categories (fill with 'unknown')
    3. Remove duplicates
    """
    df = df.copy()

    # Fill missing amounts with median (better than mean for skewed data)
    median_amount = df["amount"].median()
    df["amount"] = df["amount"].fillna(median_amount)

    # Fill missing categories
    df["merchant_category"] = df["merchant_category"].fillna("unknown")

    # Remove duplicates
    df = df.drop_duplicates(subset=["transaction_id"])

    print(f"✓ Cleaned data: {len(df)} transactions")
    print(f"  - Filled {df['amount'].isna().sum()} missing amounts")
    print(f"  - No remaining nulls: {df.isna().sum().sum() == 0}")

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create new features that help the ML model detect fraud.
    
    Feature engineering is where domain knowledge meets data science.
    """
    df = df.copy()

    # --- Amount-based features ---
    df["amount_log"] = np.log1p(df["amount"])  # Log transform (handles skew)
    df["is_high_amount"] = (df["amount"] > 500).astype(int)
    df["is_very_high_amount"] = (df["amount"] > 2000).astype(int)

    # --- Time-based features ---
    df["is_night"] = df["hour"].apply(lambda h: 1 if h < 6 or h > 22 else 0)
    df["is_weekend"] = df["day_of_week"].apply(lambda d: 1 if d >= 5 else 0)

    # --- Category encoding (one-hot) ---
    category_dummies = pd.get_dummies(
        df["merchant_category"], prefix="cat", dtype=int
    )
    df = pd.concat([df, category_dummies], axis=1)

    # --- User behavior features ---
    # Average spending per user
    user_avg = df.groupby("user_id")["amount"].transform("mean")
    df["amount_vs_user_avg"] = df["amount"] / (user_avg + 1)  # ratio

    # Transaction count per user
    user_count = df.groupby("user_id")["transaction_id"].transform("count")
    df["user_transaction_count"] = user_count

    print(f"✓ Engineered {len(df.columns)} features")

    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """Get the list of feature columns for ML model."""
    exclude = [
        "transaction_id", "timestamp", "user_id",
        "merchant_category", "is_fraud"
    ]
    return [col for col in df.columns if col not in exclude]


def prepare_for_model(df: pd.DataFrame):
    """
    Full preprocessing pipeline: clean → engineer → split features/target.
    
    Returns:
        X: feature matrix
        y: target variable (is_fraud)
        feature_names: list of feature column names
    """
    df = clean_data(df)
    df = engineer_features(df)

    feature_cols = get_feature_columns(df)
    X = df[feature_cols].values
    y = df["is_fraud"].values

    print(f"✓ Prepared data: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"  - Fraud rate: {y.mean() * 100:.1f}%")

    return X, y, feature_cols


if __name__ == "__main__":
    # Quick test
    csv_path = "data/transactions.csv"
    df = pd.read_csv(csv_path)

    print("--- Before cleaning ---")
    print(f"Missing values:\n{df.isna().sum()}\n")

    X, y, features = prepare_for_model(df)

    print(f"\n--- Features used ({len(features)}) ---")
    for f in features:
        print(f"  • {f}")
