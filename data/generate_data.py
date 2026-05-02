"""
Generate synthetic financial transaction data for fraud detection.

This creates realistic-looking transaction data with:
- Normal transactions (majority)
- Fraudulent transactions (minority, ~5%)
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

np.random.seed(42)

NUM_TRANSACTIONS = 10000
FRAUD_RATIO = 0.05  # 5% fraud rate


def generate_transactions():
    """Generate synthetic transaction dataset."""
    num_fraud = int(NUM_TRANSACTIONS * FRAUD_RATIO)
    num_normal = NUM_TRANSACTIONS - num_fraud

    # --- Normal transactions ---
    normal = pd.DataFrame({
        "amount": np.random.exponential(scale=80, size=num_normal).round(2),
        "hour": np.random.choice(range(7, 23), size=num_normal),  # daytime
        "day_of_week": np.random.choice(range(7), size=num_normal),
        "merchant_category": np.random.choice(
            ["grocery", "restaurant", "gas", "online_shopping", "utilities"],
            size=num_normal,
            p=[0.30, 0.25, 0.15, 0.20, 0.10]
        ),
        "is_international": np.random.choice(
            [0, 1], size=num_normal, p=[0.92, 0.08]
        ),
        "user_id": np.random.randint(1000, 1500, size=num_normal),
        "is_fraud": 0
    })

    # --- Fraudulent transactions ---
    # Mix of obvious and subtle fraud (more realistic)
    fraud = pd.DataFrame({
        "amount": np.concatenate([
            np.random.exponential(scale=500, size=num_fraud // 2).round(2) + 200,  # high amounts
            np.random.exponential(scale=100, size=num_fraud - num_fraud // 2).round(2) + 50  # some normal-looking amounts
        ]),
        "hour": np.concatenate([
            np.random.choice(range(0, 6), size=num_fraud // 2),  # late night
            np.random.choice(range(7, 23), size=num_fraud - num_fraud // 2)  # some during day
        ]),
        "day_of_week": np.random.choice(range(7), size=num_fraud),
        "merchant_category": np.random.choice(
            ["electronics", "jewelry", "online_shopping", "wire_transfer", "grocery", "restaurant"],
            size=num_fraud,
            p=[0.25, 0.20, 0.20, 0.15, 0.10, 0.10]
        ),
        "is_international": np.random.choice(
            [0, 1], size=num_fraud, p=[0.45, 0.55]
        ),
        "user_id": np.random.randint(1000, 1500, size=num_fraud),
        "is_fraud": 1
    })

    # Combine and shuffle
    df = pd.concat([normal, fraud], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Add transaction ID and timestamp
    df.insert(0, "transaction_id", range(1, len(df) + 1))

    base_date = datetime(2024, 1, 1)
    df["timestamp"] = [
        base_date + timedelta(
            days=np.random.randint(0, 365),
            hours=int(row["hour"]),
            minutes=np.random.randint(0, 60)
        )
        for _, row in df.iterrows()
    ]

    # Introduce some missing values (realistic messiness)
    missing_indices = np.random.choice(df.index, size=50, replace=False)
    df.loc[missing_indices[:25], "merchant_category"] = np.nan
    df.loc[missing_indices[25:], "amount"] = np.nan

    return df


if __name__ == "__main__":
    print("Generating synthetic transaction data...")
    df = generate_transactions()

    output_path = os.path.join(os.path.dirname(__file__), "transactions.csv")
    df.to_csv(output_path, index=False)

    print(f"✓ Generated {len(df)} transactions")
    print(f"  - Normal: {len(df[df['is_fraud'] == 0])}")
    print(f"  - Fraud:  {len(df[df['is_fraud'] == 1])}")
    print(f"  - Saved to: {output_path}")
