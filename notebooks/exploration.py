"""
Data Exploration & Visualization.

Run this to understand the transaction data before building the model.
Generates charts showing fraud patterns.

Run: python notebooks/exploration.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Style
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 5)


def explore_data():
    """Run exploratory data analysis on transaction data."""
    csv_path = os.path.join(
        os.path.dirname(__file__), "..", "data", "transactions.csv"
    )

    if not os.path.exists(csv_path):
        print("Error: Run 'python data/generate_data.py' first.")
        return

    df = pd.read_csv(csv_path)

    print("=" * 50)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 50)

    # --- Basic stats ---
    print(f"\n📊 Dataset Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"\n📋 Column Types:")
    print(df.dtypes.to_string())

    print(f"\n❓ Missing Values:")
    missing = df.isna().sum()
    print(missing[missing > 0].to_string())

    print(f"\n📈 Amount Statistics:")
    print(df["amount"].describe().to_string())

    print(f"\n🎯 Fraud Distribution:")
    fraud_counts = df["is_fraud"].value_counts()
    print(f"  Normal: {fraud_counts[0]} ({fraud_counts[0]/len(df)*100:.1f}%)")
    print(f"  Fraud:  {fraud_counts[1]} ({fraud_counts[1]/len(df)*100:.1f}%)")

    # --- Visualizations ---
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("Fraud Detection - Exploratory Data Analysis", fontsize=14)

    # 1. Amount distribution by fraud status
    ax = axes[0, 0]
    df[df["is_fraud"] == 0]["amount"].hist(
        ax=ax, bins=50, alpha=0.7, label="Normal", color="steelblue"
    )
    df[df["is_fraud"] == 1]["amount"].hist(
        ax=ax, bins=50, alpha=0.7, label="Fraud", color="crimson"
    )
    ax.set_title("Transaction Amount Distribution")
    ax.set_xlabel("Amount ($)")
    ax.legend()

    # 2. Fraud rate by hour
    ax = axes[0, 1]
    hourly = df.groupby("hour")["is_fraud"].mean() * 100
    hourly.plot(kind="bar", ax=ax, color="coral")
    ax.set_title("Fraud Rate by Hour of Day")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Fraud Rate (%)")

    # 3. Fraud rate by merchant category
    ax = axes[0, 2]
    cat_fraud = df.groupby("merchant_category")["is_fraud"].mean() * 100
    cat_fraud.sort_values().plot(kind="barh", ax=ax, color="teal")
    ax.set_title("Fraud Rate by Category")
    ax.set_xlabel("Fraud Rate (%)")

    # 4. International vs domestic fraud
    ax = axes[1, 0]
    intl_fraud = df.groupby("is_international")["is_fraud"].mean() * 100
    intl_fraud.index = ["Domestic", "International"]
    intl_fraud.plot(kind="bar", ax=ax, color=["steelblue", "crimson"])
    ax.set_title("Fraud Rate: Domestic vs International")
    ax.set_ylabel("Fraud Rate (%)")

    # 5. Amount boxplot by fraud status
    ax = axes[1, 1]
    df.boxplot(column="amount", by="is_fraud", ax=ax)
    ax.set_title("Amount by Fraud Status")
    ax.set_xlabel("Is Fraud (0=No, 1=Yes)")
    ax.set_ylabel("Amount ($)")
    plt.sca(ax)
    plt.title("Amount by Fraud Status")

    # 6. Correlation heatmap
    ax = axes[1, 2]
    numeric_cols = ["amount", "hour", "day_of_week", "is_international", "is_fraud"]
    corr = df[numeric_cols].corr()
    sns.heatmap(corr, annot=True, cmap="RdBu_r", center=0, ax=ax, fmt=".2f")
    ax.set_title("Feature Correlations")

    plt.tight_layout()

    output_path = os.path.join(
        os.path.dirname(__file__), "..", "data", "eda_charts.png"
    )
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\n✓ Charts saved to: {output_path}")
    plt.close()

    # --- Key insights ---
    print("\n" + "=" * 50)
    print("KEY INSIGHTS")
    print("=" * 50)
    print("""
    1. Fraud transactions have significantly higher amounts
    2. Fraud is more common during late-night hours (0-5 AM)
    3. International transactions have higher fraud rates
    4. Electronics and jewelry categories see more fraud
    5. The dataset is imbalanced (~5% fraud) — need to handle this in modeling
    """)


if __name__ == "__main__":
    explore_data()
