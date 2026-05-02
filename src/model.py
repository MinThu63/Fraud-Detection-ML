"""
Machine Learning Model for Fraud Detection.

Instead of writing rules like:
    "If amount > $10,000 → fraud"

We let the model LEARN patterns from data:
    unusual location + high amount + late night → suspicious

This module:
- Trains a Random Forest classifier
- Evaluates performance with relevant metrics
- Saves the trained model
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_recall_curve,
    auc
)
import pickle
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "fraud_model.pkl")


def train_model(X: np.ndarray, y: np.ndarray, feature_names: list) -> dict:
    """
    Train a fraud detection model.
    
    Uses Random Forest because:
    - Handles imbalanced data well
    - Provides feature importance
    - Doesn't require feature scaling
    - Good baseline performance
    
    Returns:
        Dictionary with model, metrics, and feature importances
    """
    # Split: 80% train, 20% test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training set: {len(X_train)} samples")
    print(f"Test set:     {len(X_test)} samples")
    print(f"Fraud rate:   {y_train.mean() * 100:.1f}%\n")

    # Train Random Forest with class weight balancing
    # class_weight="balanced" helps with imbalanced fraud data
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]  # fraud probability

    # --- Evaluation ---
    print("=" * 50)
    print("MODEL EVALUATION")
    print("=" * 50)

    # Classification report
    print("\nClassification Report:")
    print(classification_report(
        y_test, y_pred,
        target_names=["Normal", "Fraud"]
    ))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"Confusion Matrix:")
    print(f"  True Negatives:  {cm[0][0]} (correctly identified normal)")
    print(f"  False Positives: {cm[0][1]} (normal flagged as fraud)")
    print(f"  False Negatives: {cm[1][0]} (fraud missed!)")
    print(f"  True Positives:  {cm[1][1]} (correctly caught fraud)")

    # ROC-AUC score
    roc_auc = roc_auc_score(y_test, y_prob)
    print(f"\nROC-AUC Score: {roc_auc:.4f}")

    # Precision-Recall AUC (better for imbalanced data)
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = auc(recall, precision)
    print(f"PR-AUC Score:  {pr_auc:.4f}")

    # Feature importance
    importances = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)

    print(f"\nTop 10 Most Important Features:")
    for _, row in importances.head(10).iterrows():
        bar = "█" * int(row["importance"] * 50)
        print(f"  {row['feature']:25s} {row['importance']:.4f} {bar}")

    # Save model
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    print(f"\n✓ Model saved to {MODEL_PATH}")

    return {
        "model": model,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "feature_importances": importances,
        "confusion_matrix": cm
    }


def load_model() -> RandomForestClassifier:
    """Load a previously trained model."""
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    from preprocessing import prepare_for_model

    csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "transactions.csv")

    if not os.path.exists(csv_path):
        print("Error: Run 'python data/generate_data.py' first.")
    else:
        df = pd.read_csv(csv_path)
        X, y, feature_names = prepare_for_model(df)
        results = train_model(X, y, feature_names)
