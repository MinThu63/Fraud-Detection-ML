# 🏦 FinTech Fraud Detection

Machine learning pipeline that detects fraudulent financial transactions. Built with Python, MySQL, Pandas, and scikit-learn.

---

## Table of Contents

- [Motivation](#motivation)
- [Features](#features)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Technical Highlights](#technical-highlights)
- [Getting Started](#getting-started)
- [Screenshots](#screenshots)
- [Roadmap](#roadmap)
- [License](#license)

---

## Motivation

Banks process millions of transactions daily. Manually reviewing each one for fraud is impossible. This project builds an AI system that automatically learns fraud patterns from historical data and flags suspicious transactions in real time — the same approach used by companies like DBS Bank and PayPal.

Instead of writing rigid rules like "if amount > $10,000 → fraud", the model learns complex patterns:
> unusual amount + late night + international + electronics category → suspicious

---

## Features

- **Synthetic data generation** — Creates realistic transaction data with normal and fraudulent patterns
- **MySQL integration** — Stores and queries transaction data using SQL
- **Data preprocessing** — Handles missing values, feature engineering with Pandas
- **ML fraud detection** — Random Forest classifier with 98% accuracy
- **Model evaluation** — Precision, recall, confusion matrix, ROC-AUC scoring
- **Feature importance** — Shows which factors matter most for detecting fraud
- **End-to-end pipeline** — Single command runs the full workflow

---

## Architecture

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  Data Generation │────▶│     MySQL       │────▶│   Preprocessing │
│  (generate_data) │     │   (database)    │     │    (Pandas)     │
└─────────────────┘     └─────────────────┘     └────────┬────────┘
                                                          │
                                                          ▼
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   Predictions   │◀────│  ML Model       │◀────│ Feature Matrix  │
│  (fraud/normal) │     │ (Random Forest) │     │   (X, y)        │
└─────────────────┘     └─────────────────┘     └─────────────────┘
```

**Workflow:**
1. Generate 10,000 synthetic transactions (5% fraud rate)
2. Load into MySQL database
3. Query and pull data using SQL
4. Clean data and engineer features with Pandas
5. Train Random Forest model on 80% of data
6. Evaluate on 20% unseen test data
7. Output predictions with confidence scores

---

## Project Structure

```
fintech-fraud-detection/
├── data/
│   └── generate_data.py        # Generates synthetic transaction data
├── notebooks/
│   └── exploration.py          # EDA and visualizations
├── src/
│   ├── database.py             # MySQL connection and queries
│   ├── preprocessing.py        # Data cleaning and feature engineering
│   ├── model.py                # ML model training and evaluation
│   └── predict.py              # Full pipeline (entry point)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Technical Highlights

| Area | Details |
|------|---------|
| **Language** | Python 3.12 |
| **Database** | MySQL 8.4 |
| **ML Algorithm** | Random Forest (100 trees, balanced class weights) |
| **Accuracy** | 98% overall, 90% fraud recall |
| **Data** | 10,000 transactions, 5% fraud rate (imbalanced) |
| **Features** | 20 engineered features from 7 raw columns |

**Key techniques used:**
- Class weight balancing for imbalanced data
- Log transformation for skewed amounts
- One-hot encoding for categorical features
- User-level behavioral features (spending ratio)
- Stratified train/test split to preserve fraud ratio

---

## Getting Started

### Prerequisites

- Python 3.10+
- MySQL 8.0+
- pip

### Installation

```bash
# Clone the repo
git clone https://github.com/MinThu63/Fraud-Detection-ML.git
cd Fraud-Detection-ML

# Install dependencies
pip install -r requirements.txt

# Generate synthetic data
python data/generate_data.py

# Update MySQL password in src/database.py (line 19)

# Load data into MySQL
python src/database.py --load

# Run the full pipeline
python src/predict.py
```

---

## Screenshots

### Model Evaluation

How well the model performs on 2,000 unseen transactions. Precision tells us how many fraud flags were correct. Recall tells us how many real frauds were caught. The model catches 90 out of 100 frauds while only raising 29 false alarms.

```
Classification Report:
              precision    recall  f1-score   support
      Normal       0.99      0.98      0.99      1900
       Fraud       0.76      0.90      0.82       100
    accuracy                           0.98      2000

Confusion Matrix:
  True Negatives:  1871 (correctly identified normal)
  False Positives: 29 (normal flagged as fraud)
  False Negatives: 10 (fraud missed!)
  True Positives:  90 (correctly caught fraud)

ROC-AUC Score: 0.9882
```

### Sample Predictions

The model takes a transaction's details and outputs a fraud probability. Transaction #18 has multiple red flags (international + online shopping) so the model flags it at 77.5% confidence. Transaction #1 looks normal despite being international — the low amount keeps it safe.

```
Transaction #18:
  Amount: $208.91 | Hour: 12:00 | Category: online_shopping | International: Yes
  Predicted: 🚨 FRAUD (confidence: 77.5%)

Transaction #1:
  Amount: $32.94 | Hour: 15:00 | Category: online_shopping | International: Yes
  Predicted: ✅ Normal (confidence: 99.4%)
```

### Feature Importance

Shows what the model relies on most when making decisions. Transaction amount is the strongest signal (16%), followed by whether the transaction is international (12.5%) and whether it happens at night (10%). This matches real-world fraud patterns.

```
  amount                    0.1608 ████████
  amount_log                0.1268 ██████
  is_international          0.1257 ██████
  is_night                  0.1017 █████
  hour                      0.0992 ████
  amount_vs_user_avg        0.0943 ████
  cat_electronics           0.0718 ███
```

---

## Roadmap

- [ ] Add model comparison (Logistic Regression vs XGBoost vs Random Forest)
- [ ] Real-time prediction API with Flask
- [ ] Dashboard for fraud monitoring
- [ ] SMOTE oversampling for better fraud recall
- [ ] Deep learning approach (LSTM for sequential transactions)
- [ ] Integration with credit scoring model

---

## License

This project is open source and available under the [MIT License](LICENSE).
