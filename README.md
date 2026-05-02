# 🏦 FinTech Fraud Detection — AI Portfolio Project

A beginner-friendly machine learning project that detects fraudulent financial transactions using Python, SQL, Pandas, and scikit-learn.

## What This Project Does

Uses **data + algorithms** to help financial companies detect fraud automatically — instead of writing manual rules, we let the model **learn patterns** from transaction data.

## Tech Stack

| Tool | Purpose |
|------|---------|
| **Python** | Main language for data processing and ML |
| **SQL (SQLite)** | Query and filter transaction data |
| **Pandas** | Clean, analyze, and transform data |
| **scikit-learn** | Build fraud detection ML model |
| **matplotlib / seaborn** | Visualize patterns and results |

## Project Structure

```
fintech-fraud-detection/
├── data/
│   └── generate_data.py        # Generate synthetic transaction data
├── notebooks/
│   └── exploration.py          # Data exploration and visualization
├── src/
│   ├── database.py             # SQL operations (load, query)
│   ├── preprocessing.py        # Pandas data cleaning & feature engineering
│   ├── model.py                # ML model training & evaluation
│   └── predict.py              # Run predictions on new transactions
├── requirements.txt
└── README.md
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate synthetic transaction data
python data/generate_data.py

# 3. Run the full pipeline
python src/predict.py
```

## Workflow

1. **SQL** → Load and query transaction data from SQLite database
2. **Pandas** → Clean missing values, engineer features (hour of day, amount bins, etc.)
3. **Machine Learning** → Train a Random Forest classifier to detect fraud
4. **Output** → Predict "fraud" or "not fraud" for each transaction

## Sample Results

The model analyzes patterns like:
- Unusual transaction amounts
- Transactions at odd hours
- High-frequency spending
- Mismatched merchant categories

And outputs a fraud probability score for each transaction.

## Skills Demonstrated

- Data cleaning and preprocessing
- SQL database operations
- Exploratory data analysis
- Feature engineering
- Machine learning model training and evaluation
- End-to-end ML pipeline
