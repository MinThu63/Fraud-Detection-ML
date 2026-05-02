"""
MySQL Connection & Queries (Python side).

This file CONNECTS to the database you already set up with sql/schema.sql.
It runs queries and returns results as Pandas DataFrames.

Setup:
    1. Run: mysql -u root -p < sql/schema.sql
    2. Update DB_CONFIG below with your password
    3. Then use these functions in the pipeline
"""

import mysql.connector
import pandas as pd
import os

# ============================================
# UPDATE with your MySQL credentials
# ============================================
DB_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": "your_password",  # ← change this to your MySQL password
    "database": "fintech_fraud"
}


def get_connection():
    """Get MySQL database connection."""
    return mysql.connector.connect(**DB_CONFIG)


def setup_database():
    """Create database and table if they don't exist (no need to run schema.sql manually)."""
    conn = mysql.connector.connect(
        host=DB_CONFIG["host"],
        user=DB_CONFIG["user"],
        password=DB_CONFIG["password"]
    )
    cursor = conn.cursor()

    cursor.execute("CREATE DATABASE IF NOT EXISTS fintech_fraud")
    cursor.execute("USE fintech_fraud")

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            transaction_id   INT PRIMARY KEY AUTO_INCREMENT,
            user_id          INT NOT NULL,
            amount           DECIMAL(12, 2),
            hour             TINYINT NOT NULL,
            day_of_week      TINYINT NOT NULL,
            merchant_category VARCHAR(50),
            is_international TINYINT NOT NULL DEFAULT 0,
            is_fraud         TINYINT NOT NULL DEFAULT 0,
            timestamp        DATETIME NOT NULL,
            INDEX idx_user_id (user_id),
            INDEX idx_is_fraud (is_fraud),
            INDEX idx_amount (amount)
        )
    """)

    conn.commit()
    cursor.close()
    conn.close()
    print("✓ Database and table ready")


def load_csv_to_mysql(csv_path: str) -> None:
    """
    Load CSV data into MySQL using Python.
    Use this instead of LOAD DATA LOCAL INFILE (which MySQL often blocks).
    """
    df = pd.read_csv(csv_path)

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("TRUNCATE TABLE transactions")

    insert_query = """
        INSERT INTO transactions 
        (transaction_id, user_id, amount, hour, day_of_week, 
         merchant_category, is_international, is_fraud, timestamp)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
    """

    rows = []
    for _, row in df.iterrows():
        rows.append((
            int(row["transaction_id"]),
            int(row["user_id"]),
            float(row["amount"]) if pd.notna(row["amount"]) else None,
            int(row["hour"]),
            int(row["day_of_week"]),
            row["merchant_category"] if pd.notna(row["merchant_category"]) else None,
            int(row["is_international"]),
            int(row["is_fraud"]),
            row["timestamp"]
        ))

    cursor.executemany(insert_query, rows)
    conn.commit()
    cursor.close()
    conn.close()

    print(f"✓ Loaded {len(df)} records into MySQL")


def query_high_value_transactions(threshold: float = 5000.0) -> pd.DataFrame:
    """Show all transactions above a threshold."""
    conn = get_connection()
    query = """
        SELECT transaction_id, amount, merchant_category, timestamp, is_fraud
        FROM transactions
        WHERE amount > %s
        ORDER BY amount DESC
    """
    df = pd.read_sql_query(query, conn, params=(threshold,))
    conn.close()
    return df


def query_user_spending_history(user_id: int) -> pd.DataFrame:
    """Get full spending history for a user."""
    conn = get_connection()
    query = """
        SELECT transaction_id, amount, merchant_category, timestamp, is_fraud
        FROM transactions
        WHERE user_id = %s
        ORDER BY timestamp
    """
    df = pd.read_sql_query(query, conn, params=(user_id,))
    conn.close()
    return df


def query_fraud_summary() -> pd.DataFrame:
    """Fraud rate by merchant category."""
    conn = get_connection()
    query = """
        SELECT 
            merchant_category,
            COUNT(*) AS total_transactions,
            SUM(is_fraud) AS fraud_count,
            ROUND(AVG(is_fraud) * 100, 2) AS fraud_rate_pct,
            ROUND(AVG(amount), 2) AS avg_amount
        FROM transactions
        WHERE merchant_category IS NOT NULL
        GROUP BY merchant_category
        ORDER BY fraud_rate_pct DESC
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df


def query_all_transactions() -> pd.DataFrame:
    """Pull all transactions for ML pipeline."""
    conn = get_connection()
    query = "SELECT * FROM transactions"
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df


if __name__ == "__main__":
    csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "transactions.csv")

    if "--load" in os.sys.argv:
        # Setup database + load CSV into MySQL
        if not os.path.exists(csv_path):
            print("Error: Run 'python data/generate_data.py' first.")
        else:
            setup_database()
            load_csv_to_mysql(csv_path)
    else:
        print("--- High Value Transactions (>$5000) ---")
        print(query_high_value_transactions().head(10).to_string(index=False))

        print("\n--- Fraud Summary by Category ---")
        print(query_fraud_summary().to_string(index=False))

        print("\n--- User 1234 Spending History ---")
        print(query_user_spending_history(1234).head(10).to_string(index=False))
