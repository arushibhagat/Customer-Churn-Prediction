import pandas as pd
import sqlite3
import os
import sys

def setup_database():
    csv_file = 'WA_Fn-UseC_-Telco-Customer-Churn.csv'
    db_file = 'churn_data.db'
    
    if not os.path.exists(csv_file):
        raise FileNotFoundError(f"Error: File '{csv_file}' not found. Please place the dataset in the directory.")
    
    conn = None
    try:
        print(f"Loading dataset: {csv_file}")
        df = pd.read_csv(csv_file)
        
        if df.empty:
            raise ValueError("The CSV file is empty.")
        
        print(f"Loaded {len(df)} records from CSV.")
            
        conn = sqlite3.connect(db_file)
        df.to_sql('customers', conn, if_exists='replace', index=False)
        print(f"Loaded data into SQLite database: {db_file}")
        
        # Verify
        cursor = conn.cursor()
        cursor.execute("SELECT count(*) FROM customers")
        count = cursor.fetchone()[0]
        print(f"Total records in database: {count}")
        
        if count != len(df):
            raise ValueError(f"Data mismatch: {count} records in DB vs {len(df)} in CSV")
            
    except pd.errors.EmptyDataError:
        print(f"Error: The CSV file '{csv_file}' is empty or corrupted.")
        raise
    except sqlite3.Error as e:
        print(f"Database error: {e}")
        raise
    except Exception as e:
        print(f"Error during database setup: {e}")
        raise
    finally:
        if conn:
            conn.close()

if __name__ == "__main__":
    setup_database()
