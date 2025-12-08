import pandas as pd
import sqlite3

def export_to_csv():
    db_file = 'churn_data.db'
    output_file = 'final_churn_predictions.csv'
    
    conn = None
    try:
        conn = sqlite3.connect(db_file)
        
        print("Reading model_predictions table...")
        df = pd.read_sql("SELECT * FROM model_predictions", conn)
        
        if df.empty:
            raise ValueError("No data found in 'model_predictions' table. Please run modeling.py first.")
        
        print(f"Exporting {len(df)} records to {output_file}...")
        df.to_csv(output_file, index=False)
        
        print(f"Done. Exported to {output_file}")
        
    except sqlite3.Error as e:
        print(f"Database error: {e}")
        raise
    except Exception as e:
        print(f"Error during CSV export: {e}")
        raise
    finally:
        if conn:
            conn.close()

if __name__ == "__main__":
    export_to_csv()
