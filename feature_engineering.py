import sqlite3
import pandas as pd

def run_feature_engineering():
    db_file = 'churn_data.db'
    conn = None
    try:
        conn = sqlite3.connect(db_file)
        
        # SQL Query for Feature Engineering
        # We will create a view or just a new table with the engineered features
        query = """
    SELECT 
        customerID,
        gender,
        SeniorCitizen,
        Partner,
        Dependents,
        tenure,
        PhoneService,
        MultipleLines,
        InternetService,
        OnlineSecurity,
        OnlineBackup,
        DeviceProtection,
        TechSupport,
        StreamingTV,
        StreamingMovies,
        Contract,
        PaperlessBilling,
        PaymentMethod,
        MonthlyCharges,
        TotalCharges,
        Churn,
        
        -- Feature: Tenure in Years
        CAST(tenure / 12.0 AS FLOAT) as Tenure_Year,
        
        -- Feature: Service Count (Sum of distinct services)
        -- PhoneService OR MultipleLines counts as 1 (MultipleLines requires PhoneService)
        (CASE WHEN PhoneService = 'Yes' OR MultipleLines = 'Yes' THEN 1 ELSE 0 END +
         CASE WHEN InternetService != 'No' THEN 1 ELSE 0 END +
         CASE WHEN OnlineSecurity = 'Yes' THEN 1 ELSE 0 END +
         CASE WHEN OnlineBackup = 'Yes' THEN 1 ELSE 0 END +
         CASE WHEN DeviceProtection = 'Yes' THEN 1 ELSE 0 END +
         CASE WHEN TechSupport = 'Yes' THEN 1 ELSE 0 END +
         CASE WHEN StreamingTV = 'Yes' THEN 1 ELSE 0 END +
         CASE WHEN StreamingMovies = 'Yes' THEN 1 ELSE 0 END) as Service_Count,
         
        -- Feature: Contract Risk (High for Month-to-month)
        CASE WHEN Contract = 'Month-to-month' THEN 1 ELSE 0 END as Contract_Risk,
        
        -- Feature: High Spender will be calculated in modeling step using training data only
        -- to prevent data leakage. This is a placeholder.
        0 as High_Spender,
        
        -- Feature: Auto Payment
        CASE WHEN PaymentMethod LIKE '%automatic%' THEN 1 ELSE 0 END as Has_Auto_Payment
        
    FROM customers
    """
        
        print("Executing SQL Feature Engineering...")
        df_processed = pd.read_sql(query, conn)
        
        # Handle missing TotalCharges: Coerce to numeric (handles empty strings as NaN) and fill with 0
        df_processed['TotalCharges'] = pd.to_numeric(df_processed['TotalCharges'], errors='coerce').fillna(0)
        
        # Note: High_Spender will be calculated in modeling.py using training data only
        # to prevent data leakage. It remains as 0 (placeholder) here.
        
        # Save to new table
        df_processed.to_sql('customers_processed', conn, if_exists='replace', index=False)
        print("Feature Engineering completed. Saved to table 'customers_processed'.")
        
        # Verify
        print(df_processed[['customerID', 'Tenure_Year', 'Service_Count', 'Contract_Risk', 'High_Spender']].head())
        
    except Exception as e:
        print(f"Error during feature engineering: {e}")
        raise
    finally:
        if conn:
            conn.close()

if __name__ == "__main__":
    run_feature_engineering()
