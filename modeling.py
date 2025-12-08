import pandas as pd
import numpy as np
import sqlite3
import os
import joblib
import logging
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# Import shared utilities
from preprocessing import (
    get_preprocessor,
    identify_feature_types,
    calculate_high_spender_threshold
)
from evaluation import evaluate_model
from config import (
    DB_FILE,
    MODELS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    CV_FOLDS,
    HIGH_SPENDER_PERCENTILE,
    LOGISTIC_REGRESSION_PARAMS,
    RANDOM_FOREST_PARAMS
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def run_modeling():
    # Create models directory if it doesn't exist
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    conn = None
    try:
        conn = sqlite3.connect(DB_FILE)
        
        logger.info("Loading data from database...")
        df = pd.read_sql("SELECT * FROM customers_processed", conn)
        
        if df.empty:
            raise ValueError("No data found in 'customers_processed' table. Please run feature_engineering.py first.")
    
        if 'Churn' not in df.columns:
            raise ValueError("'Churn' column not found in the dataset.")

        # Separate features and target
        X = df.drop(['customerID', 'Churn'], axis=1)
        y = df['Churn'].map({'Yes': 1, 'No': 0})
        
        # Split data first
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )
        
        # Calculate High_Spender threshold using training data only (prevent data leakage)
        high_spender_threshold = calculate_high_spender_threshold(
            X_train['MonthlyCharges'], percentile=HIGH_SPENDER_PERCENTILE
        )
        
        # Apply threshold to both train and test sets
        X_train['High_Spender'] = (X_train['MonthlyCharges'] > high_spender_threshold).astype(int)
        X_test['High_Spender'] = (X_test['MonthlyCharges'] > high_spender_threshold).astype(int)
        
        # Also update full dataset for final predictions
        X['High_Spender'] = (X['MonthlyCharges'] > high_spender_threshold).astype(int)
        logger.info(f"Training set: {len(X_train)} samples, Test set: {len(X_test)} samples")
        
        # Identify categorical and numerical columns (after adding High_Spender)
        categorical_cols, numerical_cols = identify_feature_types(X_train)
        logger.info(f"Found {len(categorical_cols)} categorical and {len(numerical_cols)} numerical features.")
        
        # Create preprocessor using training data only
        preprocessor = get_preprocessor(X_train, categorical_cols, numerical_cols)
    
        # --- Logistic Regression ---
        logger.info("\n" + "="*60)
        logger.info("Training Logistic Regression...")
        logger.info("="*60)
        lr_pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', LogisticRegression(**LOGISTIC_REGRESSION_PARAMS))
        ])
        lr_pipeline.fit(X_train, y_train)
        
        # Cross-validation
        stratified_cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        cv_scores = cross_val_score(lr_pipeline, X_train, y_train, cv=stratified_cv, scoring='roc_auc')
        logger.info(f"Logistic Regression CV ROC AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
        
        y_pred_lr = lr_pipeline.predict(X_test)
        y_prob_lr = lr_pipeline.predict_proba(X_test)[:, 1]
        
        # Comprehensive evaluation
        lr_metrics = evaluate_model(y_test, y_pred_lr, y_prob_lr, "Logistic Regression")
        
        # Save Logistic Regression model
        lr_model_path = os.path.join(MODELS_DIR, 'logistic_regression_model.pkl')
        joblib.dump(lr_pipeline, lr_model_path)
        logger.info(f"Logistic Regression model saved to {lr_model_path}")
        
        # --- Random Forest ---
        logger.info("\n" + "="*60)
        logger.info("Training Random Forest...")
        logger.info("="*60)
        rf_pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', RandomForestClassifier(**RANDOM_FOREST_PARAMS))
        ])
        rf_pipeline.fit(X_train, y_train)
        
        # Cross-validation
        cv_scores = cross_val_score(rf_pipeline, X_train, y_train, cv=stratified_cv, scoring='roc_auc')
        logger.info(f"Random Forest CV ROC AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
        
        y_pred_rf = rf_pipeline.predict(X_test)
        y_prob_rf = rf_pipeline.predict_proba(X_test)[:, 1]
        
        # Comprehensive evaluation
        rf_metrics = evaluate_model(y_test, y_pred_rf, y_prob_rf, "Random Forest")
        
        # Feature importance for Random Forest
        rf_classifier = rf_pipeline.named_steps['classifier']
        try:
            # Get feature names from the preprocessor (already fitted)
            feature_names_transformed = preprocessor.get_feature_names_out()
            importances = rf_classifier.feature_importances_
            feature_importance_df = pd.DataFrame({
                'feature': feature_names_transformed,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            logger.info("\nTop 10 Most Important Features (Random Forest):")
            logger.info("\n" + feature_importance_df.head(10).to_string(index=False))
        except Exception as e:
            logger.warning(f"Could not extract feature importance: {e}")
        
        # Save Random Forest model
        rf_model_path = os.path.join(MODELS_DIR, 'random_forest_model.pkl')
        joblib.dump(rf_pipeline, rf_model_path)
        logger.info(f"\nRandom Forest model saved to {rf_model_path}")
        
        # Determine best model based on ROC AUC
        best_model = None
        best_model_name = None
        best_roc_auc = None
        if rf_metrics['roc_auc'] >= lr_metrics['roc_auc']:
            best_model = rf_pipeline
            best_model_name = 'Random Forest'
            best_roc_auc = rf_metrics['roc_auc']
        else:
            best_model = lr_pipeline
            best_model_name = 'Logistic Regression'
            best_roc_auc = lr_metrics['roc_auc']
        
        logger.info(f"\nBest Model: {best_model_name} (ROC AUC: {best_roc_auc:.4f})")
        
        # Save best model
        best_model_path = os.path.join(MODELS_DIR, 'best_model.pkl')
        joblib.dump(best_model, best_model_path)
        logger.info(f"Best model saved to {best_model_path}")
    
        # --- Save Predictions for Tableau ---
        # Use the best model to generate predictions for the FULL dataset
        # and save it back to the DB for visualization.
        
        logger.info("\n" + "="*60)
        logger.info(f"Generating predictions for full dataset using {best_model_name}...")
        logger.info("="*60)
        full_probs = best_model.predict_proba(X)[:, 1]
        full_preds = best_model.predict(X)
        
        df_results = df.copy()
        df_results['Predicted_Churn'] = full_preds
        df_results['Predicted_Churn_Label'] = df_results['Predicted_Churn'].map({1: 'Yes', 0: 'No'})
        df_results['Churn_Probability'] = full_probs
        df_results['Risk_Segment'] = pd.cut(full_probs, bins=[0, 0.3, 0.7, 1.0], labels=['Low', 'Medium', 'High'])
        df_results['Model_Used'] = best_model_name
        df_results['High_Spender'] = X['High_Spender']
        df_results['High_Spender_Threshold'] = high_spender_threshold
        
        # Save to new table
        df_results.to_sql('model_predictions', conn, if_exists='replace', index=False)
        logger.info(f"Predictions saved to table 'model_predictions' using {best_model_name}.")
        logger.info(f"Total predictions: {len(df_results)}")
        logger.info(f"Predicted churn rate: {full_preds.mean():.2%}")
        
        # Persist enriched features for downstream consumers (includes training-derived High_Spender)
        df_enriched = df.copy()
        df_enriched['High_Spender'] = X['High_Spender']
        df_enriched.to_sql('customers_processed_enriched', conn, if_exists='replace', index=False)
        logger.info("Enriched features (including High_Spender) saved to table 'customers_processed_enriched'.")
        
    except sqlite3.Error as e:
        logger.error(f"Database error: {e}")
        raise
    except Exception as e:
        logger.error(f"Error during modeling: {e}")
        raise
    finally:
        if conn:
            conn.close()

if __name__ == "__main__":
    run_modeling()
