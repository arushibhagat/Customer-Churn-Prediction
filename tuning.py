import pandas as pd
import sqlite3
import os
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, recall_score, accuracy_score, roc_auc_score

def run_tuning():
    db_file = 'churn_data.db'
    models_dir = 'models'
    
    # Create models directory if it doesn't exist
    os.makedirs(models_dir, exist_ok=True)
    
    conn = None
    try:
        conn = sqlite3.connect(db_file)
        
        print("Loading data from database...")
        df = pd.read_sql("SELECT * FROM customers_processed", conn)
        
        if df.empty:
            raise ValueError("No data found in 'customers_processed' table. Please run feature_engineering.py first.")
    
        # Separate features and target
        X = df.drop(['customerID', 'Churn'], axis=1)
        y = df['Churn'].map({'Yes': 1, 'No': 0})
        
        if 'Churn' not in df.columns:
            raise ValueError("'Churn' column not found in the dataset.")
        
        # Identify categorical and numerical columns
        categorical_cols = X.select_dtypes(include=['object']).columns
        numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns
        
        print(f"Found {len(categorical_cols)} categorical and {len(numerical_cols)} numerical features.")
        
        # Preprocessing
        # Use sparse_output for sklearn >= 1.2, sparse for older versions
        try:
            ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        except TypeError:
            ohe = OneHotEncoder(handle_unknown='ignore', sparse=False)
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), numerical_cols),
                ('cat', ohe, categorical_cols)
            ])
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        print(f"Training set: {len(X_train)} samples, Test set: {len(X_test)} samples")
    
        # Pipeline
        rf_pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', RandomForestClassifier(random_state=42))
        ])
        
        # Parameter Grid
        param_grid = {
            'classifier__n_estimators': [100, 200],
            'classifier__max_depth': [None, 10, 20],
            'classifier__min_samples_split': [2, 5, 10],
            'classifier__class_weight': ['balanced', 'balanced_subsample']
        }
        
        # ========== OPTIMIZATION 1: ROC AUC ==========
        print("\n" + "="*70)
        print("OPTIMIZATION 1: Tuning for ROC AUC (Best for risk ranking)")
        print("="*70)
        grid_search_roc = GridSearchCV(rf_pipeline, param_grid, cv=3, scoring='roc_auc', n_jobs=-1, verbose=2)
        grid_search_roc.fit(X_train, y_train)
        
        print("\nBest Parameters (ROC AUC optimization):")
        print(grid_search_roc.best_params_)
        print(f"Best ROC AUC Score (CV): {grid_search_roc.best_score_:.4f}")
        
        # Evaluate ROC AUC-optimized model on test set
        model_roc = grid_search_roc.best_estimator_
        y_pred_roc = model_roc.predict(X_test)
        y_prob_roc = model_roc.predict_proba(X_test)[:, 1]
        
        from sklearn.metrics import precision_score, f1_score
        roc_metrics = {
            'accuracy': accuracy_score(y_test, y_pred_roc),
            'precision': precision_score(y_test, y_pred_roc),
            'recall': recall_score(y_test, y_pred_roc),
            'f1': f1_score(y_test, y_pred_roc),
            'roc_auc': roc_auc_score(y_test, y_prob_roc)
        }
        
        # ========== OPTIMIZATION 2: Recall ==========
        print("\n" + "="*70)
        print("OPTIMIZATION 2: Tuning for Recall (Best for catching churners)")
        print("="*70)
        grid_search_recall = GridSearchCV(rf_pipeline, param_grid, cv=3, scoring='recall', n_jobs=-1, verbose=2)
        grid_search_recall.fit(X_train, y_train)
        
        print("\nBest Parameters (Recall optimization):")
        print(grid_search_recall.best_params_)
        print(f"Best Recall Score (CV): {grid_search_recall.best_score_:.4f}")
        
        # Evaluate Recall-optimized model on test set
        model_recall = grid_search_recall.best_estimator_
        y_pred_recall = model_recall.predict(X_test)
        y_prob_recall = model_recall.predict_proba(X_test)[:, 1]
        
        recall_metrics = {
            'accuracy': accuracy_score(y_test, y_pred_recall),
            'precision': precision_score(y_test, y_pred_recall),
            'recall': recall_score(y_test, y_pred_recall),
            'f1': f1_score(y_test, y_pred_recall),
            'roc_auc': roc_auc_score(y_test, y_prob_recall)
        }
        
        # ========== COMPARISON TABLE ==========
        print("\n" + "="*70)
        print("MODEL COMPARISON (Test Set Performance)")
        print("="*70)
        print(f"{'Metric':<15} {'ROC AUC Optimized':<20} {'Recall Optimized':<20}")
        print("-" * 70)
        print(f"{'Accuracy':<15} {roc_metrics['accuracy']:<20.4f} {recall_metrics['accuracy']:<20.4f}")
        print(f"{'Precision':<15} {roc_metrics['precision']:<20.4f} {recall_metrics['precision']:<20.4f}")
        print(f"{'Recall':<15} {roc_metrics['recall']:<20.4f} {recall_metrics['recall']:<20.4f}")
        print(f"{'F1-Score':<15} {roc_metrics['f1']:<20.4f} {recall_metrics['f1']:<20.4f}")
        print(f"{'ROC AUC':<15} {roc_metrics['roc_auc']:<20.4f} {recall_metrics['roc_auc']:<20.4f}")
        print("=" * 70)
        
        # Save both models
        roc_model_path = os.path.join(models_dir, 'tuned_random_forest_roc_auc.pkl')
        recall_model_path = os.path.join(models_dir, 'tuned_random_forest_recall.pkl')
        
        joblib.dump(model_roc, roc_model_path)
        joblib.dump(model_recall, recall_model_path)
        
        print(f"\n✓ ROC AUC-optimized model saved to: {roc_model_path}")
        print(f"✓ Recall-optimized model saved to: {recall_model_path}")
        
        # Recommendations
        print("\n" + "="*70)
        print("RECOMMENDATIONS")
        print("="*70)
        print("Use ROC AUC-optimized model if:")
        print("  - You need accurate risk scores/probabilities")
        print("  - You're creating risk segments (Low/Medium/High)")
        print("  - You want to prioritize customers by churn likelihood")
        print("\nUse Recall-optimized model if:")
        print("  - You want to catch as many churners as possible")
        print("  - False positives (targeting non-churners) are acceptable")
        print("  - Your retention budget allows broad targeting")
        print("=" * 70)
        
    except sqlite3.Error as e:
        print(f"Database error: {e}")
        raise
    except Exception as e:
        print(f"Error during hyperparameter tuning: {e}")
        raise
    finally:
        if conn:
            conn.close()

if __name__ == "__main__":
    run_tuning()
