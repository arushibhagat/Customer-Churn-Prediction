"""
Configuration file for the Customer Churn Prediction pipeline.
Centralize all configuration parameters here for easy modification.
"""
import os

# Database Configuration
DB_FILE = 'churn_data.db'
CSV_FILE = 'WA_Fn-UseC_-Telco-Customer-Churn.csv'

# Directory Configuration
MODELS_DIR = 'models'
LOGS_DIR = 'logs'
OUTPUT_DIR = 'output'

# Create directories if they don't exist
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Model Configuration
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# Feature Engineering Configuration
HIGH_SPENDER_PERCENTILE = 0.75
RISK_SEGMENT_BINS = [0, 0.3, 0.7, 1.0]
RISK_SEGMENT_LABELS = ['Low', 'Medium', 'High']

# Model Hyperparameters
LOGISTIC_REGRESSION_PARAMS = {
    'max_iter': 1000,
    'class_weight': 'balanced',
    'random_state': RANDOM_STATE
}

RANDOM_FOREST_PARAMS = {
    'n_estimators': 100,
    'max_depth': 10,
    'min_samples_split': 10,
    'class_weight': 'balanced',
    'random_state': RANDOM_STATE
}

# Evaluation Metrics
PRIMARY_METRIC = 'roc_auc'  # Metric used for model selection
METRICS_TO_TRACK = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']

# Logging Configuration
LOG_LEVEL = 'INFO'
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
LOG_FILE = os.path.join(LOGS_DIR, 'pipeline.log')

# Export Configuration
EXPORT_CSV = True
EXPORT_EXCEL = True
CSV_OUTPUT_FILE = 'final_churn_predictions.csv'
EXCEL_OUTPUT_FILE = 'final_churn_predictions.xlsx'

