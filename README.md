# Customer Churn Prediction

A complete end-to-end machine learning pipeline for predicting customer churn using the Telco Customer Churn dataset.

## Project Structure

```
Customer-Churn-Prediction/
├── config.py                  # Configuration parameters
├── data_setup.py              # Load CSV data into SQLite database
├── feature_engineering.py     # Create engineered features
├── preprocessing.py           # Data preprocessing utilities
├── modeling.py                # Train and evaluate models
├── evaluation.py              # Model evaluation utilities
├── tuning.py                  # Hyperparameter tuning (optional)
├── export_csv.py              # Export predictions to CSV
├── export_excel.py            # Export predictions to Excel
├── run_pipeline.py            # Main pipeline orchestrator
├── requirements.txt           # Python dependencies
├── .gitignore                 # Git ignore rules
├── churn_data.db              # SQLite database (created after running)
├── models/                    # Saved models (created after running)
│   ├── logistic_regression_model.pkl
│   ├── random_forest_model.pkl
│   ├── best_model.pkl
│   └── tuned_random_forest_model.pkl (if tuning is run)
├── logs/                      # Log files (created after running)
├── output/                    # Additional output files (created after running)
└── final_churn_predictions.csv/xlsx  # Final predictions
```

## Installation

1. Install Python dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure you have the dataset file:
   - `WA_Fn-UseC_-Telco-Customer-Churn.csv` in the project directory

## Usage

### Quick Start (Recommended)

Run the complete pipeline with a single command:

```bash
python run_pipeline.py
```

### Advanced Usage

```bash
# Skip data setup (if database already exists)
python run_pipeline.py --skip-setup

# Include hyperparameter tuning
python run_pipeline.py --tune

# Skip Excel export
python run_pipeline.py --no-excel

# Combine options
python run_pipeline.py --skip-setup --tune
```

### Running Individual Steps

You can also run individual scripts:

```bash
# Step 1: Load data
python data_setup.py

# Step 2: Feature engineering
python feature_engineering.py

# Step 3: Train models
python modeling.py

# Step 4: (Optional) Hyperparameter tuning
python tuning.py

# Step 5: Export results
python export_csv.py
python export_excel.py
```

## Pipeline Steps

1. **Data Setup** (`data_setup.py`)
   - Loads CSV data into SQLite database
   - Validates data integrity

2. **Feature Engineering** (`feature_engineering.py`)
   - Creates derived features:
     - `Tenure_Year`: Tenure converted to years
     - `Service_Count`: Count of active services
     - `Contract_Risk`: Binary indicator for month-to-month contracts
     - `High_Spender`: Indicator based on 75th percentile of monthly charges
     - `Has_Auto_Payment`: Binary indicator for automatic payment methods
   - Handles missing values in TotalCharges

3. **Model Training** (`modeling.py`)
   - Trains Logistic Regression and Random Forest models
   - Evaluates models using accuracy, ROC AUC, and classification reports
   - Selects best model based on ROC AUC
   - Generates predictions for all customers
   - Saves models to `models/` directory
   - Creates risk segments (Low/Medium/High)

4. **Hyperparameter Tuning** (`tuning.py`) - Optional
   - Performs GridSearchCV on Random Forest
   - Optimizes for recall score
   - Saves tuned model

5. **Export** (`export_csv.py`, `export_excel.py`)
   - Exports predictions to CSV and Excel formats
   - Ready for Tableau or other BI tools

## Model Performance

Based on the Telco Customer Churn dataset:

### Logistic Regression
- **ROC AUC**: 0.8418
- **Accuracy**: 73.88%
- **Precision**: 50.52%
- **Recall**: 78.61%
- **F1-Score**: 61.51%

### Random Forest
- **ROC AUC**: 0.8407
- **Accuracy**: 76.72%
- **Precision**: 54.51%
- **Recall**: 74.33%
- **F1-Score**: 62.90%

### Tuned Random Forest - ROC AUC Optimized
- **Best Parameters**: `n_estimators=200, max_depth=10, min_samples_split=10, class_weight=balanced`
- **ROC AUC**: 0.8400
- **Accuracy**: 76.44%
- **Precision**: 54.23%
- **Recall**: 71.93%
- **F1-Score**: 61.84%

### Tuned Random Forest - Recall Optimized
- **Best Parameters**: `n_estimators=200, max_depth=10, min_samples_split=10, class_weight=balanced`
- **ROC AUC**: 0.8407
- **Accuracy**: 76.37%
- **Precision**: 54.08%
- **Recall**: 72.73%
- **F1-Score**: 62.03%

> [!NOTE]
> **Hyperparameter Tuning Results**: GridSearchCV did not improve Random Forest performance over the default parameters. The tuned models show similar or slightly lower metrics compared to the default Random Forest. This demonstrates that the default hyperparameters in `config.py` were already well-chosen for this dataset.

### Best Model
**Logistic Regression** was selected as the best model based on ROC AUC score (0.8418) and highest recall (78.61%).

### Model Selection Guide
- **Recommended**: Use **Logistic Regression** for production
  - Highest ROC AUC (0.8418)
  - Best recall (78.61%) - catches most churners
  - Simpler, faster, more interpretable
- **Alternative**: Use default Random Forest if you need feature importance analysis

## Model Outputs

The pipeline generates:
- **Trained Models**: Saved in `models/` directory as pickle files
- **Predictions**: Saved in `model_predictions` table in database and exported to CSV/Excel
- **Metrics**: Printed to console (accuracy, ROC AUC, classification reports)

## Key Features

✅ **Robust Error Handling**: All scripts include comprehensive error handling  
✅ **Model Persistence**: Models are saved and can be reloaded for predictions  
✅ **Feature Importance**: Random Forest feature importance analysis  
✅ **Best Model Selection**: Automatically selects and saves the best performing model  
✅ **Risk Segmentation**: Categorizes customers into Low/Medium/High risk segments  
✅ **Database Integration**: Uses SQLite for data storage and retrieval  
✅ **Production Ready**: Includes validation, logging, and proper resource management  



## Notes

- The pipeline uses stratified train-test split to maintain class distribution
- Models use `class_weight='balanced'` to handle class imbalance
- All models are saved with their preprocessing pipelines for easy deployment
- The best model is automatically selected based on ROC AUC score

## Troubleshooting

**Issue**: `openpyxl not installed`  
**Solution**: Install with `pip install openpyxl` or use `--no-excel` flag

**Issue**: `No data found in database`  
**Solution**: Run `data_setup.py` first or use `run_pipeline.py` without `--skip-setup`

**Issue**: `File not found: WA_Fn-UseC_-Telco-Customer-Churn.csv`  
**Solution**: Ensure the dataset file is in the project root directory

