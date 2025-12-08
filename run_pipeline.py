"""
Main pipeline orchestrator for Customer Churn Prediction project.

This script runs the complete pipeline:
1. Data setup (load CSV into database)
2. Feature engineering
3. Model training
4. (Optional) Hyperparameter tuning
5. Export results to CSV/Excel
"""

import sys
import argparse
from data_setup import setup_database
from feature_engineering import run_feature_engineering
from modeling import run_modeling
from export_csv import export_to_csv
from export_excel import export_to_excel


def run_full_pipeline(skip_setup=False, run_tuning=False, export_excel=True):
    """
    Run the complete churn prediction pipeline.
    
    Args:
        skip_setup: If True, skip data setup step (assumes database already exists)
        run_tuning: If True, run hyperparameter tuning after modeling
        export_excel: If True, export to Excel in addition to CSV
    """
    print("="*70)
    print("CUSTOMER CHURN PREDICTION PIPELINE")
    print("="*70)
    
    try:
        # Step 1: Data Setup
        if not skip_setup:
            print("\n[STEP 1/5] Setting up database...")
            print("-"*70)
            setup_database()
            print("✓ Data setup completed successfully")
        else:
            print("\n[STEP 1/5] Skipping data setup (using existing database)")
        
        # Step 2: Feature Engineering
        print("\n[STEP 2/5] Running feature engineering...")
        print("-"*70)
        run_feature_engineering()
        print("✓ Feature engineering completed successfully")
        
        # Step 3: Model Training
        print("\n[STEP 3/5] Training models...")
        print("-"*70)
        run_modeling()
        print("✓ Model training completed successfully")
        
        # Step 4: (Optional) Hyperparameter Tuning
        if run_tuning:
            print("\n[STEP 4/5] Running hyperparameter tuning...")
            print("-"*70)
            from tuning import run_tuning
            run_tuning()
            print("✓ Hyperparameter tuning completed successfully")
        else:
            print("\n[STEP 4/5] Skipping hyperparameter tuning (use --tune to enable)")
        
        # Step 5: Export Results
        print("\n[STEP 5/5] Exporting results...")
        print("-"*70)
        export_to_csv()
        print("✓ CSV export completed successfully")
        
        if export_excel:
            try:
                export_to_excel()
                print("✓ Excel export completed successfully")
            except ImportError:
                print("⚠ Excel export skipped (openpyxl not installed)")
        
        print("\n" + "="*70)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*70)
        print("\nOutput files:")
        print("  - Database: churn_data.db")
        print("  - Models: models/ directory")
        print("  - Predictions CSV: final_churn_predictions.csv")
        if export_excel:
            print("  - Predictions Excel: final_churn_predictions.xlsx")
        print("\nNext steps:")
        print("  - Review model performance metrics above")
        print("  - Load final_churn_predictions.csv into Tableau or your BI tool")
        print("  - Use models in models/ directory for new predictions")
        
    except KeyboardInterrupt:
        print("\n\nPipeline interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nERROR: Pipeline failed with error: {e}")
        print("Please check the error messages above and fix any issues.")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description='Run the complete Customer Churn Prediction pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full pipeline
  python run_pipeline.py
  
  # Skip data setup (if database already exists)
  python run_pipeline.py --skip-setup
  
  # Include hyperparameter tuning
  python run_pipeline.py --tune
  
  # Skip Excel export
  python run_pipeline.py --no-excel
        """
    )
    
    parser.add_argument(
        '--skip-setup',
        action='store_true',
        help='Skip data setup step (assumes database already exists)'
    )
    
    parser.add_argument(
        '--tune',
        action='store_true',
        help='Run hyperparameter tuning after model training'
    )
    
    parser.add_argument(
        '--no-excel',
        action='store_true',
        help='Skip Excel export (only export CSV)'
    )
    
    args = parser.parse_args()
    
    run_full_pipeline(
        skip_setup=args.skip_setup,
        run_tuning=args.tune,
        export_excel=not args.no_excel
    )


if __name__ == "__main__":
    main()

