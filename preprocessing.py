"""
Shared preprocessing utilities for the churn prediction pipeline.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
import logging

logger = logging.getLogger(__name__)


def get_preprocessor(X_train, categorical_cols=None, numerical_cols=None):
    """
    Create a preprocessor pipeline for feature transformation.
    
    Args:
        X_train: Training data to fit the preprocessor
        categorical_cols: List of categorical column names (auto-detected if None)
        numerical_cols: List of numerical column names (auto-detected if None)
    
    Returns:
        Fitted ColumnTransformer preprocessor
    """
    if categorical_cols is None:
        categorical_cols = X_train.select_dtypes(include=['object']).columns.tolist()
    if numerical_cols is None:
        numerical_cols = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    logger.info(f"Preprocessing: {len(categorical_cols)} categorical, {len(numerical_cols)} numerical features")
    
    # Handle sklearn version differences
    try:
        ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False, drop='if_binary')
    except TypeError:
        try:
            ohe = OneHotEncoder(handle_unknown='ignore', sparse=False, drop='if_binary')
        except TypeError:
            ohe = OneHotEncoder(handle_unknown='ignore', sparse=False)
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', ohe, categorical_cols)
        ],
        remainder='drop'  # Drop any columns not specified
    )
    
    preprocessor.fit(X_train)
    return preprocessor


def identify_feature_types(X):
    """
    Identify categorical and numerical columns in a dataframe.
    
    Args:
        X: Input dataframe
    
    Returns:
        tuple: (categorical_cols, numerical_cols)
    """
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    return categorical_cols, numerical_cols


def calculate_high_spender_threshold(monthly_charges_train, percentile=0.75):
    """
    Calculate high spender threshold from training data only.
    This prevents data leakage.
    
    Args:
        monthly_charges_train: Training set monthly charges
        percentile: Percentile to use as threshold (default 0.75)
    
    Returns:
        float: Threshold value
    """
    threshold = monthly_charges_train.quantile(percentile)
    logger.info(f"High Spender threshold ({percentile*100}th percentile): ${threshold:.2f}")
    return threshold

