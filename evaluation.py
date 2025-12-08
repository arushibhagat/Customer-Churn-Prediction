"""
Comprehensive model evaluation utilities.
"""
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix,
    precision_recall_curve, roc_curve
)
import logging

# Optional matplotlib import for plotting
try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

logger = logging.getLogger(__name__)


def evaluate_model(y_true, y_pred, y_prob=None, model_name="Model"):
    """
    Comprehensive model evaluation with multiple metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_prob: Predicted probabilities (optional, for ROC AUC)
        model_name: Name of the model for logging
    
    Returns:
        dict: Dictionary of evaluation metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, zero_division=0)
    }
    
    if y_prob is not None:
        metrics['roc_auc'] = roc_auc_score(y_true, y_prob)
    
    # Log metrics
    logger.info(f"\n{model_name} Results:")
    logger.info(f"  Accuracy:  {metrics['accuracy']:.4f}")
    logger.info(f"  Precision: {metrics['precision']:.4f}")
    logger.info(f"  Recall:    {metrics['recall']:.4f}")
    logger.info(f"  F1-Score:  {metrics['f1_score']:.4f}")
    if 'roc_auc' in metrics:
        logger.info(f"  ROC AUC:   {metrics['roc_auc']:.4f}")
    
    # Classification report
    logger.info(f"\nClassification Report ({model_name}):")
    logger.info("\n" + classification_report(y_true, y_pred, zero_division=0))
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    logger.info(f"\nConfusion Matrix ({model_name}):")
    logger.info(f"  True Negatives:  {cm[0,0]}")
    logger.info(f"  False Positives: {cm[0,1]}")
    logger.info(f"  False Negatives: {cm[1,0]}")
    logger.info(f"  True Positives:  {cm[1,1]}")
    
    return metrics


def plot_roc_curve(y_true, y_prob, model_name="Model", save_path=None):
    """
    Plot ROC curve.
    
    Args:
        y_true: True labels
        y_prob: Predicted probabilities
        model_name: Name of the model
        save_path: Path to save the plot (optional)
    """
    if not MATPLOTLIB_AVAILABLE:
        logger.warning("matplotlib not available. Skipping ROC curve plot.")
        return
    
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = roc_auc_score(y_true, y_prob)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {model_name}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"ROC curve saved to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_precision_recall_curve(y_true, y_prob, model_name="Model", save_path=None):
    """
    Plot Precision-Recall curve.
    
    Args:
        y_true: True labels
        y_prob: Predicted probabilities
        model_name: Name of the model
        save_path: Path to save the plot (optional)
    """
    if not MATPLOTLIB_AVAILABLE:
        logger.warning("matplotlib not available. Skipping Precision-Recall curve plot.")
        return
    
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, label=model_name)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'Precision-Recall Curve - {model_name}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Precision-Recall curve saved to {save_path}")
    else:
        plt.show()
    plt.close()

