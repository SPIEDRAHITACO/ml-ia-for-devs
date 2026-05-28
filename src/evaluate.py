"""Model evaluation and metrics computation."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score
)
from typing import Dict, Any, Optional


def evaluate_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    classes: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    """
    Compute classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities (optional, for ROC-AUC)
        classes: Unique classes
    
    Returns:
        Dictionary of metrics
    """
    metrics = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision_weighted': float(precision_score(y_true, y_pred, average='weighted', zero_division=0)),
        'recall_weighted': float(recall_score(y_true, y_pred, average='weighted', zero_division=0)),
        'f1_weighted': float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
    }
    
    # ROC-AUC for binary classification
    if classes is not None and len(classes) == 2 and y_proba is not None:
        try:
            if y_proba.ndim > 1:
                # Multi-column proba, use second column
                auc = roc_auc_score(y_true, y_proba[:, 1])
            else:
                auc = roc_auc_score(y_true, y_proba)
            metrics['roc_auc'] = float(auc)
            metrics['is_binary'] = True
        except Exception:
            metrics['is_binary'] = False
    else:
        metrics['is_binary'] = False
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    metrics['confusion_matrix'] = cm.tolist()
    
    return metrics


def evaluate_regression(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict[str, float]:
    """
    Compute regression metrics.
    
    Args:
        y_true: True values
        y_pred: Predicted values
    
    Returns:
        Dictionary of metrics
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    return {
        'mae': float(mae),
        'rmse': float(rmse),
        'r2': float(r2),
    }


def get_feature_importance(
    model: Any,
    feature_names: list,
    top_n: int = 10
) -> list:
    """
    Extract top N feature importances or coefficients.
    
    Args:
        model: Trained model
        feature_names: Names of features
        top_n: Number of top features to return
    
    Returns:
        List of tuples (feature_name, importance_value)
    """
    importances = None
    
    # Try feature_importances_ (tree-based, ensemble models)
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    # Try coef_ (linear models)
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_).flatten() if model.coef_.ndim > 1 else np.abs(model.coef_)
    
    if importances is None:
        return []
    
    # Get top N
    if len(feature_names) != len(importances):
        # Handle mismatch (e.g., after OneHotEncoder)
        return []
    
    top_indices = np.argsort(importances)[-top_n:][::-1]
    top_features = [
        (feature_names[i], float(importances[i]))
        for i in top_indices
    ]
    
    return top_features


def create_predictions_dataframe(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None
) -> pd.DataFrame:
    """
    Create a dataframe with predictions, actual values, and probabilities.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        y_proba: Predicted probabilities (optional)
    
    Returns:
        DataFrame with y_true, y_pred, and optionally y_proba columns
    """
    df = pd.DataFrame({
        'y_true': y_true,
        'y_pred': y_pred,
    })
    
    if y_proba is not None:
        if y_proba.ndim > 1:
            for i in range(y_proba.shape[1]):
                df[f'y_proba_class_{i}'] = y_proba[:, i]
        else:
            df['y_proba'] = y_proba
    
    return df
