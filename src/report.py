"""Report generation module."""

import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Any, Optional
import traceback

from .evaluate import (
    evaluate_classification, evaluate_regression, get_feature_importance,
    create_predictions_dataframe
)
from .utils import ensure_plots_dir
from .data import get_data_summary


def save_metrics_json(metrics: Dict[str, Any], output_dir: Path) -> None:
    """Save metrics to JSON file."""
    # Handle numpy types for JSON serialization
    def json_serializer(obj):
        if isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Type {type(obj)} not serializable")
    
    metrics_file = output_dir / "metrics.json"
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=2, default=json_serializer)


def save_predictions_csv(predictions_df: pd.DataFrame, output_dir: Path) -> None:
    """Save predictions to CSV file."""
    predictions_file = output_dir / "predictions.csv"
    predictions_df.to_csv(predictions_file, index=False)


def plot_confusion_matrix(cm: np.ndarray, output_dir: Path) -> None:
    """Plot confusion matrix."""
    try:
        import seaborn as sns
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        ax.set_title('Confusion Matrix')
    except ImportError:
        # Fallback if seaborn not available
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(cm, cmap='Blues')
        
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        ax.set_title('Confusion Matrix')
        
        # Add values to cells
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha='center', va='center', color='black')
        
        plt.colorbar(im, ax=ax)
    
    plots_dir = ensure_plots_dir(output_dir)
    plt.savefig(plots_dir / "confusion_matrix.png", dpi=100, bbox_inches='tight')
    plt.close()


def plot_roc_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    output_dir: Path,
    auc_score: float
) -> None:
    """Plot ROC curve for binary classification."""
    from sklearn.metrics import roc_curve
    
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', label='Random')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plots_dir = ensure_plots_dir(output_dir)
    plt.savefig(plots_dir / "roc_curve.png", dpi=100, bbox_inches='tight')
    plt.close()


def plot_regression_scatter(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_dir: Path,
    r2_score: float
) -> None:
    """Plot actual vs predicted values for regression."""
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_true, y_pred, alpha=0.5)
    
    # Add perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    
    ax.set_xlabel('Actual Values')
    ax.set_ylabel('Predicted Values')
    ax.set_title(f'Actual vs Predicted (R² = {r2_score:.3f})')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plots_dir = ensure_plots_dir(output_dir)
    plt.savefig(plots_dir / "y_true_vs_y_pred.png", dpi=100, bbox_inches='tight')
    plt.close()


def plot_residuals_histogram(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_dir: Path
) -> None:
    """Plot histogram of residuals for regression."""
    residuals = y_true - y_pred
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.hist(residuals, bins=30, edgecolor='black', alpha=0.7)
    ax.axvline(x=0, color='r', linestyle='--', lw=2)
    ax.set_xlabel('Residuals')
    ax.set_ylabel('Frequency')
    ax.set_title('Distribution of Residuals')
    ax.grid(True, alpha=0.3)
    
    plots_dir = ensure_plots_dir(output_dir)
    plt.savefig(plots_dir / "residuals_hist.png", dpi=100, bbox_inches='tight')
    plt.close()


def create_summary_markdown(
    task: str,
    model_name: str,
    metrics: Dict[str, Any],
    feature_importance: list,
    dataset_summary: Dict[str, Any],
    hyperparams: Dict[str, Any]
) -> str:
    """Create a markdown summary report."""
    summary = f"""# ML Model Report

## Dataset Summary
- **Total Samples**: {dataset_summary['n_rows']}
- **Total Features**: {dataset_summary['n_cols']}
- **Missing Values**: {dataset_summary['n_missing']} ({dataset_summary['pct_missing']:.2f}%)

## Model Configuration
- **Task**: {task}
- **Model**: {model_name}
- **Hyperparameters**:
"""
    
    for param, value in hyperparams.items():
        summary += f"  - `{param}`: {value}\n"
    
    summary += "\n## Performance Metrics\n"
    
    if task == 'clasificacion':
        summary += f"- **Accuracy**: {metrics.get('accuracy', 'N/A'):.4f}\n"
        summary += f"- **Precision (weighted)**: {metrics.get('precision_weighted', 'N/A'):.4f}\n"
        summary += f"- **Recall (weighted)**: {metrics.get('recall_weighted', 'N/A'):.4f}\n"
        summary += f"- **F1-Score (weighted)**: {metrics.get('f1_weighted', 'N/A'):.4f}\n"
        if metrics.get('is_binary'):
            summary += f"- **ROC-AUC**: {metrics.get('roc_auc', 'N/A'):.4f}\n"
    else:
        summary += f"- **MAE**: {metrics.get('mae', 'N/A'):.4f}\n"
        summary += f"- **RMSE**: {metrics.get('rmse', 'N/A'):.4f}\n"
        summary += f"- **R²**: {metrics.get('r2', 'N/A'):.4f}\n"
    
    summary += "\n## Top 10 Features\n"
    if feature_importance:
        for i, (feature, importance) in enumerate(feature_importance, 1):
            summary += f"{i}. **{feature}**: {importance:.6f}\n"
    else:
        summary += "No feature importance available for this model.\n"
    
    return summary


def save_summary_markdown(summary_text: str, output_dir: Path) -> None:
    """Save markdown summary to file."""
    summary_file = output_dir / "summary.md"
    with open(summary_file, 'w') as f:
        f.write(summary_text)


def generate_report(
    task: str,
    model_name: str,
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list,
    X_original: pd.DataFrame,
    output_dir: Path,
    hyperparams: Dict[str, Any] = None
) -> None:
    """
    Generate complete report: metrics, predictions, plots, and summary.
    
    Args:
        task: 'clasificacion' or 'regresion'
        model_name: Name of the model
        model: Trained model
        X_test: Test features
        y_test: Test target
        feature_names: Names of features (post-preprocessing)
        X_original: Original feature dataframe
        output_dir: Output directory for reports
        hyperparams: Model hyperparameters
    """
    if hyperparams is None:
        hyperparams = {}
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_proba = None
    
    if task == 'clasificacion':
        # Try to get probabilities
        if hasattr(model, 'predict_proba'):
            y_proba = model.predict_proba(X_test)
        
        # Get unique classes for evaluation
        classes = np.unique(y_test)
        
        # Evaluate
        metrics = evaluate_classification(y_test, y_pred, y_proba, classes)
        
        # Plots
        if 'confusion_matrix' in metrics:
            plot_confusion_matrix(np.array(metrics['confusion_matrix']), output_dir)
        
        if metrics.get('is_binary') and y_proba is not None:
            proba_col = y_proba[:, 1] if y_proba.ndim > 1 else y_proba
            plot_roc_curve(y_test, proba_col, output_dir, metrics.get('roc_auc', 0))
    else:
        # Regression
        metrics = evaluate_regression(y_test, y_pred)
        
        # Plots
        plot_regression_scatter(y_test, y_pred, output_dir, metrics.get('r2', 0))
        plot_residuals_histogram(y_test, y_pred, output_dir)
    
    # Get feature importance
    feature_importance = get_feature_importance(model, feature_names, top_n=10)
    
    # Get dataset summary
    dataset_summary = get_data_summary(X_original)
    
    # Save outputs
    save_metrics_json(metrics, output_dir)
    
    predictions_df = create_predictions_dataframe(y_test, y_pred, y_proba)
    save_predictions_csv(predictions_df, output_dir)
    
    summary_text = create_summary_markdown(
        task, model_name, metrics, feature_importance, dataset_summary, hyperparams
    )
    save_summary_markdown(summary_text, output_dir)
    
    print(f"✓ Report saved to: {output_dir}")
