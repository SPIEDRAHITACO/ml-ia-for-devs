"""Main CLI application using Typer."""

import typer
from pathlib import Path
from typing import Optional
import sys
import traceback

from .data import load_data, validate_data
from .preprocess import preprocess_data, build_preprocessor, get_feature_names
from .train import train_full_pipeline
from .report import generate_report
from .utils import create_output_dir
from .models import get_available_models

app = typer.Typer(help="ML System for Classification and Regression Tasks")


@app.command(name="run")
def run_model(
    data: Path = typer.Option(
        ...,
        "--data",
        help="Path to CSV data file",
        exists=True
    ),
    target: str = typer.Option(
        ...,
        "--target",
        help="Target column name"
    ),
    task: str = typer.Option(
        ...,
        "--task",
        help="Task type: 'clasificacion' or 'regresion'",
    ),
    model: str = typer.Option(
        ...,
        "--model",
        help="Model name (logistic_regression, random_forest, svm, knn, ridge, svr)"
    ),
    test_size: float = typer.Option(
        0.2,
        "--test-size",
        help="Test set size (0.0-1.0)",
        min=0.0,
        max=1.0
    ),
    random_state: int = typer.Option(
        42,
        "--random-state",
        help="Random seed for reproducibility"
    ),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output-dir",
        help="Output directory for reports (default: reports/<run_id>/)"
    ),
    # RandomForest hyperparams
    n_estimators: int = typer.Option(
        100,
        "--n-estimators",
        help="Number of trees (RandomForest)"
    ),
    max_depth: Optional[int] = typer.Option(
        None,
        "--max-depth",
        help="Max tree depth (RandomForest, None for unlimited)"
    ),
    # Logistic Regression / SVM hyperparams
    C: float = typer.Option(
        1.0,
        "--C",
        help="Regularization strength (LogisticRegression, SVM)"
    ),
    # KNN hyperparams
    k: int = typer.Option(
        5,
        "--k",
        "--n-neighbors",
        help="Number of neighbors (KNN)"
    ),
    # SVM / SVR hyperparams
    kernel: str = typer.Option(
        "rbf",
        "--kernel",
        help="Kernel type: 'linear', 'poly', 'rbf', 'sigmoid' (SVM, SVR)"
    ),
    # Ridge hyperparams
    alpha: float = typer.Option(
        1.0,
        "--alpha",
        help="Regularization strength (Ridge)"
    ),
):
    """Run ML model training and evaluation."""
    
    try:
        # Validate inputs
        if task not in ['clasificacion', 'regresion']:
            typer.secho(
                f"❌ Invalid task: {task}. Must be 'clasificacion' or 'regresion'",
                fg=typer.colors.RED
            )
            raise typer.Exit(code=1)
        
        available = get_available_models(task)
        if model not in available:
            typer.secho(
                f"❌ Unknown {task} model: {model}. Available: {', '.join(available)}",
                fg=typer.colors.RED
            )
            raise typer.Exit(code=1)
        
        typer.secho(f"📂 Loading data from {data}...", fg=typer.colors.BLUE)
        
        # Load and validate data
        df = load_data(data)
        X, y = validate_data(df, target)
        
        typer.secho(
            f"✓ Data loaded: {len(X)} samples, {len(X.columns)} features",
            fg=typer.colors.GREEN
        )
        
        # Build hyperparams dict (without random_state, which is passed separately)
        hyperparams = {}
        if model == 'random_forest':
            hyperparams['n_estimators'] = n_estimators
            hyperparams['max_depth'] = max_depth
        elif model == 'logistic_regression':
            hyperparams['C'] = C
            hyperparams['max_iter'] = 1000
        elif model == 'svm':
            hyperparams['C'] = C
            hyperparams['kernel'] = kernel
        elif model == 'svr':
            hyperparams['C'] = C
            hyperparams['kernel'] = kernel
        elif model == 'knn':
            hyperparams['n_neighbors'] = k
        elif model == 'ridge':
            hyperparams['alpha'] = alpha
        
        typer.secho(f"🚀 Training {model} model ({task})...", fg=typer.colors.BLUE)
        
        # Train model
        trained_model, preprocessor, X_train, X_test, y_train, y_test = train_full_pipeline(
            X,
            y,
            X,
            task,
            model,
            test_size=test_size,
            random_state=random_state,
            **hyperparams
        )
        
        typer.secho(
            f"✓ Model trained. Train size: {len(X_train)}, Test size: {len(X_test)}",
            fg=typer.colors.GREEN
        )
        
        # Get feature names post-preprocessing
        feature_names = get_feature_names(preprocessor, list(X.columns))
        
        # Create output directory
        output_path = create_output_dir(output_dir)
        
        typer.secho(f"📊 Generating report...", fg=typer.colors.BLUE)
        
        # Generate report
        generate_report(
            task,
            model,
            trained_model,
            X_test,
            y_test,
            feature_names,
            X,
            output_path,
            hyperparams
        )
        
        typer.secho(f"\n✅ SUCCESS!", fg=typer.colors.GREEN, bold=True)
        typer.secho(f"📁 Reports saved to: {output_path.absolute()}", fg=typer.colors.CYAN)
        
    except Exception as e:
        typer.secho(f"\n❌ ERROR: {str(e)}", fg=typer.colors.RED, bold=True)
        typer.echo(traceback.format_exc())
        raise typer.Exit(code=1)


@app.command()
def list_models(
    task: str = typer.Option(
        "clasificacion",
        "--task",
        help="Task type: 'clasificacion' or 'regresion'"
    )
):
    """List available models for a task."""
    available = get_available_models(task)
    
    if available:
        typer.secho(f"\nAvailable {task} models:", fg=typer.colors.CYAN, bold=True)
        for m in available:
            typer.echo(f"  • {m}")
    else:
        typer.secho(f"No models found for task: {task}", fg=typer.colors.RED)


if __name__ == "__main__":
    app()
