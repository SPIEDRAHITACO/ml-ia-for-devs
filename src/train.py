"""Training module."""

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

from .models import build_model
from .preprocess import build_preprocessor, preprocess_data, split_data


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    task: str,
    model_name: str,
    random_state: int = 42,
    **hyperparams
):
    """
    Train a model on preprocessed data.
    
    Args:
        X_train: Training features (already preprocessed)
        y_train: Training target
        task: 'clasificacion' or 'regresion'
        model_name: Name of the model
        random_state: Random seed
        **hyperparams: Custom hyperparameters
    
    Returns:
        Trained model
    """
    model = build_model(task, model_name, random_state=random_state, **hyperparams)
    model.fit(X_train, y_train)
    return model


def train_full_pipeline(
    X: np.ndarray,
    y: np.ndarray,
    X_original: np.ndarray,
    task: str,
    model_name: str,
    test_size: float = 0.2,
    random_state: int = 42,
    **hyperparams
):
    """
    Full training pipeline: preprocess, split, train.
    
    Args:
        X: Original features dataframe (for fitting preprocessor)
        y: Target series
        X_original: Original dataframe (for column detection)
        task: 'clasificacion' or 'regresion'
        model_name: Name of the model
        test_size: Test split ratio
        random_state: Random seed
        **hyperparams: Model hyperparameters
    
    Returns:
        Tuple of (model, preprocessor, X_train, X_test, y_train, y_test)
    """
    # Build preprocessor
    preprocessor = build_preprocessor(X_original)
    
    # Preprocess data
    X_transformed, _, _ = preprocess_data(X, y, preprocessor, fit=True)
    
    # Split data
    X_train, X_test, y_train, y_test = split_data(
        X_transformed, y,
        test_size=test_size,
        random_state=random_state
    )
    
    # Train model
    model = train_model(X_train, y_train, task, model_name, random_state=random_state, **hyperparams)
    
    return model, preprocessor, X_train, X_test, y_train, y_test
