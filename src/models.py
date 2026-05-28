"""Model factory and configuration."""

from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from typing import Any, Dict


# Classification models
CLASSIFICATION_MODELS = {
    'logistic_regression': LogisticRegression,
    'random_forest': RandomForestClassifier,
    'svm': SVC,
    'knn': KNeighborsClassifier,
}

# Regression models
REGRESSION_MODELS = {
    'ridge': Ridge,
    'random_forest': RandomForestRegressor,
    'svr': SVR,
    'knn': KNeighborsRegressor,
}

# Default hyperparameters by model
DEFAULT_PARAMS = {
    'logistic_regression': {
        'max_iter': 1000,
        'random_state': 42,
    },
    'random_forest': {
        'n_estimators': 100,
        'max_depth': None,
        'random_state': 42,
    },
    'svm': {
        'kernel': 'rbf',
        'C': 1.0,
    },
    'svr': {
        'kernel': 'rbf',
        'C': 1.0,
    },
    'knn': {
        'n_neighbors': 5,
    },
    'ridge': {
        'alpha': 1.0,
    },
}


def get_model_class(task: str, model_name: str):
    """Get model class from factory."""
    if task == 'clasificacion':
        if model_name not in CLASSIFICATION_MODELS:
            raise ValueError(
                f"Unknown classification model: {model_name}. "
                f"Available: {list(CLASSIFICATION_MODELS.keys())}"
            )
        return CLASSIFICATION_MODELS[model_name]
    elif task == 'regresion':
        if model_name not in REGRESSION_MODELS:
            raise ValueError(
                f"Unknown regression model: {model_name}. "
                f"Available: {list(REGRESSION_MODELS.keys())}"
            )
        return REGRESSION_MODELS[model_name]
    else:
        raise ValueError(f"Unknown task: {task}. Must be 'clasificacion' or 'regresion'")


def build_model(
    task: str,
    model_name: str,
    random_state: int = 42,
    **hyperparams
) -> Any:
    """
    Build a model instance with hyperparameters.
    
    Args:
        task: 'clasificacion' or 'regresion'
        model_name: Name of the model
        random_state: Random seed (used for models that support it)
        **hyperparams: Custom hyperparameters
    
    Returns:
        Model instance
    """
    model_class = get_model_class(task, model_name)
    
    # Start with defaults
    params = DEFAULT_PARAMS.get(model_name, {}).copy()
    
    # Override with provided hyperparams
    params.update(hyperparams)
    
    # Set random_state for models that support it
    if model_name in ['random_forest', 'logistic_regression']:
        params['random_state'] = random_state
    
    return model_class(**params)


def get_available_models(task: str) -> list:
    """Get list of available models for a task."""
    if task == 'clasificacion':
        return list(CLASSIFICATION_MODELS.keys())
    elif task == 'regresion':
        return list(REGRESSION_MODELS.keys())
    else:
        return []
