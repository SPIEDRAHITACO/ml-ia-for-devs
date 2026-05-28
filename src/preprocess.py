"""Data preprocessing with sklearn pipelines."""

import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from typing import Tuple

from .data import get_column_types


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """
    Build a ColumnTransformer that handles both numeric and categorical features.
    
    - Numeric: SimpleImputer(median) + StandardScaler
    - Categorical: SimpleImputer(most_frequent) + OneHotEncoder
    """
    numeric_cols, categorical_cols = get_column_types(X)
    
    transformers = []
    
    # Numeric transformer
    if numeric_cols:
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        transformers.append(('num', numeric_transformer, numeric_cols))
    
    # Categorical transformer
    if categorical_cols:
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        transformers.append(('cat', categorical_transformer, categorical_cols))
    
    return ColumnTransformer(transformers=transformers, remainder='passthrough')


def get_feature_names(preprocessor: ColumnTransformer, original_feature_names: list) -> list:
    """
    Extract feature names after preprocessing (especially important for OneHotEncoder).
    """
    feature_names = []
    
    for name, transformer, columns in preprocessor.transformers_:
        if name == 'num':
            feature_names.extend(columns)
        elif name == 'cat':
            # Get feature names from OneHotEncoder
            try:
                onehot_encoder = transformer.named_steps['onehot']
                cat_feature_names = onehot_encoder.get_feature_names_out(columns)
                feature_names.extend(cat_feature_names)
            except Exception:
                # Fallback if get_feature_names_out fails
                feature_names.extend(columns)
        elif name == 'remainder':
            feature_names.extend(columns)
    
    return feature_names


def preprocess_data(
    X: pd.DataFrame,
    y: pd.Series = None,
    preprocessor: ColumnTransformer = None,
    fit: bool = True
) -> Tuple:
    """
    Fit and/or transform data.
    
    Args:
        X: Feature dataframe
        y: Target series (optional)
        preprocessor: ColumnTransformer (if None, will build one)
        fit: If True, fit the preprocessor; if False, only transform
    
    Returns:
        Tuple of (X_transformed, preprocessor) or (X_transformed, y, preprocessor)
    """
    if preprocessor is None:
        preprocessor = build_preprocessor(X)
    
    if fit:
        X_transformed = preprocessor.fit_transform(X)
    else:
        X_transformed = preprocessor.transform(X)
    
    if y is not None:
        return X_transformed, y, preprocessor
    else:
        return X_transformed, preprocessor


def split_data(
    X: np.ndarray,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split data into train and test sets."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if pd.api.types.is_object_dtype(y) or pd.api.types.is_categorical_dtype(y) else None
    )
    return X_train, X_test, y_train, y_test
