"""Data loading and exploration module."""

import pandas as pd
from pathlib import Path
from typing import Tuple


def load_data(data_path: Path) -> pd.DataFrame:
    """Load CSV data file."""
    data = pd.read_csv(data_path)
    return data


def validate_data(data: pd.DataFrame, target: str) -> Tuple[pd.DataFrame, pd.Series]:
    """Validate that data contains target column."""
    if target not in data.columns:
        raise ValueError(f"Target column '{target}' not found in data. Available: {list(data.columns)}")
    
    X = data.drop(columns=[target])
    y = data[target]
    
    if len(X) == 0:
        raise ValueError("Dataset is empty")
    
    return X, y


def get_column_types(data: pd.DataFrame) -> Tuple[list, list]:
    """
    Detect numeric and categorical columns automatically.
    
    Returns:
        Tuple of (numeric_cols, categorical_cols)
    """
    numeric_cols = []
    categorical_cols = []
    
    for col in data.columns:
        dtype = data[col].dtype
        # Numeric types
        if pd.api.types.is_numeric_dtype(dtype):
            numeric_cols.append(col)
        # Boolean type -> treat as categorical
        elif pd.api.types.is_bool_dtype(dtype):
            categorical_cols.append(col)
        # Object/string type -> categorical
        elif dtype == 'object' or pd.api.types.is_categorical_dtype(dtype):
            categorical_cols.append(col)
        else:
            # Default to categorical for unknown types
            categorical_cols.append(col)
    
    return numeric_cols, categorical_cols


def get_data_summary(data: pd.DataFrame) -> dict:
    """Get summary statistics about the dataset."""
    return {
        "n_rows": len(data),
        "n_cols": len(data.columns),
        "n_missing": int(data.isna().sum().sum()),
        "pct_missing": float((data.isna().sum().sum() / (len(data) * len(data.columns)) * 100)),
        "columns": list(data.columns),
    }
