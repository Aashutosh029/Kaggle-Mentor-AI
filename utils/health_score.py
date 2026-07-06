import pandas as pd
import numpy as np
from typing import Tuple

def calculate_dataset_health(df: pd.DataFrame) -> Tuple[int, str]:
    """
    Calculates a comprehensive health score for a dataset based on multiple factors.
    Returns:
        Tuple[int, str]: The numerical score (0-100) and the health rating string.
    """
    if df is None or df.empty:
        return 0, "Unknown"

    n_rows, n_cols = df.shape
    if n_cols == 0 or n_rows == 0:
        return 0, "Unknown"

    total_cells = df.size

    # 1. Missing Values
    missing_counts = df.isnull().sum()
    overall_missing_pct = missing_counts.sum() / total_cells
    max_missing_pct = (missing_counts / n_rows).max()

    # 2. Duplicate Rows
    duplicate_pct = df.duplicated().sum() / n_rows

    # 3. Constant Columns
    constant_cols = sum(1 for col in df.columns if df[col].nunique(dropna=False) <= 1)
    constant_pct = constant_cols / n_cols

    # 4. High-Cardinality Columns (exclude numerical columns)
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns
    high_card_cols = 0
    for col in categorical_cols:
        # A column is high cardinality if it has >90% unique string values and enough rows
        if n_rows > 50 and df[col].nunique(dropna=True) / n_rows > 0.9:
            high_card_cols += 1
    high_card_pct = high_card_cols / n_cols

    # 5. Outliers (IQR method for numerical columns)
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    outlier_cells = 0
    for col in numerical_cols:
        non_nulls = df[col].dropna()
        if len(non_nulls) >= 5:
            q1 = non_nulls.quantile(0.25)
            q3 = non_nulls.quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                outlier_cells += ((non_nulls < lower) | (non_nulls > upper)).sum()
    outlier_pct = outlier_cells / total_cells

    # 6. Invalid Data Types (mixed types in object columns)
    invalid_type_cols = 0
    for col in categorical_cols:
        inferred = pd.api.types.infer_dtype(df[col].dropna(), skipna=True)
        if inferred.startswith("mixed"):
            invalid_type_cols += 1
    invalid_types_pct = invalid_type_cols / n_cols

    # Weighted Scoring Calculation
    score = 100.0
    
    # Penalties
    score -= (overall_missing_pct * 100) * 0.5
    score -= (max_missing_pct * 100) * 0.3
    score -= (duplicate_pct * 100) * 0.5
    score -= (constant_pct * 100) * 0.5
    score -= (high_card_pct * 100) * 0.2
    score -= (outlier_pct * 100) * 0.2
    score -= (invalid_types_pct * 100) * 0.5

    # If a single column has > 70% missing, apply an extra heavy penalty
    if max_missing_pct > 0.70:
        score -= 20.0

    score = max(0, min(100, int(score)))

    # Rating Map
    if score >= 90:
        rating = "🟢 Excellent"
    elif score >= 75:
        rating = "🟢 Good"
    elif score >= 55:
        rating = "🟡 Fair"
    else:
        rating = "🔴 Poor"

    return score, rating
