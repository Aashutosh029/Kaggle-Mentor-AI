import pandas as pd
import numpy as np
from typing import Dict, List

def categorize_columns(df: pd.DataFrame) -> Dict[str, List[str]]:
    """
    Categorizes DataFrame columns into various data types and functional roles.
    Returns a dictionary with keys:
    - numerical: continuous numeric
    - categorical: categorical/string columns (not high cardinality)
    - boolean: binary (0/1 or True/False)
    - datetime: datetime columns
    - constant: zero variance columns
    - identifier: IDs, indexes
    - high_cardinality: categorical but with too many unique values to plot easily
    """
    if df is None or df.empty:
        return {
            "numerical": [], "categorical": [], "boolean": [], 
            "datetime": [], "constant": [], "identifier": [], "high_cardinality": []
        }

    n_rows = len(df)
    categories = {
        "numerical": [],
        "categorical": [],
        "boolean": [],
        "datetime": [],
        "constant": [],
        "identifier": [],
        "high_cardinality": []
    }

    for col in df.columns:
        # Check constant
        nunique = df[col].nunique(dropna=True)
        if nunique <= 1:
            categories["constant"].append(col)
            continue
            
        # Check boolean / binary
        if nunique == 2:
            categories["boolean"].append(col)
            continue

        # Check datetime
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            categories["datetime"].append(col)
            continue

        # Check identifier
        col_lower = str(col).lower()
        is_id = False
        # If numerical or object, and all values are unique, and row count is decent, it's likely an ID
        if nunique == n_rows and n_rows > 50:
            is_id = True
        # Common ID patterns
        if any(x in col_lower for x in ['id', 'uuid', 'index', 'hash']) and (nunique / n_rows > 0.9):
            is_id = True
            
        # Explicit identifier names (e.g., Titanic features)
        if col_lower in ['passengerid', 'name', 'ticket', 'cabin']:
            is_id = True
            
        if is_id:
            categories["identifier"].append(col)
            continue

        # Check numerical vs categorical
        if pd.api.types.is_numeric_dtype(df[col]):
            # If numeric but low cardinality, could be categorical, but we'll leave as numeric for now
            categories["numerical"].append(col)
        else:
            # Object or string type
            # Check high cardinality
            if nunique > 20 and (nunique / n_rows > 0.5):
                categories["high_cardinality"].append(col)
            else:
                categories["categorical"].append(col)

    return categories
