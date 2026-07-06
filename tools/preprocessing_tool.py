import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
from utils.preprocessing_rules import PreprocessingRules

def detect_problem_type(df: pd.DataFrame, target_col: Optional[str] = None) -> Dict[str, Any]:
    """
    Detects whether the problem is Classification or Regression based on the target column.
    Returns a structured dictionary with the detected type and explanation.
    """
    if df.empty:
        return {"problem_type": "Unknown", "explanation": "Dataset is empty."}
        
    if not target_col:
        # Try to guess the target column
        target_keywords = ['target', 'label', 'class', 'outcome', 'price', 'sales', 'y']
        cols_lower = [str(col).lower() for col in df.columns]
        for keyword in target_keywords:
            for original_col, lower_col in zip(df.columns, cols_lower):
                if keyword in lower_col:
                    target_col = original_col
                    break
            if target_col:
                break
        
        # Default to the last column if no guess matched
        if not target_col and len(df.columns) > 0:
            target_col = df.columns[-1]

    if not target_col or target_col not in df.columns:
        return {
            "problem_type": "Unknown", 
            "explanation": "Could not identify a valid target column."
        }

    target_series = df[target_col]
    
    if target_series.dtype == 'object' or isinstance(target_series.dtype, pd.CategoricalDtype):
        problem_type = "Classification"
        explanation = f"The target column '{target_col}' is categorical/text-based."
    else:
        unique_values_count = target_series.nunique()
        if unique_values_count < 20 and len(df) > 50:
            problem_type = "Classification"
            explanation = f"The target column '{target_col}' is numerical but has very few unique values ({unique_values_count}), suggesting distinct classes."
        else:
            problem_type = "Regression"
            explanation = f"The target column '{target_col}' has continuous numerical data with many unique values."
            
    return {
        "problem_type": problem_type,
        "target_column": target_col,
        "explanation": explanation
    }

def recommend_preprocessing(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Analyzes the dataframe for missing values and general issues, and recommends preprocessing steps.
    """
    if df.empty:
        return {"recommendations": [], "explanation": "Dataset is empty."}
        
    recommendations = []
    explanations = []
    
    missing_cols = df.isnull().sum()
    missing_cols = missing_cols[missing_cols > 0]
    
    if not missing_cols.empty:
        recommendations.append("Handle missing values.")
        high_missing = missing_cols[missing_cols / len(df) > PreprocessingRules.MISSING_DROP_THRESHOLD_PCT]
        
        details = f"Detected missing values in {len(missing_cols)} column(s). "
        if not high_missing.empty:
            details += f"Drop columns with >{PreprocessingRules.MISSING_DROP_THRESHOLD_PCT*100}% missing data: {', '.join(high_missing.index)}. "
            
        # Get missing value advice and join them
        details += " ".join(PreprocessingRules.get_missing_values_advice()[1:])
        explanations.append(details)
    else:
        recommendations.append("No missing value treatment needed.")
        explanations.append("No missing values were detected in the dataset.")
        
    # Checking for duplicate rows
    duplicate_count = df.duplicated().sum()
    if duplicate_count > 0:
        recommendations.append("Remove duplicate rows.")
        explanations.append(f"Detected {duplicate_count} duplicate row(s) which could bias the model.")
        
    return {
        "recommendations": recommendations,
        "explanation": " ".join(explanations)
    }

def suggest_feature_encoding(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Analyzes categorical columns and suggests appropriate encoding techniques based on cardinality.
    """
    if df.empty:
        return {"strategy": "None", "details": {}, "explanation": "Dataset is empty."}
        
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns
    
    if len(categorical_cols) == 0:
        return {
            "strategy": "No Encoding",
            "details": {},
            "explanation": "There are no categorical features in the dataset to encode."
        }
        
    encoding_plan = {"one_hot_encoding": [], "target_encoding": [], "label_encoding": []}
    
    for col in categorical_cols:
        unique_vals = df[col].nunique()
        # High cardinality threshold
        if unique_vals > 15:
            encoding_plan["target_encoding"].append(col)
        elif unique_vals == 2:
            encoding_plan["label_encoding"].append(col)
        else:
            encoding_plan["one_hot_encoding"].append(col)
            
    explanation = (
        f"Found {len(categorical_cols)} categorical column(s). "
        + " ".join(PreprocessingRules.get_encoding_advice())
    )
    
    return {
        "strategy": "Mixed Encoding",
        "details": encoding_plan,
        "explanation": explanation
    }

def suggest_scaling(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Analyzes numerical columns and suggests appropriate feature scaling techniques.
    """
    if df.empty:
        return {"strategy": "None", "details": [], "explanation": "Dataset is empty."}
        
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    
    if len(numerical_cols) == 0:
        return {
            "strategy": "No Scaling",
            "details": [],
            "explanation": "There are no numerical features in the dataset to scale."
        }
        
    # Check for severe skewness to decide between Standard and Robust
    scaling_plan = {"standard_scaler": [], "robust_scaler": []}
    
    for col in numerical_cols:
        # Simple skew check
        try:
            skewness = df[col].skew()
            if abs(skewness) > 1.5:
                # Highly skewed features likely have outliers
                scaling_plan["robust_scaler"].append(col)
            else:
                scaling_plan["standard_scaler"].append(col)
        except Exception:
            # Fallback
            scaling_plan["standard_scaler"].append(col)
            
    explanation = (
        f"Found {len(numerical_cols)} numerical column(s). "
        + " ".join(PreprocessingRules.get_scaling_advice()) +
        " Note: Tree-based models (like Random Forest and XGBoost) do not require feature scaling."
    )
    
    return {
        "strategy": "Standard or Robust Scaling",
        "details": scaling_plan,
        "explanation": explanation
    }
