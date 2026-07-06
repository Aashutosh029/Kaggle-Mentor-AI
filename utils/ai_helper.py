import time
from typing import Dict, Any
from ai_engine.engine import engine
from utils.context import AnalysisContext
from utils.logger import logger

def explain_dataset(context: AnalysisContext) -> str:
    """
    Generates a beginner-friendly explanation of a dataset profile using the active AI Engine.
    """
    start_time = time.time()
    
    try:
        if not context:
            raise ValueError("AnalysisContext is required.")
        context.metadata['prompt_start_time'] = start_time
        return engine.generate("dataset", context=context).strip()
    except Exception as e:
        logger.error(f"Failed to communicate with the AI API for dataset explanation: {str(e)}")
        return f"**Error**: Failed to generate dataset explanation with AI Provider: {str(e)}"

def generate_eda_summary(context: AnalysisContext) -> str:
    """
    Uses the AI Engine to generate a concise Markdown summary of Exploratory Data Analysis (EDA) results.
    """
    start_time = time.time()
    
    try:
        if not context:
            raise ValueError("AnalysisContext is required.")
        context.metadata['prompt_start_time'] = start_time
        return engine.generate("eda", context=context)
    except Exception as e:
        error_msg = str(e).lower()
        eda_results = context.eda_results if context else {}
        if 'quota' in error_msg or '429' in error_msg:
            return _generate_fallback_eda_summary(eda_results)
        return f"**Error** generating EDA summary with AI Provider: {str(e)}\n\n" + _generate_fallback_eda_summary(eda_results)

def generate_ml_summary(context: AnalysisContext) -> str:
    """
    Uses the AI Engine to generate a concise Markdown summary for Machine Learning strategy.
    """
    start_time = time.time()
    
    try:
        if not context:
            raise ValueError("AnalysisContext is required.")
            
        context.metadata['prompt_start_time'] = start_time
        return engine.generate("ml", context=context)
    except Exception as e:
        error_msg = str(e).lower()
        
        ml_results = context.ml_results if context else {}
        ml_recommendations = {
            "problem_type": ml_results.get("problem_type"),
            "recommended_preprocessing": context.preprocessing if context else {},
            "recommended_algorithms": context.recommendations.get("algorithms", []) if context and context.recommendations else []
        }
        
        if 'quota' in error_msg or '429' in error_msg:
            return _generate_fallback_ml_summary(ml_recommendations)
        return f"**Error** generating ML summary with AI Provider: {str(e)}\n\n" + _generate_fallback_ml_summary(ml_recommendations)

def _generate_fallback_eda_summary(eda_results: Dict[str, Any]) -> str:
    """Generates a basic rule-based summary when the AI service is unavailable."""
    shape = eda_results.get('dataset_shape', (0, 0))
    missing = eda_results.get('missing_values', {})
    outliers = eda_results.get('outliers_iqr', {})
    
    summary = "### ⚠️ Fallback EDA Summary (AI Quota Exceeded)\n\n"
    summary += f"- **Key observations**: The dataset contains {shape[0]} rows and {shape[1]} columns.\n"
    
    if missing:
        summary += f"- **Data quality issues**: Missing values found in columns: {', '.join(missing.keys())}.\n"
    else:
        summary += "- **Data quality issues**: No missing values detected.\n"
        
    summary += "- **Interesting correlations**: (AI analysis required for deep correlation insights. Please check the heatmap below.)\n"
    
    if outliers:
        summary += f"- **Outlier insights**: Outliers detected in columns: {', '.join(outliers.keys())}.\n"
    else:
        summary += "- **Outlier insights**: No significant outliers detected using IQR.\n"
        
    summary += "- **Recommended preprocessing**: Address missing values and evaluate the impact of the detected outliers.\n"
    return summary

def _generate_fallback_ml_summary(ml_recommendations: Dict[str, Any]) -> str:
    """Generates a basic rule-based ML summary when the AI service is unavailable."""
    prob_type = ml_recommendations.get("problem_type", "Unknown")
    algorithms = ml_recommendations.get("recommended_algorithms", [])
    preprocessing = ml_recommendations.get("recommended_preprocessing", {})
    
    summary = "### ⚠️ Fallback ML Strategy Summary (AI Quota Exceeded)\n\n"
    summary += f"- **Problem Type**: {prob_type}\n"
    
    summary += "- **Recommended Preprocessing**:\n"
    for cat, steps in preprocessing.items():
        if steps:
            summary += f"  - {cat.replace('_', ' ').title()}: {steps[0]}\n"
            
    summary += "- **Best 3 ML Algorithms & Why Each is Suitable**:\n"
    if algorithms:
        for algo in algorithms[:3]:
            summary += f"  - **{algo.get('name', 'Unknown Algorithm')}**: {algo.get('reason', '')}\n"
    else:
        summary += "  - No specific algorithms recommended. Check if target column is set.\n"
        
    summary += "- **Suggested Evaluation Metrics**:\n"
    if prob_type.lower() == "classification":
        summary += "  - Accuracy, Precision, Recall, F1-Score, and ROC-AUC.\n"
    elif prob_type.lower() == "regression":
        summary += "  - Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and R-squared (R²).\n"
    else:
        summary += "  - Dependent on the specific task. Ensure a target column is correctly identified.\n"
        
    return summary
