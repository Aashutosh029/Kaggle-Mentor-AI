"""
MCP Server for Kaggle Mentor AI.

This module exposes core capabilities of Kaggle Mentor AI as an MCP (Model Context Protocol) server.
It provides MCP-compatible tools for dataset profiling, visualization, and preprocessing recommendations.
Each tool accepts structured input (e.g. file paths) and returns a structured JSON string.
"""

import json
import io
import base64
import pandas as pd
from typing import Dict, Any, Optional

from mcp.server.fastmcp import FastMCP  # type: ignore
from utils.logger import logger

# Import underlying tools
from tools.profiler_tool import DatasetProfilerTool
from tools.visualizer_tool import plot_correlation_heatmap as v_plot_corr
from tools.visualizer_tool import plot_missing_values as v_plot_missing
from tools.preprocessing_tool import recommend_preprocessing as p_recommend

# Initialize the FastMCP server
mcp = FastMCP("Kaggle Mentor AI")

def _fig_to_base64(fig) -> Optional[str]:
    """Helper to convert a matplotlib Figure to a base64 encoded PNG string."""
    if fig is None:
        return None
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')

@mcp.tool()
def profile_dataset(dataset_path: str) -> str:
    """
    Profiles a dataset to extract essential statistics and metadata.
    
    Args:
        dataset_path (str): The file path to the CSV dataset.
        
    Returns:
        str: A JSON string containing the profile summary.
    """
    try:
        logger.info(f"MCP Call: profile_dataset for {dataset_path}")
        df = pd.read_csv(dataset_path)
        profiler = DatasetProfilerTool()
        result = profiler.profile(df)
        logger.info(f"MCP Call profile_dataset successful for {dataset_path}")
        return json.dumps({"status": "success", "result": result}, indent=2)
    except Exception as e:
        logger.error(f"MCP Call profile_dataset failed: {str(e)}")
        return json.dumps({"status": "error", "error": str(e)}, indent=2)

@mcp.tool()
def plot_correlation_heatmap(dataset_path: str) -> str:
    """
    Generates a correlation heatmap for numerical features in the dataset.
    
    Args:
        dataset_path (str): The file path to the CSV dataset.
        
    Returns:
        str: A JSON string containing the base64 encoded PNG image or a message if skipped.
    """
    try:
        logger.info(f"MCP Call: plot_correlation_heatmap for {dataset_path}")
        df = pd.read_csv(dataset_path)
        fig = v_plot_corr(df)
        if fig is None:
            logger.info(f"MCP Call plot_correlation_heatmap skipped for {dataset_path} (not enough numerical columns)")
            return json.dumps({"status": "skipped", "message": "Not enough numerical columns to compute correlation."}, indent=2)
            
        b64_img = _fig_to_base64(fig)
        logger.info(f"MCP Call plot_correlation_heatmap successful for {dataset_path}")
        return json.dumps({"status": "success", "image_base64": b64_img}, indent=2)
    except Exception as e:
        logger.error(f"MCP Call plot_correlation_heatmap failed: {str(e)}")
        return json.dumps({"status": "error", "error": str(e)}, indent=2)

@mcp.tool()
def plot_missing_values(dataset_path: str) -> str:
    """
    Generates a bar chart visualization of missing values per column.
    
    Args:
        dataset_path (str): The file path to the CSV dataset.
        
    Returns:
        str: A JSON string containing the base64 encoded PNG image or a message if no missing values.
    """
    try:
        logger.info(f"MCP Call: plot_missing_values for {dataset_path}")
        df = pd.read_csv(dataset_path)
        fig = v_plot_missing(df)
        if fig is None:
            logger.info(f"MCP Call plot_missing_values skipped for {dataset_path} (no missing values)")
            return json.dumps({"status": "skipped", "message": "No missing values found in the dataset."}, indent=2)
            
        b64_img = _fig_to_base64(fig)
        logger.info(f"MCP Call plot_missing_values successful for {dataset_path}")
        return json.dumps({"status": "success", "image_base64": b64_img}, indent=2)
    except Exception as e:
        logger.error(f"MCP Call plot_missing_values failed: {str(e)}")
        return json.dumps({"status": "error", "error": str(e)}, indent=2)

@mcp.tool()
def recommend_preprocessing(dataset_path: str) -> str:
    """
    Analyzes the dataset and recommends specific preprocessing steps based on data quality.
    
    Args:
        dataset_path (str): The file path to the CSV dataset.
        
    Returns:
        str: A JSON string containing preprocessing recommendations and explanations.
    """
    try:
        logger.info(f"MCP Call: recommend_preprocessing for {dataset_path}")
        df = pd.read_csv(dataset_path)
        result = p_recommend(df)
        logger.info(f"MCP Call recommend_preprocessing successful for {dataset_path}")
        return json.dumps({"status": "success", "result": result}, indent=2)
    except Exception as e:
        logger.error(f"MCP Call recommend_preprocessing failed: {str(e)}")
        return json.dumps({"status": "error", "error": str(e)}, indent=2)

if __name__ == "__main__":
    # Run the MCP server via standard stdio
    mcp.run()
