import pandas as pd
from typing import Dict, Any
from utils.logger import logger
from utils.context import AnalysisContext
from tools.profiler_tool import DatasetProfilerTool

class DatasetAnalystAgent:
    """
    An agent that specializes in analyzing datasets using specialized tools.
    Utilizes a unified AnalysisContext to build sequential, rule-based knowledge.
    """
    def __init__(self):
        pass

    def execute(self, df: pd.DataFrame, context: AnalysisContext) -> AnalysisContext:
        """
        Analyzes the given dataset to extract base statistics without LLM calls.

        Args:
            df (pd.DataFrame): The dataset to analyze.
            context (AnalysisContext): The shared execution context.

        Returns:
            AnalysisContext: The updated shared context.
        """
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame.")
            
        logger.info("DatasetAnalystAgent executing rule-based profile...")
        
        # Check if already computed to avoid redundant work
        if not context.dataset_profile:
            try:
                logger.info("Executing DatasetProfilerTool...")
                profiler = DatasetProfilerTool()
                context.dataset_profile = profiler.profile(df)
                logger.info("Dataset profiling state updated successfully.")
            except Exception as e:
                logger.error(f"Dataset profiling failed: {e}")
                raise
        else:
            logger.info("Dataset profile already exists in context. Skipping profiling.")
            
        return context
