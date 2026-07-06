import pandas as pd
from typing import Dict, Any
from utils.logger import logger

class DatasetProfilerTool:
    """
    A production-ready tool for profiling pandas DataFrames.
    """

    @staticmethod
    def profile(df: pd.DataFrame) -> Dict[str, Any]:
        """
        Profiles a pandas DataFrame to extract essential statistics and metadata.
        """
        logger.info("Starting Dataset Profiling...")
        
        # Handle invalid input gracefully
        if not isinstance(df, pd.DataFrame):
            logger.error(f"Invalid input type to profiler: {type(df).__name__}")
            raise TypeError(f"Invalid input type: Expected pandas.DataFrame, got {type(df).__name__}")

        # Handle empty datasets gracefully
        if df.empty:
            logger.warning("Dataset is empty. Returning default zero-metrics profile.")
            return {
                "dataset_shape": df.shape,
                "column_names": df.columns.tolist(),
                "data_types": df.dtypes.astype(str).to_dict(),
                "missing_values": {col: 0 for col in df.columns},
                "missing_percentage": {col: 0.0 for col in df.columns},
                "duplicate_rows": 0,
                "numerical_columns": df.select_dtypes(include=['number']).columns.tolist(),
                "categorical_columns": df.select_dtypes(exclude=['number']).columns.tolist(),
                "constant_columns": [],
                "high_cardinality_columns": [],
                "memory_usage": 0.0,
                "memory_usage_bytes": 0
            }

        try:
            # Calculate missing values
            missing_counts = df.isnull().sum()
            total_rows = len(df)
            missing_percentage = ((missing_counts / total_rows) * 100).round(2)

            # Categorize columns
            numerical_cols = df.select_dtypes(include=['number']).columns.tolist()
            categorical_cols = df.select_dtypes(exclude=['number']).columns.tolist()

            # Constant columns
            constant_columns = [col for col in df.columns if df[col].nunique() <= 1]
            
            # High cardinality columns (heuristic: object dtype with > 50 unique vals or > 50% unique)
            high_cardinality = []
            for col in categorical_cols:
                n_unique = df[col].nunique()
                if n_unique > 50 or (n_unique / total_rows) > 0.5:
                    high_cardinality.append(col)
                    
            # Build response
            mem_bytes = int(df.memory_usage(deep=True).sum())
            mem_mb = round(mem_bytes / (1024 * 1024), 2)
            
            profile_data = {
                "dataset_shape": df.shape,
                "column_names": df.columns.tolist(),
                "data_types": df.dtypes.astype(str).to_dict(),
                "missing_values": missing_counts.to_dict(),
                "missing_percentage": missing_percentage.to_dict(),
                "duplicate_rows": int(df.duplicated().sum()),
                "numerical_columns": numerical_cols,
                "categorical_columns": categorical_cols,
                "constant_columns": constant_columns,
                "high_cardinality_columns": high_cardinality,
                "memory_usage": mem_mb,
                "memory_usage_bytes": mem_bytes
            }
            
            logger.info(f"Dataset Profiling completed successfully. Shape: {df.shape}, Memory: {mem_mb} MB")
            return profile_data
            
        except Exception as e:
            logger.error(f"Error during dataset profiling: {e}")
            raise
