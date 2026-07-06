import pandas as pd
import numpy as np
from typing import Dict, Any
from utils.context import AnalysisContext
from utils.logger import logger

class EDAAgent:
    """
    An agent responsible for performing Exploratory Data Analysis (EDA) on datasets.
    Utilizes a shared AnalysisContext to build sequential, rule-based knowledge.
    """
    def __init__(self):
        pass
        
    def execute(self, df: pd.DataFrame, context: AnalysisContext) -> AnalysisContext:
        """
        Runs the EDA pipeline, extracting rule-based insights without LLM calls.
        """
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame.")
            
        logger.info("EDAAgent executing rule-based analysis...")
        
        if not context.eda_results:
            results = {}
            n_rows = len(df)
            
            # 1. Missing Summary
            missing = df.isnull().sum() if n_rows > 0 else pd.Series(dtype=int)
            results["missing_summary"] = missing[missing > 0].to_dict()
            
            # Identify columns using column_analyzer
            from tools.column_analyzer import categorize_columns
            col_cats = categorize_columns(df)
            numerical_cols = col_cats["numerical"]
            categorical_cols = col_cats["categorical"]
            
            # 2. Outliers (IQR) - Only on valid continuous numerical columns
            outliers = {}
            outlier_counts_for_quality = 0
            
            if n_rows > 0:
                for col in numerical_cols:
                    non_nulls = df[col].dropna()
                    if len(non_nulls) >= 5: # IQR requires at least some distribution
                        q1 = non_nulls.quantile(0.25)
                        q3 = non_nulls.quantile(0.75)
                        iqr = q3 - q1
                        if iqr > 0:
                            lower = q1 - 1.5 * iqr
                            upper = q3 + 1.5 * iqr
                            count = ((non_nulls < lower) | (non_nulls > upper)).sum()
                            if count > 0:
                                outlier_counts_for_quality += count
                                pct = round(count / n_rows * 100, 2)
                                outliers[col] = {
                                    "count": int(count),
                                    "percentage": pct,
                                    "suggestion": "Consider robust scaling or trimming if this feature is important."
                                }
            results["outliers"] = outliers
            
            # 3. Skewness
            skew_dict = {}
            if n_rows > 0 and len(numerical_cols) > 0:
                try:
                    skew_vals = df[numerical_cols].skew().fillna(0).to_dict()
                    skew_dict = {k: float(v) for k, v in skew_vals.items()}
                except Exception as e:
                    logger.warning(f"Failed to calculate skewness: {e}")
            results["skewness"] = skew_dict
            
            # 4. Distributions summary
            dist = {}
            if n_rows > 0:
                for col in numerical_cols:
                    non_nulls = df[col].dropna()
                    if not non_nulls.empty:
                        mean_val = non_nulls.mean()
                        std_val = non_nulls.std()
                        min_val = non_nulls.min()
                        max_val = non_nulls.max()
                        
                        dist[col] = {
                            "mean": float(mean_val) if pd.notnull(mean_val) else 0.0,
                            "std": float(std_val) if pd.notnull(std_val) else 0.0,
                            "min": float(min_val) if pd.notnull(min_val) else 0.0,
                            "max": float(max_val) if pd.notnull(max_val) else 0.0
                        }
                    else:
                        dist[col] = {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
            results["distributions"] = dist
            
            # 5. Feature Importance Candidates (Correlation with other features)
            corr_summary = {}
            highly_correlated = []
            if n_rows > 0 and len(numerical_cols) > 1:
                try:
                    corr_matrix = df[numerical_cols].corr().fillna(0)
                    if not corr_matrix.empty:
                        # Extract highly correlated pairs
                        for i in range(len(corr_matrix.columns)):
                            for j in range(i+1, len(corr_matrix.columns)):
                                val = corr_matrix.iloc[i, j]
                                if abs(val) > 0.8:
                                    highly_correlated.append(f"{corr_matrix.columns[i]} and {corr_matrix.columns[j]} ({val:.2f})")
                        
                        # Find strongest positive and negative correlations overall
                        corr_unstacked = corr_matrix.unstack()
                        corr_unstacked = corr_unstacked[corr_unstacked.index.get_level_values(0) != corr_unstacked.index.get_level_values(1)]
                        # Drop duplicate pairs
                        corr_unstacked = corr_unstacked.drop_duplicates()
                        
                        if not corr_unstacked.empty:
                            max_corr = corr_unstacked.max()
                            min_corr = corr_unstacked.min()
                            
                            max_pair = corr_unstacked.idxmax()
                            min_pair = corr_unstacked.idxmin()
                            
                            if abs(max_corr) >= 0.3:
                                corr_summary["strongest_positive"] = f"{max_pair[0]} & {max_pair[1]} ({max_corr:.2f})"
                            else:
                                corr_summary["strongest_positive"] = "None (|r| < 0.3)"
                                
                            if abs(min_corr) >= 0.3:
                                corr_summary["strongest_negative"] = f"{min_pair[0]} & {min_pair[1]} ({min_corr:.2f})"
                            else:
                                corr_summary["strongest_negative"] = "None (|r| < 0.3)"
                        else:
                            corr_summary["strongest_positive"] = "Not enough valid columns."
                            corr_summary["strongest_negative"] = "Not enough valid columns."

                except Exception as e:
                    logger.warning(f"Failed to calculate correlation: {e}")
            corr_summary["highly_correlated_pairs"] = highly_correlated
            results["correlation_summary"] = corr_summary
            
            # 6. Quality Score
            from utils.health_score import calculate_dataset_health
            score, rating = calculate_dataset_health(df)
            results["quality_score"] = score
            results["quality_rating"] = rating
                
            # 7. Deterministic Findings (Key Insights)
            findings = []
            
            if n_rows > 0:
                # Missing Value Insights
                for col, count in missing.items():
                    if count > 0:
                        pct = round((count / n_rows) * 100, 1)
                        if pct > 50:
                            findings.append(f"**{col}** contains {count} missing values (over {pct}%). Consider dropping this column.")
                        elif pct > 10:
                            findings.append(f"**{col}** contains {count} missing values ({pct}%). Imputation is required.")
                            
                # Skewness Insights
                for col, skew in skew_dict.items():
                    if abs(skew) > 1.5:
                        direction = "right-skewed" if skew > 0 else "left-skewed"
                        findings.append(f"**{col}** distribution is highly {direction}. Consider a log or power transformation.")
                
                # ID Columns
                for col in df.columns:
                    n_uniq = df[col].nunique()
                    if n_uniq == n_rows and n_rows > 50 and str(col).lower().endswith("id"):
                        findings.append(f"**{col}** behaves as an identifier and should not be used as a training feature.")
                
                # Correlation Insights
                if highly_correlated:
                    for pair in highly_correlated:
                        findings.append(f"**{pair}** are highly correlated (> 0.8). Consider dropping one to prevent multicollinearity.")
                
                duplicates = int(df.duplicated().sum())
                if duplicates > 0:
                    findings.append(f"Dataset contains {duplicates} duplicate rows. Consider removing them.")
                else:
                    findings.append("No duplicate rows detected.")
            else:
                findings.append("The dataset is empty. No findings can be computed.")
                
            # Categorical Insights
            cat_summary = []
            if n_rows > 0:
                for col in categorical_cols:
                    if col in df.columns:
                        n_unique = df[col].nunique()
                        if 1 < n_unique < 20:
                            val_counts = df[col].value_counts(normalize=True)
                            if not val_counts.empty:
                                top_val = val_counts.index[0]
                                top_pct = val_counts.iloc[0]
                                if top_pct > 0.5:
                                    cat_summary.append(f"Most '{col}' values are '{top_val}' ({round(top_pct*100, 1)}%).")
                                if top_pct > 0.8:
                                    cat_summary.append(f"'{col}' is highly imbalanced towards '{top_val}'.")
                                rare_pct = val_counts[val_counts < 0.05].sum()
                                if rare_pct > 0 and n_unique > 3:
                                    cat_summary.append(f"Rare categories in '{col}' account for {round(rare_pct*100, 1)}%; consider grouping them.")
            
            results["categorical_summary"] = cat_summary
            results["findings"] = findings
            
            context.eda_results = results
            logger.info(f"EDA Analysis completed. Generated {len(findings)} key findings. State updated.")
        else:
            logger.info("EDA results already exist in context. Skipping EDA.")
            
        return context
