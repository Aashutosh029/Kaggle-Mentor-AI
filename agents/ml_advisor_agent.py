import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from utils.context import AnalysisContext
from utils.logger import logger
from agents.pattern_engine import PatternDetectionEngine
from utils.preprocessing_rules import PreprocessingRules

class MLAdvisorAgent:
    """
    An agent responsible for providing Machine Learning advice based on rule-based logic.
    Utilizes a shared AnalysisContext to build sequential knowledge.
    """
    def __init__(self):
        self.pattern_engine = PatternDetectionEngine()

    def _suggest_target(self, df: pd.DataFrame, context: AnalysisContext) -> Tuple[Optional[str], str]:
        if df.empty or len(df.columns) < 2:
            return "Not specified", "Dataset is too small to determine a target."
            
        # 1. Existing user selection
        user_target = context.metadata.get('target_column') if context else None
        if user_target and user_target in df.columns:
            return user_target, f"Using manually specified target column: '{user_target}'"
            
        columns = [str(col).lower() for col in df.columns]
        target_keywords = ['target', 'label', 'class', 'outcome', 'survived', 'price', 'saleprice', 'diagnosis', 'species', 'churn', 'default']
        
        # 2. Common names (Exact Match)
        for original_col, lower_col in zip(df.columns, columns):
            if lower_col in target_keywords:
                return original_col, f"Exact match found for typical target keyword: '{lower_col}'"
                
        # 2. Common names (Partial Match)
        for keyword in target_keywords:
            for original_col, lower_col in zip(df.columns, columns):
                if keyword in lower_col:
                    return original_col, f"Column '{original_col}' contains target keyword '{keyword}'"
                    
        # 3. Binary categorical columns
        cat_cols = df.select_dtypes(exclude=['number']).columns
        for col in cat_cols:
            if df[col].nunique() == 2:
                return col, f"Guessed target based on binary categorical column: '{col}'"
                
        # 4. Last column heuristic
        last_col = df.columns[-1]
        return last_col, f"No typical target keywords found. Defaulted to the last column in the dataset: '{last_col}'"

    def _determine_problem_type(self, df: pd.DataFrame, target: str) -> Tuple[str, str]:
        if not target or target not in df.columns or target == "Not specified":
            return "Clustering", "No valid target column identified for supervised learning."
        
        series = df[target].dropna()
        if len(series) == 0:
            return "Clustering", f"Target '{target}' has no non-null values. Defaulting to clustering."
            
        unique_vals = series.nunique()
        if unique_vals <= 1:
            return "Single-Class Classification", f"Target '{target}' has only one unique value ({unique_vals}). A supervised classification model cannot learn to distinguish classes from a single class label."
            
        if series.dtype == 'object' or isinstance(series.dtype, pd.CategoricalDtype):
            return "Classification", f"Target '{target}' is categorical (non-numeric)."
            
        if unique_vals < 20 and len(df) > 50:
            return "Classification", f"Target '{target}' is numeric but has very few unique values ({unique_vals}), suggesting discrete classes."
            
        return "Regression", f"Target '{target}' is numeric with a wide continuous range of values."

    def execute(self, df: pd.DataFrame, context: AnalysisContext) -> AnalysisContext:
        """
        Runs the full ML advisory pipeline, extracting rule-based insights.
        """
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame.")
            
        logger.info("MLAdvisorAgent executing rule-based recommendations...")
        
        if df.empty or len(df.columns) < 2:
            logger.warning("Dataset is empty or has less than 2 columns. ML Advisor aborting.")
            if not context.ml_results:
                context.ml_results = {
                    "problem_type": "Insufficient Data",
                    "problem_reason": "Dataset requires at least 2 columns and 1 row for machine learning."
                }
            return context
        
        if not context.ml_results:
            target, target_reason = self._suggest_target(df, context)
            logger.info(f"MLAdvisor: Target column detected as '{target}'. Reason: {target_reason}")
            
            prob_type, prob_reason = self._determine_problem_type(df, target)
            logger.info(f"MLAdvisor: Problem type determined as '{prob_type}'. Reason: {prob_reason}")
            
            context.ml_results = {
                "base_problem_type": prob_type,
                "problem_type": prob_type,
                "problem_reason": prob_reason,
                "target_column": target,
                "target_reason": target_reason
            }
            
            # Extract generic patterns
            pattern_context = self.pattern_engine.analyze(df, context)
            context.pattern_context = pattern_context
            
            # Check for specific dataset rules (Priority 1)
            active_rule = self.pattern_engine.dataset_rules_engine.evaluate(df)
            rule_type = "Exact Dataset Rule"
            
            # Fallback to Pattern rules (Priority 2)
            if not active_rule:
                active_rule = self.pattern_engine.evaluate_patterns(pattern_context)
                rule_type = "Pattern Rule"
            
            if active_rule:
                logger.info(f"Applied {rule_type}: {active_rule.name} (Priority: {active_rule.priority})")
                context.ml_results["problem_type"] = active_rule.problem_type
                context.ml_results["problem_reason"] = f"Identified by {rule_type}: {active_rule.name}"
                pattern_context["active_pattern_name"] = active_rule.name
                pattern_context["active_pattern_priority"] = active_rule.priority
            
            # Preprocessing & Feature Engineering
            prep = {"handling_missing": [], "encoding": [], "scaling": [], "feature_engineering": []}
            
            n_rows = len(df)
            n_cols = len(df.columns)
            
            # Tiny Dataset warning
            if n_rows < 10:
                prep["feature_engineering"].append(f"⚠️ Dataset is extremely small ({n_rows} rows). Avoid complex models like XGBoost to prevent overfitting. Simple heuristics or rule-based models are recommended.")
            
            # High dimensional warning
            if n_cols > 100 or (n_rows > 0 and n_cols > n_rows):
                prep["feature_engineering"].append(f"⚠️ High-dimensional data detected ({n_cols} features vs {n_rows} rows). Apply feature selection or PCA/L1-regularization (Lasso) to prevent curse of dimensionality.")
            
            # Target imbalance check
            if prob_type == "Classification" and target in df.columns and n_rows > 10:
                vc = df[target].value_counts()
                if not vc.empty:
                    max_class = vc.max()
                    min_class = vc.min()
                    if min_class == 0 or (max_class / max(1, min_class)) > 9.0:
                        prep["feature_engineering"].append("⚠️ Highly imbalanced target class detected. Consider using SMOTE (Synthetic Minority Over-sampling Technique) or class weight adjustment in models.")

            if context.dataset_profile:
                dp = context.dataset_profile
                missing_vals = dp.get("missing_values", {})
                total_missing = sum(missing_vals.values()) if isinstance(missing_vals, dict) else 0
                
                if total_missing > 0:
                    prep["handling_missing"].extend(PreprocessingRules.get_missing_values_advice()[1:]) # Skip dropping threshold here
                
                cat_cols = dp.get("categorical_columns", [])
                if len(cat_cols) > 0:
                    prep["encoding"].extend(PreprocessingRules.get_encoding_advice())
                    
                num_cols = dp.get("numerical_columns", [])
                if len(num_cols) > 0:
                    prep["scaling"].extend(PreprocessingRules.get_scaling_advice())
                    
                # Feature engineering suggestions
                columns_lower = [str(c).lower() for c in df.columns]
                if "id" in columns_lower:
                    prep["feature_engineering"].append("Drop identifier columns (e.g., ID) as they carry no predictive signal.")
                
                if "name" in columns_lower:
                    prep["feature_engineering"].append("Extract titles (Mr, Mrs, Miss, etc.) from the 'Name' column to create a categorical 'Title' feature.")
                
                if "sibsp" in columns_lower and "parch" in columns_lower:
                    prep["feature_engineering"].append("Combine 'SibSp' and 'Parch' (plus 1) to create a 'FamilySize' feature.")
                
                if "cabin" in columns_lower:
                    prep["feature_engineering"].append("Create a binary 'CabinKnown' feature indicating if 'Cabin' is null or not.")
                    
                if "ticket" in columns_lower:
                    prep["feature_engineering"].append("Extract ticket frequency (how many people share the same ticket) as a proxy for group travel.")
                
                date_cols = df.select_dtypes(include=['datetime', 'datetimetz']).columns.tolist()
                for dc in date_cols:
                    prep["feature_engineering"].append(f"Extract Year, Month, Day, and DayOfWeek from datetime column '{dc}'.")
                
                for col in df.columns:
                    col_lower = str(col).lower()
                    if ("date" in col_lower or "time" in col_lower) and col not in date_cols:
                        prep["feature_engineering"].append(f"Convert '{col}' to datetime and extract Year, Month, Day, and DayOfWeek.")
                
                if len(num_cols) > 1:
                    prep["feature_engineering"].append("Consider creating interaction features between highly correlated numerical variables.")
            
            # Apply Rule-Specific Preprocessing Overrides
            if active_rule and active_rule.preprocessing_overrides:
                for k, v in active_rule.preprocessing_overrides.items():
                    if k in prep:
                        prep[k].extend(v)
                    else:
                        prep[k] = v
                        
            context.preprocessing = prep
            
            # Recommendations
            rec = {"algorithms": [], "evaluation_metrics": [], "strategy": []}
            
            if active_rule and (active_rule.algorithms or active_rule.evaluation_metrics or active_rule.recommended_strategy):
                if active_rule.algorithms:
                    rec["algorithms"] = active_rule.algorithms
                if active_rule.evaluation_metrics:
                    rec["evaluation_metrics"] = active_rule.evaluation_metrics
                if getattr(active_rule, 'recommended_strategy', None):
                    rec["strategy"] = active_rule.recommended_strategy
            elif n_rows < 10:
                # Tiny dataset recommendation override
                rec["algorithms"] = [
                    {
                        "name": "Decision Tree Classifier/Regressor (Max Depth = 2)",
                        "confidence": "High",
                        "reason": "Extremely small dataset limits model learning capacity. Simple shallow trees minimize overfitting.",
                        "advantages": "Interpretable, fast, immune to scaling, hard to overfit with small depth.",
                        "disadvantages": "High variance; cannot generalize well without more samples.",
                        "performance": "Baseline",
                        "cost": "Low"
                    },
                    {
                        "name": "Naive Bayes (Classification Only)",
                        "confidence": "Medium",
                        "reason": "Works well with small datasets if feature independence holds.",
                        "advantages": "Very fast, handles small sample sizes robustly.",
                        "disadvantages": "Assumes strong feature independence.",
                        "performance": "Medium",
                        "cost": "Low"
                    }
                ]
                rec["evaluation_metrics"] = [
                    {"metric": "Leave-One-Out Cross-Validation (LOOCV)", "reason": "Standard k-fold cross-validation is unstable with < 10 samples."},
                    {"metric": "Accuracy / MAE", "reason": "Basic baseline metrics to verify initial feasibility."}
                ]
            elif prob_type == "Single-Class Classification":
                rec["algorithms"] = [
                    {
                        "name": "Dummy Classifier",
                        "confidence": "High",
                        "reason": "Since the target has only one unique class, standard classifiers cannot learn patterns.",
                        "advantages": "Simplest baseline that always predicts the majority class.",
                        "disadvantages": "Cannot predict any other class.",
                        "performance": "Baseline",
                        "cost": "Low"
                    }
                ]
                rec["evaluation_metrics"] = [
                    {"metric": "Collect More Data", "reason": "Ensure you have at least two classes to train a classifier."}
                ]
            elif prob_type == "Classification":
                rec["algorithms"] = [
                    {
                        "name": "Random Forest Classifier",
                        "confidence": "High",
                        "reason": "Handles nonlinear tabular data exceptionally well without massive tuning.",
                        "advantages": "Robust to missing values and outliers; provides feature importance.",
                        "disadvantages": "Can be computationally heavy; prone to overfit noisy datasets.",
                        "performance": "High",
                        "cost": "Medium"
                    },
                    {
                        "name": "XGBoost Classifier",
                        "confidence": "High",
                        "reason": "State-of-the-art gradient boosting for tabular structured data.",
                        "advantages": "Extremely accurate; handles missing data natively.",
                        "disadvantages": "Requires careful hyperparameter tuning; less interpretable.",
                        "performance": "Very High",
                        "cost": "High"
                    },
                    {
                        "name": "Logistic Regression",
                        "confidence": "Medium",
                        "reason": "Great interpretable baseline for linearly separable problems.",
                        "advantages": "Fast training; highly interpretable coefficients.",
                        "disadvantages": "Cannot capture complex non-linear relationships.",
                        "performance": "Baseline",
                        "cost": "Low"
                    }
                ]
                
                # Check for class imbalance to prioritize metrics
                is_imbalanced = any("imbalanced" in s.lower() for s in prep.get("feature_engineering", []))
                if is_imbalanced:
                    rec["evaluation_metrics"] = [
                        {"metric": "F1-Score / PR-AUC", "reason": "Balances precision and recall, crucial since highly imbalanced target was detected."},
                        {"metric": "ROC-AUC", "reason": "Measures model's class separation capability independent of classification threshold."},
                        {"metric": "Balanced Accuracy", "reason": "Accounts for class imbalance by averaging recall per class."}
                    ]
                else:
                    rec["evaluation_metrics"] = [
                        {"metric": "F1-Score", "reason": "Balances precision and recall, crucial for imbalanced datasets."},
                        {"metric": "ROC-AUC", "reason": "Measures the model's ability to distinguish between classes independent of threshold."},
                        {"metric": "Accuracy", "reason": "Simple baseline metric, but dangerous if classes are imbalanced."}
                    ]
            elif prob_type == "Regression":
                rec["algorithms"] = [
                    {
                        "name": "Random Forest Regressor",
                        "confidence": "High",
                        "reason": "Captures complex non-linear patterns reliably.",
                        "advantages": "Requires minimal scaling; handles non-linearities natively.",
                        "disadvantages": "Cannot extrapolate outside of training data range.",
                        "performance": "High",
                        "cost": "Medium"
                    },
                    {
                        "name": "XGBoost Regressor",
                        "confidence": "High",
                        "reason": "Industry standard for tabular regression tasks.",
                        "advantages": "High predictive accuracy; handles missing values.",
                        "disadvantages": "Susceptible to overfitting if not tuned properly.",
                        "performance": "Very High",
                        "cost": "High"
                    },
                    {
                        "name": "Linear Regression",
                        "confidence": "Medium",
                        "reason": "Interpretable baseline algorithm.",
                        "advantages": "Extremely fast; easy to explain coefficients.",
                        "disadvantages": "Assumes linear relationship; sensitive to outliers.",
                        "performance": "Baseline",
                        "cost": "Low"
                    }
                ]
                rec["evaluation_metrics"] = [
                    {"metric": "RMSE (Root Mean Squared Error)", "reason": "Penalizes large errors heavily; great for understanding variance."},
                    {"metric": "MAE (Mean Absolute Error)", "reason": "More robust to extreme outliers than RMSE."},
                    {"metric": "R-Squared (R²)", "reason": "Explains the proportion of variance captured by the model."}
                ]
            else:
                rec["algorithms"] = [
                    {
                        "name": "K-Means Clustering",
                        "confidence": "High",
                        "reason": "Standard baseline for partitioning data into k groups.",
                        "advantages": "Fast and scalable.",
                        "disadvantages": "Assumes spherical clusters; requires specifying k in advance.",
                        "performance": "Baseline",
                        "cost": "Low"
                    },
                    {
                        "name": "DBSCAN",
                        "confidence": "Medium",
                        "reason": "Density-based spatial clustering.",
                        "advantages": "Does not require specifying k; handles noise/outliers well.",
                        "disadvantages": "Struggles with varying density clusters.",
                        "performance": "High",
                        "cost": "Medium"
                    }
                ]
                rec["evaluation_metrics"] = [
                    {"metric": "Silhouette Score", "reason": "Measures how similar an object is to its own cluster compared to others."},
                    {"metric": "Davies-Bouldin Index", "reason": "Evaluates intra-cluster similarity vs inter-cluster differences."}
                ]
            
            # Deduplicate preprocessing
            for k in list(context.preprocessing.keys()):
                if isinstance(context.preprocessing[k], list):
                    context.preprocessing[k] = list(dict.fromkeys(context.preprocessing[k]))
            
            # Deduplicate algorithms (by name)
            if "algorithms" in rec:
                seen_algs = set()
                dedup_algs = []
                for alg in rec["algorithms"]:
                    if alg["name"] not in seen_algs:
                        seen_algs.add(alg["name"])
                        dedup_algs.append(alg)
                rec["algorithms"] = dedup_algs
                
            # Deduplicate evaluation metrics (by metric name)
            if "evaluation_metrics" in rec:
                seen_metrics = set()
                dedup_metrics = []
                for m in rec["evaluation_metrics"]:
                    if m["metric"] not in seen_metrics:
                        seen_metrics.add(m["metric"])
                        dedup_metrics.append(m)
                rec["evaluation_metrics"] = dedup_metrics
                
            # Deduplicate strategy
            if "strategy" in rec and isinstance(rec["strategy"], list):
                rec["strategy"] = list(dict.fromkeys(rec["strategy"]))
            
            context.recommendations = rec
            logger.info("MLAdvisor: Recommendations successfully generated and populated into shared context.")
        else:
            logger.info("MLAdvisor: Results already exist in context. Skipping execution.")
            
        return context
