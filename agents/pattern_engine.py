import pandas as pd
from typing import Dict, Any, List, Optional, Callable
from utils.context import AnalysisContext
from agents.rules_engine import DatasetRule, DatasetRulesEngine # Import existing rules engine

class PatternRule:
    def __init__(
        self,
        name: str,
        problem_type: str,
        match_condition: Callable[[Dict[str, Any]], bool],
        preprocessing_overrides: Dict[str, List[str]] = None,
        algorithms: List[Dict[str, Any]] = None,
        evaluation_metrics: List[Dict[str, str]] = None,
        recommended_strategy: List[str] = None,
        priority: int = 100
    ):
        self.name = name
        self.problem_type = problem_type
        self.match_condition = match_condition
        self.preprocessing_overrides = preprocessing_overrides or {}
        self.algorithms = algorithms or []
        self.evaluation_metrics = evaluation_metrics or []
        self.recommended_strategy = recommended_strategy or []
        self.priority = priority

    def matches(self, pattern_context: Dict[str, Any]) -> bool:
        try:
            return self.match_condition(pattern_context)
        except Exception:
            return False

class PatternDetectionEngine:
    """
    Analyzes generic statistical characteristics of a dataset to detect patterns and generate a structured context.
    Also provides generalized pattern-based recommendations.
    """
    def __init__(self):
        self.pattern_rules = self._initialize_pattern_rules()
        self.dataset_rules_engine = DatasetRulesEngine()

    def _infer_domain(self, df: pd.DataFrame) -> str:
        cols = [str(c).lower() for c in df.columns]
        
        finance_keywords = ['price', 'cost', 'revenue', 'balance', 'credit', 'amount', 'transaction', 'tax', 'loan']
        health_keywords = ['patient', 'diagnosis', 'blood', 'glucose', 'bmi', 'disease', 'symptom', 'dose']
        marketing_keywords = ['campaign', 'click', 'conversion', 'impression', 'customer', 'churn']
        housing_keywords = ['sqft', 'lot', 'garage', 'neighborhood', 'bedroom', 'bath']
        
        counts = {
            'Finance': sum(1 for c in cols if any(k in c for k in finance_keywords)),
            'Healthcare': sum(1 for c in cols if any(k in c for k in health_keywords)),
            'Marketing': sum(1 for c in cols if any(k in c for k in marketing_keywords)),
            'Housing': sum(1 for c in cols if any(k in c for k in housing_keywords))
        }
        
        best_domain = max(counts.items(), key=lambda x: x[1])
        if best_domain[1] > 0:
            return best_domain[0]
        return "Generic Tabular"

    def analyze(self, df: pd.DataFrame, context: AnalysisContext) -> Dict[str, Any]:
        """
        Analyzes the dataset and context to build a structured pattern context.
        """
        pattern_context = {}
        
        # Domain
        pattern_context["domain"] = self._infer_domain(df)
        
        # Dimensions
        n_rows = len(df)
        pattern_context["rows"] = n_rows
        pattern_context["size_category"] = "Small" if n_rows < 1000 else ("Medium" if n_rows < 50000 else "Large")
        
        # Features
        dp = context.dataset_profile if context.dataset_profile else {}
        num_cols = len(dp.get("numerical_columns", []))
        cat_cols = len(dp.get("categorical_columns", []))
        pattern_context["numeric_features"] = num_cols
        pattern_context["categorical_features"] = cat_cols
        
        if cat_cols == 0 and num_cols > 0:
            pattern_context["feature_mix"] = "Numeric Only"
        elif num_cols == 0 and cat_cols > 0:
            pattern_context["feature_mix"] = "Categorical Only"
        else:
            pattern_context["feature_mix"] = "Mixed"
            
        # Quality
        missing = dp.get("missing_values", {})
        total_missing = sum(missing.values()) if isinstance(missing, dict) else 0
        if total_missing == 0:
            pattern_context["missing_values"] = "None"
        elif (total_missing / (max(1, n_rows) * max(1, len(df.columns)))) < 0.05:
            pattern_context["missing_values"] = "Low"
        else:
            pattern_context["missing_values"] = "Moderate/High"
            
        pattern_context["duplicate_rows"] = "Present" if dp.get("duplicate_rows", 0) > 0 else "None"
        
        eda = context.eda_results if context.eda_results else {}
        outliers = eda.get("outliers", {})
        pattern_context["outliers"] = "Expected" if len(outliers) > 0 else "Minimal"
        
        # Target/Problem Info
        ml = context.ml_results if context.ml_results else {}
        prob_type = ml.get("problem_type", "Unknown")
        target = ml.get("target_column", None)
        
        pattern_context["base_problem_type"] = prob_type
        
        class_imbalance = "None"
        if prob_type == "Classification" and target and target in df.columns:
            vc = df[target].value_counts()
            if not vc.empty:
                max_class = vc.max()
                min_class = vc.min()
                ratio = max_class / max(1, min_class)
                
                if ratio > 100:
                    class_imbalance = "Extreme"
                elif ratio > 10:
                    class_imbalance = "High"
                elif ratio > 3:
                    class_imbalance = "Moderate"
                else:
                    class_imbalance = "Mild"
                    
        pattern_context["class_imbalance"] = class_imbalance
        
        return pattern_context

    def _initialize_pattern_rules(self) -> List[PatternRule]:
        return [
            PatternRule(
                name="Imbalanced Anomaly Detection",
                problem_type="Anomaly Detection",
                match_condition=lambda pc: pc.get("class_imbalance") in ["High", "Extreme"] and pc.get("feature_mix") == "Numeric Only",
                preprocessing_overrides={
                    "feature_engineering": [
                        "Use Stratified Split for training and validation sets to ensure minority class is represented.",
                        "Apply class weights or SMOTE (on training data only) to handle extreme class imbalance.",
                        "Preserve anomalies; do not blindly remove outliers as they often represent the minority class."
                    ]
                },
                algorithms=[
                    {"name": "XGBoost Classifier", "confidence": "High", "reason": "Excellent at isolating sparse anomalies in numeric feature spaces.", "advantages": "High accuracy, native handling of sparse data.", "disadvantages": "Overfitting risk.", "performance": "Very High", "cost": "High"},
                    {"name": "LightGBM", "confidence": "High", "reason": "Fast and scalable for large, imbalanced tabular data.", "advantages": "Very fast, high performance.", "disadvantages": "Needs tuning.", "performance": "Very High", "cost": "Medium"},
                    {"name": "Isolation Forest", "confidence": "Medium", "reason": "Unsupervised anomaly detection can supplement supervised models when labels are extremely scarce.", "advantages": "Does not rely heavily on labels.", "disadvantages": "Hard to tune.", "performance": "Medium", "cost": "Low"}
                ],
                evaluation_metrics=[
                    {"metric": "PR-AUC", "reason": "Precision-Recall AUC is much more informative than ROC-AUC when the negative class is overwhelmingly large."},
                    {"metric": "Recall", "reason": "Crucial to detect as many true positives as possible."},
                    {"metric": "F1-Score", "reason": "Balances precision and recall."}
                ],
                recommended_strategy=[
                    "Preserve anomalies",
                    "Use Stratified Split",
                    "Apply class weights",
                    "Optimize for PR-AUC",
                    "Use tree-based ensemble models"
                ]
            ),
            PatternRule(
                name="High-Cardinality Mixed Regression",
                problem_type="Regression",
                match_condition=lambda pc: pc.get("base_problem_type") == "Regression" and pc.get("categorical_features", 0) > 5,
                preprocessing_overrides={
                    "encoding": [
                        "Use Target Encoding or CatBoost's native encoding for high-cardinality categorical features instead of One-Hot Encoding to avoid the curse of dimensionality."
                    ]
                },
                algorithms=[
                    {"name": "CatBoost Regressor", "confidence": "High", "reason": "Natively and effectively handles many categorical variables without preprocessing.", "advantages": "No manual encoding needed, high accuracy.", "disadvantages": "Slower training time.", "performance": "Very High", "cost": "High"},
                    {"name": "LightGBM Regressor", "confidence": "High", "reason": "Also handles categoricals well natively if cast to category dtype.", "advantages": "Fast training.", "disadvantages": "Can overfit small datasets.", "performance": "High", "cost": "Medium"}
                ],
                evaluation_metrics=[
                    {"metric": "RMSE", "reason": "Standard regression metric."},
                    {"metric": "MAE", "reason": "Use if there are heavy outliers in the target."}
                ],
                recommended_strategy=[
                    "Avoid generic One-Hot Encoding",
                    "Leverage native categorical support (CatBoost/LightGBM)",
                    "Check for extreme target outliers"
                ]
            )
        ]

    def evaluate_patterns(self, pattern_context: Dict[str, Any]) -> Optional[PatternRule]:
        import logging
        logger = logging.getLogger(__name__)
        
        matches = [rule for rule in self.pattern_rules if rule.matches(pattern_context)]
        if not matches:
            return None
            
        matches.sort(key=lambda r: r.priority, reverse=True)
        
        if len(matches) > 1:
            if matches[0].priority == matches[1].priority:
                names = [r.name for r in matches if r.priority == matches[0].priority]
                logger.warning(f"PatternRule conflict: Multiple rules matched with same priority ({matches[0].priority}): {names}. Using first match deterministically: {matches[0].name}")
                
        return matches[0]
