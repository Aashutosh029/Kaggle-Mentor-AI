import pandas as pd
from typing import Dict, Any, List, Optional, Tuple

class DatasetRule:
    def __init__(
        self, 
        name: str, 
        problem_type: str, 
        identifying_columns: List[str], 
        preprocessing_overrides: Dict[str, List[str]] = None,
        algorithms: List[Dict[str, Any]] = None,
        evaluation_metrics: List[Dict[str, str]] = None,
        priority: int = 100
    ):
        self.name = name
        self.problem_type = problem_type
        # Lowercase for case-insensitive matching
        self.identifying_columns = [col.lower() for col in identifying_columns]
        self.preprocessing_overrides = preprocessing_overrides or {}
        self.algorithms = algorithms or []
        self.evaluation_metrics = evaluation_metrics or []
        self.priority = priority

    def matches(self, df: pd.DataFrame) -> bool:
        df_cols = [str(c).lower() for c in df.columns]
        
        # We consider it a match if a high percentage of identifying columns are present
        match_count = sum(1 for id_col in self.identifying_columns if id_col in df_cols)
        
        if len(self.identifying_columns) == 0:
            return False
            
        # Match if at least 80% of identifying columns match (or all if < 3)
        threshold = max(len(self.identifying_columns) - 1, 1) if len(self.identifying_columns) > 2 else len(self.identifying_columns)
        return match_count >= threshold


class DatasetRulesEngine:
    """
    Engine to identify known datasets and provide tailored preprocessing and modeling recommendations.
    """
    def __init__(self):
        self.rules = self._initialize_rules()

    def evaluate(self, df: pd.DataFrame) -> Optional[DatasetRule]:
        import logging
        logger = logging.getLogger(__name__)
        
        matches = [rule for rule in self.rules if rule.matches(df)]
        if not matches:
            return None
            
        # Sort by priority descending
        matches.sort(key=lambda r: r.priority, reverse=True)
        
        if len(matches) > 1:
            if matches[0].priority == matches[1].priority:
                names = [r.name for r in matches if r.priority == matches[0].priority]
                logger.warning(f"DatasetRule conflict: Multiple rules matched with same priority ({matches[0].priority}): {names}. Using first match deterministically: {matches[0].name}")
                
        return matches[0]

    def _initialize_rules(self) -> List[DatasetRule]:
        return [
            DatasetRule(
                name="Credit Card Fraud",
                problem_type="Fraud Detection",
                identifying_columns=["time", "amount", "class", "v1", "v2", "v28"],
                preprocessing_overrides={
                    "feature_engineering": [
                        "Do NOT convert the 'Time' column to datetime; it represents seconds elapsed between transactions.",
                        "Do NOT automatically remove outliers, as fraudulent transactions naturally appear as outliers.",
                        "Apply SMOTE (Synthetic Minority Over-sampling Technique) or class weights to handle severe class imbalance."
                    ]
                },
                algorithms=[
                    {"name": "XGBoost Classifier", "confidence": "High", "reason": "Excellent for highly imbalanced tabular data with complex interactions.", "advantages": "High accuracy, handles non-linearities.", "disadvantages": "Prone to overfitting if not tuned.", "performance": "Very High", "cost": "High"},
                    {"name": "LightGBM", "confidence": "High", "reason": "Faster than XGBoost and performs exceptionally well on large fraud datasets.", "advantages": "High performance, fast training.", "disadvantages": "Can overfit small datasets.", "performance": "Very High", "cost": "Medium"},
                    {"name": "Balanced Random Forest", "confidence": "Medium", "reason": "Random Forest modified to downsample the majority class for imbalanced data.", "advantages": "Robust, less tuning required.", "disadvantages": "Loses information from majority class.", "performance": "High", "cost": "Medium"}
                ],
                evaluation_metrics=[
                    {"metric": "PR-AUC (Precision-Recall AUC)", "reason": "Better than ROC-AUC for highly imbalanced datasets like Fraud where the positive class is rare."},
                    {"metric": "Recall", "reason": "Crucial to catch as many fraudulent transactions as possible (minimize false negatives)."},
                    {"metric": "F1-Score", "reason": "Balances precision and recall."}
                ]
            ),
            DatasetRule(
                name="Titanic Survival",
                problem_type="Passenger Survival Prediction",
                identifying_columns=["survived", "pclass", "sex", "age", "sibsp", "parch", "fare"],
                preprocessing_overrides={
                    "feature_engineering": [
                        "Extract titles (Mr, Mrs, Miss, etc.) from the 'Name' column to create a categorical 'Title' feature.",
                        "Combine 'SibSp' and 'Parch' (plus 1) to create a 'FamilySize' feature.",
                        "Create a binary 'CabinKnown' feature indicating if 'Cabin' is null or not.",
                        "Impute missing 'Age' values based on the median age of their respective 'Title' group."
                    ]
                },
                algorithms=[
                    {"name": "Random Forest Classifier", "confidence": "High", "reason": "Robust to outliers and non-linear relationships common in the Titanic dataset.", "advantages": "Provides feature importance.", "disadvantages": "Can overfit.", "performance": "High", "cost": "Medium"},
                    {"name": "Gradient Boosting (XGBoost/LightGBM)", "confidence": "High", "reason": "Often yields the best performance on Kaggle Titanic leaderboard.", "advantages": "High accuracy.", "disadvantages": "Requires tuning.", "performance": "Very High", "cost": "High"},
                    {"name": "Logistic Regression", "confidence": "Medium", "reason": "Good baseline model for understanding linear impacts of features like Sex and Pclass.", "advantages": "Interpretable.", "disadvantages": "Assumes linearity.", "performance": "Baseline", "cost": "Low"}
                ],
                evaluation_metrics=[
                    {"metric": "Accuracy", "reason": "Standard metric for Titanic dataset since classes are relatively balanced."},
                    {"metric": "ROC-AUC", "reason": "Good for evaluating the classifier's threshold tradeoffs."}
                ]
            ),
            DatasetRule(
                name="House Prices",
                problem_type="House Price Prediction",
                identifying_columns=["saleprice", "lotarea", "overallqual", "yearbuilt", "grlivarea"],
                preprocessing_overrides={
                    "feature_engineering": [
                        "Apply log1p transformation to the highly skewed target variable (SalePrice) and skewed numerical features.",
                        "Handle influential outliers in 'GrLivArea' (e.g., houses > 4000 sqft with low prices).",
                        "Create a 'TotalSF' feature by summing 'TotalBsmtSF', '1stFlrSF', and '2ndFlrSF'."
                    ],
                    "handling_missing": [
                        "Fill missing categorical features like 'PoolQC', 'MiscFeature', 'Alley' with 'None' as NA implies absence, not missing data."
                    ]
                },
                algorithms=[
                    {"name": "CatBoost Regressor", "confidence": "High", "reason": "Handles the many categorical variables in housing datasets exceptionally well natively.", "advantages": "No need for extensive one-hot encoding.", "disadvantages": "Slower training.", "performance": "Very High", "cost": "Medium"},
                    {"name": "XGBoost Regressor", "confidence": "High", "reason": "Excellent performance on tabular regression tasks.", "advantages": "High accuracy.", "disadvantages": "Requires encoding categorical features.", "performance": "Very High", "cost": "High"},
                    {"name": "Regularized Linear Regression (Lasso/Ridge)", "confidence": "Medium", "reason": "Lasso is great for feature selection among the many housing features.", "advantages": "Interpretable, prevents overfitting.", "disadvantages": "Assumes linear relationships.", "performance": "High", "cost": "Low"}
                ],
                evaluation_metrics=[
                    {"metric": "RMSE of log(SalePrice)", "reason": "Standard Kaggle evaluation metric for this dataset; penalizes relative errors rather than absolute errors."}
                ]
            ),
            DatasetRule(
                name="Iris",
                problem_type="Multi-class Classification",
                identifying_columns=["sepallengthcm", "sepalwidthcm", "petallengthcm", "petalwidthcm", "species"],
                preprocessing_overrides={},
                algorithms=[
                    {"name": "Logistic Regression", "confidence": "High", "reason": "The dataset is linearly separable (mostly), making simple models highly effective.", "advantages": "Fast, interpretable.", "disadvantages": "None for this dataset.", "performance": "High", "cost": "Low"},
                    {"name": "Decision Tree", "confidence": "High", "reason": "Simple and interpretable rules are sufficient for Iris.", "advantages": "Highly interpretable.", "disadvantages": "Can overfit if depth not limited.", "performance": "High", "cost": "Low"}
                ],
                evaluation_metrics=[
                    {"metric": "Accuracy", "reason": "Classes are perfectly balanced."}
                ]
            ),
            DatasetRule(
                name="Wine Quality",
                problem_type="Quality Prediction",
                identifying_columns=["fixed acidity", "volatile acidity", "citric acid", "residual sugar", "chlorides", "quality"],
                preprocessing_overrides={
                    "scaling": ["StandardScaler is highly recommended as feature scales vary significantly (e.g., sulfur dioxide vs acidity)."]
                },
                algorithms=[
                    {"name": "Random Forest", "confidence": "High", "reason": "Captures non-linear chemical interactions well.", "advantages": "Robust to outliers.", "disadvantages": "Harder to interpret than linear models.", "performance": "High", "cost": "Medium"},
                    {"name": "Support Vector Regressor (SVR)", "confidence": "Medium", "reason": "Works well on smaller datasets with scaled features.", "advantages": "Effective in high dimensional spaces.", "disadvantages": "Requires careful scaling.", "performance": "Medium", "cost": "Medium"}
                ],
                evaluation_metrics=[
                    {"metric": "RMSE / MAE", "reason": "If treating quality as continuous."},
                    {"metric": "Cohen's Kappa", "reason": "If treating quality as ordinal classes, measures agreement."}
                ]
            ),
            DatasetRule(
                name="Heart Disease",
                problem_type="Medical Diagnostics",
                identifying_columns=["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach"],
                preprocessing_overrides={
                    "feature_engineering": [
                        "Ensure categorical medical codes (cp, restecg, slope, thal) are properly treated as categorical, not continuous integers."
                    ]
                },
                algorithms=[
                    {"name": "Logistic Regression", "confidence": "High", "reason": "Medical domains require high interpretability. Logistic Regression provides clear odds ratios for risk factors.", "advantages": "Highly interpretable, fast.", "disadvantages": "May miss complex interactions.", "performance": "Good", "cost": "Low"},
                    {"name": "Random Forest", "confidence": "High", "reason": "Good balance of accuracy and feature importance.", "advantages": "Robust.", "disadvantages": "Black-box nature.", "performance": "High", "cost": "Medium"}
                ],
                evaluation_metrics=[
                    {"metric": "Recall (Sensitivity)", "reason": "In medical diagnostics, minimizing False Negatives (missing a disease) is critical."},
                    {"metric": "ROC-AUC", "reason": "Standard measure of diagnostic ability."}
                ]
            ),
            DatasetRule(
                name="Diabetes",
                problem_type="Medical Diagnostics",
                identifying_columns=["pregnancies", "glucose", "bloodpressure", "skinthickness", "insulin", "bmi", "outcome"],
                preprocessing_overrides={
                    "handling_missing": [
                        "Zero values in Glucose, BloodPressure, SkinThickness, Insulin, and BMI are physically impossible and should be treated as missing values (NaN) and imputed."
                    ]
                },
                algorithms=[
                    {"name": "Logistic Regression", "confidence": "High", "reason": "Interpretable baseline for medical data.", "advantages": "Provides risk odds.", "disadvantages": "Assumes linear impact.", "performance": "Good", "cost": "Low"},
                    {"name": "Gradient Boosting", "confidence": "High", "reason": "Often yields top accuracy on this dataset.", "advantages": "Handles non-linearities.", "disadvantages": "Requires tuning.", "performance": "High", "cost": "Medium"}
                ],
                evaluation_metrics=[
                    {"metric": "Recall", "reason": "Crucial to identify as many positive cases as possible."},
                    {"metric": "F1-Score", "reason": "Balances precision and recall."}
                ]
            ),
            DatasetRule(
                name="Breast Cancer",
                problem_type="Medical Diagnostics",
                identifying_columns=["radius_mean", "texture_mean", "perimeter_mean", "area_mean", "smoothness_mean", "diagnosis"],
                preprocessing_overrides={
                    "feature_engineering": [
                        "Many features are highly correlated (e.g., radius, perimeter, area). Consider PCA or dropping redundant features to reduce multicollinearity."
                    ],
                    "scaling": ["Standard scaling is essential, especially for distance-based models or regularization."]
                },
                algorithms=[
                    {"name": "Support Vector Machine (SVM)", "confidence": "High", "reason": "Highly effective for this dataset after proper scaling.", "advantages": "Maximizes margin between classes.", "disadvantages": "Sensitive to scaling.", "performance": "Very High", "cost": "Low"},
                    {"name": "Logistic Regression (with L1/L2 penalty)", "confidence": "High", "reason": "Performs very well and can perform feature selection (L1).", "advantages": "Interpretable.", "disadvantages": "Assumes linear separability.", "performance": "High", "cost": "Low"}
                ],
                evaluation_metrics=[
                    {"metric": "Recall", "reason": "Minimizing false negatives (missing cancer) is the absolute highest priority."},
                    {"metric": "F1-Score", "reason": "Overall performance metric."}
                ]
            ),
            DatasetRule(
                name="Adult Income",
                problem_type="Income Prediction",
                identifying_columns=["age", "workclass", "fnlwgt", "education", "marital-status", "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss", "hours-per-week"],
                preprocessing_overrides={
                    "feature_engineering": [
                        "Group infrequent categories in 'workclass' and 'occupation' into an 'Other' category.",
                        "'education' and 'education-num' are perfectly correlated; drop 'education' to avoid redundancy."
                    ]
                },
                algorithms=[
                    {"name": "LightGBM", "confidence": "High", "reason": "Handles large datasets with many categorical features efficiently.", "advantages": "Fast, high accuracy.", "disadvantages": "Can overfit.", "performance": "Very High", "cost": "Medium"},
                    {"name": "XGBoost", "confidence": "High", "reason": "State-of-the-art for tabular data.", "advantages": "High accuracy.", "disadvantages": "Requires one-hot encoding.", "performance": "Very High", "cost": "High"}
                ],
                evaluation_metrics=[
                    {"metric": "Accuracy", "reason": "General performance metric."},
                    {"metric": "ROC-AUC", "reason": "Evaluates performance across thresholds."}
                ]
            ),
            DatasetRule(
                name="Bank Marketing",
                problem_type="Customer Conversion Prediction",
                identifying_columns=["age", "job", "marital", "education", "default", "balance", "housing", "loan", "contact", "day", "month", "duration", "campaign"],
                preprocessing_overrides={
                    "feature_engineering": [
                        "WARNING: The 'duration' feature highly affects the target (e.g., if duration=0 then y='no'). This is not known before a call is performed. For a realistic predictive model, 'duration' should be dropped."
                    ]
                },
                algorithms=[
                    {"name": "Random Forest", "confidence": "High", "reason": "Handles the mix of numerical and categorical data well.", "advantages": "Robust to outliers.", "disadvantages": "Can be slow to train.", "performance": "High", "cost": "Medium"},
                    {"name": "Gradient Boosting (XGBoost/LightGBM)", "confidence": "High", "reason": "Top performers for structured tabular datasets.", "advantages": "High accuracy.", "disadvantages": "Requires tuning.", "performance": "Very High", "cost": "High"}
                ],
                evaluation_metrics=[
                    {"metric": "PR-AUC", "reason": "The dataset is typically imbalanced (few successes). PR-AUC is more informative than ROC-AUC here."},
                    {"metric": "F1-Score", "reason": "Balances precision (don't waste time on unlikely customers) and recall (find all potential customers)."}
                ]
            )
        ]
