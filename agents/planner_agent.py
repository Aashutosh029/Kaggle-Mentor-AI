import json
import pandas as pd
from typing import Dict, Any
from utils.logger import logger
from utils.context import AnalysisContext
from ai_engine.engine import engine
from tools.nlp_detector import is_nlp_dataset

class AIPlannerAgent:
    """
    An agent that executes before the main analysis pipeline.
    It extracts lightweight metadata and asks the AI to construct an execution plan.
    """
    def __init__(self):
        pass

    def _get_lightweight_metadata(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Extracts minimal dataset information without sending raw data to the LLM."""
        shape = df.shape
        cols = list(df.columns)
        dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}
        
        n_rows = len(df)
        if n_rows > 0:
            missing = (df.isnull().sum() / n_rows * 100).round(2).to_dict()
        else:
            missing = {col: 0.0 for col in df.columns}
            
        dataset_type = "NLP" if is_nlp_dataset(df) else "Tabular"
        candidate_target = cols[-1] if len(cols) > 0 else "None"
        
        return {
            "dataset_shape": shape,
            "column_names": cols,
            "data_types": dtypes,
            "missing_value_summary": missing,
            "detected_dataset_type": dataset_type,
            "candidate_target_column": candidate_target
        }

    def _generate_fallback_plan(self) -> Dict[str, Any]:
        """Deterministic rule-based fallback plan if AI fails."""
        return {
            "execution_order": ["dataset_analyst", "eda_analyst", "ml_advisor"],
            "reasoning": "Deterministic fallback plan mirroring default concurrent execution."
        }

    def execute(self, df: pd.DataFrame, context: AnalysisContext) -> AnalysisContext:
        """
        Executes the planning stage.
        """
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame.")
            
        logger.info("AI Planner started.")
        metadata = self._get_lightweight_metadata(df)
        
        prompt = f"""
You are an expert Data Science Architect planning an automated analysis pipeline.
I am analyzing a dataset with the following lightweight metadata:
{json.dumps(metadata, indent=2)}

We have three available analysis agents in our pipeline:
1. "dataset_analyst": Computes basic profiling (shape, memory, datatypes, missing values).
2. "eda_analyst": Computes correlations, outliers, and distributions.
3. "ml_advisor": Recommends machine learning models and preprocessing.

Given this dataset, generate a structured analysis plan specifying the `execution_order` of these agents as a list of strings, and your `reasoning`.

IMPORTANT: Your response MUST be valid JSON and exactly match this schema:
{{
  "execution_order": ["dataset_analyst", "eda_analyst", "ml_advisor"],
  "reasoning": "Explain why this order was chosen."
}}
Return ONLY the raw JSON object, without Markdown code blocks or any other text.
"""
        provider_name = engine.get_provider().__class__.__name__
        logger.info(f"AI Planner requesting plan from AI Provider: {provider_name}")
        
        plan = None
        planner_source = "Rule-Based (Fallback)"
        
        try:
            response = engine.generate(prompt)
            
            # Clean possible markdown formatting
            cleaned = response.strip()
            if cleaned.startswith("```json"):
                cleaned = cleaned[7:]
            elif cleaned.startswith("```"):
                cleaned = cleaned[3:]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            cleaned = cleaned.strip()
            
            plan = json.loads(cleaned)
            if "execution_order" in plan and isinstance(plan["execution_order"], list):
                planner_source = f"AI ({provider_name})"
                logger.info(f"AI Planner successfully generated plan via AI: {plan['execution_order']}")
            else:
                raise ValueError("Invalid plan structure received from AI.")
                
        except Exception as e:
            logger.error(f"AI Planner fallback activation: Failed to generate or parse AI plan. Error: {e}")
            plan = self._generate_fallback_plan()
            
        context.analysis_plan = {
            "plan": plan,
            "planner_source": planner_source,
            "metadata_used": metadata
        }
        
        logger.info(f"AI Planner generated plan: {json.dumps(plan)}")
        return context
