"""
Coordinator Agent Module.
"""
from typing import Any, Dict
import pandas as pd
from agents.planner_agent import AIPlannerAgent
from agents.dataset_agent import DatasetAnalystAgent
from agents.eda_agent import EDAAgent
from agents.ml_advisor_agent import MLAdvisorAgent
from utils.logger import logger
from utils.context import AnalysisContext
from ai_engine.engine import engine

class CoordinatorAgent:
    """
    Production-ready Coordinator Agent that receives a dataset and orchestrates
    a dynamic execution workflow among specialized agents using AnalysisContext.
    """
    def __init__(self, data: pd.DataFrame):
        self.data = data
        self.planner_agent = AIPlannerAgent()
        self.dataset_agent = DatasetAnalystAgent()
        self.eda_agent = EDAAgent()
        self.ml_agent = MLAdvisorAgent()

    def run_workflow_generator(self):
        logger.info("Starting AnalysisContext execution workflow...")
        context = AnalysisContext()
        
        try:
            # 1. AI Planner Stage
            yield "AI Planner", "Running..."
            logger.info("Invoking AIPlannerAgent...")
            try:
                context = self.planner_agent.execute(self.data, context)
                yield "AI Planner", "Completed"
            except Exception as e:
                logger.error(f"AIPlannerAgent failed: {e}")
                context.metadata["planner_error"] = str(e)
                yield "AI Planner", "Failed"
                
            # Get execution order from the plan
            plan_obj = context.analysis_plan.get("plan", {})
            execution_order = plan_obj.get("execution_order", [])
            if not execution_order:
                # Fallback if somehow the plan is empty
                execution_order = ["dataset_analyst", "eda_analyst", "ml_advisor"]
                
            logger.info(f"Coordinator executing agents in order: {execution_order}")
            
            # Execute dynamically based on plan
            for agent_name in execution_order:
                if agent_name == "dataset_analyst":
                    yield "Dataset Agent", "Running..."
                    try:
                        self.dataset_agent.execute(self.data, context)
                        yield "Dataset Agent", "Completed"
                    except Exception as e:
                        logger.error(f"DatasetAnalystAgent failed: {e}")
                        context.metadata["dataset_agent_error"] = str(e)
                        yield "Dataset Agent", "Failed"
                        
                elif agent_name == "eda_analyst":
                    yield "EDA Agent", "Running..."
                    try:
                        self.eda_agent.execute(self.data, context)
                        yield "EDA Agent", "Completed"
                    except Exception as e:
                        logger.error(f"EDAAgent failed: {e}")
                        context.metadata["eda_agent_error"] = str(e)
                        yield "EDA Agent", "Failed"
                        
                elif agent_name == "ml_advisor":
                    yield "ML Advisor", "Running..."
                    try:
                        context = self.ml_agent.execute(self.data, context)
                        yield "ML Advisor", "Completed"
                    except Exception as e:
                        logger.error(f"MLAdvisorAgent failed: {e}")
                        context.metadata["ml_agent_error"] = str(e)
                        yield "ML Advisor", "Failed"
                        
            # Finalizing Context
            logger.info("Skipping AIEngine final report generation during coordination (deferred to UI).")
            context.metadata["final_report"] = "Final report generation deferred to UI."
            
        except Exception as e:
            logger.error(f"Error executing workflow coordinator loop: {e}")
            context.metadata["error"] = str(e)
            
        # Return a dictionary compatible with existing UI logic
        final_dict = {
            "dataset_analysis": {"results": context.dataset_profile or {}, "reasoning": context.metadata.get("final_report", "")},
            "eda_analysis": context.eda_results or {},
            "ml_recommendation": {
                "suggested_target_column": context.ml_results.get("target_column") if context.ml_results else "Not specified",
                "problem_type": context.ml_results.get("problem_type") if context.ml_results else "Unknown",
                "recommended_preprocessing": context.preprocessing or {},
                "recommended_algorithms": context.recommendations.get("algorithms", []) if context.recommendations else []
            },
            "context_object": context
        }
            
        yield "Done", final_dict

    def run_workflow(self) -> Dict[str, Any]:
        final_result = {}
        for step, state in self.run_workflow_generator():
            if step == "Done":
                final_result = state
        return final_result

    def coordinate(self, user_query: str = "") -> Dict[str, Any]:
        return {"results": self.run_workflow()}
