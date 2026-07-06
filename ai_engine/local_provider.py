import logging
import json
from typing import Optional
from ai_engine.base_provider import AIEngineProvider
from utils.context import AnalysisContext

logger = logging.getLogger(__name__)

class LocalProvider(AIEngineProvider):
    """
    A rule-based local provider for fallback or local-only mode.
    Returns a markdown report strictly based on the structured AnalysisContext, without using an LLM.
    """
    def __init__(self):
        pass

    def generate(self, prompt: str, context: Optional[AnalysisContext] = None) -> str:
        logger.info(f"Using Local Rule-Based Provider for prompt: {prompt}")
        
        if not context:
            return "### ⚠️ Local Mode Error\n\nNo AnalysisContext provided. Cannot generate report in Local mode."

        if prompt == "dataset":
            return self._generate_dataset_report(context)
        elif prompt == "eda":
            return self._generate_eda_report(context)
        elif prompt == "ml":
            return self._generate_ml_report(context)
        else:
            return self._generate_full_report(context)

    def _generate_dataset_report(self, context: AnalysisContext) -> str:
        report_sections = []
        dp = context.dataset_profile
        if dp:
            report_sections.append("## Dataset Summary")
            shape = dp.get('dataset_shape', (0, 0))
            report_sections.append(f"- **Dataset Size**: {shape[0]} rows × {shape[1]} columns")
            
            ml = context.ml_results
            prob_type = ml.get('problem_type', 'Unknown') if ml else 'Unknown'
            target_col = ml.get('target_column', 'Unknown') if ml else 'Unknown'
            report_sections.append(f"- **Problem Type**: {prob_type}")
            report_sections.append(f"- **Target Column**: {target_col}")
            
            report_sections.append("\n## Data Quality")
            missing_vals = dp.get("missing_values", {})
            total_missing = sum(missing_vals.values()) if isinstance(missing_vals, dict) else 0
            report_sections.append(f"- **Missing Values**: {total_missing} missing cells")
            report_sections.append(f"- **Duplicates**: {dp.get('duplicate_rows', 0)} duplicate rows")
            
            # Detect main concern
            concerns = []
            if total_missing > 0:
                concerns.append("missing values")
            if dp.get('duplicate_rows', 0) > 0:
                concerns.append("duplicates")
            if dp.get('constant_columns'):
                concerns.append("constant columns")
            main_concern = ", ".join(concerns) if concerns else "None"
            report_sections.append(f"- **Main Concern**: {main_concern}")
            
            report_sections.append("\n## Key Insights")
            report_sections.append("- Analyzed dataset schema and shape details.")
            if len(dp.get('categorical_columns', [])) > 0:
                report_sections.append(f"- Found {len(dp.get('categorical_columns', []))} categorical columns requiring encoding.")
            if len(dp.get('numerical_columns', [])) > 0:
                report_sections.append(f"- Found {len(dp.get('numerical_columns', []))} numerical columns available for modeling.")
                
            report_sections.append("\n## Recommendations")
            report_sections.append("- Handle any missing values using imputation rules.")
            if dp.get('constant_columns'):
                report_sections.append("- Exclude constant columns since they carry no variance.")
            report_sections.append("- Proceed to Exploratory Data Analysis to visualize distributions.")
        else:
            return "No dataset profile available to generate local report."
        return "\n".join(report_sections)

    def _generate_eda_report(self, context: AnalysisContext) -> str:
        report_sections = []
        eda = context.eda_results
        if eda:
            report_sections.append("### 📈 Exploratory Data Analysis Insights")
            
            qs = eda.get("quality_score")
            if qs is not None:
                report_sections.append(f"**Data Quality Score**: {qs}/100\n")
                
            report_sections.append("- **Key observations**: Checked all distributions, outliers, and correlations.")
            
            missing_cols = eda.get("missing_summary", {})
            if missing_cols:
                report_sections.append(f"- **Data quality issues**: Missing values found in columns: {', '.join(missing_cols.keys())}")
            else:
                report_sections.append("- **Data quality issues**: No missing values detected.")
                
            corr = eda.get("correlation_summary", {}).get("highly_correlated_pairs", [])
            if corr:
                report_sections.append(f"- **Interesting correlations**: Strong correlations found: {', '.join(corr)}")
            else:
                report_sections.append("- **Interesting correlations**: No extreme correlations (>0.8) detected.")
                
            outliers = eda.get("outliers", {})
            if outliers:
                report_sections.append(f"- **Outlier insights**: Outliers detected in columns: {', '.join(outliers.keys())}")
            else:
                report_sections.append("- **Outlier insights**: No significant outliers detected using the IQR method.")
                
            report_sections.append("- **Recommended preprocessing**: Standard scaling for skewed numerical data, mode imputation for categorical columns.")
        else:
            return "No EDA results available to generate local report."
        return "\n".join(report_sections)

    def _generate_ml_report(self, context: AnalysisContext) -> str:
        report_sections = []
        ml = context.ml_results
        prep = context.preprocessing
        rec = context.recommendations
        
        if ml:
            report_sections.append("### 🤖 Machine Learning Advisor Strategy")
            report_sections.append(f"- **Problem Type**: {ml.get('problem_type', 'Unknown')}")
            report_sections.append(f"- **Suggested Target**: `{ml.get('target_column', 'Unknown')}`")
            report_sections.append(f"- **Reasoning**: {ml.get('problem_reason', '')}")
            
            if prep:
                report_sections.append("\n**Recommended Preprocessing**:")
                for category, steps in prep.items():
                    if steps:
                        report_sections.append(f"- **{category.replace('_', ' ').title()}**: " + ", ".join(steps))
                        
            if rec:
                report_sections.append("\n**Best Recommended Algorithms**:")
                for algo in rec.get("algorithms", []):
                    report_sections.append(f"- **{algo['name']}**: {algo['reason']} (Confidence: {algo.get('confidence', 'Medium')})")
                    
                metrics = rec.get("evaluation_metrics", [])
                if metrics:
                    report_sections.append("\n**Suggested Evaluation Metrics**:")
                    for m in metrics:
                        if isinstance(m, dict):
                            report_sections.append(f"- `{m.get('metric')}`: {m.get('reason')}")
                        else:
                            report_sections.append(f"- `{m}`")
        else:
            return "No ML results available to generate local report."
        return "\n".join(report_sections)

    def _generate_full_report(self, context: AnalysisContext) -> str:
        sections = [
            "# Kaggle Dataset Analysis Report (Local Mode)",
            self._generate_dataset_report(context),
            self._generate_eda_report(context),
            self._generate_ml_report(context)
        ]
        return "\n\n".join(sections)
