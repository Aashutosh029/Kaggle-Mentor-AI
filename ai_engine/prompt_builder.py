import json
from typing import Dict, Any
from utils.context import AnalysisContext

class PromptBuilder:
    """
    Centralized Prompt Builder architecture.
    Generates compact prompts (<800 words) ensuring that we never send:
    - raw dataframes
    - dataframe previews
    - raw JSON dumps
    - AnalysisContext dumps
    - large statistics tables
    """

    @staticmethod
    def _truncate_list(lst: list, max_items: int = 5) -> list:
        if not lst: return []
        return lst[:max_items] + (["..."] if len(lst) > max_items else [])
        
    @staticmethod
    def _truncate_dict(d: dict, max_items: int = 5) -> dict:
        if not d: return {}
        items = list(d.items())
        res = {k: v for k, v in items[:max_items]}
        if len(items) > max_items:
            res["..."] = f"({len(items) - max_items} more items)"
        return res

    @staticmethod
    def _build_dataset_context(context: AnalysisContext) -> str:
        if not context or not context.dataset_profile: return "No dataset context available."
        profile = context.dataset_profile
        lines = ["[Dataset Summary]"]
        shape = profile.get("dataset_shape", (0, 0))
        lines.append(f"Rows: {shape[0]}, Columns: {shape[1]}")
        
        duplicates = profile.get("duplicate_rows", 0)
        lines.append(f"Duplicate Rows: {duplicates}")
        
        missing = profile.get("missing_values", {})
        missing_filtered = {k: v for k, v in missing.items() if v > 0}
        if missing_filtered:
            missing_str = ", ".join(f"{k}: {v}" for k, v in list(missing_filtered.items())[:5])
            if len(missing_filtered) > 5: missing_str += f", ... ({len(missing_filtered) - 5} more)"
            lines.append(f"Missing Values: {missing_str}")
        else:
            lines.append("Missing Values: None")
            
        return "\n".join(lines)

    @staticmethod
    def _build_eda_context(context: AnalysisContext) -> str:
        if not context or not context.eda_results: return "No EDA context available."
        eda = context.eda_results
        lines = ["[Exploratory Data Analysis Summary]"]
        
        findings = eda.get("findings", [])
        if findings:
            lines.append("Key Data Findings:")
            for finding in PromptBuilder._truncate_list(findings, 10):
                lines.append(f"- {finding}")
                
        outliers = eda.get("outliers", {})
        if outliers:
            outlier_details = [f"{k} ({v.get('percentage', 0)}%)" for k, v in list(outliers.items())[:5]]
            lines.append(f"Features with Outliers: {', '.join(outlier_details)}")
            
        skewness = eda.get("skewness", {})
        high_skew = {k: v for k, v in skewness.items() if abs(v) > 1.5}
        if high_skew:
            skew_details = [f"{k} (skew={v:.2f})" for k, v in list(high_skew.items())[:5]]
            lines.append(f"Highly Skewed Features: {', '.join(skew_details)}")
            
        corr = eda.get("correlation_summary", {})
        if corr:
            lines.append(f"Strongest Positive Correlation: {corr.get('strongest_positive', 'None')}")
            lines.append(f"Strongest Negative Correlation: {corr.get('strongest_negative', 'None')}")
            high_corr_pairs = corr.get("highly_correlated_pairs", [])
            if high_corr_pairs:
                lines.append(f"Highly Correlated Pairs (>0.8): {', '.join(PromptBuilder._truncate_list(high_corr_pairs))}")

        cat_summary = eda.get("categorical_summary", [])
        if cat_summary:
            lines.append("Categorical Insights:")
            for c in PromptBuilder._truncate_list(cat_summary, 5):
                lines.append(f"- {c}")
            
        return "\n".join(lines)

    @staticmethod
    def _build_ml_context(context: AnalysisContext) -> str:
        if not context or not context.ml_results: return "No ML context available."
        ml = context.ml_results
        recs = context.recommendations or {}
        prep = context.preprocessing or {}
        
        lines = ["[Machine Learning Context]"]
        problem_type = ml.get("problem_type", "Unknown")
        target_column = ml.get("target_column", "Unknown")
        lines.append(f"Problem Type: {problem_type}")
        lines.append(f"Target Column: {target_column}")
        
        if prep:
            lines.append("Preprocessing & Feature Engineering Recommendations:")
            for category, steps in prep.items():
                if steps:
                    lines.append(f"- {category.title().replace('_', ' ')}:")
                    for step in steps:
                        lines.append(f"  * {step}")
                
        algos = recs.get("algorithms", [])
        if algos:
            lines.append("Recommended ML Algorithms:")
            for a in algos:
                name = a.get("name", "Unknown")
                reason = a.get("reason", "")
                adv = a.get("advantages", "")
                lines.append(f"- {name}: {reason} (Advantages: {adv})")
                
        metrics = recs.get("evaluation_metrics", [])
        if metrics:
            lines.append("Recommended Evaluation Metrics:")
            for m in metrics:
                lines.append(f"- {m.get('metric', 'Unknown')}: {m.get('reason', '')}")
                
        strategy = recs.get("strategy", [])
        if strategy:
            lines.append("Recommended Strategy:")
            for s in strategy:
                lines.append(f"- {s}")
            
        return "\n".join(lines)

    @staticmethod
    def _build_pattern_context(context: AnalysisContext) -> str:
        if not hasattr(context, 'pattern_context') or not context.pattern_context:
            return ""
        
        pc = context.pattern_context
        lines = ["[Structured Pattern Context]"]
        lines.append(f"Domain: {pc.get('domain', 'Unknown')}")
        if "active_pattern_name" in pc:
            lines.append(f"Pattern Detected: {pc.get('active_pattern_name')} (Priority: {pc.get('active_pattern_priority', 'Unknown')})")
            
        lines.append(f"Feature Mix: {pc.get('feature_mix', 'Unknown')}")
        lines.append(f"Numeric Features: {pc.get('numeric_features', 0)}")
        lines.append(f"Categorical Features: {pc.get('categorical_features', 0)}")
        lines.append(f"Class Imbalance: {pc.get('class_imbalance', 'Unknown')}")
        lines.append(f"Missing Values: {pc.get('missing_values', 'Unknown')}")
        lines.append(f"Duplicate Rows: {pc.get('duplicate_rows', 'Unknown')}")
        lines.append(f"Outliers: {pc.get('outliers', 'Unknown')}")
        
        return "\n".join(lines)

    @staticmethod
    def build_dataset_prompt(context: AnalysisContext) -> str:
        ds_context = PromptBuilder._build_dataset_context(context)
        eda_context = PromptBuilder._build_eda_context(context)
        ml_context = PromptBuilder._build_ml_context(context)
        pattern_context = PromptBuilder._build_pattern_context(context)
        
        return f"""
You are an AI providing an executive summary of dataset insights.
Respond ONLY using the provided structured text context below.

Context:
{pattern_context}
{ds_context}
{eda_context}
{ml_context}

Strict Requirements:
- Use ONLY supplied statistics from the context.
- Never invent correlations.
- Never invent target columns.
- Never guess missing values.
- Never speculate about causes of outliers.
- Never contradict the provided analysis.
- If information is unavailable, explicitly state: "Not enough statistical evidence is available to support this conclusion."
- Maximum response length: 150–200 tokens.
- Use short bullet points instead of paragraphs.
- Do not write introductions or conclusions.

Output format (MUST use exact headings):

## Dataset Summary
- Dataset Size:
- Problem Type:
- Target Column:

## Data Quality
- Missing Values:
- Duplicates:
- Main Concern:

## Key Insights
- Insight 1
- Insight 2
- Insight 3

## Recommendations
- Recommendation 1
- Recommendation 2
- Recommendation 3
""".strip()

    @staticmethod
    def build_eda_prompt(context: AnalysisContext) -> str:
        ds_context = PromptBuilder._build_dataset_context(context)
        eda_context = PromptBuilder._build_eda_context(context)
        ml_context = PromptBuilder._build_ml_context(context)
        pattern_context = PromptBuilder._build_pattern_context(context)
        
        return f"""
You are an expert Data Scientist acting as a professional data analyst. I have performed Exploratory Data Analysis (EDA) on a dataset via deterministic Python code.
Generate a concise, professional EDA summary report based STRICTLY on the provided text context.

Strict Requirements & Constraints:
1. Base every statement ONLY on computed statistics from the context. Never hallucinate or invent insights.
2. Formatting rules:
   - Never leave incomplete sentences.
   - Never output placeholders.
   - If information is unavailable, explicitly state: "Not enough statistical evidence is available to support this conclusion."
   - Round numerical values to 2 decimal places.
   - Format large numbers using K, M, or B where appropriate.
   - Keep the summary concise (8–12 bullet points or short paragraphs total).
3. Do not hardcode feature names; dynamically use whatever is present in the context.

Your summary MUST automatically include the following sections if data is present in the context:

- **Dataset Overview & Data Quality**:
  - Summarize the dataset shape (rows, columns).
  - Include missing value summary and duplicate row summary.

- **Target Insights** (if a target column exists):
  - Summarize insights related to the target variable.

- **Distribution Insights**:
  - Mention highly skewed features and their actual skewness values.
  - Explain why it matters (e.g., indicating a small number of extreme values).

- **Outlier Insights**:
  - Mention the features with the highest outlier percentages.
  - Explain their potential impact on modeling.

- **Correlation Insights**:
  - Mention the top strongest correlations if present.
  - Explain what each relationship suggests.

- **Categorical Insights**:
  - Summarize important categorical distributions if present.

- **Preprocessing Recommendations**:
  - Generate concrete preprocessing suggestions based on the analysis.

Context Data:
{pattern_context}
{ds_context}
{eda_context}
{ml_context}
""".strip()

    @staticmethod
    def build_ml_prompt(context: AnalysisContext) -> str:
        ml_context = PromptBuilder._build_ml_context(context)
        pattern_context = PromptBuilder._build_pattern_context(context)
        
        return f"""
You are an expert Machine Learning Engineer acting as a report writer. I have analyzed a dataset via deterministic Python code and collected the following text context.
Please generate a highly concise ML strategy executive summary based STRICTLY on this data.

Strict Requirements:
- Use ONLY supplied statistics and recommendations from the context.
- Never invent or hallucinate machine learning algorithms not listed in the context.
- Never invent advantages or disadvantages; use only what is provided.
- Never contradict the provided analysis.
- If information is unavailable, explicitly state: "Not enough statistical evidence is available to support this conclusion."
- Keep the insights actionable and highly concise. Do not write filler text.

The summary MUST be formatted in Markdown and include EXACTLY these sections:
- **Problem Type**: Problem type based on the context.
- **Recommended Preprocessing**: Key steps listed in the context.
- **Best ML Algorithms**: Name the recommended algorithms from the context.
- **Why Each Algorithm is Suitable**: A brief reason for the algorithms chosen.
- **Suggested Evaluation Metrics**: The best metrics to evaluate the models.

Context Data:
{pattern_context}
{ml_context}
""".strip()
