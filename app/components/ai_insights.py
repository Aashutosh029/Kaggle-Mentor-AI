import streamlit as st
from typing import Dict, Any
from app.components.ui_helpers import render_ai_response

def render_ai_insights(eda_results: Dict[str, Any], ml_recommendations: Dict[str, Any]):
    """
    Renders the AI Insights page with professional standalone cards.
    """
    st.markdown("## 🧠 AI Insights")
    st.markdown("High-level synthesized takeaways from the automated analysis.")
    st.divider()
    
    # 1. Top Findings
    if eda_results and isinstance(eda_results, dict):
        findings = eda_results.get('findings', [])
        if findings:
            findings_text = "\n".join([f"- {f}" for f in findings])
        else:
            findings_text = "No significant exploratory findings were identified."
    else:
        findings_text = "No significant exploratory findings were identified."
    render_ai_response(findings_text, title="💡 Top Findings", border_color="#1c83e1")
        
    # 2. Potential Risks
    risks_text = ""
    if ml_recommendations and isinstance(ml_recommendations, dict):
        preproc = ml_recommendations.get('recommended_preprocessing', {})
        has_risks = False
        if preproc:
            if preproc.get('handling_missing'):
                risks_text += "- **Missing Data**: Missing values detected which may bias model training if not handled carefully.\n"
                has_risks = True
        if not has_risks:
            risks_text = "✅ No major data quality risks detected."
    else:
        risks_text = "No risk analysis available."
    render_ai_response(risks_text, title="⚠ Potential Risks", border_color="#e13c1c")
        
    # 3. Recommended Actions
    actions_text = ""
    if ml_recommendations and isinstance(ml_recommendations, dict):
        algos = ml_recommendations.get('recommended_algorithms', [])
        if algos:
            actions_text += "Based on the data profile, the following strategies are strongly recommended:\n\n"
            for algo in algos:
                actions_text += f"- **Adopt {algo.get('name')}**: {algo.get('reason')}\n"
        else:
            actions_text = "No specific actions recommended."
    else:
        actions_text = "No specific actions recommended."
    render_ai_response(actions_text, title="🎯 Recommended Actions", border_color="#1ce198")

    # 4. Business Interpretation
    biz_text = "This section requires an active LLM provider (Gemini/Ollama) to synthesize a business-level summary of the dataset. Run the full analysis pipeline to populate."
    render_ai_response(biz_text, title="💼 Business Interpretation", border_color="#8e1ce1")

    # 5. Next Steps
    next_steps_text = """1. **Review Data Quality**: Handle missing values and scale features as suggested.
2. **Model Selection**: Start with the highest confidence baseline algorithm.
3. **Export Code**: Go to the **Export** tab to download a pre-configured Jupyter Notebook."""
    render_ai_response(next_steps_text, title="📈 Next Steps", border_color="#e1a31c")

