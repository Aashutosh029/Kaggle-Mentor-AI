import streamlit as st
import json
from report.export_manager import ExportManager
from app.components.navigation import render_page_header, render_prev_next
from utils.ai_helper import generate_ml_summary
from app.components.ui_helpers import render_ai_response

def render_ml_advisor(profile: dict, eda_results: dict, ml_recommendations: dict, context_obj=None):
    """
    Renders the Machine Learning Advisor page as a professional consultant dashboard.
    """
    render_page_header(
        title="ML Strategy Advisor", 
        description="Expert guidance on model selection, preprocessing pipelines, and evaluation metrics.",
        breadcrumb="Dashboard > ML Advisor"
    )
    
    ml_results = context_obj.ml_results if context_obj else {}
    prep = context_obj.preprocessing if context_obj else {}
    rec = context_obj.recommendations if context_obj else {}
    
    target_col = ml_results.get('target_column', 'Unknown')
    problem_type = ml_results.get('problem_type', 'Unknown')
    algorithms = rec.get("algorithms", [])
    
    # 1. AI Assistant Explanation
    if st.session_state.get("persistent_ai_provider", "Gemini").lower() == "local":
        st.info("Detailed AI Strategy Explanation is disabled in Local mode. Switch to Gemini or Ollama for full insights.")
    else:
        if "ml_summary_md" not in st.session_state:
            with st.spinner("Synthesizing ML strategy..."):
                try:
                    if context_obj:
                        st.session_state["ml_summary_md"] = generate_ml_summary(context_obj)
                    else:
                        st.session_state["ml_summary_md"] = "Analysis Context missing. Please re-run the pipeline."
                except Exception as e:
                    st.error(f"Failed to generate ML summary: {e}")
                    
        if "ml_summary_md" in st.session_state:
            render_ai_response(st.session_state["ml_summary_md"], title="🤖 AI Assistant: Strategic Overview", border_color="#10B981")
            
    st.markdown("<br>", unsafe_allow_html=True)
    
    # 2. Problem Formulation
    st.markdown("<h3 style='margin-bottom: 20px;'>🎯 Problem Formulation</h3>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f"""
            <div style="background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.1); border-radius: 12px; padding: 20px; height: 100%; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
                <h4 style="margin-top: 0; color: #E2E8F0; font-weight: 600;">Target Detection</h4>
                <p style="font-size: 1.2em; font-weight: 600; color: #10B981; margin-bottom: 5px;">`{target_col}`</p>
                <p style="color: #94A3B8; font-size: 0.9em; margin-bottom: 0;">{ml_results.get('target_reason', 'Determined via heuristic analysis.')}</p>
            </div>
            """, unsafe_allow_html=True
        )
    with col2:
        st.markdown(
            f"""
            <div style="background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.1); border-radius: 12px; padding: 20px; height: 100%; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
                <h4 style="margin-top: 0; color: #E2E8F0; font-weight: 600;">Problem Identification</h4>
                <p style="font-size: 1.2em; font-weight: 600; color: #3B82F6; margin-bottom: 5px;">{problem_type}</p>
                <p style="color: #94A3B8; font-size: 0.9em; margin-bottom: 0;">{ml_results.get('problem_reason', 'Derived from target column datatype.')}</p>
            </div>
            """, unsafe_allow_html=True
        )
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    # 3. Model Recommendations
    st.markdown("<h3 style='margin-bottom: 20px;'>🏆 Recommended Models</h3>", unsafe_allow_html=True)
    
    if not algorithms:
        st.info("No specific models recommended. This may be due to an unsupported problem type.")
    else:
        primary_model = algorithms[0]
        alt_models = algorithms[1:]
        
        # Primary Model Card
        st.markdown(
            f"""
            <div style="background: linear-gradient(145deg, rgba(16, 185, 129, 0.1) 0%, rgba(16, 185, 129, 0.02) 100%); border: 1px solid rgba(16, 185, 129, 0.3); border-radius: 12px; padding: 25px; margin-bottom: 25px; box-shadow: 0 4px 15px rgba(0,0,0,0.1);">
                <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 15px;">
                    <span style="font-size: 24px;">🥇</span>
                    <h3 style="margin: 0; color: #10B981;">Primary Recommendation: {primary_model.get('name', 'Model')}</h3>
                </div>
                <p style="color: #E2E8F0; font-size: 1.05em; line-height: 1.6; margin-bottom: 20px;">
                    <strong>Why it's recommended:</strong> {primary_model.get('reason', 'Based on dataset characteristics and problem type.')}
                </p>
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 20px;">
                    <div style="background: rgba(0,0,0,0.2); padding: 15px; border-radius: 8px;">
                        <strong style="color: #34D399; display: block; margin-bottom: 8px;">Advantages</strong>
                        <ul style="color: #94A3B8; margin: 0; padding-left: 20px;">
                            <li>Robust to nonlinear relationships</li>
                            <li>Performs well on structured tabular data</li>
                            <li>Handles mixed feature types after preprocessing</li>
                            <li>Resistant to overfitting with proper tuning</li>
                        </ul>
                    </div>
                    <div style="background: rgba(0,0,0,0.2); padding: 15px; border-radius: 8px;">
                        <strong style="color: #F87171; display: block; margin-bottom: 8px;">Limitations</strong>
                        <ul style="color: #94A3B8; margin: 0; padding-left: 20px;">
                            <li>Can overfit on very small datasets</li>
                            <li>Requires careful hyperparameter tuning</li>
                            <li>Less interpretable than linear models</li>
                        </ul>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True
        )
        
        # Alternative Models
        if alt_models:
            st.markdown("#### Alternative Models")
            alt_cols = st.columns(len(alt_models))
            for i, alt in enumerate(alt_models):
                with alt_cols[i]:
                    st.markdown(
                        f"""
                        <div style="background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.1); border-radius: 12px; padding: 20px; height: 100%;">
                            <h5 style="margin-top: 0; color: #E2E8F0; font-size: 1.1em;">{alt.get('name')}</h5>
                            <p style="color: #94A3B8; font-size: 0.9em; line-height: 1.5; margin-bottom: 0;">
                                {alt.get('reason')}
                            </p>
                        </div>
                        """, unsafe_allow_html=True
                    )
                    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # 4. Preprocessing Pipeline & Metrics
    st.markdown("<h3 style='margin-bottom: 20px;'>⚙️ Suggested Preprocessing Pipeline</h3>", unsafe_allow_html=True)
    
    pipe_col1, pipe_col2 = st.columns(2)
    with pipe_col1:
        st.markdown("<div style='background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.1); border-radius: 12px; padding: 20px; height: 100%;'>", unsafe_allow_html=True)
        st.markdown("<h4 style='margin-top:0; color:#E2E8F0;'>Feature Engineering</h4>", unsafe_allow_html=True)
        if prep.get("feature_engineering"):
            for step in prep["feature_engineering"]:
                st.markdown(f"<div style='color: #94A3B8; margin-bottom: 8px;'>• {step}</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div style='color: #94A3B8;'>No specific feature engineering required.</div>", unsafe_allow_html=True)
            
        st.markdown("<h4 style='margin-top:20px; color:#E2E8F0;'>Missing Value Handling</h4>", unsafe_allow_html=True)
        if prep.get("handling_missing"):
            for step in prep["handling_missing"]:
                st.markdown(f"<div style='color: #94A3B8; margin-bottom: 8px;'>• {step}</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div style='color: #10B981;'>✅ No missing values to handle.</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with pipe_col2:
        st.markdown("<div style='background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.1); border-radius: 12px; padding: 20px; height: 100%;'>", unsafe_allow_html=True)
        st.markdown("<h4 style='margin-top:0; color:#E2E8F0;'>Encoding & Scaling</h4>", unsafe_allow_html=True)
        if prep.get("encoding") or prep.get("scaling"):
            for step in prep.get("encoding", []):
                st.markdown(f"<div style='color: #94A3B8; margin-bottom: 8px;'>• [Encode] {step}</div>", unsafe_allow_html=True)
            for step in prep.get("scaling", []):
                st.markdown(f"<div style='color: #94A3B8; margin-bottom: 8px;'>• [Scale] {step}</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div style='color: #94A3B8;'>No specific encoding or scaling required.</div>", unsafe_allow_html=True)
            
        st.markdown("<h4 style='margin-top:20px; color:#E2E8F0;'>Expected Evaluation Metrics</h4>", unsafe_allow_html=True)
        if "classification" in problem_type.lower():
            st.markdown("<div style='color: #94A3B8; margin-bottom: 8px;'>• <strong>Accuracy</strong> (overall correctness)</div>", unsafe_allow_html=True)
            st.markdown("<div style='color: #94A3B8; margin-bottom: 8px;'>• <strong>Precision & Recall</strong> (false positives vs false negatives)</div>", unsafe_allow_html=True)
            st.markdown("<div style='color: #94A3B8; margin-bottom: 8px;'>• <strong>F1 Score</strong> (primary metric for imbalanced classes)</div>", unsafe_allow_html=True)
            st.markdown("<div style='color: #94A3B8; margin-bottom: 8px;'>• <strong>ROC-AUC</strong> (evaluates threshold trade-offs)</div>", unsafe_allow_html=True)
            st.markdown("<div style='color: #94A3B8; margin-bottom: 8px;'>• <strong>Confusion Matrix</strong> (analyzes false positives vs negatives)</div>", unsafe_allow_html=True)
            st.markdown("<div style='color: #94A3B8; margin-bottom: 8px;'>• <strong>Log Loss</strong> (measures prediction confidence)</div>", unsafe_allow_html=True)
        elif "regression" in problem_type.lower():
            st.markdown("<div style='color: #94A3B8; margin-bottom: 8px;'>• <strong>RMSE</strong> (penalizes large errors heavily)</div>", unsafe_allow_html=True)
            st.markdown("<div style='color: #94A3B8; margin-bottom: 8px;'>• <strong>MAE</strong> (interpretable average error)</div>", unsafe_allow_html=True)
            st.markdown("<div style='color: #94A3B8; margin-bottom: 8px;'>• <strong>R-Squared</strong> (explained variance)</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div style='color: #94A3B8; margin-bottom: 8px;'>• <strong>Accuracy</strong> (overall correctness)</div>", unsafe_allow_html=True)
            st.markdown("<div style='color: #94A3B8; margin-bottom: 8px;'>• <strong>Precision & Recall</strong> (false positives vs false negatives)</div>", unsafe_allow_html=True)
            st.markdown("<div style='color: #94A3B8; margin-bottom: 8px;'>• <strong>F1 Score</strong> (primary metric for imbalanced classes)</div>", unsafe_allow_html=True)
            st.markdown("<div style='color: #94A3B8; margin-bottom: 8px;'>• <strong>ROC-AUC</strong> (evaluates threshold trade-offs)</div>", unsafe_allow_html=True)
            st.markdown("<div style='color: #94A3B8; margin-bottom: 8px;'>• <strong>Confusion Matrix</strong> (analyzes false positives vs negatives)</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    render_prev_next("Visualizations", "Export")
