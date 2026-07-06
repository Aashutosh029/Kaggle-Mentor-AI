import streamlit as st
import pandas as pd
from utils.ai_helper import explain_dataset
from app.components.navigation import render_page_header, render_prev_next
from app.components.ui_helpers import render_ai_response

def render_dataset_overview(df: pd.DataFrame, structured_analysis: dict, profile: dict, context_obj=None):
    """
    Renders the Dataset Analysis page summarizing AI discoveries.
    """
    render_page_header(
        title="Dataset Analysis", 
        description="Insights and discoveries automatically extracted by the AI Profiling Agent.",
        breadcrumb="Dashboard > Analysis"
    )
    
    # 1. Dataset Understanding
    st.markdown("<h3 style='margin-bottom: 20px;'>📊 Dataset Understanding</h3>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        num_cols = len([c for c, t in profile.get("data_types", {}).items() if t in ["int64", "float64"]])
        cat_cols = len(profile.get("data_types", {})) - num_cols
        st.markdown(
            f"""
            <div style="background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.1); border-radius: 12px; padding: 20px; text-align: center;">
                <div style="font-size: 24px; margin-bottom: 10px;">🧮</div>
                <div style="color: #94A3B8; font-size: 0.9em; text-transform: uppercase;">Features</div>
                <div style="font-size: 1.2em; font-weight: 600; color: #E2E8F0; margin-top: 5px;">{num_cols} Numerical</div>
                <div style="font-size: 1.2em; font-weight: 600; color: #E2E8F0;">{cat_cols} Categorical</div>
            </div>
            """, unsafe_allow_html=True
        )
    with col2:
        missing_vals = sum(profile.get("missing_values", {}).values()) if isinstance(profile.get("missing_values"), dict) else 0
        dup_rows = profile.get("duplicate_rows", 0)
        st.markdown(
            f"""
            <div style="background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.1); border-radius: 12px; padding: 20px; text-align: center;">
                <div style="font-size: 24px; margin-bottom: 10px;">⚠️</div>
                <div style="color: #94A3B8; font-size: 0.9em; text-transform: uppercase;">Data Quality</div>
                <div style="font-size: 1.2em; font-weight: 600; color: {'#EF4444' if missing_vals > 0 else '#10B981'}; margin-top: 5px;">{missing_vals:,} Missing</div>
                <div style="font-size: 1.2em; font-weight: 600; color: {'#F59E0B' if dup_rows > 0 else '#10B981'};">{dup_rows:,} Duplicates</div>
            </div>
            """, unsafe_allow_html=True
        )
    with col3:
        target_col = context_obj.ml_results.get("target_column", "Unknown") if context_obj and context_obj.ml_results else "Unknown"
        prob_type = context_obj.ml_results.get("problem_type", "Unknown") if context_obj and context_obj.ml_results else "Unknown"
        st.markdown(
            f"""
            <div style="background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.1); border-radius: 12px; padding: 20px; text-align: center;">
                <div style="font-size: 24px; margin-bottom: 10px;">🎯</div>
                <div style="color: #94A3B8; font-size: 0.9em; text-transform: uppercase;">Target Identity</div>
                <div style="font-size: 1.2em; font-weight: 600; color: #3B82F6; margin-top: 5px;">{target_col}</div>
                <div style="font-size: 1.2em; font-weight: 600; color: #8B5CF6;">{prob_type}</div>
            </div>
            """, unsafe_allow_html=True
        )
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    # 2. AI Findings
    st.markdown("<h3 style='margin-bottom: 20px;'>🔍 AI Findings</h3>", unsafe_allow_html=True)
    
    findings = []
    
    if missing_vals > 0:
        findings.append(("⚠️ Missing Values Detected", f"Found {missing_vals:,} missing values across features. Imputation will be required before modeling."))
    else:
        findings.append(("✅ Complete Dataset", "No missing values detected. Data is structurally complete."))
        
    constant_cols = profile.get("constant_columns", [])
    if constant_cols:
        findings.append(("❌ Constant Columns", f"Found {len(constant_cols)} columns with zero variance. These provide no predictive power and should be dropped: {', '.join(constant_cols[:3])}{'...' if len(constant_cols)>3 else ''}"))
        
    high_cardinality_cols = profile.get("high_cardinality_columns", [])
    if high_cardinality_cols:
        findings.append(("⚠️ High Cardinality", f"Found {len(high_cardinality_cols)} categorical features with high cardinality. Consider target encoding or hashing to prevent overfitting: {', '.join(high_cardinality_cols[:3])}{'...' if len(high_cardinality_cols)>3 else ''}"))
        
    if context_obj and context_obj.ml_results:
        prob_reason = context_obj.ml_results.get("problem_reason", "")
        if prob_reason:
            findings.append(("🎯 Target Analysis", prob_reason))
            
    # Render findings as modern cards
    for title, desc in findings:
        st.markdown(
            f"""
            <div style="background: rgba(255,255,255,0.02); border-left: 4px solid #1c83e1; padding: 15px 20px; margin-bottom: 15px; border-radius: 0 8px 8px 0;">
                <strong style="color: #E2E8F0; display: block; margin-bottom: 5px; font-size: 1.1em;">{title}</strong>
                <span style="color: #94A3B8;">{desc}</span>
            </div>
            """, unsafe_allow_html=True
        )
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    # 3. AI Assistant Explanation
    if st.session_state.get("persistent_ai_provider", "Gemini").lower() == "local":
        st.info("Detailed AI Explanation is disabled in Local mode. Please switch to Gemini or Ollama in Settings to enable this feature.")
    else:
        if "dataset_explanation" not in st.session_state:
            if not st.session_state.get("is_generating_explanation"):
                st.session_state["is_generating_explanation"] = True
                st.rerun()
            else:
                with st.spinner("Analyzing dataset structure..."):
                    try:
                        explanation = explain_dataset(context_obj) if context_obj else "Context not available."
                        st.session_state["dataset_explanation"] = explanation
                    except Exception as e:
                        from utils.logger import logger
                        logger.exception("Failed to generate AI explanation")
                        st.session_state["dataset_explanation"] = "AI summary is temporarily unavailable."
                st.session_state["is_generating_explanation"] = False
                st.rerun()
        
        if "dataset_explanation" in st.session_state:
            render_ai_response(st.session_state["dataset_explanation"], title="AI Assistant: Discovery Summary", border_color="#8B5CF6")
            
    st.markdown("<br>", unsafe_allow_html=True)
    
    # 4. AI Recommendations (Preprocessing steps)
    st.markdown("<h3 style='margin-bottom: 20px;'>🛠️ AI Recommendations</h3>", unsafe_allow_html=True)
    
    preproc = context_obj.preprocessing if context_obj else {}
    if not preproc:
        st.info("No specific preprocessing steps recommended.")
    else:
        recs = []
        if preproc.get("handling_missing"):
            recs.extend(preproc["handling_missing"])
        if preproc.get("encoding"):
            recs.extend(preproc["encoding"])
        if preproc.get("scaling"):
            recs.extend(preproc["scaling"])
        if preproc.get("feature_engineering"):
            recs.extend(preproc["feature_engineering"])
            
        if recs:
            for rec in recs:
                st.markdown(
                    f"""
                    <div style="background: rgba(16, 185, 129, 0.05); border: 1px solid rgba(16, 185, 129, 0.2); border-radius: 8px; padding: 15px; margin-bottom: 10px; display: flex; align-items: flex-start; gap: 12px;">
                        <div style="font-size: 1.2em;">💡</div>
                        <div style="color: #E2E8F0; line-height: 1.5;">{rec}</div>
                    </div>
                    """, unsafe_allow_html=True
                )
        else:
            st.success("✅ Dataset is clean and ready for modeling with minimal preprocessing.")

    st.markdown("<br>", unsafe_allow_html=True)
    render_prev_next("Dashboard", "Visualizations")
