import streamlit as st
import pandas as pd
from utils.ai_helper import generate_eda_summary
from tools.column_analyzer import categorize_columns
from tools.visualizer_tool import (
    plot_missing_values,
    plot_correlation_heatmap,
    plot_numerical_distributions,
    plot_boxplots,
    plot_count_plots,
    plot_target_distribution,
    plot_target_vs_features,
    plot_datetime_trends,
    _calculate_feature_importance
)
from app.components.navigation import render_page_header, render_prev_next
from app.components.ui_helpers import render_ai_response

def select_top_features(df: pd.DataFrame, cols: list, target_col: str, problem_type: str, max_n: int = 8) -> list:
    if len(cols) <= max_n:
        return cols
    if target_col and target_col in df.columns and problem_type:
        importances = _calculate_feature_importance(df, target_col, cols, [], problem_type)
        if importances:
            return [x[0] for x in sorted(importances.items(), key=lambda x: x[1], reverse=True)[:max_n]]
    var_cols = []
    for c in cols:
        if pd.api.types.is_numeric_dtype(df[c]):
            var_cols.append((c, df[c].var()))
    return [x[0] for x in sorted(var_cols, key=lambda x: x[1], reverse=True)[:max_n]]

def render_chart_card(fig, title: str, explanation: str):
    if not fig:
        return
    st.markdown(
        f"""
        <div style="background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.05); border-radius: 12px; padding: 20px; margin-bottom: 25px; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
            <h4 style="margin-top: 0; margin-bottom: 10px; color: #E2E8F0; font-weight: 600;">{title}</h4>
            <p style="color: #94A3B8; font-size: 0.95em; margin-bottom: 20px; line-height: 1.5;">{explanation}</p>
        </div>
        """, unsafe_allow_html=True
    )
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("<br>", unsafe_allow_html=True)

def render_eda_results(df: pd.DataFrame, eda_results: dict, context_obj=None):
    """
    Renders the Exploratory Data Analysis page including structured visualization tabs.
    """
    render_page_header(
        title="Visualizations & EDA", 
        description="Interactive charts and visual insights generated from your dataset.",
        breadcrumb="Dashboard > Visualizations"
    )
    
    # 1. AI Generated Summary
    if st.session_state.get("persistent_ai_provider", "Gemini").lower() == "local":
        findings = eda_results.get("findings", [])
        if findings:
            findings_text = "\n".join([f"- {f}" for f in findings])
            render_ai_response(findings_text, title="🤖 AI Assistant: Pattern Findings (Local Mode)", border_color="#3B82F6")
    else:
        with st.spinner("Analyzing visual patterns..."):
            try:
                if context_obj and hasattr(context_obj, 'eda_results'):
                    if "eda_summary_md" not in st.session_state:
                        st.session_state["eda_summary_md"] = generate_eda_summary(context_obj)
                    render_ai_response(st.session_state["eda_summary_md"], title="🤖 AI Assistant: Chart Explanations", border_color="#3B82F6")
            except Exception as e:
                st.error(f"Failed to generate EDA summary: {e}")
            
    st.markdown("<br>", unsafe_allow_html=True)
    
    # 2. Intelligent Visualizations
    categories = categorize_columns(df)
    ml_res = context_obj.ml_results if context_obj and hasattr(context_obj, 'ml_results') else {}
    target_col = ml_res.get("target_column")
    problem_type = ml_res.get("base_problem_type") or ml_res.get("problem_type")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Dataset Overview", 
        "Relationship Analysis", 
        "Feature Analysis", 
        "Target Analysis"
    ])
    
    with tab1:
        st.markdown("### Dataset Overview")
        st.markdown("<p style='color: #94A3B8; margin-bottom: 20px;'>Macro-level checks for data quality and time-based trends.</p>", unsafe_allow_html=True)
        
        fig_missing = plot_missing_values(df)
        if fig_missing:
            render_chart_card(
                fig_missing, 
                "Missing Values Distribution", 
                "**Why it matters:** Identifying which features have missing data dictates our imputation strategy and alerts us to potential data collection issues."
            )
        else:
            st.success("✅ No missing values detected in the dataset.")
            
        date_cols = categories.get('datetime', [])
        if date_cols:
            fig_dt = plot_datetime_trends(df, date_cols, target_col if target_col in df.columns else None)
            if fig_dt:
                render_chart_card(
                    fig_dt, 
                    "Time Series Trends", 
                    "**Why it matters:** Reveals seasonality, trends, or structural breaks over time, which are critical for forecasting models."
                )

    with tab2:
        st.markdown("### Relationship Analysis")
        st.markdown("<p style='color: #94A3B8; margin-bottom: 20px;'>Understanding how numerical features interact with one another.</p>", unsafe_allow_html=True)
        
        fig_corr = plot_correlation_heatmap(df, categories.get('numerical', []))
        if fig_corr:
            render_chart_card(
                fig_corr, 
                "Feature Correlation Matrix", 
                "**Why it matters:** Highly correlated features (multicollinearity) can confuse linear models. It also highlights which features most strongly correlate with numerical targets."
            )
        else:
            st.info("Not enough numerical columns to generate a correlation heatmap.")
            
    with tab3:
        st.markdown("### Feature Analysis")
        st.markdown("<p style='color: #94A3B8; margin-bottom: 20px;'>Examining the distributions and outliers of individual features.</p>", unsafe_allow_html=True)
        
        num_cols = select_top_features(df, categories.get('numerical', []), target_col, problem_type)
        if num_cols:
            fig_dist = plot_numerical_distributions(df, num_cols)
            render_chart_card(
                fig_dist, 
                "Numerical Distributions (Histograms)", 
                "**Why it matters:** Checks for skewness and multimodality. Highly skewed features often require log transformations before modeling."
            )
            
            fig_box = plot_boxplots(df, num_cols)
            render_chart_card(
                fig_box, 
                "Outlier Detection (Box Plots)", 
                "**Why it matters:** Highlights extreme values (outliers) that might distort algorithms like Linear Regression or K-Means Clustering."
            )
            
        cat_cols = [c for c in categories.get('categorical', []) if c != target_col][:8]
        if cat_cols:
            fig_count = plot_count_plots(df, cat_cols)
            render_chart_card(
                fig_count, 
                "Categorical Frequencies", 
                "**Why it matters:** Reveals dominant categories and rare classes that may need to be grouped together ('Other') during preprocessing."
            )
            
    with tab4:
        st.markdown("### Target Analysis")
        if target_col and target_col in df.columns and target_col != "Unknown":
            st.markdown(f"<p style='color: #94A3B8; margin-bottom: 20px;'>Deep dive into the target variable: <strong>{target_col}</strong></p>", unsafe_allow_html=True)
            
            fig_target = plot_target_distribution(df, target_col, problem_type)
            render_chart_card(
                fig_target, 
                f"Target Distribution: {target_col}", 
                "**Why it matters:** Checks for severe class imbalance (in classification) or extreme skewness (in regression), dictating our sampling and metric strategies."
            )
            
            if num_cols or cat_cols:
                fig_vs = plot_target_vs_features(df, target_col, num_cols, cat_cols, problem_type)
                if fig_vs:
                    render_chart_card(
                        fig_vs, 
                        "Feature vs. Target Relationships", 
                        "**Why it matters:** Visually confirms if a feature holds predictive power over the target variable (e.g. clear separations in box plots or strong scatter trends)."
                    )
        else:
            st.warning("No valid target column identified for target analysis.")

    st.markdown("<br>", unsafe_allow_html=True)
    render_prev_next("Analysis", "ML Advisor")
