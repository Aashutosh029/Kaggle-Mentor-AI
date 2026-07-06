import streamlit as st
import os
from utils.logger import logger

from utils.health_score import calculate_dataset_health

def calculate_health_score(df, missing_vals=None, duplicate_rows=None):
    if df is None or df.empty:
        return "Unknown"
        
    _, rating = calculate_dataset_health(df)
    return rating

def reset_workspace():
    """
    Centralized function responsible for resetting the entire application state.
    Clears all datasets, ML/EDA results, caches, and resets all navigation variables.
    """
    # 1. Clear Data, Results, and Cache
    data_keys = [
        "df", "analysis_results", "analysis_context", "data_source_id",
        "uploaded_file", "selected_csv_path", "extracted_csvs", "trigger_analysis",
        "dataset_explanation", "eda_summary_md", "ml_summary_md", "execution_times",
        "is_generating_explanation"
    ]
    for key in data_keys:
        if key in st.session_state:
            del st.session_state[key]
            
    # 2. Explicitly reset all requested navigation variables to Dashboard
    nav_vars = [
        "current_page", "active_page", "selected_page", 
        "sidebar_selection", "navigation_index", "active_tab"
    ]
    for var in nav_vars:
        st.session_state[var] = "Dashboard"
        
    # 3. Explicitly force main navigation to Dashboard
    st.session_state["nav_override"] = "Dashboard"
    
    # 4. Rerun application to sync state and sidebar
    st.rerun()

def render_sidebar():
    """
    Renders the sidebar for navigation and dataset context.
    Returns the selected navigation pane.
    """
    st.sidebar.markdown(
        """
        <div style='padding-bottom: 10px; margin-bottom: 20px; border-bottom: 1px solid rgba(255,255,255,0.1);'>
            <h2 style='margin-bottom: 0; color: #1c83e1; display: flex; align-items: center; gap: 8px;'>
                🤖 Kaggle Mentor AI
            </h2>
            <p style='color: #94A3B8; font-size: 0.85em; margin-top: 4px;'>ML Workspace</p>
        </div>
        """, 
        unsafe_allow_html=True
    )
    
    # Navigation Radio Buttons
    navigation_options = {
        "Dashboard": "🏠 Dashboard",
        "Analysis": "📊 Analysis",
        "Visualizations": "📈 Visualizations",
        "ML Advisor": "🤖 ML Advisor",
        "Export": "📥 Export",
        "Settings": "⚙️ Settings"
    }
    
    # Check if there is an override from the Next/Prev buttons
    if "nav_override" in st.session_state:
        override_key = st.session_state["nav_override"]
        if override_key in navigation_options:
            st.session_state["nav_radio"] = navigation_options[override_key]
        del st.session_state["nav_override"]
    
    if "nav_radio" not in st.session_state:
        st.session_state["nav_radio"] = list(navigation_options.values())[0]

    st.sidebar.markdown("<div style='font-size: 0.85em; color: #94A3B8; text-transform: uppercase; font-weight: 600; letter-spacing: 0.05em; margin-bottom: 10px;'>Navigation</div>", unsafe_allow_html=True)
    selected_nav_label = st.sidebar.radio(
        "Navigation", 
        list(navigation_options.values()),
        key="nav_radio",
        label_visibility="collapsed"
    )
    
    # Map back to internal name
    selected_nav = next(k for k, v in navigation_options.items() if v == selected_nav_label)
    
    st.sidebar.divider()
    
    # Dataset Summary if loaded
    if "df" in st.session_state:
        st.sidebar.markdown("<div style='font-size: 0.85em; color: #94A3B8; text-transform: uppercase; font-weight: 600; letter-spacing: 0.05em; margin-bottom: 15px;'>Dataset Identity</div>", unsafe_allow_html=True)
        
        df_name = st.session_state.get("data_source_id", "Unknown Dataset")
        df = st.session_state["df"]
        rows, cols = df.shape
        missing_vals = df.isnull().sum().sum()
        duplicates = df.duplicated().sum()
        health = calculate_health_score(df, missing_vals, duplicates)
        
        name = os.path.basename(df_name)
        if len(name) > 25:
            name = name[:22] + "..."
            
        # Pull extracted ML info if analysis is done
        analysis_res = st.session_state.get("analysis_results", {})
        ml_rec = analysis_res.get("MLAdvisorAgent", {})
        prob_type = ml_rec.get("problem_type", "Pending") if isinstance(ml_rec, dict) else "Pending"
        target_col = ml_rec.get("target_column", "Pending") if isinstance(ml_rec, dict) else "Pending"
        
        st.sidebar.markdown(
            f"""
            <div style="background-color: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.1); border-radius: 8px; padding: 12px; font-size: 0.9em; margin-bottom: 20px;">
                <div style="margin-bottom: 8px; font-weight: 600; color: #E2E8F0;">{name}</div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 4px; color: #94A3B8;"><span>Rows/Cols:</span> <span style="color: #E2E8F0;">{rows:,} / {cols:,}</span></div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 4px; color: #94A3B8;"><span>Target:</span> <span style="color: #E2E8F0;">{target_col}</span></div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 4px; color: #94A3B8;"><span>Problem:</span> <span style="color: #E2E8F0;">{prob_type}</span></div>
                <div style="display: flex; justify-content: space-between; color: #94A3B8;"><span>Health:</span> <span style="color: #E2E8F0;">{health}</span></div>
            </div>
            """, 
            unsafe_allow_html=True
        )
        
        st.sidebar.markdown("<div style='font-size: 0.85em; color: #94A3B8; text-transform: uppercase; font-weight: 600; letter-spacing: 0.05em; margin-bottom: 15px;'>AI Workflow</div>", unsafe_allow_html=True)
        
        # Calculate steps
        has_results = "analysis_results" in st.session_state
        step_idx = 0
        if selected_nav == "Dashboard" and not has_results:
            step_idx = 0
        elif selected_nav == "Dashboard" and has_results:
            step_idx = 1
        elif selected_nav == "Analysis":
            step_idx = 2
        elif selected_nav == "Visualizations":
            step_idx = 3
        elif selected_nav == "ML Advisor":
            step_idx = 4
        elif selected_nav == "Export":
            step_idx = 5
            
        steps = [
            ("Upload Dataset", step_idx >= 0),
            ("Profiling & Target Detection", has_results),
            ("EDA Findings", step_idx >= 2),
            ("Visualizations", step_idx >= 3),
            ("ML Strategy", step_idx >= 4),
            ("Export Reports", step_idx >= 5)
        ]
        
        workflow_html = "<div style='margin-bottom: 25px;'>"
        for i, (step_name, is_done) in enumerate(steps):
            icon = "✅" if is_done else "⏳"
            color = "#E2E8F0" if is_done else "#64748B"
            weight = "600" if i == step_idx else "400"
            workflow_html += f"<div style='color: {color}; font-weight: {weight}; margin-bottom: 6px; font-size: 0.9em; display: flex; align-items: center; gap: 8px;'><span>{icon}</span> {step_name}</div>"
        workflow_html += "</div>"
        st.sidebar.markdown(workflow_html, unsafe_allow_html=True)
        
        if st.sidebar.button("Close Workspace", width="stretch", key="btn_clear_data_sidebar"):
            reset_workspace()

    return selected_nav
