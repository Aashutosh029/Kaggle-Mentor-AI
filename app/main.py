import streamlit as st
import pandas as pd
import os
import sys
import time
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv(override=True)

# Ensure the root project directory is in the sys path to import local modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from agents.adk_coordinator import ADKCoordinatorAgent as CoordinatorAgent
from app.components.sidebar import render_sidebar
from app.components.dataset_overview import render_dataset_overview
from app.components.eda_results import render_eda_results
from app.components.ml_advisor import render_ml_advisor
from app.components.home import render_home
from app.components.ai_insights import render_ai_insights
from app.components.export_page import render_export_page
from app.components.settings_page import render_settings
from utils.logger import logger

from app.components.timeline import AgentTimeline
from app.components.navigation import render_provider_badge

def process_dataset(df: pd.DataFrame):
    """
    Processes the dataset using the CoordinatorAgent and caches the result in session state.
    Displays a real-time execution timeline using Streamlit status components.
    """
    if "analysis_results" not in st.session_state:
        logger.info("Initializing CoordinatorAgent for dataset processing.")
        
        start_total = time.time()
        st.session_state["execution_times"] = {}
        
        coordinator = CoordinatorAgent(df)
        timeline = AgentTimeline()
        timeline.update_agent("Coordinator Agent", "Running...")
        
        last_time = time.time()
        current_agent = "Initialization"
        
        try:
            # Consume the generator to provide real-time updates
            for agent_name, state in coordinator.run_workflow_generator():
                if agent_name == "Done":
                    timeline.complete_all()
                    st.session_state["analysis_results"] = state
                    st.session_state["analysis_context"] = state.get("context_object")
                    
                    # Log final time
                    now = time.time()
                    st.session_state["execution_times"][current_agent] = now - last_time
                    
                    # Update Planner Decision if available
                    ml_state = state.get("MLAdvisorAgent", {})
                    if isinstance(ml_state, dict):
                        prob_type = ml_state.get("problem_type", "Unknown")
                        workflow = "Dataset Profiling -> EDA -> Visualization -> ML Strategy"
                        timeline.update_planner_decision(prob_type, workflow)
                        
                    break
                    
                if state == "Running...":
                    # Finished previous agent, mark time
                    now = time.time()
                    if current_agent != "Initialization":
                        st.session_state["execution_times"][current_agent] = now - last_time
                    current_agent = agent_name
                    last_time = now
                    
                    timeline.update_agent(agent_name, "Running...")
                else:
                    timeline.update_agent(agent_name, state)
                    
            st.session_state["execution_times"]["Total Time"] = time.time() - start_total
            logger.info("Dataset processing completed successfully.")
        except Exception as e:
            st.error("The analysis pipeline encountered a critical error. Please ensure your API quota is not exhausted and try again.")
            logger.error(f"Analysis failed: {e}")

def inject_custom_css():
    st.markdown("""
        <style>
        /* Modernized AI Workspace Theme */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
        
        .stApp {
            font-family: "Inter", sans-serif;
            background-color: #0E1117; /* Streamlit dark theme default */
        }
        
        /* Reduce top padding */
        .block-container {
            padding-top: 2rem !important;
            padding-bottom: 5rem !important;
        }
        
        /* Premium Metric Cards (Glassmorphism) */
        div[data-testid="metric-container"] {
            background-color: rgba(255, 255, 255, 0.03);
            border: 1px solid rgba(255, 255, 255, 0.1);
            padding: 20px;
            border-radius: 12px;
            box-shadow: 0px 4px 6px rgba(0, 0, 0, 0.3);
            text-align: center;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        div[data-testid="metric-container"]:hover {
            transform: translateY(-2px);
            box-shadow: 0px 6px 12px rgba(0, 0, 0, 0.4);
            border-color: rgba(255, 255, 255, 0.2);
        }
        
        /* Footer Styling */
        .footer {
            margin-top: 60px;
            color: rgba(255,255,255,0.4);
            text-align: center;
            padding: 20px;
            font-size: 0.85em;
            pointer-events: none;
            border-top: 1px solid rgba(255,255,255,0.05);
        }
        
        /* Global Text Wrapping */
        .stMarkdown p, .stMarkdown li, .stMarkdown span, .stMarkdown div {
            word-wrap: break-word !important;
            overflow-wrap: break-word !important;
            white-space: normal !important;
            line-height: 1.6;
        }
        
        /* Sidebar Refinements */
        [data-testid="stSidebar"] {
            background-color: rgba(0, 0, 0, 0.2) !important;
            border-right: 1px solid rgba(255, 255, 255, 0.05);
        }
        [data-testid="stSidebar"] * {
            word-wrap: break-word !important;
            overflow-wrap: break-word !important;
        }
        
        /* Styled Headers */
        h1, h2, h3 {
            font-weight: 600 !important;
            letter-spacing: -0.02em;
        }
        
        /* Primary Button Enhancements */
        .stButton button {
            border-radius: 8px !important;
            font-weight: 500 !important;
            transition: all 0.2s ease !important;
        }
        </style>
    """, unsafe_allow_html=True)

def render_empty_state(title: str, msg: str):
    """Renders a premium empty state with clear context and next steps."""
    st.markdown(
        f"""
        <div style="
            text-align: center; 
            padding: 60px 20px; 
            background: linear-gradient(145deg, rgba(255,255,255,0.03) 0%, rgba(255,255,255,0.01) 100%);
            border: 1px solid rgba(255,255,255,0.05);
            border-radius: 16px; 
            margin-top: 30px;
            box-shadow: inset 0 0 20px rgba(0,0,0,0.2);
        ">
            <div style="font-size: 48px; margin-bottom: 20px; opacity: 0.8;">🧭</div>
            <h2 style="color: #E2E8F0; margin-bottom: 12px; font-weight: 600;">{title}</h2>
            <p style="color: #94A3B8; font-size: 1.1em; max-width: 500px; margin: 0 auto 25px auto; line-height: 1.5;">{msg}</p>
        </div>
        """, unsafe_allow_html=True
    )
    # Streamlit button for CTA
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        if st.button("Return to Dashboard", use_container_width=True, type="primary"):
            st.session_state["nav_override"] = "Dashboard"
            st.rerun()

def main():
    try:
        # Set the page configuration including the browser tab title
        st.set_page_config(page_title="Kaggle Mentor AI", page_icon="🤖", layout="wide", initial_sidebar_state="expanded")
        
        # Inject Custom Dashboard CSS
        inject_custom_css()
        
        # Render footer
        st.markdown("<div class='footer'>Built with Google ADK, AI Engine and MCP.</div>", unsafe_allow_html=True)
        
        if "app_initialized" not in st.session_state:
            logger.info("Application startup: Kaggle Mentor AI Streamlit interface initialized.")
            st.session_state["app_initialized"] = True
            
            # Initialize provider states globally to prevent "Unknown" state
            if "persistent_ai_provider" not in st.session_state:
                st.session_state["persistent_ai_provider"] = os.getenv("AI_MODE", "Gemini").capitalize()
            if "persistent_gemini_model" not in st.session_state:
                st.session_state["persistent_gemini_model"] = "gemini-2.5-flash"
            if "persistent_ollama_model" not in st.session_state:
                st.session_state["persistent_ollama_model"] = "gemma3:4b"

        # Render Sidebar and get selections
        selected_nav = render_sidebar()
        
        # Render Provider Badge globally
        render_provider_badge()
        
        if "df" not in st.session_state:
            # Clear any stale results
            if "analysis_results" in st.session_state:
                del st.session_state["analysis_results"]
            if "dataset_explanation" in st.session_state:
                del st.session_state["dataset_explanation"]
            
            if selected_nav == "Settings":
                render_settings()
            else:
                # Render Home Page for empty state
                render_home()
            return

        # Get df from session state
        df = st.session_state["df"]
        
        # Handle Missing Values gracefully (Warning)
        if df.isnull().all().all():
            st.warning("⚠️ Warning: All values in this dataset are missing (NaN). The analysis might not be highly meaningful.")

        # Run Analysis (only triggers if not cached)
        if st.session_state.get("trigger_analysis"):
            process_dataset(df)
            st.session_state["trigger_analysis"] = False
            
        if "analysis_results" in st.session_state:
            # Extract Results
            results = st.session_state["analysis_results"]
            structured_analysis = results.get("dataset_analysis", {})
            profile = structured_analysis.get("results", {})
            eda_results = results.get("eda_analysis", {})
            ml_recommendations = results.get("ml_recommendation", {})
            context_obj = st.session_state.get("analysis_context")
            
            # Display banners for agent warnings or fallbacks if present in context
            if context_obj and context_obj.metadata:
                meta = context_obj.metadata
                if meta.get("dataset_agent_error"):
                    st.warning("⚠️ **Dataset Agent Warning**: Base profiling could not complete. Reverting to rule-based defaults.")
                if meta.get("eda_agent_error"):
                    st.warning("⚠️ **EDA Agent Warning**: Statistical analysis encountered an error. Some visualizations or metrics may be unavailable.")
                if meta.get("ml_agent_error"):
                    st.warning("⚠️ **ML Advisor Agent Warning**: Machine learning recommendation logic did not complete.")
                if meta.get("ai_provider_failed"):
                    st.info("ℹ️ **Local Engine Fallback**: The AI Provider (Gemini/Ollama) was offline or hit rate limits. Kaggle Mentor AI is running in Local Rule-Based fallback mode.")
        else:
            structured_analysis, profile, eda_results, ml_recommendations, context_obj = {}, {}, {}, {}, None
        
        # Route to the Selected Component Page
        if selected_nav == "Dashboard":
            render_home(df)
            
        elif selected_nav == "Analysis":
            if not profile:
                render_empty_state("No Analysis Available", "Run analysis from the Dashboard to generate insights.")
            else:
                render_dataset_overview(df, structured_analysis, profile, context_obj)
            
        elif selected_nav == "Visualizations":
            if not eda_results:
                render_empty_state("No Visualizations Available", "Run analysis from the Dashboard to generate charts.")
            else:
                if st.session_state.get("dataset_type") == "nlp":
                    from app.components.nlp_eda import render_nlp_eda
                    render_nlp_eda(df)
                else:
                    render_eda_results(df, eda_results, context_obj)
            
        elif selected_nav == "ML Advisor":
            if not ml_recommendations:
                render_empty_state("ML Recommendations Not Ready", "Run analysis from the Dashboard to generate ML strategy.")
            else:
                if st.session_state.get("dataset_type") == "nlp":
                    from app.components.nlp_advisor import render_nlp_advisor
                    render_nlp_advisor(df)
                else:
                    render_ml_advisor(profile, eda_results, ml_recommendations, context_obj)
            
        elif selected_nav == "Export":
            if not ml_recommendations:
                render_empty_state("No Export Available", "Complete the analysis before exporting reports.")
            else:
                selected_csv = st.session_state.get("selected_csv_path", "dataset.csv")
                render_export_page(structured_analysis, eda_results, ml_recommendations, selected_csv, context_obj)
            
        elif selected_nav == "Settings":
            render_settings()

    except Exception as e:
        # Catch-all for any other unexpected application errors
        logger.error(f"Unexpected application error: {e}")
        st.error("An unexpected system error occurred. Please clear the session in Settings if this persists.")

# Standard Python idiom to execute the main function when the script is run directly
if __name__ == "__main__":
    main()
