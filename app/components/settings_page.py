import streamlit as st
import os
import time

from app.components.navigation import render_page_header, render_prev_next

def _get_ollama_models():
    """Attempt to fetch installed Ollama models, fallback if unavailable."""
    try:
        import requests
        response = requests.get("http://localhost:11434/api/tags", timeout=1)
        if response.status_code == 200:
            models = response.json().get('models', [])
            return [m['name'] for m in models] if models else ["gemma3:4b (Mocked Fallback)"]
    except Exception:
        pass
    return ["gemma3:4b (Mocked Fallback)", "llama3", "mistral"]

def render_settings():
    """
    Renders the Settings page where users can configure app behaviors and view metadata.
    """
    render_page_header(
        title="Settings & Preferences", 
        description="Configure AI providers, manage performance, and application behavior.",
        breadcrumb="Dashboard > Settings"
    )
    
    # Provider Persistence Init
    if "persistent_ai_provider" not in st.session_state:
        st.session_state["persistent_ai_provider"] = "Gemini"
    if "persistent_gemini_model" not in st.session_state:
        st.session_state["persistent_gemini_model"] = "gemini-2.5-flash"
    if "persistent_ollama_model" not in st.session_state:
        st.session_state["persistent_ollama_model"] = _get_ollama_models()[0]

    tab1, tab2, tab3, tab4 = st.tabs(["🤖 AI Providers", "⚡ Performance", "🎨 Appearance", "ℹ️ About"])
    
    with tab1:
        st.subheader("AI Provider Management")
        st.markdown("Select and configure the AI backend used for explanations and ML insights.")
        
        provider = st.radio(
            "Active Provider", 
            ["Gemini", "Ollama", "Local"],
            index=["Gemini", "Ollama", "Local"].index(st.session_state["persistent_ai_provider"]),
            horizontal=True
        )
        
        # When provider changes, update session state safely
        if provider != st.session_state["persistent_ai_provider"]:
            st.session_state["persistent_ai_provider"] = provider
            # Rerun is NOT required here natively as Streamlit updates state dynamically on radio interaction, 
            # but to force UI refresh safely:
            st.rerun()

        # Provider Cards
        if provider == "Gemini":
            st.markdown(
                """
                <div style="background-color: white; border-left: 5px solid #1c83e1; border-radius: 8px; padding: 15px; margin-top: 15px; box-shadow: 0 2px 5px rgba(0,0,0,0.05);">
                    <div style="display: flex; justify-content: space-between;">
                        <h4 style="margin: 0;">🔵 Google Gemini</h4>
                        <span style="background-color: #1ce198; color: white; padding: 2px 8px; border-radius: 12px; font-size: 0.8em; font-weight: bold;">🟢 Available</span>
                    </div>
                    <p style="color: gray; font-size: 0.9em;">Cloud-based LLM via Google API.</p>
                </div>
                """, unsafe_allow_html=True
            )
            gemini_options = ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-1.5-pro", "gemini-1.0-pro"]
            selected_model = st.selectbox(
                "Select Model", 
                gemini_options, 
                index=gemini_options.index(st.session_state["persistent_gemini_model"]) if st.session_state["persistent_gemini_model"] in gemini_options else 0
            )
            if selected_model != st.session_state["persistent_gemini_model"]:
                st.session_state["persistent_gemini_model"] = selected_model
                st.rerun()

        elif provider == "Ollama":
            available_models = _get_ollama_models()
            is_running = not available_models[0].endswith("(Mocked Fallback)")
            badge = '<span style="background-color: #1ce198; color: white; padding: 2px 8px; border-radius: 12px; font-size: 0.8em; font-weight: bold;">🟢 Running</span>' if is_running else '<span style="background-color: #e13c1c; color: white; padding: 2px 8px; border-radius: 12px; font-size: 0.8em; font-weight: bold;">🔴 Offline</span>'
            
            st.markdown(
                f"""
                <div style="background-color: white; border-left: 5px solid #8e1ce1; border-radius: 8px; padding: 15px; margin-top: 15px; box-shadow: 0 2px 5px rgba(0,0,0,0.05);">
                    <div style="display: flex; justify-content: space-between;">
                        <h4 style="margin: 0;">🟣 Ollama Local LLM</h4>
                        {badge}
                    </div>
                    <p style="color: gray; font-size: 0.9em;">Privacy-first local inference engine.</p>
                </div>
                """, unsafe_allow_html=True
            )
            
            if not is_running:
                st.error("Ollama is not running. Start the Ollama service to fetch installed models natively.")
                
            selected_model = st.selectbox(
                "Select Model", 
                available_models,
                index=available_models.index(st.session_state["persistent_ollama_model"]) if st.session_state["persistent_ollama_model"] in available_models else 0
            )
            if selected_model != st.session_state["persistent_ollama_model"]:
                st.session_state["persistent_ollama_model"] = selected_model
                st.rerun()

        else:
            st.markdown(
                """
                <div style="background-color: white; border-left: 5px solid #1ce198; border-radius: 8px; padding: 15px; margin-top: 15px; box-shadow: 0 2px 5px rgba(0,0,0,0.05);">
                    <div style="display: flex; justify-content: space-between;">
                        <h4 style="margin: 0;">🟢 Local Rule-Based Engine</h4>
                        <span style="background-color: #1ce198; color: white; padding: 2px 8px; border-radius: 12px; font-size: 0.8em; font-weight: bold;">🟢 Available</span>
                    </div>
                    <p style="color: gray; font-size: 0.9em;">Ultra-fast, deterministic rule-based analysis. No LLM utilized.</p>
                </div>
                """, unsafe_allow_html=True
            )

        st.info("ℹ️ Switching providers updates the active model but does NOT clear your analysis context or require a rerun of the Dataset/EDA agents.")

    with tab2:
        st.subheader("Performance Dashboard")
        st.markdown("Execution times for your most recent analysis pipeline.")
        
        exec_times = st.session_state.get("execution_times", {})
        
        if not exec_times:
            st.info("No analysis has been run yet. Run the analysis to view performance metrics.")
        else:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Dataset Profiling", f"{exec_times.get('Dataset Agent', 0):.2f}s")
            with col2:
                st.metric("EDA Generation", f"{exec_times.get('EDA Agent', 0):.2f}s")
            with col3:
                st.metric("ML Advisor Logic", f"{exec_times.get('ML Advisor Agent', 0):.2f}s")
                
            st.divider()
            
            # The total time may be slightly more than the sum of agents due to overhead
            total = exec_times.get('Total Time', 0)
            st.metric("Total Analysis Time", f"{total:.2f}s")

    with tab3:
        st.subheader("Appearance")
        st.markdown(
            """
            <div style="background-color: white; border: 1px solid rgba(0,0,0,0.1); border-radius: 8px; padding: 15px; box-shadow: 0 2px 5px rgba(0,0,0,0.05);">
                <p style="margin: 0; font-weight: 600; font-size: 1.1em;">Theme</p>
                <p style="margin: 5px 0 0 0; color: gray;">System Default</p>
            </div>
            """, unsafe_allow_html=True
        )
        st.info("To change the appearance, open the Streamlit menu (⋮) → Settings → Appearance and select Light, Dark, or System.")
        
        st.divider()
        
        st.markdown("### 🚨 Danger Zone")
        st.markdown("<p style='color: gray;'>Wiping the session will remove the current loaded dataset and all analysis results.</p>", unsafe_allow_html=True)
        if st.button("Clear Session & Reset App", type="primary"):
            for key in list(st.session_state.keys()):
                if key != "app_initialized":
                    del st.session_state[key]
            st.success("Session cleared! The app is resetting...")
            st.rerun()

    with tab4:
        st.subheader("About Kaggle Mentor AI")
        st.markdown(
            f"""
            **Version**: 2.0.0 (Professional Edition)  
            **Architecture**: Hierarchical Multi-Agent Delegation Pipeline  
            **Active Provider**: {st.session_state.get("persistent_ai_provider", "Gemini")}  
            
            **Libraries Used**:
            - Streamlit & Pandas
            - Plotly for EDA
            - Google ADK (Agent Development Kit)
            - SqliteSessionService (State Persistence)
            - MCP & Kaggle API
            - Google Generative AI (gemini-2.5-flash)
            """
        )
        
    render_prev_next("Export", None)
