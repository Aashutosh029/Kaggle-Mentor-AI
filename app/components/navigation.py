import streamlit as st

def render_provider_badge():
    """
    Renders a compact provider badge at the top of the app indicating
    the active AI provider, model, and status.
    """
    provider = st.session_state.get("persistent_ai_provider", "Gemini")
    
    if provider.lower() == "local":
        badge_text = "🟢 Local Mode"
        model = "Rule-based Engine"
    elif provider.lower() == "ollama":
        badge_text = "🟣 Ollama"
        model = st.session_state.get("persistent_ollama_model", "gemma3:4b")
    else:
        badge_text = "🔵 Gemini"
        model = st.session_state.get("persistent_gemini_model", "gemini-2.5-flash")
    session_id = st.session_state.get("session_id", None)
    session_status = "Restored Previous Session" if session_id else "Session Active"
    
    st.markdown(
        f"""
        <div style="
            display: flex; 
            justify-content: flex-end; 
            align-items: center; 
            padding: 5px 15px; 
            background: rgba(128,128,128,0.1); 
            border-radius: 20px; 
            font-size: 0.85em; 
            margin-bottom: 20px;
            width: fit-content;
            margin-left: auto;">
            <span style="font-weight: 600; margin-right: 10px; color: #4285F4;">🛡️ Google ADK Active</span>
            <span style="color: gray; margin-right: 10px;">|</span>
            <span style="font-weight: 600; margin-right: 10px;">{badge_text}</span>
            <span style="color: gray; margin-right: 10px;">•</span>
            <span style="color: gray; margin-right: 10px;">Model: {model}</span>
            <span style="color: gray; margin-right: 10px;">|</span>
            <span style="color: gray; font-style: italic;">{session_status}</span>
        </div>
        """,
        unsafe_allow_html=True
    )

def render_page_header(title: str, description: str, breadcrumb: str):
    """
    Renders a consistent page header with breadcrumb, title, and description.
    """
    st.markdown(
        f"""
        <div style="margin-bottom: 20px;">
            <div style="color: gray; font-size: 0.9em; margin-bottom: 5px;">{breadcrumb}</div>
            <h2 style="margin: 0; font-weight: 600;">{title}</h2>
            <p style="color: gray; margin-top: 5px;">{description}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

def render_prev_next(prev_page: str, next_page: str):
    """
    Renders previous and next navigation buttons at the bottom of the page.
    """
    st.markdown("<br><hr style='margin-top: 30px; margin-bottom: 20px;'>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col1:
        if prev_page:
            if st.button(f"⬅️ Previous: {prev_page}", key=f"nav_prev_{prev_page}", use_container_width=True):
                st.session_state["nav_override"] = prev_page
                st.rerun()
                
    with col3:
        if next_page:
            if st.button(f"Next: {next_page} ➡️", key=f"nav_next_{next_page}", use_container_width=True):
                st.session_state["nav_override"] = next_page
                st.rerun()
