import streamlit as st
import markdown
import re

def render_ai_response(content: str, title: str = "🧠 AI Insights", border_color: str = "#1c83e1"):
    """
    Renders an AI response in a consistent, professional card format.
    Converts markdown to HTML to ensure proper rendering without Streamlit quirks.
    """
    # Clean up markdown code block wrappers if they exist (e.g. ```markdown ... ```)
    content = re.sub(r'^```markdown\s*', '', content, flags=re.IGNORECASE)
    content = re.sub(r'```\s*$', '', content)
    
    # Convert Markdown to HTML
    html_content = markdown.markdown(content, extensions=['tables', 'fenced_code', 'nl2br'])
    
    st.markdown(
        f'''
        <div style="
            background: linear-gradient(145deg, rgba(28, 131, 225, 0.05) 0%, rgba(28, 131, 225, 0.01) 100%);
            border-left: 4px solid {border_color}; 
            border-radius: 12px; 
            padding: 25px; 
            margin: 20px 0; 
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            font-family: 'Inter', sans-serif;
            color: #E2E8F0;
            overflow-wrap: break-word;
            word-wrap: break-word;
        ">
            <h3 style="margin-top: 0; margin-bottom: 15px; color: {border_color}; font-weight: 600; display: flex; align-items: center; gap: 8px;">
                ✨ {title}
            </h3>
            <div style="font-size: 1.05em; line-height: 1.7; color: #CBD5E1;">
                {html_content}
            </div>
        </div>
        ''', 
        unsafe_allow_html=True
    )
