import streamlit as st
import os
import json
from report.report_generator import ReportGenerator
from report.pdf_exporter import PDFExporter
from report.notebook_generator import NotebookGenerator
from report.export_manager import ExportManager
from app.components.navigation import render_page_header, render_prev_next
from app.components.ui_helpers import render_ai_response

def _generate_markdown_report(context_obj=None):
    """Generates the Markdown string representation of the full report."""
    rg = ReportGenerator()
    
    # Extract AI explanations from session state
    dataset_explanation = st.session_state.get("dataset_explanation", "")
    ml_summary = st.session_state.get("ml_summary_md", "")
    df = st.session_state.get("df", None)
    
    return rg.generate_report(
        context_obj=context_obj,
        dataset_explanation=dataset_explanation,
        ml_summary=ml_summary,
        df=df
    )
    
def validate_context(context_obj):
    if not context_obj:
        return False, "AnalysisContext is missing. Complete the analysis before exporting."
    if not context_obj.dataset_profile:
        return False, "Dataset Summary is missing."
    if not context_obj.eda_results:
        return False, "EDA results are missing."
    if not context_obj.ml_results or not context_obj.recommendations:
        return False, "ML Advisor recommendations are missing."
    if "df" not in st.session_state or st.session_state["df"] is None:
        return False, "Dataset (Dataframe for Visualizations) is missing."
        
    # Check for AI insights
    eda = context_obj.eda_results
    if not (eda.get("findings") or eda.get("correlation_insights") or eda.get("text_insights") or eda.get("image_insights") or eda.get("time_series_insights") or eda.get("final_interpretation")):
        return False, "AI Insights are missing."
        
    return True, ""

def render_export_page(selected_csv_path, context_obj=None):
    """
    Renders the Export Results page, allowing users to generate Markdown, PDF, HTML, CSV, and Notebook exports.
    """
    render_page_header(
        title="Export Center", 
        description="Share your insights, code, and artifacts with your team.",
        breadcrumb="Dashboard > Export"
    )
    
    is_valid, error_msg = validate_context(context_obj)
    
    if not is_valid:
        st.warning(f"⚠️ Cannot export: {error_msg}")
        st.info("Please ensure you have completed the Dataset Profiling, EDA, and ML Advisor steps.")
        render_prev_next("ML Advisor", None)
        return
    
    export_manager = ExportManager(export_dir="exports")
    
    # Pre-generate markdown text for preview
    try:
        md_content = _generate_markdown_report(context_obj)
    except Exception as e:
        st.error(f"Failed to generate report preview: {str(e)}")
        render_prev_next("ML Advisor", None)
        return
        
    # 1. AI Assistant Explanation
    render_ai_response(
        "I have compiled all the insights from profiling, data quality analysis, visualizations, and ML strategy into a comprehensive technical report. You can preview the structure below and export it to PDF, Markdown, or an executable Jupyter Notebook for your Kaggle competition.", 
        title="🤖 AI Assistant: Export Summary", 
        border_color="#F59E0B"
    )
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # 2. Interactive Preview
    st.markdown("<h3 style='margin-bottom: 15px;'>👁️ Report Preview</h3>", unsafe_allow_html=True)
    with st.expander("Expand to Preview Technical Report Structure", expanded=False):
        st.markdown(md_content)
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    # 3. Export Formats
    st.markdown("<h3 style='margin-bottom: 20px;'>💾 Export Formats</h3>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(
            """
            <div style="background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.1); border-radius: 12px; padding: 25px; text-align: center; margin-bottom: 15px; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
                <h3 style="margin-top:0; color: #3B82F6; font-weight: 600;">📝 Markdown</h3>
                <p style="color: #94A3B8; font-size: 0.9em; line-height: 1.5; margin-bottom: 0;">Raw text report containing full EDA and ML strategy. Ideal for GitHub Readmes.</p>
            </div>
            """, unsafe_allow_html=True
        )
        if st.button("Download .MD", use_container_width=True, key="btn_export_md"):
            try:
                with st.spinner("Generating Markdown..."):
                    md_path = export_manager.save_file(md_content, base_filename="report", extension="md")
                    st.success(f"✅ Saved to `{md_path}`")
            except Exception as e:
                st.error(f"Failed to generate Markdown report. Reason: {str(e)}")
                
    with col2:
        st.markdown(
            """
            <div style="background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.1); border-radius: 12px; padding: 25px; text-align: center; margin-bottom: 15px; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
                <h3 style="margin-top:0; color: #EF4444; font-weight: 600;">📄 PDF</h3>
                <p style="color: #94A3B8; font-size: 0.9em; line-height: 1.5; margin-bottom: 0;">Clean, formatted PDF version of the report for sharing with stakeholders.</p>
            </div>
            """, unsafe_allow_html=True
        )
        if st.button("Download .PDF", use_container_width=True, key="btn_export_pdf"):
            try:
                with st.spinner("Generating PDF..."):
                    pe = PDFExporter(output_dir="exports")
                    pdf_path = pe.export(md_content, f"report_{export_manager.get_export_path('x','x').split('_')[-1].split('.')[0]}.pdf")
                    st.success(f"✅ Saved to `{pdf_path}`")
            except Exception as e:
                st.error(f"Failed to generate PDF. Reason: {str(e)}")
                
    with col3:
        st.markdown(
            """
            <div style="background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.1); border-radius: 12px; padding: 25px; text-align: center; margin-bottom: 15px; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
                <h3 style="margin-top:0; color: #F59E0B; font-weight: 600;">📓 Notebook</h3>
                <p style="color: #94A3B8; font-size: 0.9em; line-height: 1.5; margin-bottom: 0;">Executable Jupyter template pre-loaded with dataset loading scripts and basic EDA.</p>
            </div>
            """, unsafe_allow_html=True
        )
        if st.button("Download .IPYNB", use_container_width=True, key="btn_export_notebook"):
            try:
                with st.spinner("Generating Notebook and bundling dataset..."):
                    # First, ensure the dataset is copied to the exports folder
                    import shutil
                    csv_basename = "dataset.csv"
                    if selected_csv_path and os.path.exists(selected_csv_path):
                        csv_basename = os.path.basename(selected_csv_path)
                        dest_csv_path = os.path.join(export_manager.export_dir, csv_basename)
                        shutil.copy(selected_csv_path, dest_csv_path)
                    elif "df" in st.session_state and st.session_state["df"] is not None:
                        # Fallback to saving the current DF state
                        dest_csv_path = os.path.join(export_manager.export_dir, csv_basename)
                        st.session_state["df"].to_csv(dest_csv_path, index=False)
                        
                    ng = NotebookGenerator(output_dir="exports")
                    
                    target_col = context_obj.ml_results.get("target_column", "Unknown")
                    dataset_explanation = st.session_state.get("dataset_explanation", "")
                    ml_summary = st.session_state.get("ml_summary_md", "")

                    nb_path = ng.generate_notebook(
                        dataset_path=csv_basename,
                        context_obj=context_obj,
                        dataset_explanation=dataset_explanation,
                        ml_summary=ml_summary,
                        filename="analysis_notebook.ipynb",
                        df=st.session_state.get("df")
                    )
                    
                    st.success(f"✅ Saved Notebook to `{nb_path}` and bundled dataset `{csv_basename}`.")
            except Exception as e:
                import logging
                logging.error(f"Failed to generate notebook: {e}", exc_info=True)
                st.error(f"Unable to generate notebook. Reason: {e}")

    st.markdown("<br>", unsafe_allow_html=True)
    render_prev_next("ML Advisor", None)

