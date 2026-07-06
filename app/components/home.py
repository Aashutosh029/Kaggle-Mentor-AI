import streamlit as st
import pandas as pd
import os
import time
from utils.kaggle_downloader import download_and_extract
from tools.kaggle_auth import is_kaggle_configured, get_setup_instructions, validate_credentials
from app.components.sidebar import calculate_health_score
from app.components.navigation import render_page_header, render_prev_next

def render_home(df: pd.DataFrame = None):
    """
    Renders the professional Dashboard landing page for Kaggle Mentor AI.
    """
    st.markdown("""
        <div style='padding-bottom: 20px;'>
            <h1 style='margin-bottom: 0;'>Kaggle Mentor AI</h1>
            <p style='color: gray; font-size: 1.1em; margin-top: 5px;'>AI-powered Dataset Analysis & Machine Learning Recommendation Assistant</p>
        </div>
    """, unsafe_allow_html=True)
    
    if df is not None:
        dataset_name = os.path.basename(st.session_state.get("data_source_id", "Uploaded Dataset"))
        
        st.markdown("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        colA, colB = st.columns([4, 1])
        with colA:
            st.markdown(f"<div style='font-size: 1.2em; font-weight: 600; color: #E2E8F0;'>📄 {dataset_name}</div>", unsafe_allow_html=True)
            st.markdown("<div style='color: #94A3B8; font-size: 0.9em;'>Only one active dataset is permitted. Please remove it before uploading another.</div>", unsafe_allow_html=True)
        with colB:
            if st.button("❌ Remove", key="remove_dataset_btn", use_container_width=True):
                from app.components.sidebar import reset_workspace
                reset_workspace()
        st.markdown("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        
        provider = st.session_state.get("persistent_ai_provider", "Gemini")
        model = "Rule-based Engine" if provider.lower() == 'local' else st.session_state.get(f"persistent_{provider.lower()}_model", "Unknown")
        
        has_results = "analysis_results" in st.session_state
        analysis_status = "✅ Completed" if has_results else "⏳ Not Started"
        
        # Calculate time (mocked for visual if not available)
        analysis_time = "Unknown"
        if has_results:
            analysis_time = "Ready" # Can be updated if actual timing is stored
            
        # Calculate metrics
        rows, cols = df.shape
        missing_vals = df.isnull().sum().sum()
        duplicate_rows = df.duplicated().sum()
        memory_usage = df.memory_usage(deep=True).sum() / (1024 * 1024)
        health_score = calculate_health_score(df, missing_vals, duplicate_rows)
        
        # Pull ADK Planner problem type / target if available
        analysis_res = st.session_state.get("analysis_results", {})
        ml_rec = analysis_res.get("MLAdvisorAgent", {})
        problem_type = ml_rec.get("problem_type", "Unknown") if isinstance(ml_rec, dict) else "Unknown"
        target_col = ml_rec.get("target_column", "Unknown") if isinstance(ml_rec, dict) else "Unknown"
        
        has_results = "analysis_results" in st.session_state
        
        st.markdown("<h2 style='font-weight: 600; margin-bottom: 20px;'>Dashboard</h2>", unsafe_allow_html=True)
        
        # Split into columns for Identity and Health
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📊 Dataset Identity")
            st.markdown(
                f"""
                <div style="background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.1); border-radius: 12px; padding: 20px; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
                    <div style="margin-bottom: 10px;"><span style="color: #94A3B8;">Name:</span> <strong style="color: #E2E8F0;">{dataset_name}</strong></div>
                    <div style="margin-bottom: 10px;"><span style="color: #94A3B8;">Shape:</span> <strong style="color: #E2E8F0;">{rows:,} rows × {cols:,} columns</strong></div>
                    <div style="margin-bottom: 10px;"><span style="color: #94A3B8;">Target:</span> <strong style="color: #10B981;">{target_col}</strong></div>
                    <div><span style="color: #94A3B8;">Problem Type:</span> <strong style="color: #3B82F6;">{problem_type}</strong></div>
                </div>
                """, unsafe_allow_html=True
            )
            
        with col2:
            st.markdown("### 🏥 Dataset Health")
            st.markdown(
                f"""
                <div style="background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.1); border-radius: 12px; padding: 20px; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
                    <div style="margin-bottom: 10px;"><span style="color: #94A3B8;">Missing Values:</span> <strong style="color: {'#EF4444' if missing_vals > 0 else '#10B981'};">{missing_vals:,}</strong></div>
                    <div style="margin-bottom: 10px;"><span style="color: #94A3B8;">Duplicate Rows:</span> <strong style="color: {'#F59E0B' if duplicate_rows > 0 else '#10B981'};">{duplicate_rows:,}</strong></div>
                    <div style="margin-bottom: 10px;"><span style="color: #94A3B8;">Memory Usage:</span> <strong style="color: #E2E8F0;">{memory_usage:.2f} MB</strong></div>
                    <div><span style="color: #94A3B8;">Overall Score:</span> <strong style="color: #8B5CF6;">{health_score}</strong></div>
                </div>
                """, unsafe_allow_html=True
            )
            
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Dataset Preview
        st.markdown("### 🔎 Dataset Preview")
        st.dataframe(df.head(100), use_container_width=True, height=250)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # AI Summary & Next Actions
        if not has_results:
            st.markdown("### 🚀 AI Assistant: Next Action")
            st.info("I am ready to analyze this dataset. Click the button below to trigger the multi-agent pipeline which will profile the data, identify the problem type, generate visualizations, and recommend an ML strategy.")
            if st.button("Start Analysis Pipeline", use_container_width=True, type="primary", key="btn_start_analysis_home"):
                st.session_state["trigger_analysis"] = True
                st.rerun()
        else:
            st.markdown("### 🧠 AI Assistant: Summary")
            # Generate a fast static summary
            summary_text = f"This dataset contains **{rows:,} records** with **{cols:,} features**. It has been identified as a **{problem_type}** problem predicting **'{target_col}'**. The data quality is **{health_score.lower()}** with {missing_vals:,} missing values."
            
            from app.components.ui_helpers import render_ai_response
            render_ai_response(summary_text, title="Dataset Overview Context", border_color="#10B981")
            
            st.markdown("<br>", unsafe_allow_html=True)
            colA, colB, colC = st.columns([1, 2, 1])
            with colB:
                if st.button("View Detailed Analysis ➡️", use_container_width=True, type="primary"):
                    st.session_state["nav_override"] = "Analysis"
                    st.rerun()
    else:
        if st.session_state.get("image_dataset_detected"):
            st.error(st.session_state["image_dataset_detected"])
            if st.button("Clear and Try Again", key="btn_clear_image_detected"):
                del st.session_state["image_dataset_detected"]
                st.rerun()
                
        # Enhanced Welcome Banner
        st.markdown(
            """
            <div style="background: linear-gradient(135deg, rgba(28, 131, 225, 0.1) 0%, rgba(28, 131, 225, 0.02) 100%); border: 1px solid rgba(28, 131, 225, 0.2); border-radius: 12px; padding: 25px; margin-bottom: 30px;">
                <h2 style="margin-top: 0; color: #1c83e1; display: flex; align-items: center; gap: 10px;">
                    🤖 Welcome to Kaggle Mentor AI
                </h2>
                <p style="margin-bottom: 0; color: #e2e8f0; font-size: 1.1em; line-height: 1.6;">
                    Your intelligent data science companion. Upload a dataset or connect to Kaggle to automatically generate <strong>Exploratory Data Analysis</strong>, evaluate <strong>Data Quality</strong>, and receive actionable <strong>Machine Learning Recommendations</strong>.
                </p>
            </div>
            """, unsafe_allow_html=True
        )
        
        # Inject Custom CSS for File Uploader & Radio Cards
        st.markdown(
            """
            <style>
            /* File Uploader Customization */
            [data-testid="stFileUploader"] {
                border: 2px dashed rgba(28, 131, 225, 0.4);
                border-radius: 12px;
                padding: 20px;
                background-color: rgba(28, 131, 225, 0.02);
                transition: all 0.2s ease;
                text-align: center;
                margin-top: 10px;
            }
            [data-testid="stFileUploader"]:hover {
                border-color: #1c83e1;
                background-color: rgba(28, 131, 225, 0.05);
            }
            [data-testid="stFileUploader"] section > button {
                background-color: #1c83e1 !important;
                color: white !important;
                border-radius: 8px !important;
                padding: 12px 30px !important;
                font-weight: 600 !important;
                font-size: 1.1em !important;
                border: none !important;
                transition: background-color 0.2s !important;
                margin-top: 10px !important;
            }
            [data-testid="stFileUploader"] section > button:hover {
                background-color: #1565C0 !important;
            }
            
            /* Add Cloud Icon and custom text to File Uploader */
            [data-testid="stFileUploader"] section::before {
                content: "☁️";
                font-size: 48px;
                display: block;
                margin-bottom: 5px;
            }
            [data-testid="stFileUploader"] section::after {
                content: "Drag and drop your dataset here, or click Browse Files";
                display: block;
                color: #94a3b8;
                font-size: 1.1em;
                margin-top: 15px;
                font-weight: 500;
            }
            /* Hide the default small limit text */
            [data-testid="stFileUploader"] small {
                display: none;
            }
            </style>
            """, unsafe_allow_html=True
        )
        
        # Mode Selection using styled radio buttons
        ingestion_mode = st.radio(
            "Select Data Source", 
            ["📁 Upload Local Dataset", "🌐 Kaggle Hub"], 
            horizontal=True,
        )
        
        if ingestion_mode == "📁 Upload Local Dataset":
            # Compact Supported/Unsupported info card
            st.markdown(
                """
                <div style="display: flex; gap: 15px; margin-bottom: 20px; font-size: 0.9em; flex-wrap: wrap;">
                    <div style="flex: 1; min-width: 200px; background-color: rgba(16, 185, 129, 0.1); border: 1px solid rgba(16, 185, 129, 0.3); padding: 15px; border-radius: 8px;">
                        <div style="color: #34d399; font-weight: 600; margin-bottom: 10px; font-size: 1.1em;">✅ Supported Formats</div>
                        <div style="display: flex; gap: 8px; flex-wrap: wrap;">
                            <span style="background-color: rgba(255,255,255,0.1); padding: 4px 10px; border-radius: 6px; border: 1px solid rgba(255,255,255,0.2);">CSV</span>
                            <span style="background-color: rgba(255,255,255,0.1); padding: 4px 10px; border-radius: 6px; border: 1px solid rgba(255,255,255,0.2);">Excel</span>
                            <span style="background-color: rgba(255,255,255,0.1); padding: 4px 10px; border-radius: 6px; border: 1px solid rgba(255,255,255,0.2);">Parquet</span>
                            <span style="background-color: rgba(255,255,255,0.1); padding: 4px 10px; border-radius: 6px; border: 1px solid rgba(255,255,255,0.2);">JSON</span>
                        </div>
                    </div>
                    <div style="flex: 1; min-width: 200px; background-color: rgba(239, 68, 68, 0.1); border: 1px solid rgba(239, 68, 68, 0.3); padding: 15px; border-radius: 8px;">
                        <div style="color: #f87171; font-weight: 600; margin-bottom: 10px; font-size: 1.1em;">❌ Unsupported</div>
                        <div style="color: #cbd5e1; line-height: 1.5;">Images, Audio, Video, Zip Archives, Object Detection, Segmentation</div>
                    </div>
                </div>
                """, unsafe_allow_html=True
            )
            
            uploaded_file = st.file_uploader("Upload Dataset file", type=["csv", "xlsx", "xls", "parquet", "json"], label_visibility="collapsed")
            if uploaded_file:
                from tools.validation import validate_uploaded_file
                from tools.nlp_detector import is_nlp_dataset, clean_sms_dataset
                
                is_valid, error_msg, df, dtype = validate_uploaded_file(uploaded_file)
                if is_valid:
                    dataset_type = "tabular"
                    if is_nlp_dataset(df):
                        df = clean_sms_dataset(df)
                        dataset_type = "nlp"
                        
                    st.session_state["df"] = df
                    st.session_state["dataset_type"] = dataset_type
                    st.session_state["data_source_id"] = uploaded_file.name
                    st.session_state["uploaded_file"] = None
                    st.session_state["selected_csv_path"] = None
                    if "analysis_results" in st.session_state:
                        del st.session_state["analysis_results"]
                    if "eda_summary_md" in st.session_state:
                        del st.session_state["eda_summary_md"]
                    if "image_dataset_detected" in st.session_state:
                        del st.session_state["image_dataset_detected"]
                    st.rerun()
                else:
                    if dtype == "image":
                        st.session_state["image_dataset_detected"] = error_msg
                        st.rerun()
                    else:
                        st.error(error_msg)
        else:
            if not is_kaggle_configured():
                st.warning("⚠️ Kaggle API Credentials Missing")
                st.markdown("Authenticate below using your Kaggle Username and API Key. You can create a new API Token in your [Kaggle Account Settings](https://www.kaggle.com/settings).")
                col1, col2 = st.columns(2)
                with col1:
                    k_user = st.text_input("Kaggle Username")
                with col2:
                    k_key = st.text_input("Kaggle API Key", type="password")
                if st.button("Save & Authenticate", key="btn_kaggle_auth", type="primary"):
                    if k_user and k_key:
                        from tools.kaggle_auth import authenticate_with_credentials
                        is_auth, err = authenticate_with_credentials(k_user, k_key)
                        if is_auth:
                            st.success("Successfully authenticated!")
                            st.rerun()
                        else:
                            st.error(err)
                    else:
                        st.error("Please provide both Username and API Key.")
            else:
                st.success("✅ Authenticated with Kaggle API")
                
                tab1, tab2 = st.tabs(["🔍 Search Datasets", "🔗 Paste URL"])
                
                with tab1:
                    search_query = st.text_input("Search Kaggle Datasets (e.g., 'titanic')")
                    if search_query:
                        from tools.kaggle_auth import search_kaggle_datasets
                        with st.spinner("Searching Kaggle..."):
                            results = search_kaggle_datasets(search_query)
                            
                        if results:
                            selected_ref = st.selectbox("Select a Dataset to Download", results)
                            if st.button("Download & Analyze Dataset", key="btn_dl_search", type="primary"):
                                try:
                                    # Convert the ref into a mock URL so download_and_extract can parse it
                                    mock_url = f"https://www.kaggle.com/datasets/{selected_ref}"
                                    
                                    progress_text = st.empty()
                                    progress_bar = st.progress(0)
                                    def update_progress(status: str, percent: int):
                                        progress_text.text(status)
                                        progress_bar.progress(percent)
                                        
                                    csv_list = download_and_extract(mock_url, progress_callback=update_progress)
                                    st.session_state["extracted_csvs"] = csv_list
                                    progress_text.text("")
                                    progress_bar.empty()
                                    st.success(f"✅ Successfully extracted {len(csv_list)} CSVs!")
                                except Exception as e:
                                    st.error(f"Failed to download dataset: {e}")
                        else:
                            st.info("No datasets found for your query.")
                            
                with tab2:
                    kaggle_url = st.text_input("Kaggle Competition/Dataset URL")
                    if st.button("Download & Extract URL", key="btn_download_extract"):
                        is_valid_auth, auth_error = validate_credentials()
                        if not is_valid_auth:
                            st.error(f"Authentication Failed: {auth_error}")
                        elif kaggle_url:
                            progress_text = st.empty()
                            progress_bar = st.progress(0)
                            
                            def update_progress(status: str, percent: int):
                                progress_text.text(status)
                                progress_bar.progress(percent)
     
                            try:
                                csv_list = download_and_extract(kaggle_url, progress_callback=update_progress)
                                st.session_state["extracted_csvs"] = csv_list
                                progress_text.text("")
                                progress_bar.empty()
                                st.success(f"✅ Successfully extracted {len(csv_list)} CSVs!")
                            except Exception as e:
                                progress_text.empty()
                                progress_bar.empty()
                                st.error(f"Failed to download: {e}")
                        else:
                            st.warning("Please enter a valid Kaggle URL.")
                
            if "extracted_csvs" in st.session_state and st.session_state["extracted_csvs"]:
                csvs = st.session_state["extracted_csvs"]
                default_idx = next((i for i, c in enumerate(csvs) if "train.csv" in c.lower()), 0)
                        
                selected_csv_path = st.selectbox(
                    "Select CSV to Analyze",
                    options=csvs,
                    index=default_idx,
                    format_func=lambda x: os.path.basename(x)
                )
                
                if st.button("Load Kaggle Dataset", type="primary", key="btn_load_kaggle_dataset"):
                    try:
                        from tools.validation import validate_local_file
                        is_valid, error_msg, df, dtype = validate_local_file(selected_csv_path)
                        if is_valid:
                            st.session_state["df"] = df
                            st.session_state["selected_csv_path"] = selected_csv_path
                            st.session_state["data_source_id"] = selected_csv_path
                            st.session_state["uploaded_file"] = None
                            if "analysis_results" in st.session_state:
                                del st.session_state["analysis_results"]
                            if 'df' in st.session_state:
                                from tools.nlp_detector import is_nlp_dataset, clean_sms_dataset
                                df_loaded = st.session_state["df"]
                                if is_nlp_dataset(df_loaded):
                                    df_loaded = clean_sms_dataset(df_loaded)
                                    st.session_state["df"] = df_loaded
                                    st.session_state["dataset_type"] = "nlp"
                                else:
                                    st.session_state["dataset_type"] = "tabular"
                            if "eda_summary_md" in st.session_state:
                                del st.session_state["eda_summary_md"]
                            if "image_dataset_detected" in st.session_state:
                                del st.session_state["image_dataset_detected"]
                            st.rerun()
                        else:
                            if dtype == "image":
                                st.session_state["image_dataset_detected"] = error_msg
                                st.rerun()
                            else:
                                st.error(error_msg)
                    except Exception as e:
                        st.error(f"Dataset Validation Failed: {e}")
