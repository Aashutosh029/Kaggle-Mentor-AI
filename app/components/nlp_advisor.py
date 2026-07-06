import streamlit as st
from app.components.navigation import render_page_header, render_prev_next

def render_nlp_advisor(df):
    render_page_header(
        title="NLP Model Advisor", 
        description="Ranked machine learning strategy and embeddings selection for Text Data.",
        breadcrumb="Dashboard > ML Advisor"
    )
    
    text_col = None
    if 'Message' in df.columns:
        text_col = 'Message'
    elif 'text' in df.columns:
        text_col = 'text'
        
    if not text_col:
        for c in df.columns:
            if df[c].dtype == 'object':
                text_col = c
                break
                
    if not text_col:
        st.warning("No text column detected. This dataset appears to be tabular rather than textual. NLP analysis has been skipped.")
        return
        
    st.subheader("🎯 Problem Formulation")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div style="background-color: white; color: #1F2937; border: 1px solid rgba(0,0,0,0.1); border-radius: 8px; padding: 15px; height: 100%;">
            <h4 style="margin-top: 0; color: #1c83e1;">Task Type</h4>
            <p style="font-size: 1.2em; font-weight: 600; margin-bottom: 5px;">Natural Language Processing (Text Classification)</p>
            <p style="color: gray; font-size: 0.9em; margin-bottom: 0;">Auto-detected from unstructured text structures.</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div style="background-color: white; color: #1F2937; border: 1px solid rgba(0,0,0,0.1); border-radius: 8px; padding: 15px; height: 100%;">
            <h4 style="margin-top: 0; color: #1c83e1;">Recommended Target</h4>
            <p style="font-size: 1.2em; font-weight: 600; margin-bottom: 5px;">Label</p>
            <p style="color: gray; font-size: 0.9em; margin-bottom: 0;">Binary/Multiclass categorical target.</p>
        </div>
        """, unsafe_allow_html=True)
        
    st.write("")
    st.subheader("🚀 Ranked NLP Model Recommendations")
    
    models = [
        {"name": "Multinomial Naive Bayes", "stars": "★★★★★", "why": "The industry standard baseline for text classification with TF-IDF.", "perf": "High", "train": "Very Fast", "inf": "Very Fast", "dataset": "Excellent for sparse TF-IDF matrices."},
        {"name": "Logistic Regression", "stars": "★★★★★", "why": "Highly interpretable and works perfectly with high-dimensional n-gram features.", "perf": "High", "train": "Fast", "inf": "Very Fast", "dataset": "Great for extracting predictive keyword coefficients."},
        {"name": "Linear SVM", "stars": "★★★★★", "why": "Excellent margin separation in high-dimensional text spaces.", "perf": "High", "train": "Fast", "inf": "Very Fast", "dataset": "Highly effective for spam vs ham text boundaries."},
        {"name": "DistilBERT", "stars": "★★★★★", "why": "A lighter, faster Transformer model that retains 97% of BERT's language understanding.", "perf": "State-of-the-Art", "train": "Slow (Requires GPU)", "inf": "Moderate", "dataset": "Perfect for complex semantic meaning instead of just keywords."},
        {"name": "BERT", "stars": "★★★★★", "why": "Deep bidirectional transformer for absolute maximum accuracy on text data.", "perf": "State-of-the-Art", "train": "Very Slow (GPU)", "inf": "Slow", "dataset": "Requires significant hardware, but dominates complex tasks."},
        {"name": "Random Forest", "stars": "★★★★☆", "why": "Good non-linear baseline, but can struggle with extremely sparse text features.", "perf": "Moderate", "train": "Moderate", "inf": "Moderate", "dataset": "Use with truncated SVD or dense embeddings, not TF-IDF."},
        {"name": "XGBoost", "stars": "★★★★☆", "why": "Powerful boosting tree, but often overkill and slower than SVM for raw TF-IDF text.", "perf": "High", "train": "Moderate", "inf": "Moderate", "dataset": "Better suited for metadata features (lengths, counts) combined with embeddings."},
        {"name": "LSTM", "stars": "★★★★☆", "why": "Recurrent neural network that reads text sequentially.", "perf": "High", "train": "Slow", "inf": "Moderate", "dataset": "Good for sequential data, but mostly superseded by Transformers like BERT."},
        {"name": "GRU", "stars": "★★★★☆", "why": "A slightly faster alternative to LSTM with similar performance.", "perf": "High", "train": "Slow", "inf": "Moderate", "dataset": "Faster than LSTM, still superseded by Transformers."}
    ]
    
    for m in models:
        st.markdown(f"""
        <div style="background-color: white; color: #1F2937; border: 1px solid rgba(0,0,0,0.1); border-radius: 8px; padding: 15px; margin-bottom: 15px;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
                <h4 style="margin: 0; color: #1c83e1;">{m['name']}</h4>
                <span style="color: #F59E0B; font-size: 1.2em;">{m['stars']}</span>
            </div>
            <p style="margin-top: 0;"><strong>Why it fits:</strong> {m['why']}</p>
            <div style="display: flex; gap: 20px; font-size: 0.9em; background-color: #f8f9fa; color: #1F2937; padding: 10px; border-radius: 5px;">
                <div><strong>Performance:</strong> {m['perf']}</div>
                <div><strong>Training Speed:</strong> {m['train']}</div>
                <div><strong>Inference Speed:</strong> {m['inf']}</div>
                <div><strong>Dataset Suitability:</strong> {m['dataset']}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()
    st.subheader("📏 Recommended Preprocessing Pipeline")
    st.markdown("- **Text Cleaning**: Lowercase text, remove special characters and punctuation.\n- **Tokenization**: Split text into individual words or subwords.\n- **Stopwords**: Remove common non-informative words (the, a, is).\n- **Lemmatization**: Reduce words to their dictionary roots (e.g., 'running' -> 'run').\n- **Vectorization**: Use TF-IDF (Term Frequency-Inverse Document Frequency) or word embeddings (Word2Vec, GloVe, BERT).")
    
    render_prev_next("Visualizations", "Export")
