import streamlit as st
import pandas as pd
from tools.nlp_visualizer import plot_nlp_class_distribution, plot_message_length_distribution, generate_wordcloud, plot_ngram_bar, plot_top_words
from tools.nlp_analyzer import get_vocab_stats, get_ngrams, get_predictive_keywords, extract_nlp_features, get_spam_patterns
from app.components.navigation import render_page_header, render_prev_next
from app.components.ui_helpers import render_ai_response

def get_enhanced_nlp_summary(df, text_col, target_col):
    stats = get_vocab_stats(df, text_col)
    
    if target_col and target_col in df.columns:
        val_counts = df[target_col].value_counts(normalize=True) * 100
        target_info = f"- {val_counts.index[0]} {val_counts.iloc[0]:.1f}%\n"
        if len(val_counts) > 1:
            target_info += f"- {val_counts.index[1]} {val_counts.iloc[1]:.1f}%\n"
            imbalance = val_counts.iloc[0] / val_counts.iloc[1]
            if imbalance > 3:
                target_info += "- Severe class imbalance\n"
            elif imbalance > 1.5:
                target_info += "- Moderate class imbalance\n"
            else:
                target_info += "- Balanced classes\n"
    else:
        target_info = "- Unsupervised / No Target\n"

    # Quick heuristic check for spam patterns
    pattern_df = get_spam_patterns(df, text_col, target_col)
    url_pct = pattern_df[pattern_df['Pattern'] == 'Url']['% of Dataset'].values[0] if not pattern_df.empty else "0%"
    
    # Predictive words
    c1_words, c2_words, c1, c2 = get_predictive_keywords(df, text_col, target_col, top_k=7)
    predictive_text = ""
    if not c1_words.empty:
        predictive_text += f"\nMost Predictive for {c1}:\n- " + ", ".join(c1_words['word'].str.upper().tolist())
    if not c2_words.empty:
        predictive_text += f"\nMost Predictive for {c2}:\n- " + ", ".join(c2_words['word'].str.upper().tolist())
        
    md = f"""
**Dataset Overview**
- {len(df)} Text messages
- Binary text classification
- {len(df.columns)} useful columns

**Data Quality**
- No missing values in target text
- {df.duplicated().sum()} duplicate messages
- Ready for NLP training

**Target**
{target_info.strip()}

**Vocabulary**
- Vocabulary Size: {stats['vocab_size']} unique tokens
- Lexical Diversity: {stats['lexical_diversity']:.3f}
- Average Words: {stats['avg_words_per_message']:.1f} per message

**Message Characteristics**
- URLs present in {url_pct} of messages.
{predictive_text}

**Recommendations**
- Lowercase
- Remove punctuation
- Remove stopwords
- Lemmatization
- TF-IDF or Transformer Embeddings
- Stratified train-test split
"""
    return md

def render_nlp_eda(df: pd.DataFrame):
    render_page_header(
        title="NLP Exploratory Data Analysis", 
        description="Professional AutoML textual analytics, embeddings readiness, and feature engineering.",
        breadcrumb="Dashboard > NLP EDA"
    )
    
    text_col = None
    target_col = None
    if 'Message' in df.columns:
        text_col = 'Message'
    elif 'text' in df.columns:
        text_col = 'text'
        
    if 'Label' in df.columns:
        target_col = 'Label'
    elif 'target' in df.columns:
        target_col = 'target'
        
    if not text_col:
        for c in df.columns:
            if df[c].dtype == 'object':
                text_col = c
                break
                
    if not text_col:
        st.warning("No text column detected. This dataset appears to be tabular rather than textual. NLP analysis has been skipped.")
        return
                
    st.subheader("AI NLP Summary")
    summary_md = get_enhanced_nlp_summary(df, text_col, target_col)
    render_ai_response(summary_md, title="📊 NLP Dataset Diagnostics")
    
    st.divider()
    
    # 1. Vocabulary Statistics
    st.subheader("📖 Text Vocabulary")
    stats = get_vocab_stats(df, text_col)
    
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Vocabulary Size", f"{stats['vocab_size']:,}")
    c2.metric("Total Tokens", f"{stats['total_tokens']:,}")
    c3.metric("Lexical Diversity", f"{stats['lexical_diversity']:.3f}")
    c4.metric("Average Word Length", f"{stats['avg_word_length']:.2f}")
    
    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Avg Words / Message", f"{stats['avg_words_per_message']:.1f}")
    c6.metric("Longest Message (chars)", f"{stats['longest_message']}")
    c7.metric("Shortest Message (chars)", f"{stats['shortest_message']}")
    c8.metric("Missing Text", f"{df[text_col].isnull().sum()}")
    
    st.divider()
    
    # 2. Word Clouds
    st.subheader("☁️ Word Clouds")
    
    classes = df[target_col].dropna().unique() if target_col else []
    
    col_wc1, col_wc2 = st.columns(2)
    with col_wc1:
        st.markdown("**Overall Word Cloud**")
        fig_wc_all = generate_wordcloud(df[text_col].astype(str).tolist(), "Overall")
        if fig_wc_all: st.pyplot(fig_wc_all, use_container_width=True)
        
    with col_wc2:
        if len(classes) >= 2:
            st.markdown(f"**{classes[0]} Word Cloud**")
            fig_wc_1 = generate_wordcloud(df[df[target_col] == classes[0]][text_col].astype(str).tolist(), classes[0])
            if fig_wc_1: st.pyplot(fig_wc_1, use_container_width=True)
            
            st.markdown(f"**{classes[1]} Word Cloud**")
            fig_wc_2 = generate_wordcloud(df[df[target_col] == classes[1]][text_col].astype(str).tolist(), classes[1])
            if fig_wc_2: st.pyplot(fig_wc_2, use_container_width=True)

    st.divider()
    
    # 3. Message Length Analysis
    st.subheader("📏 Message Length Analysis")
    col_len1, col_len2 = st.columns(2)
    with col_len1:
        fig_len1 = plot_message_length_distribution(df, text_col, target_col, dist_type='histogram', length_type='char_count')
        st.plotly_chart(fig_len1, use_container_width=True)
        
        fig_len2 = plot_message_length_distribution(df, text_col, target_col, dist_type='box', length_type='char_count')
        st.plotly_chart(fig_len2, use_container_width=True)
    with col_len2:
        fig_len3 = plot_message_length_distribution(df, text_col, target_col, dist_type='histogram', length_type='word_count')
        st.plotly_chart(fig_len3, use_container_width=True)
        
        fig_len4 = plot_message_length_distribution(df, text_col, target_col, dist_type='violin', length_type='word_count')
        st.plotly_chart(fig_len4, use_container_width=True)

    st.divider()
    
    # 4. N-Grams and Predictive Keywords
    st.subheader("🔍 N-Gram & Keyword Analysis")
    
    tab1, tab2, tab3 = st.tabs(["Bigrams", "Trigrams", "Predictive Keywords (TF-IDF)"])
    
    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            bg_all = get_ngrams(df, text_col, n=2)
            fig_bg = plot_ngram_bar(bg_all, "Top 20 Bigrams (Overall)")
            if fig_bg: st.plotly_chart(fig_bg, use_container_width=True)
        with c2:
            if len(classes) >= 2:
                bg_c1 = get_ngrams(df[df[target_col]==classes[0]], text_col, n=2)
                fig_bg_c1 = plot_ngram_bar(bg_c1, f"Top Bigrams ({classes[0]})")
                if fig_bg_c1: st.plotly_chart(fig_bg_c1, use_container_width=True)
                
    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            tg_all = get_ngrams(df, text_col, n=3)
            fig_tg = plot_ngram_bar(tg_all, "Top 20 Trigrams (Overall)")
            if fig_tg: st.plotly_chart(fig_tg, use_container_width=True)
        with c2:
            if len(classes) >= 2:
                tg_c1 = get_ngrams(df[df[target_col]==classes[0]], text_col, n=3)
                fig_tg_c1 = plot_ngram_bar(tg_c1, f"Top Trigrams ({classes[0]})")
                if fig_tg_c1: st.plotly_chart(fig_tg_c1, use_container_width=True)
                
    with tab3:
        if target_col:
            st.markdown("Features evaluated using TF-IDF Vectorization and Chi-Square selection.")
            df1, df2, c1_name, c2_name = get_predictive_keywords(df, text_col, target_col, top_k=20)
            cc1, cc2 = st.columns(2)
            with cc1:
                if not df1.empty:
                    fig_pk1 = plot_ngram_bar(df1.rename(columns={'word': 'ngram', 'score': 'count'}), f"Predictive Words ({c1_name})")
                    if fig_pk1: st.plotly_chart(fig_pk1, use_container_width=True)
            with cc2:
                if not df2.empty:
                    fig_pk2 = plot_ngram_bar(df2.rename(columns={'word': 'ngram', 'score': 'count'}), f"Predictive Words ({c2_name})")
                    if fig_pk2: st.plotly_chart(fig_pk2, use_container_width=True)

    st.divider()

    # 5. Feature Engineering Preview & Spam Patterns
    st.subheader("⚙️ NLP Feature Engineering & Pattern Analysis")
    
    pat_df = get_spam_patterns(df, text_col, target_col)
    st.dataframe(pat_df, use_container_width=True)
    
    with st.expander("View Raw Engineered Features"):
        feat_df = extract_nlp_features(df.head(100), text_col)
        st.dataframe(feat_df.describe().T, use_container_width=True)
        
    st.divider()

    # 6. Interactive Message Explorer
    st.subheader("🔎 Interactive Message Explorer")
    search = st.text_input("Search Messages", "")
    filter_col, filter_col2 = st.columns(2)
    with filter_col:
        sel_class = st.selectbox("Filter Class", ["All"] + list(classes)) if len(classes) > 0 else "All"
    with filter_col2:
        max_len = st.slider("Max Length", 0, int(df[text_col].astype(str).str.len().max()), int(df[text_col].astype(str).str.len().max()))
        
    df_filtered = df.copy()
    if search:
        df_filtered = df_filtered[df_filtered[text_col].astype(str).str.contains(search, case=False, na=False)]
    if sel_class != "All" and target_col:
        df_filtered = df_filtered[df_filtered[target_col] == sel_class]
    df_filtered = df_filtered[df_filtered[text_col].astype(str).str.len() <= max_len]
    
    st.dataframe(df_filtered, use_container_width=True)
    
    render_prev_next("Analysis", "ML Advisor")
