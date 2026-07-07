import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Optional, Any, List
import logging
import streamlit as st

logger = logging.getLogger(__name__)

@st.cache_data(show_spinner=False, ttl=3600)
def plot_missing_values(df: pd.DataFrame) -> Optional[Any]:
    try:
        if df is None or df.empty:
            return None
        missing_counts = df.isnull().sum()
        missing_counts = missing_counts[missing_counts > 0]
        if missing_counts.empty:
            return None
        missing_df = missing_counts.sort_values(ascending=False).reset_index()
        missing_df.columns = ['Columns', 'Count']
        fig = px.bar(
            missing_df, x='Columns', y='Count', 
            title='Missing Values per Column',
            color_discrete_sequence=['#ff7f50']
        )
        return fig
    except Exception as e:
        logger.error(f"Error plotting missing values: {e}")
        return None

@st.cache_data(show_spinner=False, ttl=3600)
def plot_correlation_heatmap(df: pd.DataFrame, numerical_cols: List[str]) -> Optional[Any]:
    try:
        if df is None or df.empty or len(numerical_cols) < 2:
            return None
        valid_cols = []
        for col in numerical_cols:
            col_data = df[col].dropna()
            if len(col_data) > 1 and col_data.std() > 0:
                valid_cols.append(col)
        if len(valid_cols) < 2:
            return None
        sample_df = df if len(df) <= 50000 else df.sample(50000, random_state=42)
        corr = sample_df[valid_cols].corr()
        if corr.isnull().all().all():
            return None
        fig = px.imshow(
            corr, text_auto=".2f", aspect="auto",
            title="Correlation Heatmap",
            color_continuous_scale='RdBu_r', zmin=-1, zmax=1
        )
        fig.update_traces(textfont_size=12)
        fig.update_layout(margin=dict(l=20, r=20, t=40, b=20), height=max(400, len(valid_cols) * 40))
        return fig
    except Exception as e:
        logger.error(f"Error plotting correlation heatmap: {e}")
        return None

@st.cache_data(show_spinner=False, ttl=3600)
def plot_numerical_distributions(df: pd.DataFrame, numerical_cols: List[str]) -> Optional[Any]:
    try:
        if df is None or df.empty or not numerical_cols:
            return None
        valid_cols = [col for col in numerical_cols if df[col].dropna().nunique() > 0][:9]
        if not valid_cols:
            return None
        n_cols = len(valid_cols)
        cols_per_row = min(3, n_cols)
        n_rows = (n_cols + cols_per_row - 1) // cols_per_row
        total_cells = n_rows * cols_per_row
        
        fig = make_subplots(
            rows=n_rows, cols=cols_per_row, 
            subplot_titles=valid_cols,
            vertical_spacing=0.25 if n_rows > 1 else 0.1
        )
        for i, col in enumerate(valid_cols):
            r, c = (i // cols_per_row) + 1, (i % cols_per_row) + 1
            clean_data = df[col].dropna()
            if len(clean_data) > 50000:
                clean_data = clean_data.sample(50000, random_state=42)
            if not clean_data.empty:
                if len(clean_data.unique()) <= 20:
                    val_counts = clean_data.value_counts().reset_index()
                    val_counts.columns = [col, 'count']
                    fig.add_trace(go.Bar(x=val_counts[col], y=val_counts['count'], name=col, marker_color='skyblue'), row=r, col=c)
                else:
                    fig.add_trace(go.Histogram(x=clean_data, name=col, marker_color='skyblue'), row=r, col=c)
        
        for empty_idx in range(n_cols, total_cells):
            r, c = (empty_idx // cols_per_row) + 1, (empty_idx % cols_per_row) + 1
            fig.update_xaxes(visible=False, row=r, col=c)
            fig.update_yaxes(visible=False, row=r, col=c)
            
        fig.update_layout(title_text="Numerical Distributions", height=max(350, 350 * n_rows), showlegend=False)
        return fig
    except Exception as e:
        logger.error(f"Error plotting numerical distributions: {e}")
        return None

@st.cache_data(show_spinner=False, ttl=3600)
def plot_boxplots(df: pd.DataFrame, numerical_cols: List[str]) -> Optional[Any]:
    try:
        if df is None or df.empty or not numerical_cols:
            return None
        valid_cols = [col for col in numerical_cols if df[col].dropna().nunique() > 0][:9]
        if not valid_cols:
            return None
        n_cols = len(valid_cols)
        cols_per_row = min(3, n_cols)
        n_rows = (n_cols + cols_per_row - 1) // cols_per_row
        total_cells = n_rows * cols_per_row
        
        fig = make_subplots(
            rows=n_rows, cols=cols_per_row, 
            subplot_titles=valid_cols,
            vertical_spacing=0.25 if n_rows > 1 else 0.1
        )
        for i, col in enumerate(valid_cols):
            r, c = (i // cols_per_row) + 1, (i % cols_per_row) + 1
            clean_data = df[col].dropna()
            if len(clean_data) > 50000:
                clean_data = clean_data.sample(50000, random_state=42)
            if not clean_data.empty:
                fig.add_trace(go.Box(y=clean_data, name=col, marker_color='lightgreen'), row=r, col=c)
                
        for empty_idx in range(n_cols, total_cells):
            r, c = (empty_idx // cols_per_row) + 1, (empty_idx % cols_per_row) + 1
            fig.update_xaxes(visible=False, row=r, col=c)
            fig.update_yaxes(visible=False, row=r, col=c)
            
        fig.update_layout(title_text="Outlier Analysis (Boxplots)", height=max(350, 350 * n_rows), showlegend=False)
        return fig
    except Exception as e:
        logger.error(f"Error plotting boxplots: {e}")
        return None

@st.cache_data(show_spinner=False, ttl=3600)
def plot_count_plots(df: pd.DataFrame, categorical_cols: List[str]) -> Optional[Any]:
    try:
        if df is None or df.empty or not categorical_cols:
            return None
        # Only plot if unique values <= 20
        valid_cols = [col for col in categorical_cols if df[col].dropna().nunique() <= 20][:9]
        if not valid_cols:
            return None
        n_cols = len(valid_cols)
        cols_per_row = min(3, n_cols)
        n_rows = (n_cols + cols_per_row - 1) // cols_per_row
        total_cells = n_rows * cols_per_row
        
        fig = make_subplots(
            rows=n_rows, cols=cols_per_row, 
            subplot_titles=valid_cols,
            vertical_spacing=0.25 if n_rows > 1 else 0.1
        )
        for i, col in enumerate(valid_cols):
            r, c = (i // cols_per_row) + 1, (i % cols_per_row) + 1
            val_counts = df[col].value_counts().head(20).reset_index()
            val_counts.columns = [col, 'count']
            fig.add_trace(go.Bar(x=val_counts[col], y=val_counts['count'], name=col, marker_color='mediumpurple'), row=r, col=c)
            
        for empty_idx in range(n_cols, total_cells):
            r, c = (empty_idx // cols_per_row) + 1, (empty_idx % cols_per_row) + 1
            fig.update_xaxes(visible=False, row=r, col=c)
            fig.update_yaxes(visible=False, row=r, col=c)
            
        fig.update_layout(title_text="Categorical Frequencies", height=max(350, 350 * n_rows), showlegend=False)
        return fig
    except Exception as e:
        logger.error(f"Error plotting count plots: {e}")
        return None

@st.cache_data(show_spinner=False, ttl=3600)
def plot_target_distribution(df: pd.DataFrame, target_col: str, problem_type: str) -> Optional[Any]:
    try:
        if df is None or df.empty or target_col not in df.columns:
            return None
        clean_data = df[target_col].dropna()
        if problem_type == "Classification":
            val_counts = clean_data.value_counts().reset_index()
            val_counts.columns = [target_col, 'count']
            if len(val_counts) <= 10:
                fig = px.pie(val_counts, names=target_col, values='count', title=f"Class Distribution: {target_col}")
            else:
                fig = px.bar(val_counts.head(20), x=target_col, y='count', title=f"Class Distribution (Top 20): {target_col}")
            return fig
        elif problem_type == "Regression":
            if len(clean_data) > 50000:
                clean_data = clean_data.sample(50000, random_state=42)
            fig = px.histogram(clean_data, x=target_col, title=f"Target Distribution: {target_col}", marginal="box")
            return fig
        return None
    except Exception as e:
        logger.error(f"Error plotting target dist: {e}")
        return None

def _calculate_feature_importance(df: pd.DataFrame, target_col: str, num_features: List[str], cat_features: List[str], problem_type: str) -> dict:
    importances = {}
    clean_df = df.dropna(subset=[target_col])
    if clean_df.empty:
        return importances

    y = clean_df[target_col]

    if problem_type == "Regression" and pd.api.types.is_numeric_dtype(y):
        # Numerical features: Absolute Correlation
        for f in num_features:
            if f in clean_df.columns and f != target_col:
                if pd.api.types.is_numeric_dtype(clean_df[f]):
                    corr = clean_df[f].corr(y)
                    if pd.notna(corr):
                        importances[f] = abs(corr)
        
        # Categorical features: Correlation Ratio
        for f in cat_features:
            if f in clean_df.columns and f != target_col:
                mask = clean_df[f].notna()
                temp = clean_df.loc[mask, [f, target_col]]
                if len(temp) > 1 and temp[f].nunique() > 1:
                    mean_val = temp[target_col].mean()
                    ss_total = ((temp[target_col] - mean_val) ** 2).sum()
                    if ss_total > 0:
                        group_means = temp.groupby(f)[target_col].mean()
                        group_counts = temp.groupby(f)[target_col].count()
                        ss_between = ((group_means - mean_val) ** 2 * group_counts).sum()
                        importances[f] = float(np.sqrt(ss_between / ss_total))

    elif problem_type == "Classification":
        try:
            from sklearn.preprocessing import LabelEncoder
            from sklearn.feature_selection import mutual_info_classif
            
            le = LabelEncoder()
            y_enc = le.fit_transform(y.astype(str))
            
            for f in num_features:
                if f in clean_df.columns and f != target_col:
                    mask = clean_df[f].notna()
                    if mask.sum() > 0:
                        mi = mutual_info_classif(clean_df.loc[mask, [f]], y_enc[mask], random_state=42)
                        importances[f] = float(mi[0])
                        
            for f in cat_features:
                if f in clean_df.columns and f != target_col:
                    mask = clean_df[f].notna()
                    if mask.sum() > 0:
                        le_f = LabelEncoder()
                        f_enc = le_f.fit_transform(clean_df.loc[mask, f].astype(str))
                        mi = mutual_info_classif(f_enc.reshape(-1, 1), y_enc[mask], discrete_features=True, random_state=42)
                        importances[f] = float(mi[0])
        except Exception as e:
            logger.error(f"Error calculating classification feature importance: {e}")

    return importances

@st.cache_data(show_spinner=False, ttl=3600)
def plot_target_vs_features(df: pd.DataFrame, target_col: str, num_features: List[str], cat_features: List[str], problem_type: str, top_n: int = 6, feature_importances: dict = None) -> Optional[Any]:
    try:
        if df is None or df.empty or target_col not in df.columns:
            return None
            
        importances = feature_importances or {}
        if not importances:
            importances = _calculate_feature_importance(df, target_col, num_features, cat_features, problem_type)
            
        if not importances:
            valid_num = [f for f in num_features if f != target_col and f in df.columns]
            valid_cat = [f for f in cat_features if f != target_col and f in df.columns]
            top_features = (valid_num + valid_cat)[:top_n]
        else:
            sorted_importances = sorted(importances.items(), key=lambda x: x[1], reverse=True)
            top_features = []
            for feat, imp in sorted_importances:
                if len(top_features) < top_n:
                    top_features.append(feat)
                else:
                    last_imp = importances[top_features[-1]]
                    if np.isclose(imp, last_imp, rtol=1e-5, atol=1e-8):
                        top_features.append(feat)
                    else:
                        break
                        
        if not top_features:
            return None
            
        n_features = len(top_features)
        n_rows = (n_features + 1) // 2
        
        num_features_set = set(num_features)
        cat_features_set = set(cat_features)
        
        n_cols = min(2, max(1, n_features))
        total_cells = n_rows * n_cols
        
        fig = make_subplots(
            rows=n_rows, cols=n_cols,
            subplot_titles=[f"{target_col} vs {f}" for f in top_features],
            vertical_spacing=0.25 if n_rows > 1 else 0.1
        )
        
        for i, feat in enumerate(top_features):
            r, c = (i // 2) + 1, (i % 2) + 1
            sample = df[[feat, target_col]].dropna()
            
            is_continuous = len(sample[feat].unique()) > 20 and pd.api.types.is_numeric_dtype(sample[feat])
            
            if problem_type == "Classification":
                if is_continuous:
                    if len(sample) > 50000: sample = sample.sample(50000, random_state=42)
                    fig.add_trace(go.Box(y=sample[feat], x=sample[target_col], name=feat), row=r, col=c)
                else:
                    if len(sample) > 10000: sample = sample.sample(10000, random_state=42)
                    cross_tab = pd.crosstab(sample[feat], sample[target_col])
                    for t_class in cross_tab.columns:
                        fig.add_trace(go.Bar(x=cross_tab.index, y=cross_tab[t_class], name=str(t_class), opacity=0.8), row=r, col=c)
                    fig.update_layout(barmode='stack')
                    
            elif problem_type == "Regression":
                if is_continuous:
                    if len(sample) > 10000:
                        fig.add_trace(go.Histogram2dContour(
                            x=sample[feat], y=sample[target_col], 
                            colorscale='Blues', showscale=False, name=feat
                        ), row=r, col=c)
                    else:
                        fig.add_trace(go.Scatter(
                            x=sample[feat], y=sample[target_col], 
                            mode='markers', opacity=0.5, name=f"{feat} (Scatter)",
                            marker=dict(color='skyblue')
                        ), row=r, col=c)
                        
                        if len(sample) > 1:
                            m, b = np.polyfit(sample[feat], sample[target_col], 1)
                            trend_x = np.array([sample[feat].min(), sample[feat].max()])
                            trend_y = m * trend_x + b
                            fig.add_trace(go.Scatter(
                                x=trend_x, y=trend_y, 
                                mode='lines', line=dict(color='red', width=2),
                                name=f"{feat} (Trend)"
                            ), row=r, col=c)
                else:
                    if len(sample) > 10000: sample = sample.sample(10000, random_state=42)
                    fig.add_trace(go.Box(x=sample[feat], y=sample[target_col], name=feat, marker_color='lightgreen'), row=r, col=c)

        for empty_idx in range(n_features, total_cells):
            r, c = (empty_idx // 2) + 1, (empty_idx % 2) + 1
            fig.update_xaxes(visible=False, row=r, col=c)
            fig.update_yaxes(visible=False, row=r, col=c)

        fig.update_layout(height=max(400, 400 * n_rows), showlegend=False, title_text="Target vs Top Informative Features")
        return fig
            
    except Exception as e:
        logger.error(f"Error plotting target vs features: {e}")
        return None

@st.cache_data(show_spinner=False, ttl=3600)
def plot_datetime_trends(df: pd.DataFrame, datetime_cols: List[str]) -> Optional[Any]:
    try:
        if df is None or df.empty or not datetime_cols:
            return None
        valid_cols = datetime_cols[:2] # Limit
        n_cols = len(valid_cols)
        fig = make_subplots(rows=n_cols, cols=1, subplot_titles=[f"Time Series: {col}" for col in valid_cols])
        
        for i, col in enumerate(valid_cols):
            counts = df[col].dropna().dt.date.value_counts().sort_index().reset_index()
            counts.columns = ['Date', 'Count']
            fig.add_trace(go.Scatter(x=counts['Date'], y=counts['Count'], mode='lines', name=col), row=i+1, col=1)
            
        fig.update_layout(height=max(350, 300 * n_cols), showlegend=False, title_text="Datetime Event Frequency")
        return fig
    except Exception as e:
        logger.error(f"Error plotting datetime trends: {e}")
        return None

@st.cache_data(show_spinner=False, ttl=3600)
def plot_message_length_distribution(df: pd.DataFrame, text_col: str, target_col: str = None) -> Optional[Any]:
    try:
        if df is None or df.empty or text_col not in df.columns:
            return None
        
        lengths = df[text_col].dropna().astype(str).apply(len)
        plot_df = pd.DataFrame({'Length': lengths})
        
        if target_col and target_col in df.columns and df[target_col].nunique() <= 10:
            plot_df[target_col] = df[target_col].loc[lengths.index]
            fig = px.histogram(plot_df, x='Length', color=target_col, marginal="box",
                               title=f"Message Length Distribution by {target_col}",
                               opacity=0.7, barmode='overlay')
        else:
            fig = px.histogram(plot_df, x='Length', marginal="box",
                               title="Message Length Distribution")
            
        fig.update_layout(xaxis_title="Message Length (Characters)", yaxis_title="Count")
        return fig
    except Exception as e:
        logger.error(f"Error plotting message length: {e}")
        return None

@st.cache_data(show_spinner=False, ttl=3600)
def plot_top_words(df: pd.DataFrame, text_col: str, top_n: int = 20) -> Optional[Any]:
    try:
        from collections import Counter
        import re
        
        if df is None or df.empty or text_col not in df.columns:
            return None
            
        text_data = df[text_col].dropna().astype(str).str.lower()
        all_text = " ".join(text_data.tolist())
        words = re.findall(r'\b[a-z]{3,}\b', all_text)
        
        stopwords = {'the', 'and', 'is', 'in', 'to', 'of', 'it', 'that', 'for', 'on', 'with', 'as', 'this', 'was', 'at', 'by', 'an', 'be', 'from', 'or', 'are', 'not', 'have', 'but', 'which', 'you'}
        filtered_words = [w for w in words if w not in stopwords]
        
        word_counts = Counter(filtered_words).most_common(top_n)
        if not word_counts:
            return None
            
        words_df = pd.DataFrame(word_counts, columns=['Word', 'Frequency'])
        
        fig = px.bar(words_df, x='Frequency', y='Word', orientation='h',
                     title=f"Top {top_n} Most Frequent Words",
                     color='Frequency', color_continuous_scale='Viridis')
        fig.update_layout(yaxis={'categoryorder':'total ascending'})
        return fig
    except Exception as e:
        logger.error(f"Error plotting top words: {e}")
        return None

@st.cache_data(show_spinner=False, ttl=3600)
def plot_word_cloud(df: pd.DataFrame, text_col: str) -> Optional[Any]:
    try:
        from wordcloud import WordCloud
        import matplotlib.pyplot as plt
        import io
        from PIL import Image
        
        if df is None or df.empty or text_col not in df.columns:
            return None
            
        text_data = " ".join(df[text_col].dropna().astype(str).tolist())
        if not text_data.strip():
            return None
            
        wc = WordCloud(width=800, height=400, background_color='white', max_words=100).generate(text_data)
        
        plt.figure(figsize=(10, 5))
        plt.imshow(wc, interpolation='bilinear')
        plt.axis('off')
        
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
        plt.close()
        buf.seek(0)
        img = Image.open(buf)
        
        fig = px.imshow(img, title="Word Cloud")
        fig.update_xaxes(showticklabels=False).update_yaxes(showticklabels=False)
        return fig
    except ImportError:
        logger.warning("wordcloud library not installed. Skipping word cloud generation.")
        return None
    except Exception as e:
        logger.error(f"Error plotting word cloud: {e}")
        return None
