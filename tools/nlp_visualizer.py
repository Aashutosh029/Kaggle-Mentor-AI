import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from collections import Counter
import re
import matplotlib.pyplot as plt
from wordcloud import WordCloud

def plot_nlp_class_distribution(df: pd.DataFrame, label_col: str):
    if label_col not in df.columns:
        return None
    val_counts = df[label_col].value_counts().reset_index()
    val_counts.columns = [label_col, 'count']
    fig = px.pie(val_counts, names=label_col, values='count', title=f"Class Distribution: {label_col}", hole=0.3)
    return fig

def plot_message_length_distribution(df: pd.DataFrame, text_col: str, label_col: str = None, dist_type='histogram', length_type='char_count'):
    if text_col not in df.columns:
        return None
    df = df.copy()
    if length_type == 'char_count':
        df['length'] = df[text_col].astype(str).str.len()
        title = "Message Length (Characters)"
    else:
        df['length'] = df[text_col].astype(str).str.split().str.len()
        title = "Message Length (Words)"
        
    color_col = label_col if label_col and label_col in df.columns else None
    
    if dist_type == 'histogram':
        fig = px.histogram(df, x='length', color=color_col, barmode='overlay', title=title, marginal="box")
    elif dist_type == 'violin':
        fig = px.violin(df, y='length', color=color_col, box=True, title=title)
    elif dist_type == 'box':
        fig = px.box(df, y='length', color=color_col, title=title)
        
    return fig

def generate_wordcloud(text_data, title=None):
    if not text_data or len(text_data) == 0:
        return None
    stopwords = {'the', 'and', 'to', 'of', 'a', 'in', 'is', 'that', 'for', 'it', 'with', 'as', 'was', 'on', 'are', 'be', 'this', 'you', 'not', 'have', 'at', 'from', 'but', 'by', 'all', 'or', 'your', 'can', 'will', 'my', 'me', 'so', 'if', 'we', 'out', 'just', 'up', 'do', 'how', 'what', 'now', 'there', 'their'}
    text_joined = " ".join(text_data).lower()
    if not text_joined.strip():
        return None
        
    wordcloud = WordCloud(width=800, height=400, background_color='#0E1117', 
                          stopwords=stopwords, min_word_length=3, colormap='viridis').generate(text_joined)
    
    fig, ax = plt.subplots(figsize=(10, 5), facecolor='#0E1117')
    ax.imshow(wordcloud, interpolation='bilinear')
    ax.axis("off")
    if title:
        ax.set_title(title, color='white')
    return fig

def plot_ngram_bar(ngram_df, title="Top N-Grams"):
    if ngram_df.empty:
        return None
    fig = px.bar(ngram_df, x='count', y='ngram', orientation='h', title=title)
    fig.update_layout(yaxis={'categoryorder':'total ascending'})
    return fig

def get_top_words(df: pd.DataFrame, text_col: str, n=15):
    text = " ".join(df[text_col].astype(str).tolist()).lower()
    words = re.findall(r'\b[a-z]{3,}\b', text)
    stopwords = {'the', 'and', 'to', 'of', 'a', 'in', 'is', 'that', 'for', 'it', 'with', 'as', 'was', 'on', 'are', 'be', 'this', 'you', 'not', 'have', 'at', 'from', 'but', 'by', 'all', 'or', 'your', 'can', 'will', 'my', 'me', 'so', 'if', 'we', 'out', 'just', 'up', 'do', 'how', 'what', 'now'}
    words = [w for w in words if w not in stopwords]
    counts = Counter(words).most_common(n)
    return pd.DataFrame(counts, columns=['word', 'count'])

def plot_top_words(df: pd.DataFrame, text_col: str, label_col: str = None, label_val = None):
    if text_col not in df.columns:
        return None
    
    if label_col and label_val:
        subset = df[df[label_col] == label_val]
        title = f"Top Words: {label_val}"
    else:
        subset = df
        title = "Top Frequent Words (Overall)"
        
    top_df = get_top_words(subset, text_col)
    if top_df.empty:
        return None
        
    fig = px.bar(top_df, x='count', y='word', orientation='h', title=title)
    fig.update_layout(yaxis={'categoryorder':'total ascending'})
    return fig
