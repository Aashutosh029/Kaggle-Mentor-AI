import pandas as pd
import numpy as np
import re
from collections import Counter
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import chi2

def get_vocab_stats(df: pd.DataFrame, text_col: str):
    text_data = df[text_col].dropna().astype(str)
    all_text = " ".join(text_data).lower()
    tokens = re.findall(r'\b\w+\b', all_text)
    
    total_tokens = len(tokens)
    unique_tokens = len(set(tokens))
    lexical_diversity = unique_tokens / total_tokens if total_tokens > 0 else 0
    
    avg_words = text_data.str.split().str.len().mean()
    longest_msg = text_data.str.len().max()
    shortest_msg = text_data.str.len().min()
    
    words_only = [w for w in tokens if len(w) > 0]
    avg_word_len = sum(len(w) for w in words_only) / len(words_only) if words_only else 0
    
    return {
        "vocab_size": unique_tokens,
        "total_tokens": total_tokens,
        "unique_tokens": unique_tokens,
        "lexical_diversity": lexical_diversity,
        "avg_words_per_message": avg_words,
        "longest_message": longest_msg,
        "shortest_message": shortest_msg,
        "avg_word_length": avg_word_len
    }

def get_ngrams(df: pd.DataFrame, text_col: str, n=2, top_k=20):
    text_data = df[text_col].dropna().astype(str)
    if len(text_data) == 0:
        return pd.DataFrame()
    vec = CountVectorizer(ngram_range=(n, n), stop_words='english')
    try:
        counts = vec.fit_transform(text_data)
        sums = counts.sum(axis=0)
        vocab = vec.vocabulary_
        words = [(word, sums[0, idx]) for word, idx in vocab.items()]
        words = sorted(words, key=lambda x: x[1], reverse=True)[:top_k]
        return pd.DataFrame(words, columns=['ngram', 'count'])
    except:
        return pd.DataFrame()

def get_predictive_keywords(df: pd.DataFrame, text_col: str, target_col: str, top_k=20):
    df_clean = df.dropna(subset=[text_col, target_col])
    if len(df_clean) < 10 or df_clean[target_col].nunique() < 2:
        return pd.DataFrame(), pd.DataFrame()
        
    vec = TfidfVectorizer(stop_words='english', max_features=5000)
    try:
        X = vec.fit_transform(df_clean[text_col].astype(str))
        y = df_clean[target_col].astype(str)
        
        chi2_scores, pval = chi2(X, y)
        feature_names = np.array(vec.get_feature_names_out())
        
        results = pd.DataFrame({'word': feature_names, 'score': chi2_scores})
        results = results.sort_values(by='score', ascending=False).head(top_k * 4) # get extra to filter
        
        classes = y.unique()
        c1, c2 = classes[0], classes[1]
        
        c1_means = np.asarray(X[y == c1].mean(axis=0))[0]
        c2_means = np.asarray(X[y == c2].mean(axis=0))[0]
        
        c1_words = []
        c2_words = []
        
        for idx, row in results.iterrows():
            word = row['word']
            w_idx = vec.vocabulary_[word]
            if c1_means[w_idx] > c2_means[w_idx]:
                c1_words.append({'word': word, 'score': row['score'], 'class': c1})
            else:
                c2_words.append({'word': word, 'score': row['score'], 'class': c2})
                
        df1 = pd.DataFrame(c1_words).sort_values(by='score', ascending=False).head(top_k) if c1_words else pd.DataFrame()
        df2 = pd.DataFrame(c2_words).sort_values(by='score', ascending=False).head(top_k) if c2_words else pd.DataFrame()
        
        return df1, df2, c1, c2
    except:
        return pd.DataFrame(), pd.DataFrame(), None, None

def extract_nlp_features(df: pd.DataFrame, text_col: str):
    df = df.copy()
    texts = df[text_col].astype(str)
    
    df['char_count'] = texts.str.len()
    df['word_count'] = texts.str.split().str.len()
    df['sentence_count'] = texts.str.count(r'[.!?]+') + 1
    df['average_word_length'] = df['char_count'] / (df['word_count'] + 1)
    
    df['uppercase_count'] = texts.str.count(r'[A-Z]')
    df['uppercase_ratio'] = df['uppercase_count'] / (df['char_count'] + 1)
    
    df['digit_count'] = texts.str.count(r'[0-9]')
    df['punctuation_count'] = texts.str.count(r'[^\w\s]')
    df['special_character_count'] = texts.str.count(r'[@#$%^&*]')
    
    df['url_count'] = texts.str.count(r'(https?://\S+|www\.\S+)')
    df['email_count'] = texts.str.count(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}')
    df['phone_number_count'] = texts.str.count(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b')
    df['currency_symbol_count'] = texts.str.count(r'[$£€¥]')
    df['emoji_count'] = texts.str.count(r'[^\x00-\x7F]+')
    
    return df

def get_spam_patterns(df: pd.DataFrame, text_col: str, target_col: str = None):
    features = extract_nlp_features(df, text_col)
    patterns = ['url_count', 'email_count', 'phone_number_count', 'currency_symbol_count']
    results = []
    
    for p in patterns:
        total_detected = features[p].sum()
        pct_dataset = (features[p] > 0).mean() * 100
        
        spam_val = "N/A"
        ham_val = "N/A"
        
        if target_col and target_col in features.columns:
            means = features.groupby(target_col)[p].mean()
            if len(means) >= 2:
                # Format: usually means.index[0] is one class, means.index[1] is another
                c1, c2 = means.index[0], means.index[1]
                val1 = f"{means.loc[c1]:.3f} avg ({c1})"
                val2 = f"{means.loc[c2]:.3f} avg ({c2})"
                
                spam_val = val2
                ham_val = val1
                
        results.append({
            "Pattern": p.replace('_count', '').replace('_', ' ').title(),
            "Total Detected": total_detected,
            "% of Dataset": f"{pct_dataset:.2f}%",
            "Class 1 Avg": ham_val,
            "Class 2 Avg": spam_val
        })
        
    return pd.DataFrame(results)
