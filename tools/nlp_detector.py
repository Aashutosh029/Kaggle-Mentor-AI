import pandas as pd
import logging

logger = logging.getLogger(__name__)

def is_nlp_dataset(df: pd.DataFrame) -> bool:
    """
    Detects if the dataset is likely a Text Classification (NLP) dataset.
    Heuristics:
    1. Checks for common NLP column names (text, message, review, tweet, etc.)
    2. Checks if there is a string column with long text (avg len > 40)
    3. Rejects datasets with many numerical columns (Tabular datasets like Titanic)
    4. Rejects datasets with a large number of columns overall
    """
    if df is None or df.empty:
        return False
        
    # 1. Explicit column names often found in NLP datasets
    nlp_keywords = ['text', 'message', 'tweet', 'comment', 'review', 'sentence', 'document', 'content', 'v2']
    has_nlp_col_name = any(kw in str(col).lower() for col in df.columns for kw in nlp_keywords)
    
    has_long_text = False
    has_labels = False
    
    # 2. Analyze columns for long text and labels
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]) or pd.api.types.is_object_dtype(df[col]):
            # Check length for text columns (sample to speed up)
            sample = df[col].dropna().head(100)
            if not sample.empty:
                avg_len = sample.astype(str).str.len().mean()
                if avg_len > 40:  # Name columns are usually < 30. True text is often > 40.
                    has_long_text = True
                    
        # Check for potential labels
        nunique = df[col].nunique()
        if 2 <= nunique <= 10:
            has_labels = True
            
    num_numeric = sum(pd.api.types.is_numeric_dtype(df[c]) for c in df.columns)
    total_cols = len(df.columns)
    
    # If it has an explicit NLP column name and long text, it's NLP
    if has_nlp_col_name and has_long_text:
        return True
        
    # Tabular datasets like Titanic have many numerical columns
    if num_numeric > 3:
        return False
        
    # Tabular datasets generally have many columns overall
    if total_cols > 10:
        return False
            
    return has_long_text and has_labels

def clean_sms_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Specifically cleans common SMS Spam datasets that have v1, v2, and Unnamed columns.
    - Renames v1 -> Label, v2 -> Message.
    - Drops 'Unnamed' columns if they have > 95% missing values.
    """
    if df is None or df.empty:
        return df
        
    df = df.copy()
    
    # Rename v1/v2 if present
    if 'v1' in df.columns and 'v2' in df.columns:
        df = df.rename(columns={'v1': 'Label', 'v2': 'Message'})
        logger.info("Renamed 'v1' to 'Label' and 'v2' to 'Message'.")
        
    # Drop empty 'Unnamed' columns
    cols_to_drop = []
    for col in df.columns:
        if str(col).startswith("Unnamed"):
            missing_pct = df[col].isnull().sum() / len(df)
            if missing_pct > 0.95:
                cols_to_drop.append(col)
                
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)
        logger.info(f"Dropped {len(cols_to_drop)} mostly empty Unnamed columns.")
        
    return df
