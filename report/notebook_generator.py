import os
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
from report.export_manager import ExportManager

class NotebookGenerator:
    """Generates an executable Jupyter notebook strictly from the AnalysisContext."""
    def __init__(self, output_dir="exports"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        
    def generate_notebook(self, dataset_path: str, context_obj=None, dataset_explanation="", ml_summary="", filename="analysis_notebook.ipynb", df=None) -> str:
        if not context_obj:
            raise ValueError("Internal Validation Error: AnalysisContext is missing. The export cannot proceed.")
            
        dataset_info = context_obj.dataset_profile
        eda_insights = context_obj.eda_results
        ml_recommendations = context_obj.ml_results
        prep_recommendations = context_obj.preprocessing
        recommendations = context_obj.recommendations
        
        # VALIDATION
        if not dataset_info or "dataset_shape" not in dataset_info:
            raise ValueError("Internal Validation Error: Dataset Profile is missing from AnalysisContext.")
            
        dataset_type = ExportManager.detect_dataset_type(context_obj, df)
        target_column = ml_recommendations.get("target_column", "Unknown")
            
        nb = new_notebook()
        cells = []
        
        # 1. Title & Executive Summary
        cells.append(new_markdown_cell(f"# Kaggle Mentor AI: Complete Project Notebook ({dataset_type})\n\nThis notebook was auto-generated. It contains the complete EDA and ML strategy extracted by the AI agents."))
        
        if dataset_explanation or ml_summary:
            exec_summary = "## Executive Summary\n\n"
            if dataset_explanation:
                exec_summary += dataset_explanation + "\n\n"
            if ml_summary:
                exec_summary += ml_summary + "\n\n"
            cells.append(new_markdown_cell(exec_summary))
            
        # 2. Setup
        cells.append(new_markdown_cell("## 1. Setup & Data Loading"))
        code_setup = f"""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

# Set visualization style
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# Load dataset
df = pd.read_csv("{dataset_path}")
print(f"Dataset Shape: {{df.shape}}")
df.head()"""
        cells.append(new_code_cell(code_setup))
        
        # 3. Dataset Profile & Data Quality
        num_cols = len(dataset_info.get('numerical_columns', []))
        cat_cols = len(dataset_info.get('categorical_columns', []))
        missing_vals = dataset_info.get('missing_values', {})
        total_missing = sum(missing_vals.values()) if isinstance(missing_vals, dict) else 0
        duplicates = dataset_info.get('duplicate_rows', 0)
        
        profile_md = f"""## 2. Dataset Profile & Data Quality\n- **Dataset Type:** {dataset_type}\n"""
        
        if dataset_type == "NLP":
            text_cols = len(dataset_info.get('text_columns', []))
            profile_md += f"- **Text Features:** {text_cols}\n"
        elif dataset_type == "Computer Vision":
            img_cols = len(dataset_info.get('image_columns', []))
            profile_md += f"- **Image Features:** {img_cols}\n"
        else:
            profile_md += f"- **Numerical Features:** {num_cols}\n- **Categorical Features:** {cat_cols}\n"
            
        profile_md += f"- **Total Missing Values:** {total_missing}\n- **Duplicate Rows:** {duplicates}\n"
        
        if dataset_info.get("constant_columns"):
            profile_md += f"- **Constant Columns (to drop):** {', '.join(dataset_info['constant_columns'])}"
            
        cells.append(new_markdown_cell(profile_md))
        cells.append(new_code_cell("df.info()\n\n# Summary statistics\ndf.describe(include='all').T"))
        
        # 4. EDA Insights & Visualizations (Tailored)
        eda_md = "## 3. Exploratory Data Analysis (EDA)\n\n### AI Findings\n"
        
        if dataset_type == "NLP" and eda_insights.get("text_insights"):
            for f in eda_insights["text_insights"]: eda_md += f"- {f}\n"
        elif dataset_type == "Computer Vision" and eda_insights.get("image_insights"):
            for f in eda_insights["image_insights"]: eda_md += f"- {f}\n"
        elif dataset_type == "Time Series" and eda_insights.get("time_series_insights"):
            for f in eda_insights["time_series_insights"]: eda_md += f"- {f}\n"
        else:
            if eda_insights.get("findings"):
                for f in eda_insights["findings"]: eda_md += f"- {f}\n"
            if eda_insights.get("correlation_insights"):
                for f in eda_insights["correlation_insights"]: eda_md += f"- {f}\n"
                
        cells.append(new_markdown_cell(eda_md))
        
        # Missing values plot
        if total_missing > 0:
            cells.append(new_markdown_cell("### Missing Values Analysis"))
            code_missing = """missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
plt.figure(figsize=(10, 5))
sns.barplot(x=missing.index, y=missing.values, palette="rocket")
plt.xticks(rotation=45, ha='right')
plt.title("Missing Values per Column")
plt.tight_layout()
plt.show()"""
            cells.append(new_code_cell(code_missing))
            
        # Target Distribution
        if target_column and target_column != "Unknown" and dataset_type not in ["Time Series"]:
            cells.append(new_markdown_cell(f"### Target Variable Distribution: `{target_column}`"))
            code_target = f"""if '{target_column}' in df.columns:
    if pd.api.types.is_numeric_dtype(df['{target_column}']):
        sns.histplot(data=df, x='{target_column}', kde=True, color='blue')
        plt.title('Distribution of {target_column}')
    else:
        sns.countplot(data=df, x='{target_column}', palette='viridis')
        plt.title('Count of {target_column}')
        plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()"""
            cells.append(new_code_cell(code_target))
            
        # Correlation Heatmap (Only for tabular numerical heavy)
        if dataset_type in ["Tabular Classification", "Tabular Regression", "Generic"]:
            cells.append(new_markdown_cell("### Correlation Heatmap (Numerical Features)"))
            code_corr = """num_df = df.select_dtypes(include=['number'])
if not num_df.empty and len(num_df.columns) > 1:
    plt.figure(figsize=(12, 8))
    corr = num_df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=False, cmap='coolwarm', linewidths=0.5)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.show()"""
            cells.append(new_code_cell(code_corr))
        
        # 5. Machine Learning Strategy
        prob_type = ml_recommendations.get("problem_type", "Unknown")
        algo_list = recommendations.get("algorithms", [])
        
        ml_md = f"## 4. Machine Learning Strategy\n\n- **Target Column:** `{target_column}`\n- **Problem Type:** {prob_type}\n\n### Recommended Models\n"
        for idx, algo in enumerate(algo_list):
            ml_md += f"{idx + 1}. **{algo.get('name', 'Model')}**: {algo.get('reason', '')}\n"
            
        if dataset_type not in ["NLP", "Computer Vision"]:
            ml_md += "\n### Recommended Preprocessing\n"
            for key in ["feature_engineering", "handling_missing", "encoding", "scaling"]:
                if prep_recommendations.get(key):
                    ml_md += f"**{key.replace('_', ' ').title()}:**\n"
                    for step in prep_recommendations[key]:
                        ml_md += f"- {step}\n"
                    
        cells.append(new_markdown_cell(ml_md))
        
        # 6. Starter Code for ML Pipeline (Tailored)
        cells.append(new_markdown_cell("## 5. Starter Code Pipeline\n\n*Based on the AI recommendations, here is a starting point for your preprocessing pipeline.*"))
        
        if dataset_type == "NLP":
            starter_code = f"""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline

# 1. Verify Target and Text Features
target = '{target_column}'
if target in df.columns:
    # Identify candidate text columns, strictly excluding the target
    text_cols = [c for c in df.select_dtypes(include=['object', 'string']).columns if c != target]
    
    text_col = None
    if len(text_cols) == 1:
        text_col = text_cols[0]
    elif len(text_cols) > 1:
        # Heuristic scoring to find the primary text column
        best_col = None
        best_score = -1
        for col in text_cols:
            sample = df[col].dropna().astype(str).head(1000)
            if sample.empty:
                continue
            avg_len = sample.apply(len).mean()
            unique_ratio = sample.nunique() / len(sample)
            vocab_size = len(set(" ".join(sample).split()))
            
            # Score combining average length, uniqueness, and vocabulary size
            score = (avg_len * 0.5) + (unique_ratio * 100) + (vocab_size * 0.1)
            if score > best_score:
                best_score = score
                best_col = col
        text_col = best_col
    
    if text_col:
        print(f"Using '{{text_col}}' as the primary text feature for prediction.")
        
        # Drop missing values
        clean_df = df.dropna(subset=[text_col, target])
        
        # 2. Basic Text Cleaning (Optional but recommended)
        # clean_df[text_col] = clean_df[text_col].str.lower().str.replace('[^a-zA-Z\\s]', '', regex=True)
        
        X = clean_df[text_col]
        y = clean_df[target]
        
        # 3. Train-Test Split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        # 4. Text Vectorization & Modeling Pipeline
        # We use TF-IDF which is generally superior to pure word counts
        pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1, 2))),
            ('clf', MultinomialNB()) # Try LogisticRegression(max_iter=1000) for an alternative baseline
        ])
        
        # 5. Train Model
        print("Training model...")
        pipeline.fit(X_train, y_train)
        
        # 6. Evaluation
        y_pred = pipeline.predict(X_test)
        print("\\n--- Classification Report ---")
        print(classification_report(y_test, y_pred))
        
        print("--- Confusion Matrix ---")
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.show()
        
        # 7. Example Prediction
        sample_texts = X_test.head(3).tolist()
        sample_preds = pipeline.predict(sample_texts)
        print("\\n--- Example Predictions ---")
        for text, pred in zip(sample_texts, sample_preds):
            print(f"Text: {{text[:50]}}... => Predicted: {{pred}}")
            
    else:
        print(f"Could not identify a valid text column in the dataset (Target: {{target}}).")
else:
    print(f"Target column '{{target}}' not found in dataset. Please update manually.")
"""
        else: # Standard Tabular pipeline
            starter_code = f"""from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

# 1. Drop constant columns if any
constant_cols = {dataset_info.get('constant_columns', [])}
if constant_cols:
    df = df.drop(columns=constant_cols, errors='ignore')

# 2. Define Features and Target
target = '{target_column}'
if target in df.columns:
    X = df.drop(columns=[target])
    y = df[target]
    
    # 3. Train-Test Split (with stratified splitting if classification)
    is_classification = '{prob_type}'.lower() == 'classification'
    stratify_col = y if is_classification else None
    
    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=stratify_col)
    except ValueError:
        # Fallback if classes are too small for stratified split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 4. Identify column types for the pipeline
    num_features = X_train.select_dtypes(include=['number']).columns.tolist()
    cat_features = X_train.select_dtypes(exclude=['number']).columns.tolist()
    
    # 5. Define Transformers
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, num_features),
            ('cat', categorical_transformer, cat_features)
        ])
        
    print("Pipeline ready! You can now append a model to this preprocessor.")
else:
    print(f"Target column '{{target}}' not found in dataset. Please update manually.")
"""
        cells.append(new_code_cell(starter_code))
        
        nb['cells'] = cells
        
        filepath = os.path.join(self.output_dir, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            nbformat.write(nb, f)
            
        return filepath

