import os
from tools.visualizer_tool import (
    plot_missing_values,
    plot_correlation_heatmap,
    plot_target_distribution,
    plot_message_length_distribution,
    plot_top_words,
    plot_word_cloud
)
from report.export_manager import ExportManager

class ReportGenerator:
    """Generates a structured Markdown report strictly from AnalysisContext."""
    def __init__(self, export_dir="exports"):
        self.export_dir = export_dir
        os.makedirs(self.export_dir, exist_ok=True)
        
    def generate_report(self, context_obj=None, dataset_explanation="", ml_summary="", df=None) -> str:
        if not context_obj:
            raise ValueError("Internal Validation Error: AnalysisContext is missing. The export cannot proceed.")
            
        dataset_info = context_obj.dataset_profile
        eda_findings = context_obj.eda_results
        ml_recommendations = context_obj.ml_results
        prep_recommendations = context_obj.preprocessing
        
        # VALIDATION
        if not dataset_info or "dataset_shape" not in dataset_info:
            raise ValueError("Internal Validation Error: Dataset Profile is missing from AnalysisContext.")
            
        dataset_type = ExportManager.detect_dataset_type(context_obj, df)
            
        # Build the Markdown string
        lines = []
        lines.append(f"# Kaggle Mentor AI: Comprehensive Technical Report ({dataset_type})")
        lines.append("")
        
        # Executive Summary
        if dataset_explanation or ml_summary:
            lines.append("## Executive Summary")
            if dataset_explanation:
                lines.append(dataset_explanation)
                lines.append("")
            if ml_summary:
                lines.append(ml_summary)
                lines.append("")
                
        # Dataset Overview (Shared)
        lines.append("## 1. Dataset Overview")
        lines.append(f"- **Dataset Type Detected:** {dataset_type}")
        lines.append(f"- **Total Rows:** {dataset_info.get('dataset_shape', [0,0])[0]}")
        lines.append(f"- **Total Columns:** {dataset_info.get('dataset_shape', [0,0])[1]}")
        
        target = ml_recommendations.get('target_column', 'Unknown')
        prob_type = ml_recommendations.get("problem_type", "Unknown")
        
        if dataset_type == "NLP":
            # Detect text columns dynamically if df is present
            text_cols_found = []
            if df is not None:
                obj_cols = df.select_dtypes(include=['object', 'string']).columns
                for col in obj_cols:
                    sample = df[col].dropna().astype(str).head(100)
                    if not sample.empty and sample.apply(len).mean() > 20:
                        text_cols_found.append(col)
            
            if not text_cols_found:
                text_cols_found = dataset_info.get('text_columns', [])
                if not text_cols_found and df is not None:
                    # Fallback: Pick the first object column that isn't the target
                    text_cols_found = [c for c in df.select_dtypes(include=['object']).columns if c != target][:1]
            
            primary_text_col = text_cols_found[0] if text_cols_found else "Unknown"
                
            lines.append(f"- **Text Features Detected:** {len(text_cols_found)}")
            if text_cols_found:
                lines.append(f"- **Primary Text Column:** `{primary_text_col}`")
            lines.append(f"- **Target Column:** `{target}`")
            lines.append("")
            
            lines.append("## 2. Text Analysis")
            if df is not None and primary_text_col in df.columns:
                text_series = df[primary_text_col].dropna().astype(str)
                lengths = text_series.apply(len)
                word_counts = text_series.apply(lambda x: len(x.split()))
                
                vocab = set()
                text_series.str.lower().str.split().apply(vocab.update)
                
                lines.append(f"- **Average Message Length:** {lengths.mean():.1f} characters")
                lines.append(f"- **Minimum Message Length:** {lengths.min()} characters")
                lines.append(f"- **Maximum Message Length:** {lengths.max()} characters")
                lines.append(f"- **Average Word Count:** {word_counts.mean():.1f} words")
                lines.append(f"- **Median Word Count:** {word_counts.median():.1f} words")
                lines.append(f"- **Vocabulary Size (Unique Tokens):** {len(vocab)}")
                
                dups = df[primary_text_col].duplicated().sum()
                lines.append(f"- **Duplicate Messages:** {dups}")
                missing_msgs = df[primary_text_col].isnull().sum()
                lines.append(f"- **Missing Messages:** {missing_msgs}")
                lines.append("")
                
                # Visualizations
                try:
                    fig_len = plot_message_length_distribution(df, primary_text_col, target)
                    if fig_len:
                        fig_path = os.path.join(self.export_dir, "msg_len_dist.png")
                        fig_len.write_image(fig_path)
                        lines.append("### Message Length Distribution")
                        lines.append("![Message Length Distribution](msg_len_dist.png)")
                        lines.append("> **AI Insight:** The message length distribution reveals how verbose the text entries are. In many datasets (like spam detection), certain classes tend to have systematically longer or shorter messages.")
                        lines.append("")
                        
                    fig_words = plot_top_words(df, primary_text_col)
                    if fig_words:
                        fig_path = os.path.join(self.export_dir, "top_words.png")
                        fig_words.write_image(fig_path)
                        lines.append("### Top Frequent Words")
                        lines.append("![Top Words](top_words.png)")
                        lines.append("> **AI Insight:** The most frequent words highlight the primary topics and common lexicon of the dataset, excluding standard English stopwords.")
                        lines.append("")
                        
                    fig_wc = plot_word_cloud(df, primary_text_col)
                    if fig_wc:
                        fig_path = os.path.join(self.export_dir, "word_cloud.png")
                        fig_wc.write_image(fig_path)
                        lines.append("### Word Cloud")
                        lines.append("![Word Cloud](word_cloud.png)")
                        lines.append("> **AI Insight:** The word cloud provides a qualitative, visual representation of token frequency and textual themes.")
                        lines.append("")
                except Exception as e:
                    import logging
                    logging.error(f"Failed to generate NLP plots: {e}")
            else:
                lines.append("- Text analysis metrics could not be computed (Dataset not available in memory).")
                lines.append("")
            
            lines.append("## 3. NLP Preprocessing Recommendations")
            lines.append("For optimal modeling on this text dataset, implement the following pipeline steps:")
            lines.append("- **Lowercasing:** Convert all characters to lowercase to unify token representations.")
            lines.append("- **Punctuation & Number Removal:** Strip special characters and digits unless they carry specific semantic meaning for this domain.")
            lines.append("- **Tokenization:** Split text into discrete word tokens.")
            lines.append("- **Stopword Removal:** Remove highly frequent, low-information words (e.g., 'the', 'and', 'is').")
            lines.append("- **Lemmatization / Stemming:** Reduce words to their base or dictionary form (e.g., 'running' -> 'run').")
            lines.append("- **Text Vectorization:** Convert the cleaned text into numerical features using **TF-IDF (Term Frequency-Inverse Document Frequency)** or **CountVectorizer**.")
            lines.append("- **Advanced Embeddings (Optional):** For deep learning approaches, consider dense representations like Word2Vec or transformer embeddings (e.g., BERT, DistilBERT).")
            lines.append("")
                
        elif dataset_type == "Computer Vision":
            img_cols = len(dataset_info.get('image_columns', []))
            lines.append(f"- **Image Features:** {img_cols}")
            lines.append(f"- **Target Column:** {target}")
            lines.append("")
            
            lines.append("## 2. Image Statistics")
            if 'image_stats' in dataset_info:
                im = dataset_info['image_stats']
                lines.append(f"- **Average Dimensions:** {im.get('dimensions', 'N/A')}")
            else:
                lines.append("- Image statistics available in context.")
                
            if eda_findings.get("image_insights"):
                lines.append("### AI Interpretation")
                for insight in eda_findings["image_insights"]:
                    lines.append(f"- {insight}")
                    
        elif dataset_type == "Time Series":
            lines.append(f"- **Target Column:** {target}")
            lines.append("")
            
            lines.append("## 2. Trend & Seasonality Analysis")
            if eda_findings.get("time_series_insights"):
                for f in eda_findings["time_series_insights"]:
                    lines.append(f"- {f}")
            else:
                lines.append("- Refer to raw findings for trend details.")
                
        else: # Tabular (Classification, Regression) or Generic
            num_cols = len(dataset_info.get('numerical_columns', []))
            cat_cols = len(dataset_info.get('categorical_columns', []))
            lines.append(f"- **Numerical Features:** {num_cols}")
            lines.append(f"- **Categorical Features:** {cat_cols}")
            lines.append("")
            
            # Data Quality
            lines.append("## 2. Data Quality Assessment")
            missing_vals = dataset_info.get('missing_values', {})
            total_missing = sum(missing_vals.values()) if isinstance(missing_vals, dict) else 0
            lines.append(f"- **Total Missing Values:** {total_missing}")
            lines.append(f"- **Duplicate Rows:** {dataset_info.get('duplicate_rows', 0)}")
            
            constant_cols = dataset_info.get("constant_columns", [])
            if constant_cols:
                lines.append(f"- **Constant Columns:** {', '.join(constant_cols)}")
                
            # Missing values per column
            if total_missing > 0 and isinstance(missing_vals, dict):
                lines.append("### Missing Values by Column")
                for col, count in missing_vals.items():
                    if count > 0:
                        lines.append(f"- `{col}`: {count} missing ({(count/dataset_info['dataset_shape'][0])*100:.1f}%)")
                lines.append("")
                
                # Embed Missing Values Plot
                if df is not None:
                    try:
                        fig = plot_missing_values(df)
                        if fig:
                            fig_path = os.path.join(self.export_dir, "missing_values.png")
                            fig.write_image(fig_path)
                            lines.append("![Missing Values Distribution](missing_values.png)")
                            lines.append("")
                    except Exception:
                        pass
                        
            # EDA Findings
            lines.append("## 3. Exploratory Data Analysis (EDA)")
            if eda_findings.get("findings"):
                lines.append("### General Findings")
                for f in eda_findings["findings"]:
                    lines.append(f"- {f}")
                lines.append("")
                
            if eda_findings.get("numerical_insights"):
                lines.append("### Numerical Insights")
                for f in eda_findings["numerical_insights"]:
                    lines.append(f"- {f}")
                lines.append("")
                
            if eda_findings.get("correlation_insights"):
                lines.append("### Correlation Analysis")
                for f in eda_findings["correlation_insights"]:
                    lines.append(f"- {f}")
                lines.append("")
                
                if df is not None:
                    try:
                        fig = plot_correlation_heatmap(df, dataset_info.get('numerical_columns', []))
                        if fig:
                            fig_path = os.path.join(self.export_dir, "correlation_heatmap.png")
                            fig.write_image(fig_path)
                            lines.append("![Correlation Heatmap](correlation_heatmap.png)")
                            lines.append("")
                    except Exception:
                        pass
        
        # Machine Learning Strategy (Shared Logic but tailored structure)
        lines.append("## 4. Machine Learning Strategy")
        
        lines.append(f"- **Target Column:** `{target}`")
        lines.append(f"- **Problem Type:** {prob_type}")
        lines.append("")
        
        if dataset_type in ["Tabular Classification", "Tabular Regression", "NLP", "Computer Vision"]:
            if df is not None and target != "Unknown" and target in df.columns:
                try:
                    fig = plot_target_distribution(df, target, prob_type)
                    if fig:
                        fig_path = os.path.join(self.export_dir, "target_distribution.png")
                        fig.write_image(fig_path)
                        lines.append("![Target Distribution](target_distribution.png)")
                        lines.append("> **AI Insight:** Observing the class distribution or target spread is critical. Heavy class imbalance (e.g. 90% Ham vs 10% Spam) necessitates stratified splitting and using F1-score rather than simple accuracy.")
                        lines.append("")
                except Exception:
                    pass
        
        # Recommended Models
        lines.append("### Recommended Models")
        
        # Override generic models if dataset is NLP
        if dataset_type == "NLP":
            lines.append("#### 1. Multinomial Naive Bayes")
            lines.append("**Reason:** The standard baseline for text classification tasks. It performs exceptionally well on word frequency (CountVectorizer or TF-IDF) data, is fast to train, and highly interpretable.")
            lines.append("")
            lines.append("#### 2. Logistic Regression (with TF-IDF)")
            lines.append("**Reason:** A robust linear model that provides probability estimates. It effectively handles high-dimensional sparse data generated by text vectorization and serves as a strong baseline.")
            lines.append("")
            lines.append("#### 3. Linear Support Vector Machine (SVM)")
            lines.append("**Reason:** Extremely effective for text classification due to its ability to find the optimal hyperplane in high-dimensional feature spaces, maximizing the margin between classes.")
            lines.append("")
            lines.append("#### 4. DistilBERT / BERT (Advanced)")
            lines.append("**Reason:** State-of-the-art transformer models that capture deep semantic context and bidirectional word relationships. Use this if maximum accuracy is needed and computational resources allow.")
            lines.append("")
        else:
            algorithms = context_obj.recommendations.get("algorithms", [])
            if not algorithms:
                lines.append("- No specific models recommended.")
            else:
                for idx, algo in enumerate(algorithms):
                    lines.append(f"#### {idx + 1}. {algo.get('name', 'Model')}")
                    lines.append(f"**Reason:** {algo.get('reason', '')}")
                    lines.append("")
                
        # Preprocessing Pipeline (Generic/Tabular fallback logic)
        if dataset_type not in ["NLP", "Computer Vision"]:
            lines.append("### Preprocessing Pipeline")
            
            lines.append("#### Feature Engineering")
            if prep_recommendations.get("feature_engineering"):
                for step in prep_recommendations["feature_engineering"]:
                    lines.append(f"- {step}")
            else:
                lines.append("- No specific feature engineering required.")
                
            lines.append("#### Missing Value Handling")
            if prep_recommendations.get("handling_missing"):
                for step in prep_recommendations["handling_missing"]:
                    lines.append(f"- {step}")
                    
            lines.append("#### Encoding & Scaling")
            if prep_recommendations.get("encoding") or prep_recommendations.get("scaling"):
                for step in prep_recommendations.get("encoding", []):
                    lines.append(f"- [Encode] {step}")
                for step in prep_recommendations.get("scaling", []):
                    lines.append(f"- [Scale] {step}")
        
        lines.append("")
        if eda_findings.get("final_interpretation"):
            lines.append("### AI Interpretation & Next Steps")
            lines.append(eda_findings["final_interpretation"])
            lines.append("")
            
        lines.append("## Conclusion & Next Steps")
        lines.append("Based on the complete AI profile and extracted insights, the dataset is mapped and pre-processed for modeling. Import the companion Jupyter Notebook to execute this exact pipeline.")
        
        return "\n".join(lines)

