import os
import time

class ExportManager:
    """Manages the creation of export directories and file saving."""
    def __init__(self, export_dir="exports"):
        self.export_dir = export_dir
        os.makedirs(self.export_dir, exist_ok=True)
        
    def get_export_path(self, prefix: str, extension: str) -> str:
        """Generates a unique file path based on a prefix and timestamp."""
        timestamp = int(time.time())
        filename = f"{prefix}_{timestamp}.{extension}"
        return os.path.join(self.export_dir, filename)

    def save_file(self, content: str, base_filename: str = "report", extension: str = "md") -> str:
        """Saves string content to a file in the export directory."""
        filepath = self.get_export_path(base_filename, extension)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        return filepath

    @staticmethod
    def detect_dataset_type(context_obj, df=None) -> str:
        """Infers the dataset type from the AnalysisContext and DataFrame."""
        if not context_obj:
            return "Generic"
            
        dataset_info = context_obj.dataset_profile
        ml_results = context_obj.ml_results
        
        prob_type = ml_results.get("problem_type", "").lower()
        
        # Check Computer Vision
        if dataset_info.get("image_columns") or "vision" in prob_type or "image" in prob_type:
            return "Computer Vision"
            
        # Check Time Series
        datetime_cols = dataset_info.get("datetime_columns", [])
        if datetime_cols and "time series" in prob_type:
            return "Time Series"
            
        # NLP Confidence Scoring
        nlp_confidence = 0
        
        # 1. Metadata check
        text_cols = dataset_info.get("text_columns", [])
        if text_cols or "nlp" in prob_type or "text" in prob_type:
            nlp_confidence += 30
            
        # 2. DataFrame analysis for NLP
        if df is not None:
            obj_cols = df.select_dtypes(include=['object', 'string']).columns
            for col in obj_cols:
                col_score = 0
                
                # Check column name heuristics
                col_lower = str(col).lower()
                if any(kw in col_lower for kw in ['message', 'text', 'review', 'tweet', 'comment', 'content', 'description', 'headline', 'body', 'email', 'sms']):
                    col_score += 20
                
                # Check raw data heuristics
                sample = df[col].dropna().astype(str).head(100)
                if not sample.empty:
                    # Avg length
                    avg_len = sample.apply(len).mean()
                    if avg_len > 50:
                        col_score += 20
                    elif avg_len > 20:
                        col_score += 10
                        
                    # Avg word count
                    avg_words = sample.apply(lambda x: len(x.split())).mean()
                    if avg_words > 10:
                        col_score += 20
                        
                    # Whitespace density (proxy for sentences)
                    if avg_len > 0:
                        space_density = sample.apply(lambda x: x.count(' ')).mean() / avg_len
                        if space_density > 0.05:
                            col_score += 10
                            
                    # Unique values ratio (free-form text is highly unique)
                    unique_ratio = sample.nunique() / len(sample)
                    if unique_ratio > 0.8:
                        col_score += 15
                
                # Add the max column score to the overall confidence
                nlp_confidence = max(nlp_confidence, nlp_confidence + col_score)
                
                # Only need one strong text column to consider it NLP
                if nlp_confidence >= 50:
                    break
        
        if nlp_confidence >= 50:
            return "NLP"
            
        # Tabular types
        if prob_type == "classification":
            return "Tabular Classification"
        elif prob_type == "regression":
            return "Tabular Regression"
            
        return "Generic"

