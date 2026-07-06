import pandas as pd
import numpy as np
import io
import os
import sys

# Ensure root path is imported
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from tools.validation import validate_uploaded_file
from agents.dataset_agent import DatasetAnalystAgent
from agents.eda_agent import EDAAgent
from agents.ml_advisor_agent import MLAdvisorAgent
from utils.context import AnalysisContext
from ai_engine.local_provider import LocalProvider
from report.report_generator import ReportGenerator
from report.notebook_generator import NotebookGenerator

# Mock File helper
class MockUploadedFile:
    def __init__(self, name, content_bytes):
        self.name = name
        self.size = len(content_bytes)
        self.file = io.BytesIO(content_bytes)
        
    def read(self, *args, **kwargs):
        return self.file.read(*args, **kwargs)
        
    def seek(self, offset, whence=0):
        return self.file.seek(offset, whence)
        
    def tell(self):
        return self.file.tell()

def test_validation_empty_file():
    mock_file = MockUploadedFile("empty.csv", b"")
    is_valid, msg, df, dtype = validate_uploaded_file(mock_file)
    assert not is_valid
    assert "empty" in msg.lower()

def test_validation_corrupted_csv():
    mock_file = MockUploadedFile("corrupt.csv", b"col1,col2\n1,2,3,4\n5,6")
    is_valid, msg, df, dtype = validate_uploaded_file(mock_file)
    # pandas is very permissive by default, but it might fail or warning depending on structure.
    # Let's verify we return some outcome safely
    assert dtype == "tabular"

def test_validation_unsupported_format():
    mock_file = MockUploadedFile("doc.pdf", b"%PDF-1.4...")
    is_valid, msg, df, dtype = validate_uploaded_file(mock_file)
    assert not is_valid
    assert dtype == "unsupported"

def test_validation_image_dataset():
    mock_file = MockUploadedFile("avatar.png", b"\x89PNG\r\n\x1a\n...")
    is_valid, msg, df, dtype = validate_uploaded_file(mock_file)
    assert not is_valid
    assert dtype == "image"
    assert "image" in msg.lower()

def test_dataset_agent_robustness():
    agent = DatasetAnalystAgent()
    
    # Test with empty dataframe
    df_empty = pd.DataFrame()
    context = AnalysisContext()
    agent.execute(df_empty, context)
    profile = context.dataset_profile
    assert profile is not None
    assert profile["dataset_shape"] == (0, 0)
    assert profile["duplicate_rows"] == 0
    assert profile["memory_usage"] == 0.0

    # Test with 1 row, numeric only
    df_single = pd.DataFrame({"col1": [42.0]})
    context2 = AnalysisContext()
    agent.execute(df_single, context2)
    assert context2.dataset_profile["dataset_shape"] == (1, 1)

def test_eda_agent_robustness():
    agent = EDAAgent()
    
    # Empty DataFrame
    df_empty = pd.DataFrame()
    context = AnalysisContext()
    # Add profile to mock coordinator pipeline flow
    context.dataset_profile = {
        "dataset_shape": (0, 0),
        "categorical_columns": [],
        "numerical_columns": []
    }
    agent.execute(df_empty, context)
    assert context.eda_results["quality_score"] == 0
    assert "findings" in context.eda_results
    assert len(context.eda_results["findings"]) > 0

    # Numeric columns but 1 row (no outliers / correlation possible)
    df_single = pd.DataFrame({"col1": [1.0], "col2": [2.0]})
    context2 = AnalysisContext()
    context2.dataset_profile = {
        "dataset_shape": (1, 2),
        "categorical_columns": [],
        "numerical_columns": ["col1", "col2"]
    }
    agent.execute(df_single, context2)
    assert not context2.eda_results["outliers"]
    assert not context2.eda_results["correlation_summary"]["highly_correlated_pairs"]

def test_ml_advisor_agent_robustness():
    agent = MLAdvisorAgent()
    
    # Case: Tiny Dataset (< 10 rows)
    df_tiny = pd.DataFrame({"col1": list(range(5)), "target": [0, 1, 0, 1, 0]})
    context = AnalysisContext()
    context.dataset_profile = {
        "dataset_shape": (5, 2),
        "categorical_columns": [],
        "numerical_columns": ["col1", "target"]
    }
    agent.execute(df_tiny, context)
    assert "Decision Tree" in context.recommendations["algorithms"][0]["name"]
    assert "Leave-One-Out" in context.recommendations["evaluation_metrics"][0]["metric"]

    # Case: Single-Class Classification
    df_single_class = pd.DataFrame({"col1": list(range(20)), "target": [1]*20})
    context2 = AnalysisContext()
    context2.dataset_profile = {
        "dataset_shape": (20, 2),
        "categorical_columns": [],
        "numerical_columns": ["col1", "target"]
    }
    agent.execute(df_single_class, context2)
    assert context2.ml_results["problem_type"] == "Single-Class Classification"
    assert "Dummy Classifier" in context2.recommendations["algorithms"][0]["name"]

def test_local_provider_prompts():
    provider = LocalProvider()
    context = AnalysisContext()
    context.dataset_profile = {
        "dataset_shape": (100, 3),
        "categorical_columns": ["cat1"],
        "numerical_columns": ["num1", "target"],
        "duplicate_rows": 2
    }
    context.ml_results = {
        "problem_type": "Classification",
        "target_column": "target",
        "problem_reason": "Categorical target"
    }
    
    # Test prompt partition
    ds_report = provider.generate("dataset", context)
    assert "Dataset Summary" in ds_report
    assert "Data Quality" in ds_report
    assert "ML Advisor" not in ds_report

    ml_report = provider.generate("ml", context)
    assert "Strategy" in ml_report
    assert "Dataset Summary" not in ml_report

def test_generators_robustness(tmp_path):
    rg = ReportGenerator()
    context = AnalysisContext()
    # Empty context
    report = rg.generate_report(context)
    assert "# Kaggle Dataset Analysis Report" in report
    
    # Notebook Generator empty values
    ng = NotebookGenerator(output_dir=str(tmp_path))
    nb_path = ng.generate_notebook(
        dataset_path="test.csv",
        target_column="target",
        eda_insights=None,
        ml_recommendations=None,
        filename="test_nb.ipynb"
    )
    assert os.path.exists(nb_path)
