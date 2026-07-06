class PreprocessingRules:
    """
    Centralized configuration and rule engine for data preprocessing.
    Ensures consistency across UI recommendations, MCP tools, and Notebook generation.
    """
    
    # Missing Values Rules
    MISSING_DROP_THRESHOLD_PCT = 0.90
    NUMERIC_IMPUTATION = "median"  # options: 'median', 'mean'
    CATEGORICAL_IMPUTATION = "mode" # options: 'mode', 'missing_label'
    
    # Encoding Rules
    LOW_CARDINALITY_MAX = 15
    LOW_CARDINALITY_ENCODER = "One-Hot Encoding"
    HIGH_CARDINALITY_ENCODER = "Target Encoding"
    BINARY_ENCODER = "Label Encoding"
    
    # Scaling Rules
    SKEW_THRESHOLD = 1.5
    NORMAL_SCALER = "StandardScaler (Z-score normalization)"
    SKEWED_SCALER = "RobustScaler"
    
    @classmethod
    def get_missing_values_advice(cls) -> list[str]:
        advice = []
        advice.append(f"Drop columns with > {cls.MISSING_DROP_THRESHOLD_PCT * 100}% missing data.")
        advice.append(f"Impute missing numeric values using {cls.NUMERIC_IMPUTATION.capitalize()} to resist outliers.")
        if cls.CATEGORICAL_IMPUTATION == "mode":
            advice.append("Impute missing categorical values using the Mode (most frequent).")
        else:
            advice.append("Impute missing categorical values by filling with a 'Missing' label.")
        return advice
        
    @classmethod
    def get_encoding_advice(cls) -> list[str]:
        return [
            f"Apply {cls.BINARY_ENCODER} for binary categorical features.",
            f"Apply {cls.LOW_CARDINALITY_ENCODER} for nominal features with low cardinality (<{cls.LOW_CARDINALITY_MAX}).",
            f"Apply {cls.HIGH_CARDINALITY_ENCODER} for features with high cardinality (>={cls.LOW_CARDINALITY_MAX})."
        ]
        
    @classmethod
    def get_scaling_advice(cls) -> list[str]:
        return [
            f"Apply {cls.NORMAL_SCALER} for normally distributed numerical data.",
            f"Apply {cls.SKEWED_SCALER} for highly skewed numerical data (|skewness| > {cls.SKEW_THRESHOLD})."
        ]

    @classmethod
    def get_missing_values_code(cls) -> str:
        code = (
            "# Drop columns with extremely high missing values\n"
            "missing_pct = df_processed.isnull().mean()\n"
            f"cols_to_drop = missing_pct[missing_pct > {cls.MISSING_DROP_THRESHOLD_PCT}].index\n"
            "if len(cols_to_drop) > 0:\n"
            f"    print(f'Dropping columns with >{cls.MISSING_DROP_THRESHOLD_PCT*100}% missing values: {{list(cols_to_drop)}}')\n"
            "    df_processed = df_processed.drop(columns=cols_to_drop)\n\n"
            "# Impute remaining missing values\n"
            "for col in df_processed.columns:\n"
            "    if df_processed[col].isnull().any():\n"
            "        if df_processed[col].dtype in ['int64', 'float64']:\n"
        )
        if cls.NUMERIC_IMPUTATION == "median":
            code += "            df_processed[col] = df_processed[col].fillna(df_processed[col].median())\n"
        else:
            code += "            df_processed[col] = df_processed[col].fillna(df_processed[col].mean())\n"
            
        code += "        else:\n"
        if cls.CATEGORICAL_IMPUTATION == "mode":
            code += (
                "            mode_val = df_processed[col].mode()[0] if not df_processed[col].mode().empty else 'Unknown'\n"
                "            df_processed[col] = df_processed[col].fillna(mode_val)\n\n"
            )
        else:
            code += "            df_processed[col] = df_processed[col].fillna('Missing')\n\n"
            
        return code
