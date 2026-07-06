import pandas as pd
import numpy as np
from agents.adk_coordinator import ADKCoordinatorAgent
from dotenv import load_dotenv

load_dotenv(override=True)

def create_classification_data():
    return pd.DataFrame({
        'feature1': np.random.rand(100),
        'feature2': np.random.rand(100),
        'category': np.random.choice(['A', 'B', 'C'], 100),
        'target_class': np.random.choice([0, 1], 100)
    })

def create_regression_data():
    return pd.DataFrame({
        'square_feet': np.random.randint(500, 5000, 100),
        'bedrooms': np.random.randint(1, 6, 100),
        'house_price': np.random.rand(100) * 1000000
    })

def create_nlp_data():
    return pd.DataFrame({
        'review_text': [
            "This product is amazing! I love it so much.",
            "Terrible experience, would not recommend.",
            "It was okay, nothing special but it works.",
            "Absolutely fantastic, five stars!",
            "Worst purchase of my life, broke immediately."
        ] * 20, # 100 rows
        'sentiment': np.random.choice(['positive', 'negative', 'neutral'], 100)
    })

def run_stress_test():
    datasets = {
        "Classification": create_classification_data(),
        "Regression": create_regression_data(),
        "NLP": create_nlp_data()
    }
    
    for name, df in datasets.items():
        print(f"\n=========================================")
        print(f"Stress Testing Dataset: {name}")
        print(f"=========================================")
        
        coordinator = ADKCoordinatorAgent(df)
        
        for agent_name, state in coordinator.run_workflow_generator():
            if agent_name == "Done":
                print(f"✅ Pipeline Completed Successfully!")
                print(f"Target Column Selected: {state['ml_recommendation'].get('suggested_target_column')}")
                print(f"Problem Type: {state['ml_recommendation'].get('problem_type')}")
                print(f"Recommended Algorithms: {state['ml_recommendation'].get('recommended_algorithms')}")
            else:
                if state == "Running...":
                    print(f"⏳ Running: {agent_name}...")
                
if __name__ == "__main__":
    run_stress_test()
