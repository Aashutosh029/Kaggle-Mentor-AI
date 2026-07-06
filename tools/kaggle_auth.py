import os
from typing import Tuple, Optional

def is_kaggle_configured() -> bool:
    """
    Checks if the Kaggle API credentials exist on the system.
    This can be either a ~/.kaggle/kaggle.json file or environment variables.
    """
    # Check for environment variables first
    if os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"):
        return True
        
    # Check for kaggle.json in standard location
    kaggle_dir = os.path.join(os.path.expanduser('~'), '.kaggle')
    kaggle_json_path = os.path.join(kaggle_dir, 'kaggle.json')
    
    if os.path.exists(kaggle_json_path):
        return True
        
    return False

def get_setup_instructions() -> str:
    """
    Returns markdown-formatted setup instructions for Kaggle API.
    """
    return """
### Kaggle API Setup Required
To download datasets directly from Kaggle, you need to configure your API credentials.

**Option 1: Using kaggle.json (Recommended)**
1. Go to your [Kaggle Account Settings](https://www.kaggle.com/settings).
2. Scroll down to the **API** section and click **Create New Token**.
3. A file named `kaggle.json` will be downloaded.
4. Place this file in your user directory:
   - Windows: `C:\\Users\\<Your-Username>\\.kaggle\\kaggle.json`
   - Mac/Linux: `~/.kaggle/kaggle.json`

**Option 2: Environment Variables**
Alternatively, set the following environment variables before running the app:
- `KAGGLE_USERNAME`
- `KAGGLE_KEY`
"""

def authenticate_with_credentials(username: str, key: str) -> Tuple[bool, Optional[str]]:
    """
    Dynamically sets Kaggle credentials in the environment and validates them.
    """
    os.environ["KAGGLE_USERNAME"] = username
    os.environ["KAGGLE_KEY"] = key
    return validate_credentials()

def validate_credentials() -> Tuple[bool, Optional[str]]:
    """
    Attempts to authenticate with the Kaggle API.
    Returns (True, None) if successful, or (False, error_message) if it fails.
    """
    if not is_kaggle_configured():
        return False, "Kaggle credentials not found on the system or environment."
        
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        return True, None
    except Exception as e:
        return False, f"Failed to authenticate with Kaggle: {str(e)}"

def search_kaggle_datasets(query: str) -> list:
    """
    Searches Kaggle for datasets matching the query.
    Returns a list of dataset references (e.g., 'username/dataset-name').
    """
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        results = api.dataset_list(search=query)
        # Returns a list of strings representing the dataset ref
        return [dataset.ref for dataset in results]
    except Exception as e:
        print(f"Failed to search Kaggle datasets: {e}")
        return []
