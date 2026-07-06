import re
from typing import Dict, Optional

def detect_url_type(url: str) -> Optional[str]:
    """
    Detects whether the given Kaggle URL is for a 'competition' or a 'dataset'.
    Returns None if the URL is invalid.
    """
    if re.search(r'kaggle\.com/competitions/', url):
        return 'competition'
    elif re.search(r'kaggle\.com/datasets/', url):
        return 'dataset'
    return None

def extract_competition_name(url: str) -> Optional[str]:
    """
    Extracts the competition name from a Kaggle competition URL.
    Example: https://www.kaggle.com/competitions/titanic -> titanic
    """
    match = re.search(r'kaggle\.com/competitions/([^/]+)', url)
    if match:
        # Some URLs might have query parameters or subpaths, so we split on '?' or '/'
        return match.group(1).split('?')[0]
    return None

def extract_dataset_owner(url: str) -> Optional[str]:
    """
    Extracts the owner name from a Kaggle dataset URL.
    Example: https://www.kaggle.com/datasets/owner/dataset-name -> owner
    """
    match = re.search(r'kaggle\.com/datasets/([^/]+)/', url)
    if match:
        return match.group(1)
    return None

def extract_dataset_name(url: str) -> Optional[str]:
    """
    Extracts the dataset name from a Kaggle dataset URL.
    Example: https://www.kaggle.com/datasets/owner/dataset-name -> dataset-name
    """
    match = re.search(r'kaggle\.com/datasets/[^/]+/([^/]+)', url)
    if match:
        return match.group(1).split('?')[0]
    return None

def parse_url(url: str) -> Dict[str, Optional[str]]:
    """
    Parses a Kaggle URL and returns structured metadata.
    """
    url_type = detect_url_type(url)
    
    metadata = {
        "url": url,
        "type": url_type,
        "competition_name": None,
        "dataset_owner": None,
        "dataset_name": None,
        "api_slug": None
    }
    
    if url_type == 'competition':
        comp_name = extract_competition_name(url)
        metadata["competition_name"] = comp_name
        metadata["api_slug"] = comp_name
    elif url_type == 'dataset':
        owner = extract_dataset_owner(url)
        name = extract_dataset_name(url)
        metadata["dataset_owner"] = owner
        metadata["dataset_name"] = name
        if owner and name:
            metadata["api_slug"] = f"{owner}/{name}"
            
    return metadata
