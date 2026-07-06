import os
import re
import zipfile
from typing import List
from utils.logger import logger
from utils.url_parser import parse_url

def download_and_extract(url: str, output_dir: str = "data/", progress_callback=None) -> List[str]:
    """
    Downloads and extracts a dataset from a Kaggle URL using robust parsing.
    Returns a list of extracted CSV file paths.
    """
    if progress_callback: progress_callback("Initializing Kaggle API...", 5)
    import kaggle
    
    metadata = parse_url(url)
    k_type = metadata.get("type")
    k_name = metadata.get("api_slug")
    
    if not k_type or not k_name:
        raise ValueError("Invalid Kaggle URL. Must be a competition or dataset URL.")
    
    os.makedirs(output_dir, exist_ok=True)
    
    logger.info(f"Downloading {k_type}: {k_name} into {output_dir}")
    if progress_callback: progress_callback(f"Downloading {k_type}...", 20)
    
    if k_type == 'competition':
        kaggle.api.competition_download_files(k_name, path=output_dir, quiet=False)
        zip_path = os.path.join(output_dir, f"{k_name}.zip")
    else:
        kaggle.api.dataset_download_files(k_name, path=output_dir, quiet=False, unzip=False)
        dataset_slug = k_name.split('/')[-1]
        zip_path = os.path.join(output_dir, f"{dataset_slug}.zip")
        
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"Failed to download zip file to {zip_path}")
        
    # Extract
    if progress_callback: progress_callback("Extracting files...", 70)
    extracted_csvs = []
    extract_folder = os.path.join(output_dir, k_name.replace('/', '_'))
    
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_folder)
        for name in zip_ref.namelist():
            if name.endswith('.csv'):
                extracted_csvs.append(os.path.join(extract_folder, name))
                
    if progress_callback: progress_callback("Finalizing...", 100)
    logger.info(f"Successfully extracted {len(extracted_csvs)} CSVs.")
    return extracted_csvs
