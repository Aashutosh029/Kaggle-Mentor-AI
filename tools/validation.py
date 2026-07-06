import pandas as pd
from typing import Tuple, Optional
import io
import zipfile
import logging

logger = logging.getLogger(__name__)

def load_csv_with_fallback(file) -> pd.DataFrame:
    encodings = ['utf-8', 'utf-8-sig', 'latin-1', 'ISO-8859-1', 'cp1252', 'utf-16']
    for enc in encodings:
        try:
            file.seek(0)
            df = pd.read_csv(file, encoding=enc)
            logger.info(f"Successfully loaded CSV with encoding: {enc}")
            return df
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError:
            raise
        except pd.errors.ParserError:
            continue
        except Exception:
            continue
    raise ValueError("UNSUPPORTED_ENCODING")

MAX_FILE_SIZE_MB = 500
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

def check_if_image_dataset(uploaded_file) -> bool:
    name = uploaded_file.name.lower()
    image_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.webp')
    
    if name.endswith(image_exts):
        return True
        
    if name.endswith('.zip'):
        try:
            with zipfile.ZipFile(uploaded_file, 'r') as z:
                infolist = z.infolist()
                total_files = len([info for info in infolist if not info.is_dir()])
                if total_files == 0:
                    return False
                    
                img_count = sum(1 for info in infolist if not info.is_dir() and info.filename.lower().endswith(image_exts))
                
                # If more than 50% of the files are images, consider it an image dataset
                if img_count / total_files > 0.5:
                    return True
        except zipfile.BadZipFile:
            pass
        finally:
            uploaded_file.seek(0)
            
    return False

def check_if_tabular_dataset(uploaded_file) -> bool:
    name = uploaded_file.name.lower()
    return name.endswith(('.csv', '.xlsx', '.xls', '.parquet', '.json'))

def validate_uploaded_file(uploaded_file) -> Tuple[bool, Optional[str], Optional[pd.DataFrame], str]:
    """
    Validates an uploaded file for security and structural integrity, 
    and checks dataset type (tabular vs image vs unsupported).
    Returns (is_valid, error_msg, dataframe, dataset_type)
    """
    if uploaded_file is None:
        return False, "No file uploaded.", None, "unsupported"

    # Detect empty file by size
    try:
        uploaded_file.seek(0, io.SEEK_END)
        size = uploaded_file.tell()
        uploaded_file.seek(0)
    except Exception:
        size = getattr(uploaded_file, 'size', 0)

    if size == 0:
        return False, "The uploaded file is empty (0 bytes). Please upload a valid dataset.", None, "unsupported"

    if uploaded_file.size > MAX_FILE_SIZE_BYTES:
        return False, f"File size exceeds the maximum limit of {MAX_FILE_SIZE_MB} MB.", None, "unsupported"

    if check_if_image_dataset(uploaded_file):
        msg = "🖼️ Image Dataset Detected\n\nKaggle Mentor AI currently supports structured/tabular datasets only.\n\nImage datasets (JPG, JPEG, PNG, BMP, GIF, TIFF, WEBP, and image ZIP archives) are not supported in the current version.\n\nImage dataset analysis will be available in a future release."
        return False, msg, None, "image"

    if not check_if_tabular_dataset(uploaded_file):
        return False, "Unsupported dataset format. Please upload a structured tabular dataset (CSV, XLSX, XLS, Parquet, or JSON).", None, "unsupported"

    name = uploaded_file.name.lower()
    try:
        uploaded_file.seek(0)
        if name.endswith('.csv'):
            try:
                df = load_csv_with_fallback(uploaded_file)
            except ValueError as e:
                if str(e) == "UNSUPPORTED_ENCODING":
                    msg = "❌ Unable to read this CSV file.\n\nPossible reasons:\n• Unsupported file encoding\n• Corrupted CSV\n• Invalid CSV format\n\nPlease upload a valid CSV file."
                    return False, msg, None, "tabular"
                raise
        elif name.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(uploaded_file)
        elif name.endswith('.parquet'):
            df = pd.read_parquet(uploaded_file)
        elif name.endswith('.json'):
            df = pd.read_json(uploaded_file)
        else:
            return False, "Unsupported dataset format.", None, "unsupported"
            
    except pd.errors.EmptyDataError:
        return False, "The uploaded dataset has no columns or data (EmptyDataError).", None, "tabular"
    except pd.errors.ParserError:
        return False, "The uploaded dataset appears to be corrupted or improperly formatted (ParserError). Please check its structure.", None, "tabular"
    except Exception as e:
        return False, f"Failed to parse the file: it may be corrupted or malformed. (Details: {str(e)})", None, "tabular"
        
    if df is None or df.empty:
        return False, "The parsed dataset has no rows. Please upload a dataset containing records.", None, "tabular"
        
    if len(df.columns) == 0:
        return False, "The parsed dataset has no columns.", None, "tabular"
        
    return True, None, df, "tabular"

def validate_local_file(filepath: str) -> Tuple[bool, Optional[str], Optional[pd.DataFrame], str]:
    import os
    if not os.path.exists(filepath):
        return False, f"File does not exist: {filepath}", None, "unsupported"
        
    class FileWrapper:
        def __init__(self, path):
            self.name = path
            self.size = os.path.getsize(path)
            self.file = open(path, 'rb')
        def read(self, *args, **kwargs):
            return self.file.read(*args, **kwargs)
        def seek(self, *args, **kwargs):
            return self.file.seek(*args, **kwargs)
        def tell(self):
            return self.file.tell()
        def close(self):
            self.file.close()
            
    wrapper = FileWrapper(filepath)
    try:
        res = validate_uploaded_file(wrapper)
    finally:
        wrapper.close()
    return res

