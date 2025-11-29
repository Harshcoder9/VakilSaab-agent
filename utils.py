# utils.py
import os

def ensure_dir(folder: str):
    """Create folder if it does not exist."""
    if not os.path.exists(folder):
        os.makedirs(folder)
