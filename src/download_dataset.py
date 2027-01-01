"""
Forest Fire Risk Prediction and Visualization Using Data Mining Techniques
Module: Dataset Downloader (src/download_dataset.py)
Author: Nandhupriya N (USN: 1RF25MC062)
Subject: Data Mining and Visualization (DMV) - Case Study 22

Downloads authentic Portugal Wildfire Research datasets derived from Mesogeos:
- Burned Data (climatic and meteorological observations)
- Non-Burned / Unburned Data (climatic and meteorological observations)
"""

import os
import sys
import time
import requests
import pandas as pd

BURNED_DATA_URL = (
    "https://raw.githubusercontent.com/Aser-Abdelfatah/Portugal-Wildfire-Research/main/"
    "Portugal_Dataset_Extraction/Datasets/Burned_Data/climatic_and_meteorological_data.csv"
)

UNBURNED_DATA_URL = (
    "https://raw.githubusercontent.com/Aser-Abdelfatah/Portugal-Wildfire-Research/main/"
    "Portugal_Dataset_Extraction/Datasets/Non_Burned_Data/climatic_and_meteorological_data.csv"
)

RAW_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets", "raw")
BURNED_PATH = os.path.join(RAW_DIR, "burned_data.csv")
UNBURNED_PATH = os.path.join(RAW_DIR, "unburned_data.csv")


def download_file(url: str, dest_path: str, chunk_size: int = 1024 * 1024) -> bool:
    """Download a file with streaming and progress feedback."""
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    print(f"Downloading from:\n  {url}")
    print(f"Destination:\n  {dest_path}")

    start_time = time.time()
    response = requests.get(url, stream=True, timeout=120)
    if response.status_code != 200:
        print(f"Error: HTTP {response.status_code} while fetching {url}")
        return False

    total_bytes = 0
    with open(dest_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=chunk_size):
            if chunk:
                f.write(chunk)
                total_bytes += len(chunk)
                print(f"\r  Downloaded: {total_bytes / (1024*1024):.2f} MB", end="", flush=True)

    elapsed = time.time() - start_time
    print(f"\nCompleted in {elapsed:.1f}s ({total_bytes / (1024*1024):.2f} MB).")
    return True


def validate_file(path: str, label: str) -> bool:
    """Validate downloaded CSV file."""
    if not os.path.exists(path):
        print(f"Validation failed: File does not exist at {path}")
        return False
    size_mb = os.path.getsize(path) / (1024 * 1024)
    if size_mb < 0.5:
        print(f"Validation failed: File size too small ({size_mb:.2f} MB)")
        return False

    # Read preview
    try:
        df_preview = pd.read_csv(path, nrows=5)
        print(f"[OK] {label} validated successfully:")
        print(f"     File size: {size_mb:.2f} MB")
        print(f"     Columns count: {len(df_preview.columns)}")
        print(f"     Sample columns: {list(df_preview.columns[:8])}")
        return True
    except Exception as e:
        print(f"Error reading {path}: {e}")
        return False


def main():
    print("=" * 70)
    print("Portugal Wildfire Research Dataset Acquisition")
    print("=" * 70)
    os.makedirs(RAW_DIR, exist_ok=True)

    # Download Burned Data
    if not os.path.exists(BURNED_PATH) or os.path.getsize(BURNED_PATH) < 1024 * 1024:
        print("\n--- Downloading Burned Observations ---")
        success = download_file(BURNED_DATA_URL, BURNED_PATH)
        if not success:
            sys.exit(1)
    else:
        print(f"\nBurned dataset already exists at {BURNED_PATH}")

    # Download Unburned Data
    if not os.path.exists(UNBURNED_PATH) or os.path.getsize(UNBURNED_PATH) < 1024 * 1024:
        print("\n--- Downloading Unburned Observations ---")
        success = download_file(UNBURNED_DATA_URL, UNBURNED_PATH)
        if not success:
            sys.exit(1)
    else:
        print(f"\nUnburned dataset already exists at {UNBURNED_PATH}")

    # Validate
    print("\n--- Validating Datasets ---")
    val_b = validate_file(BURNED_PATH, "Burned Data")
    val_u = validate_file(UNBURNED_PATH, "Unburned Data")

    if val_b and val_u:
        print("\nAll raw datasets are successfully acquired and verified!")
    else:
        print("\nDataset validation encountered issues.")
        sys.exit(1)


if __name__ == "__main__":
    main()
