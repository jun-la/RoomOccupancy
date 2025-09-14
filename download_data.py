#!/usr/bin/env python3
"""
Download Room Occupancy Estimation Dataset from UCI ML Repository
"""

import os
import urllib.request
import zipfile
import tempfile
from pathlib import Path


def download_room_occupancy_data(data_dir="data"):
    """
    Download the Room Occupancy Estimation dataset from UCI ML Repository

    Args:
        data_dir (str): Directory to save the extracted data files
    """
    # Create data directory if it doesn't exist
    data_path = Path(data_dir)
    data_path.mkdir(exist_ok=True)

    # URL for the dataset
    url = "https://archive.ics.uci.edu/static/public/864/room+occupancy+estimation.zip"

    print(f"Downloading Room Occupancy Estimation dataset...")
    print(f"URL: {url}")

    try:
        # Create a temporary file for the zip
        with tempfile.NamedTemporaryFile(suffix='.zip', delete=False) as tmp_file:
            # Download the file
            urllib.request.urlretrieve(url, tmp_file.name)
            print(f"Download completed. File size: {os.path.getsize(tmp_file.name)} bytes")

            # Extract the zip file
            print(f"Extracting to {data_path}...")
            with zipfile.ZipFile(tmp_file.name, 'r') as zip_ref:
                zip_ref.extractall(data_path)

            print("Extraction completed!")

            # Clean up temporary file
            os.unlink(tmp_file.name)

    except urllib.error.URLError as e:
        print(f"Error downloading file: {e}")
        return False
    except zipfile.BadZipFile:
        print("Error: Downloaded file is not a valid zip file")
        return False
    except Exception as e:
        print(f"Unexpected error: {e}")
        return False

    # List the extracted files
    print(f"\nFiles extracted to {data_path}:")
    for file_path in data_path.rglob("*"):
        if file_path.is_file():
            print(f"  - {file_path.relative_to(data_path)}")

    return True


if __name__ == "__main__":
    success = download_room_occupancy_data()
    if success:
        print("\nDataset download and extraction completed successfully!")
    else:
        print("\nFailed to download or extract the dataset.")