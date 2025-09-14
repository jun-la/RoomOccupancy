#!/usr/bin/env python3
"""
Explore the Room Occupancy dataset to understand its structure and features
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def explore_dataset():
    """Explore the room occupancy dataset"""

    # Load the dataset
    print("Loading dataset...")
    df = pd.read_csv('data/Occupancy_Estimation.csv')

    # Basic information about the dataset
    print("\n=== DATASET OVERVIEW ===")
    print(f"Dataset shape: {df.shape}")
    print(f"Number of rows: {df.shape[0]}")
    print(f"Number of columns: {df.shape[1]}")

    print("\n=== COLUMN INFORMATION ===")
    print(df.info())

    print("\n=== FIRST FEW ROWS ===")
    print(df.head())

    print("\n=== COLUMN NAMES ===")
    print(list(df.columns))

    print("\n=== STATISTICAL SUMMARY ===")
    print(df.describe())

    # Check for missing values
    print("\n=== MISSING VALUES ===")
    missing_values = df.isnull().sum()
    print(missing_values[missing_values > 0])
    if missing_values.sum() == 0:
        print("No missing values found!")

    # Check target variable distribution
    if 'Room_Occupancy_Count' in df.columns:
        print("\n=== TARGET VARIABLE ANALYSIS ===")
        target_col = 'Room_Occupancy_Count'
        print(f"Target variable: {target_col}")
        print(f"Min value: {df[target_col].min()}")
        print(f"Max value: {df[target_col].max()}")
        print(f"Mean: {df[target_col].mean():.2f}")
        print(f"Median: {df[target_col].median():.2f}")
        print(f"Standard deviation: {df[target_col].std():.2f}")

        print(f"\nValue counts:")
        print(df[target_col].value_counts().sort_index())
    else:
        print("\n=== SEARCHING FOR TARGET VARIABLE ===")
        # Look for potential target columns
        potential_targets = [col for col in df.columns if 'occupancy' in col.lower() or 'count' in col.lower()]
        print(f"Potential target columns: {potential_targets}")

    # Feature correlation analysis
    print("\n=== CORRELATION ANALYSIS ===")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    print(f"Numeric columns: {list(numeric_cols)}")

    if len(numeric_cols) > 1:
        correlation_matrix = df[numeric_cols].corr()
        print("\nCorrelation matrix:")
        print(correlation_matrix)

    return df

if __name__ == "__main__":
    dataset = explore_dataset()