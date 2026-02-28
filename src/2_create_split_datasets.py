import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from collections import Counter
import random
import sklearn

# Configuration
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
PROCESSED_DIR = os.path.join(DATASET_DIR, "processed")

# Input files
BENIGN_PATH = os.path.join(DATASET_DIR, "train_benign.csv")
MIXED_PATH = os.path.join(DATASET_DIR, "test_mixed.csv")

# Output files
TRAIN_IF_PATH = os.path.join(PROCESSED_DIR, "train_if.csv")      # Benign only for IF
TRAIN_RF_PATH = os.path.join(PROCESSED_DIR, "train_rf.csv")      # Mixed for RF
TEST_SET_PATH = os.path.join(PROCESSED_DIR, "test_set.csv")      # Unseen Test Set (Mixed)

os.makedirs(PROCESSED_DIR, exist_ok=True)


def clean_df(df, name="data"):
    """Remove duplicates and impute missing values. Prints counts before and after."""
    print(f"\n[CLEAN] Starting cleanup for {name}")
    initial_rows = len(df)
    print(f"  Initial rows: {initial_rows}")

    # Remove duplicates
    dup_before = initial_rows
    df = df.drop_duplicates()
    dup_after = len(df)
    print(f"  Duplicates removed: {dup_before - dup_after}")

    # Missing values
    missing_before = df.isnull().sum()
    print(f"  Missing values before imputation: {missing_before.to_dict()}")

    # Impute numeric columns with median, categorical with mode
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    for c in num_cols:
        if c == 'label':
            continue
        median = df[c].median()
        df[c] = df[c].fillna(median)

    for c in cat_cols:
        mode = df[c].mode()
        fill = mode[0] if not mode.empty else 'missing'
        df[c] = df[c].fillna(fill)

    missing_after = df.isnull().sum()
    print(f"  Missing values after imputation: {missing_after.to_dict()}")
    print(f"  Rows after cleanup: {len(df)}")
    return df

def main():
    print("=== 2. Create Split Datasets ===\n")
    # Versions
    print(f"numpy version: {np.__version__}")
    print(f"sklearn version: {sklearn.__version__}")
    # Reproducibility seeds
    np.random.seed(42)
    random.seed(42)
    print("Reproducibility: numpy and python 'random' seeds set to 42. sklearn functions should use random_state=42 where applicable.")

    # 1. Load Raw Data
    print(f"Loading {BENIGN_PATH}...")
    if not os.path.exists(BENIGN_PATH):
        print(f"[ERROR] {BENIGN_PATH} not found. Run extract_features.py first.")
        return
    df_benign_raw = pd.read_csv(BENIGN_PATH)
    # Ensure they are labeled 0
    df_benign_raw['label'] = 0
    df_benign_raw = clean_df(df_benign_raw, name='train_benign.csv')
    
    print(f"Loading {MIXED_PATH}...")
    if not os.path.exists(MIXED_PATH):
        print(f"[ERROR] {MIXED_PATH} not found. Run extract_features.py first.")
        return
    df_mixed_raw = pd.read_csv(MIXED_PATH)
    df_mixed_raw = clean_df(df_mixed_raw, name='test_mixed.csv')
    
    # 2. Combine sources and perform a single stratified train/test split
    df_all = pd.concat([df_benign_raw, df_mixed_raw], ignore_index=True)
    print(f"\nCombined dataset rows: {len(df_all)}")
    # Ensure label exists
    if 'label' not in df_all.columns:
        raise ValueError("'label' column missing from combined dataset")

    # Stratify if possible
    stratify_col = df_all['label'] if df_all['label'].nunique() > 1 else None
    if stratify_col is None:
        print("[WARN] Only one class present; proceeding without stratification")

    print("Performing stratified train/test split: test_size=0.2, random_state=42")
    df_train, df_test = train_test_split(
        df_all,
        test_size=0.2,
        stratify=stratify_col,
        random_state=42
    )

    print(f"Train rows: {len(df_train)}, Test rows: {len(df_test)}")
    print(f"Train distribution: {df_train['label'].value_counts().to_dict()}")
    print(f"Test distribution: {df_test['label'].value_counts().to_dict()}")

    # 3. Construct final datasets without leakage
    # A) Isolation Forest Training Set: only benign samples from the TRAIN split
    df_train_if = df_train[df_train['label'] == 0].copy()

    # B) Random Forest Training Set: full TRAIN split (contains both classes)
    df_train_rf = df_train.copy()

    # C) Final Test Set: the TEST split (unseen during training)
    # Already assigned to df_test
    
    # 5. Save
    print("\nSAVING DATASETS:")
    
    print(f"  1. IF Training Set (Benign only): {len(df_train_if)} samples")
    df_train_if.to_csv(TRAIN_IF_PATH, index=False)
    
    print(f"  2. RF Training Set (Mixed): {len(df_train_rf)} samples")
    print(f"     Distribution: {df_train_rf['label'].value_counts().to_dict()}")
    df_train_rf.to_csv(TRAIN_RF_PATH, index=False)
    
    print(f"  3. Final Test Set (Unseen): {len(df_test)} samples")
    print(f"     Distribution: {df_test['label'].value_counts().to_dict()}")
    df_test.to_csv(TEST_SET_PATH, index=False)
    
    print(f"\nData split complete. Files saved to {PROCESSED_DIR}")

if __name__ == "__main__":
    main()
