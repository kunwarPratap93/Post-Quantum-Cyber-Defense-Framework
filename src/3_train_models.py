import pandas as pd
import joblib
import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import ParameterGrid, StratifiedKFold, cross_val_score
from scipy.stats import ttest_rel
from sklearn.metrics import f1_score
import random
import sklearn

from collections import Counter
try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
except Exception:
    SMOTE = None
    ImbPipeline = None

# Configuration
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "dataset", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Input files
TRAIN_RF_PATH = os.path.join(PROCESSED_DATA_DIR, "train_rf.csv")    # Mixed
TRAIN_IF_PATH = os.path.join(PROCESSED_DATA_DIR, "train_if.csv")    # Pure Benign

# Output artifacts
RF_MODEL_PATH = os.path.join(MODELS_DIR, "rf_model.pkl")
RF_SCALER_PATH = os.path.join(MODELS_DIR, "rf_scaler.pkl")

IF_MODEL_PATH = os.path.join(MODELS_DIR, "isolation_forest.pkl")
IF_SCALER_PATH = os.path.join(MODELS_DIR, "if_scaler.pkl")

os.makedirs(MODELS_DIR, exist_ok=True)

def load_data(path):
    print(f"Loading {path}...")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found.")
    df = pd.read_csv(path)
    # Basic cleaning checks (idempotent if already cleaned)
    print(f"  Initial rows: {len(df)}")
    dup_before = len(df)
    df = df.drop_duplicates()
    print(f"  Duplicates removed: {dup_before - len(df)}")

    missing_before = df.isnull().sum().to_dict()
    print(f"  Missing values before imputation: {missing_before}")

    # Impute numeric with median, categorical with mode (do not touch 'label')
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    for c in num_cols:
        if c == 'label':
            continue
        df[c] = df[c].fillna(df[c].median())
    for c in cat_cols:
        mode = df[c].mode()
        fill = mode[0] if not mode.empty else 'missing'
        df[c] = df[c].fillna(fill)

    missing_after = df.isnull().sum().to_dict()
    print(f"  Missing values after imputation: {missing_after}")
    return df

def preprocess(df, scaler=None, is_training=False, method='standard', has_label=False):
    """
    Prepares X (features) and y (labels).
    Scales features.
    """
    drop_cols = ['src_ip', 'dst_ip', 'src_port', 'dst_port']
    X = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')

    if has_label and 'label' in df.columns:
        y = df['label'].values
    else:
        y = np.zeros(len(df))

    # Identify numeric columns to scale (preserve all feature names)
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    print(f"  All features: {list(X.columns)}")
    print(f"  Numeric features to be scaled: {numeric_cols}")

    if is_training:
        if method == 'robust':
            base_scaler = RobustScaler()
        else:
            base_scaler = StandardScaler()

        # Fit scaler on numeric columns only
        if numeric_cols:
            scaled_values = base_scaler.fit_transform(X[numeric_cols])
            X_scaled_df = X.copy()
            X_scaled_df[numeric_cols] = scaled_values
        else:
            X_scaled_df = X.copy()

        # Pack scaler and metadata so transforms later use same columns
        scaler_obj = {
            'scaler': base_scaler,
            'numeric_cols': numeric_cols,
            'feature_columns': list(X.columns)
        }
        print(f"  Completed scaling on training data.")
        return X_scaled_df.values, y, scaler_obj
    else:
        if scaler is None:
            raise ValueError("Values scaler must be provided.")

        # scaler is expected to be the scaler_obj dict
        base_scaler = scaler.get('scaler') if isinstance(scaler, dict) else scaler
        numeric_cols = scaler.get('numeric_cols') if isinstance(scaler, dict) else numeric_cols

        X_scaled_df = X.copy()
        if numeric_cols:
            X_scaled_df[numeric_cols] = base_scaler.transform(X[numeric_cols])

        return X_scaled_df.values, y, scaler

def train_random_forest(df_train):
    print("\n--- Training Random Forest (Supervised) ---")

    # Preprocess (scaling on numeric features only)
    X_train, y_train, scaler = preprocess(df_train, is_training=True, method='standard', has_label=True)

    print(f"  Training samples: {len(X_train)}")
    # Distribution before any resampling
    try:
        import pandas as _pd
        dist_before = _pd.Series(y_train).value_counts().to_dict()
    except Exception:
        vals, cnts = np.unique(y_train, return_counts=True)
        dist_before = dict(zip(vals.tolist(), cnts.tolist()))
    print(f"  Class distribution (train): {dist_before}")

    # Configure Random Forest to research-paper standards
    rf_params = dict(
        n_estimators=100,
        max_depth=None,
        bootstrap=True,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    # Cross-validation (5-fold Stratified) using ROC-AUC
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    if SMOTE is not None and ImbPipeline is not None and len(np.unique(y_train)) > 1:
        pipeline = ImbPipeline(steps=[('smote', SMOTE(random_state=42)), ('clf', RandomForestClassifier(**rf_params))])
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=-1)
    else:
        # No SMOTE or single class: evaluate RF directly
        clf_cv = RandomForestClassifier(**rf_params)
        scores = cross_val_score(clf_cv, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=-1)

    print(f"  CV ROC-AUC scores: {scores}")
    print(f"  Mean ROC-AUC: {scores.mean():.4f}, Std: {scores.std():.4f}")

    # --- Isolation Forest cross-validation for comparison ---
    # We perform cross-validation for IF by training IF on normal samples in each training fold
    # and evaluating ROC-AUC on the validation fold. This mirrors a research-style evaluation
    # where the anomaly detector is only exposed to normal data during training for each fold.
    if_scores = []
    for train_idx, val_idx in cv.split(X_train, y_train):
        # Train IF on normal samples only from train_idx
        X_tr_fold = X_train[train_idx]
        y_tr_fold = y_train[train_idx]
        X_val_fold = X_train[val_idx]
        y_val_fold = y_train[val_idx]

        # Select only normal samples for IF training
        normals_mask = (y_tr_fold == 0)
        if normals_mask.sum() == 0:
            # No normal samples in this fold; skip
            continue

        X_if_train = X_tr_fold[normals_mask]

        # Estimate contamination from training fold's anomaly ratio (avoid leakage from validation)
        anom_ratio_fold = np.mean(y_tr_fold)
        contamination_fold = float(anom_ratio_fold) if anom_ratio_fold > 0 else 0.01
        contamination_fold = min(max(contamination_fold, 0.0001), 0.5)

        if_clf = IsolationForest(n_estimators=100, contamination=contamination_fold, random_state=42, n_jobs=-1)
        if_clf.fit(X_if_train)

        # Compute anomaly scores on validation fold (higher = anomaly after negation)
        scores_val = -if_clf.decision_function(X_val_fold)
        try:
            auc_val = roc_auc_score(y_val_fold, scores_val)
        except Exception:
            auc_val = 0.5
        if_scores.append(auc_val)

    if_scores = np.array(if_scores)
    if len(if_scores) > 0:
        print(f"  IF CV ROC-AUC scores: {if_scores}")
        print(f"  IF Mean ROC-AUC: {if_scores.mean():.4f}, Std: {if_scores.std():.4f}")
    else:
        print("  [WARN] IF cross-validation produced no valid folds.")

    # Paired statistical test (paired t-test) between RF and IF CV scores
    # Use only the number of folds common to both score arrays
    min_len = min(len(scores), len(if_scores))
    if min_len > 1:
        rf_scores_cut = np.array(scores[:min_len])
        if_scores_cut = np.array(if_scores[:min_len])
        t_stat, p_val = ttest_rel(rf_scores_cut, if_scores_cut)
        print(f"\nPaired t-test between RF and IF CV ROC-AUC scores: p-value = {p_val:.6f}")
        if p_val < 0.05:
            print("  Interpretation: Significant difference (p < 0.05)")
        else:
            print("  Interpretation: No significant difference (p >= 0.05)")
    else:
        print("  [WARN] Not enough paired CV folds to perform paired t-test.")

    # Train final model on full training data (apply SMOTE to full train if available)
    final_clf = RandomForestClassifier(**rf_params)
    if SMOTE is not None and len(np.unique(y_train)) > 1:
        sm = SMOTE(random_state=42)
        X_res, y_res = sm.fit_resample(X_train, y_train)
        try:
            dist_after = _pd.Series(y_res).value_counts().to_dict()
        except Exception:
            vals, cnts = np.unique(y_res, return_counts=True)
            dist_after = dict(zip(vals.tolist(), cnts.tolist()))
        print(f"  Class distribution after SMOTE (for final training): {dist_after}")
        final_clf.fit(X_res, y_res)
    else:
        final_clf.fit(X_train, y_train)

    # Save final model and scaler metadata
    joblib.dump(final_clf, RF_MODEL_PATH)
    joblib.dump(scaler, RF_SCALER_PATH)
    print(f"  RF Model saved to {RF_MODEL_PATH}")

def train_isolation_forest(df_benign_train, df_mixed_val):
    print("\n--- Training Isolation Forest (Research-standard) ---")

    # Ensure we only train on normal samples (label==0)
    if 'label' in df_benign_train.columns:
        df_train_norm = df_benign_train[df_benign_train['label'] == 0].copy()
    else:
        df_train_norm = df_benign_train.copy()

    # 1. Preprocess Training Data (Benign Only) using RobustScaler
    X_train, _, scaler = preprocess(df_train_norm, is_training=True, method='robust', has_label=False)

    # 2. Use mixed validation data to estimate contamination (anomaly ratio)
    if df_mixed_val is not None and 'label' in df_mixed_val.columns:
        anom_ratio = df_mixed_val['label'].mean()
    else:
        anom_ratio = 0.01  # fallback small contamination

    # Ensure contamination is within (0,0.5]
    contamination = float(anom_ratio) if anom_ratio > 0 else 0.01
    contamination = min(max(contamination, 0.0001), 0.5)

    print(f"  Training (Benign-only) samples: {len(X_train)}")
    print(f"  Estimated contamination (from mixed validation): {contamination:.6f}")

    # 3. Train Isolation Forest with research-standard hyperparams
    clf = IsolationForest(n_estimators=100, contamination=contamination, random_state=42, n_jobs=-1)
    clf.fit(X_train)

    # Save model and scaler
    joblib.dump(clf, IF_MODEL_PATH)
    joblib.dump(scaler, IF_SCALER_PATH)
    print(f"  IF Model saved to {IF_MODEL_PATH}")

def main():
    print("=== 3. Model Training Pipeline ===")
    # Versions
    print(f"numpy version: {np.__version__}")
    print(f"sklearn version: {sklearn.__version__}")
    # Reproducibility seeds
    np.random.seed(42)
    random.seed(42)
    print("Reproducibility: numpy and python 'random' seeds set to 42. All sklearn models will use random_state=42.")
    
    # Load Datasets
    # 1. RF Training Data (Mixed)
    df_rf_train = load_data(TRAIN_RF_PATH)
    
    # 2. IF Training Data (Benign)
    df_if_train = load_data(TRAIN_IF_PATH)
    
    # Train RF
    train_random_forest(df_rf_train)
    
    # Train IF (Uses RF Train set as Validation for tuning)
    train_isolation_forest(df_if_train, df_rf_train)
    
    print("\n=== Training Complete ===")
    # -------------------------------
    # Model persistence verification
    # Reload saved models and verify a sample prediction to ensure reproducibility
    # -------------------------------
    try:
        print('\nVerifying saved model artifacts...')
        # Reload RF model and scaler
        rf_loaded = joblib.load(RF_MODEL_PATH)
        rf_scaler_loaded = joblib.load(RF_SCALER_PATH)

        # Take a small sample from the RF training CSV to test predictions
        sample_rf = df_rf_train.head(5).copy()
        X_samp, y_samp, _ = preprocess(sample_rf, scaler=rf_scaler_loaded, is_training=False, has_label=True)
        rf_preds = rf_loaded.predict(X_samp)
        print(f'  RF sample predictions: {rf_preds}')

        # Reload IF model and scaler
        if_loaded = joblib.load(IF_MODEL_PATH)
        if_scaler_loaded = joblib.load(IF_SCALER_PATH)

        # Use a few samples (may be benign) to verify IF predict mapping
        sample_if = df_if_train.head(5).copy()
        X_if_samp, y_if_samp, _ = preprocess(sample_if, scaler=if_scaler_loaded, is_training=False, has_label=True)
        if_pred_raw = if_loaded.predict(X_if_samp)
        if_pred_mapped = np.where(if_pred_raw == -1, 1, 0)
        print(f'  IF sample raw predictions: {if_pred_raw}')
        print(f'  IF sample mapped predictions (1=anomaly): {if_pred_mapped}')

        print('Model persistence verification complete.')
    except Exception as e:
        print(f'Warning: verification failed: {e}')
        import matplotlib.pyplot as plt
        import pandas as pd
        import os
    
        # Feature importance analysis
        try:
            feature_names = scaler.get('feature_columns') if isinstance(scaler, dict) else None
            if feature_names is None:
                # fallback: generate generic feature names
                feature_names = [f'feat_{i}' for i in range(final_clf.n_features_)]

            importances = final_clf.feature_importances_
            df_imp = pd.DataFrame({'feature': feature_names, 'importance': importances})
            df_imp = df_imp.sort_values('importance', ascending=False).reset_index(drop=True)

            print('\n--- Random Forest Feature Importances (ranked) ---')
            print(df_imp.to_string(index=False))

            # Plot top 15 features
            top_n = 15
            top_df = df_imp.head(top_n).iloc[::-1]
            OUTPUTS_DIR = os.path.join(BASE_DIR, 'outputs')
            os.makedirs(OUTPUTS_DIR, exist_ok=True)
            plt.figure(figsize=(8, 0.4 * len(top_df)))
            plt.barh(top_df['feature'], top_df['importance'], color='tab:blue')
            plt.xlabel('Importance')
            plt.title(f'Top {min(top_n, len(df_imp))} Random Forest Feature Importances')
            plt.tight_layout()
            figpath = os.path.join(OUTPUTS_DIR, 'rf_feature_importances.png')
            plt.savefig(figpath)
            plt.close()
            print(f"  Feature importance plot saved to {figpath}")
        except Exception as e:
            print(f"  [WARN] Could not compute feature importances: {e}")

if __name__ == "__main__":
    main()
