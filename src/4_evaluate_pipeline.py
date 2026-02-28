import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
import random
import sklearn
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve, precision_recall_curve, auc
)

# Configuration
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATASET_DIR = os.path.join(BASE_DIR, "dataset", "processed")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

# Files
TEST_SET_PATH = os.path.join(DATASET_DIR, "test_set.csv")
CALIBRATION_SET_PATH = os.path.join(DATASET_DIR, "train_rf.csv") # Use mixed training set for IF calibration

RF_MODEL_PATH = os.path.join(MODELS_DIR, "random_forest.pkl")
RF_SCALER_PATH = os.path.join(MODELS_DIR, "rf_scaler.pkl")

IF_MODEL_PATH = os.path.join(MODELS_DIR, "isolation_forest.pkl")
IF_SCALER_PATH = os.path.join(MODELS_DIR, "if_scaler.pkl")

os.makedirs(OUTPUTS_DIR, exist_ok=True)

def load_data(path):
    print(f"Loading {path}...")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run previous steps first.")
    df = pd.read_csv(path)
    # Basic cleanup checks (idempotent)
    print(f"  Initial rows: {len(df)}")
    dup_before = len(df)
    df = df.drop_duplicates()
    print(f"  Duplicates removed: {dup_before - len(df)}")

    missing_before = df.isnull().sum().to_dict()
    print(f"  Missing values before imputation: {missing_before}")

    # Impute numeric with median, categorical with mode, but do not touch 'label'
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

def preprocess(df, scaler, drop_cols=['src_ip', 'dst_ip', 'src_port', 'dst_port', 'label']):
    # Drop identifier columns
    X = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')
    if 'label' in df.columns:
        y = df['label'].values
    else:
        y = np.zeros(len(df))

    # scaler is expected to be a dict with keys: 'scaler', 'numeric_cols', 'feature_columns'
    if isinstance(scaler, dict):
        base_scaler = scaler.get('scaler')
        numeric_cols = scaler.get('numeric_cols', [])
    else:
        base_scaler = scaler
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()

    X_scaled_df = X.copy()
    if numeric_cols:
        X_scaled_df[numeric_cols] = base_scaler.transform(X[numeric_cols])

    return X_scaled_df.values, y

def calibrate_if_threshold(model, X_val, y_val):
    """
    Find best threshold for Isolation Forest using F1 Score on a labeled validation set.
    """
    print("Calibrating Isolation Forest Threshold...")
    if y_val.sum() == 0:
        print("[WARN] No anomalies in validation set. Skipping calibration, using default 0.")
        return 0.0

    scores = model.decision_function(X_val)
    min_score, max_score = scores.min(), scores.max()
    thresholds = np.linspace(min_score, max_score, 100)
    
    best_f1 = -1
    best_thresh = 0.0
    
    for thresh in thresholds:
        # Predict 1 (Anomaly) if score < thresh
        y_pred = (scores < thresh).astype(int)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh
            
    print(f"  Best F1: {best_f1:.4f} at Threshold: {best_thresh:.4f}")
    return best_thresh

def evaluate_model(name, y_true, y_pred, y_scores, color):
    # Metrics
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    roc_auc = 0.5
    pr_auc = 0.0
    
    if y_scores is not None:
        try:
            roc_auc = roc_auc_score(y_true, y_scores)
            precision, recall, _ = precision_recall_curve(y_true, y_scores)
            pr_auc = auc(recall, precision)
        except:
             pass

    print(f"\n--- {name} Results ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC AUC:   {roc_auc:.4f}")
    print(f"PR AUC:    {pr_auc:.4f}")
    
    # Confusion Matrix Plot
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title(f'{name} Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(os.path.join(OUTPUTS_DIR, f"{name.replace(' ', '_')}_confusion.png"))
    plt.close()
    
    return {
        'name': name,
        'y_true': y_true,
        'y_pred': y_pred,
        'y_scores': y_scores,
        'color': color,
        'metrics': [acc, prec, rec, f1, roc_auc, pr_auc]
    }


def unified_evaluation(results):
    """Generate confusion matrices for each model separately and plot ROC curves together.
    Results: list of dicts returned by `evaluate_model`.
    """
    # 1) Confusion matrices (separate plots)
    for res in results:
        cm = confusion_matrix(res['y_true'], res['y_pred'])
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
        plt.title(f"{res['name']} Confusion Matrix")
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        fname = os.path.join(OUTPUTS_DIR, f"{res['name'].replace(' ', '_')}_confusion.png")
        plt.savefig(fname)
        plt.close()

    # 2) ROC Curve Comparison (both models on same graph)
    plt.figure(figsize=(8, 6))
    for res in results:
        if res['y_scores'] is not None:
            try:
                fpr, tpr, _ = roc_curve(res['y_true'], res['y_scores'])
                auc_val = roc_auc_score(res['y_true'], res['y_scores'])
                plt.plot(fpr, tpr, color=res['color'], label=f"{res['name']} (AUC = {auc_val:.2f})")
            except Exception:
                continue

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve Comparison for TLS Encrypted Traffic Anomaly Detection')
    plt.legend(loc='lower right')
    plt.savefig(os.path.join(OUTPUTS_DIR, "comparison_roc_curve.png"))
    plt.close()

def plot_curves(results):
    # ROC Curve
    plt.figure(figsize=(8, 6))
    for res in results:
        if res['y_scores'] is not None:
            fpr, tpr, _ = roc_curve(res['y_true'], res['y_scores'])
            roc_auc = res['metrics'][4]
            plt.plot(fpr, tpr, color=res['color'], label=f"{res['name']} (AUC = {roc_auc:.2f})")
            
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve Comparison')
    plt.legend(loc='lower right')
    plt.savefig(os.path.join(OUTPUTS_DIR, "comparison_roc_curve.png"))
    plt.close()
    
    # PR Curve
    plt.figure(figsize=(8, 6))
    for res in results:
        if res['y_scores'] is not None:
            precision, recall, _ = precision_recall_curve(res['y_true'], res['y_scores'])
            pr_auc = res['metrics'][5]
            plt.plot(recall, precision, color=res['color'], label=f"{res['name']} (AUC = {pr_auc:.2f})")
            
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve Comparison')
    plt.legend(loc='lower left')
    plt.savefig(os.path.join(OUTPUTS_DIR, "comparison_pr_curve.png"))
    plt.close()

def main():
    print("=== 4. Evaluate Pipeline ===")
    # Versions
    print(f"numpy version: {np.__version__}")
    print(f"sklearn version: {sklearn.__version__}")
    # Reproducibility seeds
    np.random.seed(42)
    random.seed(42)
    print("Reproducibility: numpy and python 'random' seeds set to 42. sklearn models used during evaluation were trained with random_state=42.")
    
    # 1. Load Models
    print("Loading models...")
    rf_model = joblib.load(RF_MODEL_PATH)
    rf_scaler = joblib.load(RF_SCALER_PATH)
    
    if_model = joblib.load(IF_MODEL_PATH)
    if_scaler = joblib.load(IF_SCALER_PATH)
    
    # 2. Load Unseen Test Data
    print("Loading test dataset...")
    df_test = load_data(TEST_SET_PATH)
    print(f"Test samples: {len(df_test)}")
    print(f"Anomaly count: {df_test['label'].sum()}")
    
    # Preprocess
    X_test_rf, y_test = preprocess(df_test, rf_scaler) # Standard Scaler
    X_test_if, _ = preprocess(df_test, if_scaler)      # Robust Scaler (Same X, just different scale)
    
    # 3. RF Evaluation
    rf_pred = rf_model.predict(X_test_rf)
    rf_probs = rf_model.predict_proba(X_test_rf)[:, 1]
    
    rf_res = evaluate_model("Random Forest", y_test, rf_pred, rf_probs, 'green')
    
    # 4. IF Evaluation (predict mapping and use decision scores for ROC-AUC)
    # Predict using model.predict -> returns -1 (anomaly) or 1 (normal)
    if_pred_raw = if_model.predict(X_test_if)
    # Map to 1=anomaly, 0=normal
    if_pred = np.where(if_pred_raw == -1, 1, 0)

    # Decision function: higher values indicate more 'normal' -> negate to have higher=anomaly
    if_scores_raw = if_model.decision_function(X_test_if)
    if_scores_anomaly = -if_scores_raw

    if_res = evaluate_model("Isolation Forest", y_test, if_pred, if_scores_anomaly, 'blue')
    
    # 5. Unified Evaluation: confusion matrices + ROC comparison
    unified_evaluation([rf_res, if_res])
    
    # 6. Print Final Report
    print("\n" + "="*40)
    print("FINAL PERFORMANCE REPORT")
    print("="*40)
    print(f"{'Metric':<20} {'Random Forest':<18} {'Isolation Forest':<18}")
    print("-" * 56)

    metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC", "PR AUC"]
    
    # Extract metrics from results dictionaries
    rf_m = rf_res['metrics']
    if_m = if_res['metrics']
    
    for i, metric in enumerate(metrics):
        print(f"{metric:<20} {rf_m[i]:<18.4f} {if_m[i]:<18.4f}")
    
    print("="*40)
    
    print("\n=== Evalution Complete ===")
    print(f"Results saved to {OUTPUTS_DIR}")

if __name__ == "__main__":
    main()
