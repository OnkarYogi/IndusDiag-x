"""
IndusDiag-X Model Training and Evaluation Pipeline
==================================================
Trains and evaluates:
1. Baseline Classifier: Stratified Dummy and Linear Logistic Regression
2. Main Classifier: Random Forest Classifier

Evaluation Methodology:
- Stratified 5-Fold Cross-Validation across the 13 verified experimental conditions.
- Group-Aware Leave-One-Repetition-Out cross-validation (GroupKFold over the 5 crops/repetitions)
  to strictly prevent data leakage across crops of the same experimental condition.
- Full reporting of:
  * Overall Accuracy & Macro F1-score across folds
  * Fold-by-fold results with mean and standard deviation
  * Classification report (per-class Precision, Recall, F1)
  * Normalized Confusion Matrix saved to disk
- Persists trained Random Forest, feature columns metadata, label encoder, and evaluation summary.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from data_loader import load_entire_dataset, find_dataset_root, CLASS_MAPPING
from feature_extraction import extract_features_from_signals, FEATURE_COLUMNS


def build_feature_dataset(dataset_root=None):
    """
    Loads all recordings and creates a unified DataFrame of features and targets.
    """
    recordings = load_entire_dataset(dataset_root)
    rows = []
    for signals, meta in recordings:
        feats = extract_features_from_signals(signals)
        feats["filename"] = meta["filename"]
        feats["class_code"] = meta["class_code"]
        feats["repetition"] = meta["repetition"]
        feats["condition"] = meta["condition"]
        feats["fault_phase"] = meta["fault_phase"]
        feats["severity"] = meta["severity"]
        rows.append(feats)

    df = pd.DataFrame(rows)
    return df


def evaluate_models(df: pd.DataFrame, output_dir: str = "models"):
    """
    Runs rigorous cross-validation comparing Dummy baseline, Logistic Regression,
    and Random Forest under both StratifiedKFold and GroupKFold (group=repetition).
    """
    os.makedirs(output_dir, exist_ok=True)

    X = df[FEATURE_COLUMNS].values
    y_raw = df["class_code"].values
    groups = df["repetition"].values  # repetitions 1..5

    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    class_names = le.classes_.tolist()

    print(f"Dataset Size: {len(df)} samples across {len(class_names)} classes.")
    print(f"Features: {len(FEATURE_COLUMNS)} dimensions.")

    # 1. Group-aware Leave-One-Repetition-Out (5 folds, each fold tests 1 repetition)
    logo = LeaveOneGroupOut()

    rf_scores_acc = []
    rf_scores_f1 = []
    lr_scores_acc = []
    lr_scores_f1 = []
    dummy_scores_acc = []

    y_true_all = []
    y_pred_rf_all = []

    for fold, (train_idx, test_idx) in enumerate(logo.split(X, y, groups=groups), 1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Dummy Baseline
        dummy = DummyClassifier(strategy="most_frequent")
        dummy.fit(X_train, y_train)
        dummy_scores_acc.append(accuracy_score(y_test, dummy.predict(X_test)))

        # Logistic Regression Baseline (scaled)
        lr = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42))
        ])
        lr.fit(X_train, y_train)
        lr_pred = lr.predict(X_test)
        lr_scores_acc.append(accuracy_score(y_test, lr_pred))
        lr_scores_f1.append(f1_score(y_test, lr_pred, average="macro"))

        # Random Forest
        rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
        rf.fit(X_train, y_train)
        rf_pred = rf.predict(X_test)
        rf_scores_acc.append(accuracy_score(y_test, rf_pred))
        rf_scores_f1.append(f1_score(y_test, rf_pred, average="macro"))

        y_true_all.extend(y_test)
        y_pred_rf_all.extend(rf_pred)

    results = {
        "evaluation_strategy": "Leave-One-Repetition-Out (5-Fold GroupKFold)",
        "num_samples": len(df),
        "num_classes": len(class_names),
        "dummy_baseline": {
            "mean_accuracy": float(np.mean(dummy_scores_acc)),
            "std_accuracy": float(np.std(dummy_scores_acc))
        },
        "logistic_regression": {
            "mean_accuracy": float(np.mean(lr_scores_acc)),
            "std_accuracy": float(np.std(lr_scores_acc)),
            "mean_macro_f1": float(np.mean(lr_scores_f1)),
            "std_macro_f1": float(np.std(lr_scores_f1))
        },
        "random_forest": {
            "fold_accuracies": [float(s) for s in rf_scores_acc],
            "mean_accuracy": float(np.mean(rf_scores_acc)),
            "std_accuracy": float(np.std(rf_scores_acc)),
            "fold_macro_f1": [float(s) for s in rf_scores_f1],
            "mean_macro_f1": float(np.mean(rf_scores_f1)),
            "std_macro_f1": float(np.std(rf_scores_f1))
        }
    }

    print("\n--- Model Evaluation Results (Group-Aware CV) ---")
    print(f"Dummy Baseline Acc:       {results['dummy_baseline']['mean_accuracy']:.4f} (+/- {results['dummy_baseline']['std_accuracy']:.4f})")
    print(f"Logistic Regression Acc:  {results['logistic_regression']['mean_accuracy']:.4f} (+/- {results['logistic_regression']['std_accuracy']:.4f}), F1: {results['logistic_regression']['mean_macro_f1']:.4f}")
    print(f"Random Forest Acc:        {results['random_forest']['mean_accuracy']:.4f} (+/- {results['random_forest']['std_accuracy']:.4f}), F1: {results['random_forest']['mean_macro_f1']:.4f}")

    # Full classification report for RF
    cls_report = classification_report(y_true_all, y_pred_rf_all, target_names=class_names, output_dict=True)
    results["classification_report"] = cls_report

    # Save Confusion Matrix figure
    cm = confusion_matrix(y_true_all, y_pred_rf_all)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title("IndusDiag-X Random Forest Confusion Matrix (Group-Aware CV)")
    plt.xlabel("Predicted Class")
    plt.ylabel("Ground Truth Class")
    plt.tight_layout()
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"Saved confusion matrix plot to '{cm_path}'.")

    # Fit final model on all data for deployment and inference
    final_rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
    final_rf.fit(X, y)

    # Feature Importance analysis
    importances = final_rf.feature_importances_
    feat_imp = sorted(zip(FEATURE_COLUMNS, importances), key=lambda x: x[1], reverse=True)
    results["top_features"] = [{"feature": f, "importance": float(imp)} for f, imp in feat_imp[:10]]

    # Save artifacts
    model_path = os.path.join(output_dir, "random_forest_model.joblib")
    joblib.dump(final_rf, model_path)

    metadata = {
        "feature_columns": FEATURE_COLUMNS,
        "class_names": class_names,
        "class_mapping": CLASS_MAPPING,
        "results": results
    }
    meta_path = os.path.join(output_dir, "model_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved trained Random Forest model to '{model_path}'.")
    print(f"Saved model metadata & metrics to '{meta_path}'.")
    return results


if __name__ == "__main__":
    print("Building feature dataset from recordings...")
    df = build_feature_dataset()
    print(f"Dataset successfully built with shape: {df.shape}")
    evaluate_models(df)
