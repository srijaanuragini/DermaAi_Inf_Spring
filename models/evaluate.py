"""
DermAI Model Evaluation Module
Evaluates trained CNN classifiers on the held-out PAD-UFES-20 test split (344 samples).
Computes:
  - Overall Accuracy & Balanced Accuracy
  - Macro and Weighted Precision, Recall, and F1-Scores
  - Detailed Per-Class Classification Report
  - Confusion Matrix
  - Full Prediction Output CSV with Probabilities
"""

import os
import sys
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix, classification_report
)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from models.classifiers import create_classifier, CLASS_NAMES
from preprocessing.dataset import DermAIDataset, DermAITorchDataset

SPLITS_DIR = WORKSPACE_DIR / "preprocessing" / "splits"
ARTIFACTS_MODELS_DIR = WORKSPACE_DIR / "artifacts" / "models"


def evaluate_checkpoint(
    checkpoint_path: str,
    test_csv_path: Optional[str] = None,
    device_name: str = "cpu"
) -> Dict[str, Any]:
    """
    Loads model from checkpoint and generates full evaluation on test split.
    """
    device = torch.device(device_name)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model_name = ckpt.get("model_name", ckpt.get("metadata", {}).get("model_name", "resnet18"))

    print("=" * 75)
    print(f"   DermAI Test Evaluation: {model_name.upper()}   ")
    print("=" * 75)
    print(f"Loading checkpoint from: {checkpoint_path}")

    # Recreate model and load weights
    model = create_classifier(model_name, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Load test split
    test_path = Path(test_csv_path) if test_csv_path else SPLITS_DIR / "test_split.csv"
    test_df = pd.read_csv(test_path)
    images_dir = str(WORKSPACE_DIR / "Padufes")
    print(f"Test split samples: {len(test_df)} across {test_df['patient_id'].nunique()} unique patients")

    test_dermai = DermAIDataset(test_df, images_dir=images_dir, mode="eval", use_cache=True)
    test_torch = DermAITorchDataset(test_dermai)
    test_loader = DataLoader(test_torch, batch_size=32, shuffle=False, num_workers=0)

    all_preds = []
    all_targets = []
    all_probs = []
    all_image_ids = []
    all_patient_ids = []

    print("\nRunning inference on test dataset...")
    softmax = nn.Softmax(dim=1)
    with torch.no_grad():
        for inputs, targets, metas in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = softmax(outputs).cpu().numpy()
            preds = np.argmax(probs, axis=1)

            all_probs.extend(probs)
            all_preds.extend(preds)
            all_targets.extend(targets.numpy())
            all_image_ids.extend(metas["image_id"])
            all_patient_ids.extend(metas["patient_id"])

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)
    probs_array = np.array(all_probs)

    # Core Metrics
    acc = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    macro_prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    report_dict = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    report_text = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, zero_division=0
    )

    print("\n" + "=" * 50)
    print(f"   CLASSIFICATION REPORT ({model_name.upper()})   ")
    print("=" * 50)
    print(report_text)
    print(f"Overall Accuracy:          {acc * 100:.2f}%")
    print(f"Balanced Accuracy:         {bacc * 100:.2f}%")
    print(f"Macro F1-Score:            {macro_f1 * 100:.2f}%")
    print(f"Weighted F1-Score:         {weighted_f1 * 100:.2f}%")

    # Export Predictions CSV
    pred_records = []
    for i in range(len(test_df)):
        true_name = CLASS_NAMES[y_true[i]]
        pred_name = CLASS_NAMES[y_pred[i]]
        record = {
            "image_id": all_image_ids[i],
            "patient_id": all_patient_ids[i],
            "true_label": true_name,
            "pred_label": pred_name,
            "is_correct": bool(y_true[i] == y_pred[i])
        }
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            record[f"prob_{cls_name}"] = float(probs_array[i, cls_idx])
        pred_records.append(record)

    pred_df = pd.DataFrame(pred_records)
    pred_csv_path = ARTIFACTS_MODELS_DIR / f"{model_name}_test_predictions.csv"
    pred_df.to_csv(pred_csv_path, index=False)
    print(f"\nSaved test predictions to: {pred_csv_path}")

    # Export Metrics JSON
    metrics_result = {
        "model_name": model_name,
        "checkpoint_path": str(checkpoint_path),
        "overall_accuracy": float(acc),
        "balanced_accuracy": float(bacc),
        "macro_precision": float(macro_prec),
        "macro_recall": float(macro_rec),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "class_names": CLASS_NAMES,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict
    }
    metrics_json_path = ARTIFACTS_MODELS_DIR / f"{model_name}_test_metrics.json"
    with open(metrics_json_path, "w") as f:
        json.dump(metrics_result, f, indent=2)
    print(f"Saved evaluation metrics to: {metrics_json_path}")

    return metrics_result


if __name__ == "__main__":
    ckpt = sys.argv[1] if len(sys.argv) > 1 else str(ARTIFACTS_MODELS_DIR / "resnet18_baseline.pt")
    evaluate_checkpoint(ckpt)
