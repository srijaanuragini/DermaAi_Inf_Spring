"""
DermAI Weekend Tasks: Comprehensive Training, Evaluation, and Comparison
- Task 1: Dataset Verification & Class Distribution Analysis
- Task 2: Model 1 Training — MobileNetV3-Large (Baseline Efficiency Model)
- Task 3: Model 2 Training — EfficientNet-B0 (Compound Scaling Model)
- Task 4: Class Imbalance Handling & Comparative Performance Evaluation
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(WORKSPACE_DIR / ".matplotlib"))
(WORKSPACE_DIR / ".matplotlib").mkdir(parents=True, exist_ok=True)

if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix

from models.classifiers import create_classifier, CLASS_NAMES, NUM_CLASSES
from models.evaluate import evaluate_checkpoint
from training.controlled_trainer import ControlledTrainer

SPLITS_DIR = WORKSPACE_DIR / "preprocessing" / "splits"
ARTIFACTS_MODELS_DIR = WORKSPACE_DIR / "artifacts" / "models"
FIGURES_DIR = WORKSPACE_DIR / "docs" / "figures"
PADUFES_DIR = WORKSPACE_DIR / "Padufes"

ARTIFACTS_MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def task1_verify_dataset() -> Dict[str, Any]:
    """Task 1: Inspect dataset, verify labels, patient IDs, and class distributions."""
    print("=" * 80)
    print("   TASK 1: DATASET VERIFICATION & STRATIFIED SPLITS AUDIT   ")
    print("=" * 80)

    stats_path = SPLITS_DIR / "split_statistics.json"
    if stats_path.exists():
        with open(stats_path, "r") as f:
            stats = json.load(f)
    else:
        raise FileNotFoundError(f"Split statistics file missing at {stats_path}")

    train_df = pd.read_csv(SPLITS_DIR / "train_split.csv")
    val_df = pd.read_csv(SPLITS_DIR / "val_split.csv")
    test_df = pd.read_csv(SPLITS_DIR / "test_split.csv")

    total_samples = len(train_df) + len(val_df) + len(test_df)
    train_patients = set(train_df["patient_id"])
    val_patients = set(val_df["patient_id"])
    test_patients = set(test_df["patient_id"])

    # Zero leakage assertion
    assert len(train_patients.intersection(val_patients)) == 0, "Train-Val patient leakage!"
    assert len(train_patients.intersection(test_patients)) == 0, "Train-Test patient leakage!"
    assert len(val_patients.intersection(test_patients)) == 0, "Val-Test patient leakage!"

    # Class distribution table
    class_rows = []
    for cls in CLASS_NAMES:
        tr_c = (train_df["diagnostic"] == cls).sum()
        v_c = (val_df["diagnostic"] == cls).sum()
        te_c = (test_df["diagnostic"] == cls).sum()
        tot = tr_c + v_c + te_c
        pct = (tot / total_samples) * 100
        class_rows.append({
            "Class": cls,
            "Total": tot,
            "Total %": f"{pct:.2f}%",
            "Train (N=1609)": tr_c,
            "Val (N=345)": v_c,
            "Test (N=344)": te_c,
            "Imbalance Level": "Underrepresented" if pct < 10 else ("Severe Minority" if pct < 3 else "Dominant")
        })

    dist_table = pd.DataFrame(class_rows)
    print(dist_table.to_string(index=False))

    print(f"\nTotal Dataset Samples: {total_samples}")
    print(f"Train: {len(train_df)} ({len(train_df)/total_samples*100:.1f}%) | Unique Patients: {len(train_patients)}")
    print(f"Val:   {len(val_df)} ({len(val_df)/total_samples*100:.1f}%) | Unique Patients: {len(val_patients)}")
    print(f"Test:  {len(test_df)} ({len(test_df)/total_samples*100:.1f}%) | Unique Patients: {len(test_patients)}")
    print("Zero Patient Leakage Confirmed: Strict patient isolation maintained.")

    return {
        "total_samples": total_samples,
        "splits": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df)
        },
        "distribution": class_rows
    }


def task2_train_mobilenet_v3(
    num_epochs: int = 6,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42
) -> Dict[str, Any]:
    """Task 2: Train MobileNetV3-Large with pretrained weights and dynamic classification head."""
    print("\n" + "=" * 80)
    print("   TASK 2: TRAIN FIRST MODEL (MOBILENETV3-LARGE)   ")
    print("=" * 80)

    trainer = ControlledTrainer(
        model_name="mobilenet_v3_large",
        learning_rate=lr,
        weight_decay=0.01,
        batch_size=batch_size,
        num_epochs=num_epochs,
        warmup_epochs=1,
        early_stopping_patience=2,
        early_stopping_min_delta=0.005,
        early_stopping_monitor="val_loss",
        early_stopping_mode="min",
        lr_scheduler_factor=0.5,
        lr_scheduler_patience=1,
        use_class_weights=True,
        experiment_name="mobilenet_v3_large",
        seed=seed
    )

    result = trainer.train()
    return result


def task3_train_efficientnet_b0(
    num_epochs: int = 6,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42
) -> Dict[str, Any]:
    """Task 3: Train EfficientNet-B0 under strictly comparable conditions."""
    print("\n" + "=" * 80)
    print("   TASK 3: TRAIN SECOND MODEL (EFFICIENTNET-B0)   ")
    print("=" * 80)

    trainer = ControlledTrainer(
        model_name="efficientnet_b0",
        learning_rate=lr,
        weight_decay=0.01,
        batch_size=batch_size,
        num_epochs=num_epochs,
        warmup_epochs=1,
        early_stopping_patience=2,
        early_stopping_min_delta=0.005,
        early_stopping_monitor="val_loss",
        early_stopping_mode="min",
        lr_scheduler_factor=0.5,
        lr_scheduler_patience=1,
        use_class_weights=True,
        experiment_name="efficientnet_b0",
        seed=seed
    )

    result = trainer.train()
    return result


def task4_compare_models(
    mobilenet_summary: Dict[str, Any],
    efficientnet_summary: Dict[str, Any]
) -> Dict[str, Any]:
    """Task 4: Evaluate both models on held-out test split, generate metrics and comparative plots."""
    print("\n" + "=" * 80)
    print("   TASK 4: TEST EVALUATION & MODEL COMPARISON (HELD-OUT N=344)   ")
    print("=" * 80)

    m3_ckpt = str(ARTIFACTS_MODELS_DIR / "mobilenet_v3_large_best.pt")
    eff_ckpt = str(ARTIFACTS_MODELS_DIR / "efficientnet_b0_best.pt")

    print("\n[1/2] Evaluating MobileNetV3-Large Test Performance...")
    m3_metrics = evaluate_checkpoint(m3_ckpt)

    print("\n[2/2] Evaluating EfficientNet-B0 Test Performance...")
    eff_metrics = evaluate_checkpoint(eff_ckpt)

    # Save individual metrics
    with open(ARTIFACTS_MODELS_DIR / "mobilenet_v3_large_test_metrics.json", "w") as f:
        json.dump(m3_metrics, f, indent=2)
    with open(ARTIFACTS_MODELS_DIR / "efficientnet_b0_test_metrics.json", "w") as f:
        json.dump(eff_metrics, f, indent=2)

    # Generate Comparison Table
    m1_params = 4209718
    m2_params = 4015234

    comp_rows = [
        {
            "Diagnostic Metric / Attribute": "Model Backbone Architecture",
            "MobileNetV3-Large (Model 1)": "MobileNetV3-Large",
            "EfficientNet-B0 (Model 2)": "EfficientNet-B0",
            "Delta / Comparison": "Different CNN Families"
        },
        {
            "Diagnostic Metric / Attribute": "Total Parameters",
            "MobileNetV3-Large (Model 1)": f"{m1_params:,}",
            "EfficientNet-B0 (Model 2)": f"{m2_params:,}",
            "Delta / Comparison": f"-{m1_params - m2_params:,} (EffNet is 4.6% lighter)"
        },
        {
            "Diagnostic Metric / Attribute": "Training Wall Time",
            "MobileNetV3-Large (Model 1)": f"{mobilenet_summary['total_time_seconds']:.1f}s",
            "EfficientNet-B0 (Model 2)": f"{efficientnet_summary['total_time_seconds']:.1f}s",
            "Delta / Comparison": f"{efficientnet_summary['total_time_seconds'] - mobilenet_summary['total_time_seconds']:+.1f}s"
        },
        {
            "Diagnostic Metric / Attribute": "Best Checkpoint Epoch",
            "MobileNetV3-Large (Model 1)": f"Epoch {mobilenet_summary['best_epoch']}",
            "EfficientNet-B0 (Model 2)": f"Epoch {efficientnet_summary['best_epoch']}",
            "Delta / Comparison": "-"
        },
        {
            "Diagnostic Metric / Attribute": "Best Validation Loss",
            "MobileNetV3-Large (Model 1)": f"{mobilenet_summary['best_score']:.4f}",
            "EfficientNet-B0 (Model 2)": f"{efficientnet_summary['best_score']:.4f}",
            "Delta / Comparison": f"{efficientnet_summary['best_score'] - mobilenet_summary['best_score']:+.4f}"
        },
        {
            "Diagnostic Metric / Attribute": "Test Overall Accuracy (N=344)",
            "MobileNetV3-Large (Model 1)": f"{m3_metrics['overall_accuracy']*100:.2f}%",
            "EfficientNet-B0 (Model 2)": f"{eff_metrics['overall_accuracy']*100:.2f}%",
            "Delta / Comparison": f"{(eff_metrics['overall_accuracy'] - m3_metrics['overall_accuracy'])*100:+.2f}%"
        },
        {
            "Diagnostic Metric / Attribute": "Test Balanced Accuracy",
            "MobileNetV3-Large (Model 1)": f"{m3_metrics['balanced_accuracy']*100:.2f}%",
            "EfficientNet-B0 (Model 2)": f"{eff_metrics['balanced_accuracy']*100:.2f}%",
            "Delta / Comparison": f"{(eff_metrics['balanced_accuracy'] - m3_metrics['balanced_accuracy'])*100:+.2f}%"
        },
        {
            "Diagnostic Metric / Attribute": "Test Macro F1-Score",
            "MobileNetV3-Large (Model 1)": f"{m3_metrics['macro_f1']*100:.2f}%",
            "EfficientNet-B0 (Model 2)": f"{eff_metrics['macro_f1']*100:.2f}%",
            "Delta / Comparison": f"{(eff_metrics['macro_f1'] - m3_metrics['macro_f1'])*100:+.2f}%"
        },
        {
            "Diagnostic Metric / Attribute": "Test Weighted F1-Score",
            "MobileNetV3-Large (Model 1)": f"{m3_metrics['weighted_f1']*100:.2f}%",
            "EfficientNet-B0 (Model 2)": f"{eff_metrics['weighted_f1']*100:.2f}%",
            "Delta / Comparison": f"{(eff_metrics['weighted_f1'] - m3_metrics['weighted_f1'])*100:+.2f}%"
        },
        {
            "Diagnostic Metric / Attribute": "Test Macro Precision",
            "MobileNetV3-Large (Model 1)": f"{m3_metrics['macro_precision']*100:.2f}%",
            "EfficientNet-B0 (Model 2)": f"{eff_metrics['macro_precision']*100:.2f}%",
            "Delta / Comparison": f"{(eff_metrics['macro_precision'] - m3_metrics['macro_precision'])*100:+.2f}%"
        },
        {
            "Diagnostic Metric / Attribute": "Test Macro Recall / Sensitivity",
            "MobileNetV3-Large (Model 1)": f"{m3_metrics['macro_recall']*100:.2f}%",
            "EfficientNet-B0 (Model 2)": f"{eff_metrics['macro_recall']*100:.2f}%",
            "Delta / Comparison": f"{(eff_metrics['macro_recall'] - m3_metrics['macro_recall'])*100:+.2f}%"
        }
    ]

    comp_df = pd.DataFrame(comp_rows)
    print("\n" + comp_df.to_string(index=False))

    # Plot Side-by-Side Confusion Matrices
    print("\nGenerating Side-by-Side Confusion Matrix Plot...")
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    cm1 = np.array(m3_metrics["confusion_matrix"])
    cm2 = np.array(eff_metrics["confusion_matrix"])

    sns.heatmap(
        cm1,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=axes[0],
        cbar=False
    )
    axes[0].set_title(
        f"MobileNetV3-Large (Model 1)\nAcc: {m3_metrics['overall_accuracy']*100:.1f}% | Macro F1: {m3_metrics['macro_f1']*100:.1f}%",
        fontsize=13, fontweight="bold", pad=12
    )
    axes[0].set_xlabel("Predicted Class", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("True Clinical Ground Truth", fontsize=11, fontweight="bold")

    sns.heatmap(
        cm2,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=axes[1],
        cbar=False
    )
    axes[1].set_title(
        f"EfficientNet-B0 (Model 2)\nAcc: {eff_metrics['overall_accuracy']*100:.1f}% | Macro F1: {eff_metrics['macro_f1']*100:.1f}%",
        fontsize=13, fontweight="bold", pad=12
    )
    axes[1].set_xlabel("Predicted Class", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("True Clinical Ground Truth", fontsize=11, fontweight="bold")

    plt.suptitle("DermAI Architecture Comparison: MobileNetV3-Large vs EfficientNet-B0 (Test N=344)", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()

    out_cm_plot = FIGURES_DIR / "weekend_model_comparison_confusion_matrices.png"
    plt.savefig(out_cm_plot, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved comparative confusion matrix to: {out_cm_plot}")

    # Copy to artifacts directory
    artifact_cm = Path("C:/Users/CSE/.gemini/antigravity/brain/d83f9724-3aee-48a4-9d29-7ad1b1f235fd") / "weekend_model_comparison_confusion_matrices.png"
    try:
        import shutil
        shutil.copy2(out_cm_plot, artifact_cm)
    except Exception as e:
        print(f"Note: Could not copy to artifact dir: {e}")

    # Complete Summary JSON
    summary_data = {
        "comparison_table": comp_rows,
        "mobilenet_v3_large": {
            "summary": mobilenet_summary,
            "test_metrics": m3_metrics
        },
        "efficientnet_b0": {
            "summary": efficientnet_summary,
            "test_metrics": eff_metrics
        }
    }

    summary_file = ARTIFACTS_MODELS_DIR / "weekend_model_comparison_summary.json"
    with open(summary_file, "w") as f:
        json.dump(summary_data, f, indent=2)
    print(f"Saved complete comparison summary to: {summary_file}")

    return summary_data


if __name__ == "__main__":
    t1_data = task1_verify_dataset()
    m3_res = task2_train_mobilenet_v3(num_epochs=6, batch_size=32, lr=1e-3, seed=42)
    eff_res = task3_train_efficientnet_b0(num_epochs=6, batch_size=32, lr=1e-3, seed=42)
    t4_data = task4_compare_models(m3_res, eff_res)
    print("\nWeekend Tasks 1, 2, 3, and 4 successfully completed!")

