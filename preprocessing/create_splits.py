"""
DermAI Patient-Stratified Dataset Split Generator
Creates Train (70%), Validation (15%), and Test (15%) splits on PAD-UFES-20.
Enforces ZERO data leakage by patient grouping (GroupKFold).
Analyzes class counts and proportions across splits.
Documents whether lesion masks or bounding-box annotations exist.
"""

import os
import sys
import json
import glob
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
PADUFES_DIR = WORKSPACE_DIR / "Padufes"
METADATA_PATH = PADUFES_DIR / "metadata.csv"
SPLITS_DIR = WORKSPACE_DIR / "preprocessing" / "splits"
FIGURES_DIR = WORKSPACE_DIR / "docs" / "figures"

SPLITS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

def generate_splits():
    print("=" * 75)
    print("   DermAI: Patient-Stratified Classification Dataset Preparation   ")
    print("=" * 75)

    # 1. Load PAD-UFES-20 Metadata
    df = pd.read_csv(METADATA_PATH)
    print(f"\n[1] Loaded Metadata from: {METADATA_PATH}")
    print(f"    - Total Samples: {len(df)}")
    print(f"    - Unique Patients: {df['patient_id'].nunique()}")
    print(f"    - Columns: {list(df.columns)}")

    # 2. Check for Lesion Masks or Bounding Boxes
    print("\n[2] Annotation Audit (Lesion Masks & Bounding Boxes):")
    has_masks = False
    has_bboxes = False
    mask_files = glob.glob(str(PADUFES_DIR / "**" / "*mask*"), recursive=True)
    bbox_files = glob.glob(str(PADUFES_DIR / "**" / "*bbox*"), recursive=True)
    if mask_files:
        has_masks = True
    if bbox_files:
        has_bboxes = True

    print(f"    - Pixel-level segmentation masks: {'EXIST' if has_masks else 'DO NOT EXIST in PAD-UFES-20'}")
    print(f"    - Bounding-box coordinate annotations: {'EXIST' if has_bboxes else 'DO NOT EXIST in PAD-UFES-20'}")
    print("    - Annotation types available: Diagnostic ground-truth (BCC, ACK, NEV, SEK, SCC, MEL),")
    print("      biopsy verification ('biopsed'), physical lesion diameters (mm), and patient clinical metadata.")

    # 3. Locate physical image files
    print("\n[3] Indexing Physical Image Files...")
    file_map = {}
    for p in glob.glob(str(PADUFES_DIR / "imgs_part_*" / "**" / "*.png"), recursive=True):
        file_map[os.path.basename(p)] = str(Path(p).resolve())

    df["file_path"] = df["img_id"].map(file_map)
    missing = df["file_path"].isna().sum()
    print(f"    - Verified {len(file_map)} image files on disk. Missing files: {missing}")

    # 4. Patient-Stratified Splitting (70% Train, 15% Val, 15% Test)
    # Using 20-fold StratifiedGroupKFold: 14 folds = 70% Train, 3 folds = 15% Val, 3 folds = 15% Test
    print("\n[4] Generating Patient-Stratified Splits (Zero Leakage)...")
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)
    folds = list(sgkf.split(df, df["diagnostic"], df["patient_id"]))

    train_indices = np.concatenate([folds[i][1] for i in range(14)])
    val_indices = np.concatenate([folds[i][1] for i in range(14, 17)])
    test_indices = np.concatenate([folds[i][1] for i in range(17, 20)])

    df["split"] = ""
    df.loc[train_indices, "split"] = "train"
    df.loc[val_indices, "split"] = "val"
    df.loc[test_indices, "split"] = "test"

    # 5. Data Leakage Verification
    train_patients = set(df[df["split"] == "train"]["patient_id"])
    val_patients = set(df[df["split"] == "val"]["patient_id"])
    test_patients = set(df[df["split"] == "test"]["patient_id"])

    leak_train_val = len(train_patients.intersection(val_patients))
    leak_train_test = len(train_patients.intersection(test_patients))
    leak_val_test = len(val_patients.intersection(test_patients))

    print(f"    - Train Samples: {len(train_indices)} ({len(train_indices)/len(df)*100:.1f}%) | Unique Patients: {len(train_patients)}")
    print(f"    - Val Samples:   {len(val_indices)} ({len(val_indices)/len(df)*100:.1f}%) | Unique Patients: {len(val_patients)}")
    print(f"    - Test Samples:  {len(test_indices)} ({len(test_indices)/len(df)*100:.1f}%) | Unique Patients: {len(test_patients)}")
    print(f"    - Data Leakage Check: Train-Val={leak_train_val}, Train-Test={leak_train_test}, Val-Test={leak_val_test}")
    assert leak_train_val == 0 and leak_train_test == 0 and leak_val_test == 0, "Patient leakage detected!"
    print("    [PASS] Zero patient overlap confirmed across all three splits.")

    # 6. Analyze Class Counts and Proportions
    classes = ["BCC", "ACK", "NEV", "SEK", "SCC", "MEL"]
    stats = {
        "dataset_name": "PAD-UFES-20",
        "total_samples": len(df),
        "unique_patients": int(df["patient_id"].nunique()),
        "annotation_audit": {
            "has_lesion_masks": has_masks,
            "has_bounding_boxes": has_bboxes,
            "annotation_types": ["image_level_diagnostic", "biopsy_gold_standard", "lesion_diameter_mm", "clinical_metadata"]
        },
        "splits_summary": {},
        "class_breakdown": {}
    }

    for s in ["train", "val", "test"]:
        sub_df = df[df["split"] == s]
        stats["splits_summary"][s] = {
            "sample_count": len(sub_df),
            "percentage": round(len(sub_df) / len(df) * 100, 2),
            "patient_count": int(sub_df["patient_id"].nunique())
        }

    print("\n[5] Class Counts and Proportions Across Splits:")
    print(f"{'Class':<6} | {'Full Count':<10} | {'Train Count (%)':<18} | {'Val Count (%)':<18} | {'Test Count (%)':<18}")
    print("-" * 75)

    for c in classes:
        full_cnt = int(np.sum(df["diagnostic"] == c))
        full_pct = full_cnt / len(df) * 100

        tr_cnt = int(np.sum((df["split"] == "train") & (df["diagnostic"] == c)))
        tr_pct = tr_cnt / len(train_indices) * 100

        val_cnt = int(np.sum((df["split"] == "val") & (df["diagnostic"] == c)))
        val_pct = val_cnt / len(val_indices) * 100

        te_cnt = int(np.sum((df["split"] == "test") & (df["diagnostic"] == c)))
        te_pct = te_cnt / len(test_indices) * 100

        stats["class_breakdown"][c] = {
            "full_count": full_cnt,
            "full_pct": round(full_pct, 2),
            "train_count": tr_cnt,
            "train_pct": round(tr_pct, 2),
            "val_count": val_cnt,
            "val_pct": round(val_pct, 2),
            "test_count": te_cnt,
            "test_pct": round(te_pct, 2)
        }

        print(f"{c:<6} | {full_cnt:<4} ({full_pct:.1f}%) | {tr_cnt:<4} ({tr_pct:.1f}%)     | {val_cnt:<4} ({val_pct:.1f}%)     | {te_cnt:<4} ({te_pct:.1f}%)")

    # 7. Save Split CSV Artifacts
    print("\n[6] Exporting Split Artifacts...")
    master_csv = SPLITS_DIR / "padufes_dataset_splits.csv"
    train_csv = SPLITS_DIR / "train_split.csv"
    val_csv = SPLITS_DIR / "val_split.csv"
    test_csv = SPLITS_DIR / "test_split.csv"
    json_path = SPLITS_DIR / "split_statistics.json"

    df.to_csv(master_csv, index=False)
    df[df["split"] == "train"].to_csv(train_csv, index=False)
    df[df["split"] == "val"].to_csv(val_csv, index=False)
    df[df["split"] == "test"].to_csv(test_csv, index=False)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"    - Saved master splits: {master_csv}")
    print(f"    - Saved train split:   {train_csv}")
    print(f"    - Saved val split:     {val_csv}")
    print(f"    - Saved test split:    {test_csv}")
    print(f"    - Saved statistics:    {json_path}")

    # 8. Generate Visual Figure
    print("\n[7] Generating Split Analysis Visualization...")
    fig_path = FIGURES_DIR / "dataset_splits_distribution.png"
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=150)
    fig.suptitle("DermAI: Patient-Stratified Dataset Partitioning (PAD-UFES-20)\nTrain (70%) / Val (15%) / Test (15%) — Zero Patient Data Leakage", fontsize=13, fontweight="bold")

    x = np.arange(len(classes))
    width = 0.25

    # Subplot 1: Absolute Class Counts
    axes[0].bar(x - width, [stats["class_breakdown"][c]["train_count"] for c in classes], width, label="Train (n=1609)", color="#0f766e")
    axes[0].bar(x, [stats["class_breakdown"][c]["val_count"] for c in classes], width, label="Val (n=345)", color="#14b8a6")
    axes[0].bar(x + width, [stats["class_breakdown"][c]["test_count"] for c in classes], width, label="Test (n=344)", color="#f59e0b")
    axes[0].set_ylabel("Number of Lesion Images", fontweight="bold")
    axes[0].set_title("Absolute Sample Counts per Class Across Splits", fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(classes)
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    # Subplot 2: Relative Class Proportions (%)
    axes[1].bar(x - width, [stats["class_breakdown"][c]["train_pct"] for c in classes], width, label="Train %", color="#0f766e")
    axes[1].bar(x, [stats["class_breakdown"][c]["val_pct"] for c in classes], width, label="Val %", color="#14b8a6")
    axes[1].bar(x + width, [stats["class_breakdown"][c]["test_pct"] for c in classes], width, label="Test %", color="#f59e0b")
    # Plot true population percentage as dashed line markers
    for i, c in enumerate(classes):
        target_pct = stats["class_breakdown"][c]["full_pct"]
        axes[1].hlines(target_pct, i - 0.35, i + 0.35, colors="#e11d48", linestyles="dashed", linewidth=1.5, label="Full Dataset %" if i == 0 else "")

    axes[1].set_ylabel("Class Proportion (% of Split)", fontweight="bold")
    axes[1].set_title("Stratification Preservation (% Balance)", fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(classes)
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(fig_path, bbox_inches="tight")
    plt.close()
    print(f"    - Saved visual figure to: {fig_path}")

    print("\n" + "=" * 75)
    print("   DATASET SPLIT PREPARATION COMPLETE   ")
    print("=" * 75)

if __name__ == "__main__":
    generate_splits()

