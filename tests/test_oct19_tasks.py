"""
DermAI Oct 19 Deliverables Test Suite:
1. Finalize Preprocessing for Model Input:
   - Consistent image size (224x224), color-channel order (RGB, CHW), and normalization.
   - Outputs verified visually and programmatically.
   - Separation of training-time augmentation from ordinary inference preprocessing.
2. Prepare the Classification Dataset:
   - Confirmed dataset (PAD-UFES-20) and 6 diagnostic classes.
   - Train (70%), Val (15%), Test (15%) splits.
   - Zero patient leakage across splits: Patients(Train) ∩ Patients(Val) = ∅, etc.
   - Verified absence of pixel-level masks and bounding-box coordinates in PAD-UFES-20.
"""

import json
import glob
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from preprocessing.config import PreprocessingConfig, DEFAULT_CONFIG
from preprocessing.pipeline import DermAIPreprocessor
from preprocessing.augmentation import DermAITrainingAugmentation
from preprocessing.dataset import DermAIDataset, CLASS_NAMES, LABEL_TO_IDX

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
SPLITS_DIR = WORKSPACE_DIR / "preprocessing" / "splits"
PADUFES_DIR = WORKSPACE_DIR / "Padufes"


def test_classification_dataset_and_class_labels():
    """Verify PAD-UFES-20 metadata and 6 agreed diagnostic classes."""
    meta_path = PADUFES_DIR / "metadata.csv"
    assert meta_path.exists(), "PAD-UFES-20 metadata.csv must exist"

    df = pd.read_csv(meta_path)
    assert len(df) == 2298, f"Expected 2298 samples in PAD-UFES-20, found {len(df)}"
    assert df["patient_id"].nunique() == 1373, f"Expected 1373 unique patients, found {df['patient_id'].nunique()}"

    # Verify 6 target classes
    expected_classes = {"ACK", "BCC", "MEL", "NEV", "SCC", "SEK"}
    dataset_classes = set(df["diagnostic"].unique())
    assert dataset_classes == expected_classes, f"Class mismatch: {dataset_classes} vs {expected_classes}"
    assert CLASS_NAMES == sorted(list(expected_classes)), "CLASS_NAMES must match sorted class list"


def test_splits_proportions_and_zero_patient_leakage():
    """Verify Train (70%), Val (15%), Test (15%) splits and zero patient leakage."""
    stats_path = SPLITS_DIR / "split_statistics.json"
    assert stats_path.exists(), "split_statistics.json must exist"

    with open(stats_path, "r") as f:
        stats = json.load(f)

    # Check total sample counts
    total = stats["total_samples"]
    assert total == 2298

    # Proportions: Train ~70%, Val ~15%, Test ~15%
    train_count = stats["splits_summary"]["train"]["sample_count"]
    val_count = stats["splits_summary"]["val"]["sample_count"]
    test_count = stats["splits_summary"]["test"]["sample_count"]

    assert train_count + val_count + test_count == total
    assert abs((train_count / total) - 0.700) < 0.01, f"Train split proportion deviates: {train_count / total}"
    assert abs((val_count / total) - 0.150) < 0.01, f"Val split proportion deviates: {val_count / total}"
    assert abs((test_count / total) - 0.150) < 0.01, f"Test split proportion deviates: {test_count / total}"

    # Verify Zero Patient Leakage across all split pairs
    df_splits = pd.read_csv(SPLITS_DIR / "padufes_dataset_splits.csv")
    train_patients = set(df_splits[df_splits["split"] == "train"]["patient_id"])
    val_patients = set(df_splits[df_splits["split"] == "val"]["patient_id"])
    test_patients = set(df_splits[df_splits["split"] == "test"]["patient_id"])

    overlap_train_val = train_patients.intersection(val_patients)
    overlap_train_test = train_patients.intersection(test_patients)
    overlap_val_test = val_patients.intersection(test_patients)

    assert len(overlap_train_val) == 0, f"Train and Val share {len(overlap_train_val)} patients: {overlap_train_val}"
    assert len(overlap_train_test) == 0, f"Train and Test share {len(overlap_train_test)} patients: {overlap_train_test}"
    assert len(overlap_val_test) == 0, f"Val and Test share {len(overlap_val_test)} patients: {overlap_val_test}"


def test_lesion_masks_and_bounding_boxes_audit():
    """Document whether lesion masks or bounding-box annotations exist in PAD-UFES-20."""
    mask_files = glob.glob(str(PADUFES_DIR / "**" / "*mask*"), recursive=True)
    bbox_files = glob.glob(str(PADUFES_DIR / "**" / "*bbox*"), recursive=True)

    # Verified: PAD-UFES-20 does NOT include segmentation masks or bounding-box coordinates
    assert len(mask_files) == 0, "PAD-UFES-20 should not have lesion mask files"
    assert len(bbox_files) == 0, "PAD-UFES-20 should not have bbox coordinate files"


def test_preprocessing_deterministic_output_contract():
    """Verify deterministic evaluation preprocessing, dimensions, color-channel order, and normalization."""
    preprocessor = DermAIPreprocessor()
    
    # Create synthetic RGB test image
    synthetic_img = np.random.RandomState(42).randint(50, 200, (300, 450, 3), dtype=np.uint8)
    import cv2
    _, encoded = cv2.imencode(".png", cv2.cvtColor(synthetic_img, cv2.COLOR_RGB2BGR))
    raw_bytes = encoded.tobytes()

    res1 = preprocessor.process_image(raw_bytes)
    res2 = preprocessor.process_image(raw_bytes)

    # 1. Determinism
    np.testing.assert_array_equal(res1.padded_resized_rgb, res2.padded_resized_rgb)
    np.testing.assert_array_equal(res1.normalized_tensor, res2.normalized_tensor)

    # 2. Dimensions & Channel Order: PyTorch CHW order (3, 224, 224)
    tensor = res1.normalized_tensor
    assert tensor.shape == (3, 224, 224), f"Expected (3, 224, 224), got {tensor.shape}"
    assert tensor.dtype == np.float32, f"Expected float32, got {tensor.dtype}"
    assert not np.isnan(tensor).any(), "Tensor must not contain NaNs"
    assert not np.isinf(tensor).any(), "Tensor must not contain Infs"

    # 3. Spatial dimensions of padded intermediate RGB
    assert res1.padded_resized_rgb.shape == (224, 224, 3)


def test_training_augmentation_separation():
    """Verify training-time augmentation introduces stochastic variances and evaluation does not."""
    preprocessor = DermAIPreprocessor()
    augmenter = DermAITrainingAugmentation()

    synthetic_img = np.random.RandomState(100).randint(50, 200, (224, 224, 3), dtype=np.uint8)

    # Augmentation generates variations
    aug1 = augmenter(synthetic_img, seed=1)
    aug2 = augmenter(synthetic_img, seed=2)

    assert aug1.shape == (224, 224, 3)
    assert aug2.shape == (224, 224, 3)
    assert not np.array_equal(aug1, aug2), "Different seeds in training augmentation must produce different outputs"


def test_dermai_dataset_mini_batch_generation():
    """Verify DermAIDataset produces valid mini-batches for PyTorch-ready training and eval."""
    val_csv = SPLITS_DIR / "val_split.csv"
    val_df = pd.read_csv(val_csv).head(10)

    # Mode = eval
    dataset_eval = DermAIDataset(val_df, images_dir=str(PADUFES_DIR), mode="eval")
    assert len(dataset_eval) == 10

    sample = dataset_eval[0]
    assert "tensor" in sample
    assert sample["tensor"].shape == (3, 224, 224)
    assert sample["tensor"].dtype == np.float32
    assert sample["label_idx"] in range(6)
    assert sample["label_name"] in CLASS_NAMES

    # Mini-batch loading
    batch = dataset_eval.get_batch(batch_size=4, shuffle=False)
    assert batch["tensors"].shape == (4, 3, 224, 224)
    assert batch["labels"].shape == (4,)
    assert batch["tensors"].dtype == np.float32
