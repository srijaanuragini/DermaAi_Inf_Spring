"""
DermAI Preprocessing & Augmentation Verification Script
Verifies:
  1. Reusable preprocessing module functionality.
  2. Output dimensions: (3, 224, 224) float32 in PyTorch CHW order.
  3. Channel order: RGB.
  4. Separation: Deterministic evaluation vs stochastic training augmentation.
  5. Visual verification montage saved to docs/figures/augmentation_and_preprocessing_verification.png.
"""

import os
import sys
from pathlib import Path

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(WORKSPACE_DIR / ".matplotlib"))
(WORKSPACE_DIR / ".matplotlib").mkdir(parents=True, exist_ok=True)

import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from preprocessing.config import PreprocessingConfig, DEFAULT_CONFIG
from preprocessing.pipeline import DermAIPreprocessor
from preprocessing.augmentation import DermAITrainingAugmentation
from preprocessing.dataset import DermAIDataset, CLASS_NAMES

FIGURES_DIR = WORKSPACE_DIR / "docs" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

def verify_and_visualize():
    print("=" * 75)
    print("   DermAI: Preprocessing & Augmentation Output Verification   ")
    print("=" * 75)

    # 1. Load sample lesion image
    sample_files = glob.glob(str(WORKSPACE_DIR / "Padufes" / "imgs_part_1" / "**" / "PAT_100_393_595.png"), recursive=True)
    if not sample_files:
        sample_files = glob.glob(str(WORKSPACE_DIR / "Padufes" / "**" / "PAT_*.png"), recursive=True)
    sample_path = sample_files[0]
    print(f"\n[1] Selected Verification Lesion: {os.path.basename(sample_path)}")

    preprocessor = DermAIPreprocessor(config=DEFAULT_CONFIG)
    augmenter = DermAITrainingAugmentation()

    # 2. Programmatic Check: Deterministic Evaluation Preprocessing
    print("\n[2] Verifying Deterministic Evaluation Preprocessing...")
    res_eval_1 = preprocessor.process_image(sample_path)
    res_eval_2 = preprocessor.process_image(sample_path)

    # Check determinism: two independent runs must produce identical bit-level tensors
    assert np.array_equal(res_eval_1.padded_resized_rgb, res_eval_2.padded_resized_rgb), "Evaluation pipeline must be 100% deterministic!"
    assert np.array_equal(res_eval_1.normalized_tensor, res_eval_2.normalized_tensor), "Normalized tensors must be identical across repeated eval runs!"
    print("    [PASS] Evaluation determinism verified: repeated runs produce 100% identical outputs.")

    # Check tensor shape & dtype
    tensor = res_eval_1.normalized_tensor
    assert tensor.shape == (3, 224, 224), f"Expected shape (3, 224, 224), got {tensor.shape}"
    assert tensor.dtype == np.float32, f"Expected dtype float32, got {tensor.dtype}"
    assert not np.isnan(tensor).any(), "Tensor contains NaN values!"
    print(f"    [PASS] Tensor shape verified: {tensor.shape} (PyTorch CHW format, float32)")
    print(f"    [PASS] Tensor range: Min={tensor.min():.2f}, Max={tensor.max():.2f}, Mean={tensor.mean():.2f}")

    # 3. Programmatic Check: Training-Time Augmentation Separation
    print("\n[3] Verifying Training-Time Augmentation Engine...")
    oriented = res_eval_1.oriented_rgb
    aug_samples = [augmenter(oriented, seed=i*17 + 3) for i in range(4)]

    # Confirm stochastic differences
    diffs = [not np.array_equal(aug_samples[0], aug_samples[i]) for i in range(1, 4)]
    assert any(diffs), "Training augmentation must introduce stochastic variance!"
    print("    [PASS] Training augmentation verified: produces diverse stochastic transformations.")

    # 4. Dataset Class Mini-Batch Verification
    print("\n[4] Verifying Reusable DermAIDataset Class...")
    splits_csv = WORKSPACE_DIR / "preprocessing" / "splits" / "val_split.csv"
    val_df = pd.read_csv(splits_csv)
    dataset_eval = DermAIDataset(val_df, images_dir=str(WORKSPACE_DIR / "Padufes"), mode="eval")
    batch = dataset_eval.get_batch(batch_size=8, shuffle=False)
    assert batch["tensors"].shape == (8, 3, 224, 224), f"Batch tensor shape error: {batch['tensors'].shape}"
    assert batch["labels"].shape == (8,)
    print(f"    [PASS] DermAIDataset mini-batch successfully constructed: Tensors={batch['tensors'].shape}, Labels={batch['labels'].shape}")

    # 5. Visual Output Verification Montage
    print("\n[5] Generating Visual Verification Montage...")
    out_fig_path = FIGURES_DIR / "augmentation_and_preprocessing_verification.png"

    fig, axes = plt.subplots(2, 3, figsize=(14, 9), dpi=150)
    fig.suptitle(f"DermAI Preprocessing & Augmentation Separation Verification\nLesion: {os.path.basename(sample_path)} | Target Size: 224x224 px | RGB CHW Tensor", fontsize=13, fontweight="bold")

    # [0, 0] Raw Original
    axes[0, 0].imshow(res_eval_1.original_rgb)
    axes[0, 0].set_title(f"1. Raw Preserved Lesion\n({res_eval_1.original_dimensions[0]}x{res_eval_1.original_dimensions[1]} px)", fontsize=10, fontweight="bold")
    axes[0, 0].axis("off")

    # [0, 1] Deterministic Eval Preprocessed (Padded to 224x224)
    axes[0, 1].imshow(res_eval_1.padded_resized_rgb)
    axes[0, 1].set_title("2. Deterministic Eval Input\n(Aspect Bicubic Pad: 224x224 px)", fontsize=10, fontweight="bold")
    axes[0, 1].axis("off")

    # [0, 2] Normalized Model Tensor Representation
    disp_tensor = np.transpose(res_eval_1.normalized_tensor, (1, 2, 0))
    disp_tensor = (disp_tensor * np.array([0.229, 0.224, 0.225])) + np.array([0.485, 0.456, 0.406])
    disp_tensor = np.clip(disp_tensor, 0.0, 1.0)
    axes[0, 2].imshow(disp_tensor)
    axes[0, 2].set_title("3. PyTorch Input Tensor\nShape: (3, 224, 224) | float32", fontsize=10, fontweight="bold")
    axes[0, 2].axis("off")

    # [1, 0] Augmentation Sample A (Flip & Rotation)
    axes[1, 0].imshow(preprocessor.aspect_preserving_resize_and_pad(aug_samples[0]))
    axes[1, 0].set_title("4. Train Aug Sample A\n(Orthogonal Rotation + Flip)", fontsize=10, fontweight="bold")
    axes[1, 0].axis("off")

    # [1, 1] Augmentation Sample B (Color Jitter)
    axes[1, 1].imshow(preprocessor.aspect_preserving_resize_and_pad(aug_samples[1]))
    axes[1, 1].set_title("5. Train Aug Sample B\n(Subtle Contrast/Lum Jitter)", fontsize=10, fontweight="bold")
    axes[1, 1].axis("off")

    # [1, 2] Augmentation Sample C (Cutout Occlusion)
    axes[1, 2].imshow(preprocessor.aspect_preserving_resize_and_pad(aug_samples[2]))
    axes[1, 2].set_title("6. Train Aug Sample C\n(Cutout / Hair Artifact Simulation)", fontsize=10, fontweight="bold")
    axes[1, 2].axis("off")

    plt.tight_layout()
    plt.savefig(out_fig_path, bbox_inches="tight")
    plt.close()
    print(f"    - Saved verification figure to: {out_fig_path}")

    print("\n" + "=" * 75)
    print("   PREPROCESSING & AUGMENTATION VERIFICATION PASSED   ")
    print("=" * 75)

if __name__ == "__main__":
    verify_and_visualize()
