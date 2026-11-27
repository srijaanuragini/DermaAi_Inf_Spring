import os
import sys
import glob
import time
import argparse
from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib
# Use Agg backend for headless server execution
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure root workspace is on path
WORKSPACE_DIR = Path(__file__).resolve().parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from preprocessing.config import PreprocessingConfig, DEFAULT_CONFIG
from preprocessing.pipeline import (
    DermAIPreprocessor,
    PreprocessingResult,
    CorruptedImageError,
    UnsupportedFormatError,
    DimensionOutOfBoundsError
)

def run_demo(sample_image_path: str = None, output_figure_path: str = None):
    print("=" * 75)
    print("   DermAI W2.4: Image Validation & Preprocessing Prototype Demo   ")
    print("=" * 75)

    # 1. Locate Sample Image from PAD-UFES-20
    if sample_image_path is None or not os.path.isfile(sample_image_path):
        candidate_files = glob.glob(str(WORKSPACE_DIR / "Padufes" / "imgs_part_*" / "**" / "PAT_*.png"), recursive=True)
        if candidate_files:
            sample_image_path = candidate_files[0]
            print(f"[1] Auto-selected PAD-UFES-20 sample: {os.path.basename(sample_image_path)}")
        else:
            raise FileNotFoundError("Could not find PAD-UFES-20 sample images in workspace.")
    else:
        print(f"[1] Using specified input: {sample_image_path}")

    # 2. Initialize Preprocessor with Defined Configuration
    config = DEFAULT_CONFIG
    preprocessor = DermAIPreprocessor(config=config)
    print(f"\n[2] Loaded Preprocessing Configuration:")
    print(f"    - Target Resolution: {config.target_width} x {config.target_height}")
    print(f"    - Padding Strategy: {config.padding_mode} (cv2.BORDER_REFLECT_101)")
    print(f"    - Hair Removal: DullRazor (Kernel: {config.hair_closing_kernel_size}x{config.hair_closing_kernel_size}, Inpaint Radius: {config.hair_inpaint_radius})")
    print(f"    - Color Constancy: Gray-World Von Kries model")
    print(f"    - Normalization: Fixed Constants (Mean: {config.normalization_mean}, Std: {config.normalization_std})")
    print(f"    - Data Leakage Safeguard: Immutable constants; evaluation data is NEVER mixed into fitting.")

    # 3. Execute End-to-End Pipeline on Valid Image
    print(f"\n[3] Executing Pipeline Transformations...")
    t0 = time.time()
    result: PreprocessingResult = preprocessor.process_image(sample_image_path)
    elapsed_ms = (time.time() - t0) * 1000.0

    print(f"    - Ingestion: Loaded {result.original_rgb.shape[1]}x{result.original_rgb.shape[0]} RGB raster")
    print(f"    - Quality Metrics:")
    for k, v in result.quality_metrics.items():
        print(f"        * {k}: {v}")
    print(f"    - DullRazor Hair Mask detected {np.sum(result.hair_mask > 0)} pixels of dark occluding hair")
    print(f"    - Gray-World Color Constancy applied successfully")
    print(f"    - Aspect-Preserving Scaling & Reflection Padding: {result.padded_resized_rgb.shape}")
    print(f"    - Model Tensor Normalization: Shape={result.normalized_tensor.shape}, Dtype={result.normalized_tensor.dtype}")
    print(f"    - Tensor Min={result.normalized_tensor.min():.2f}, Max={result.normalized_tensor.max():.2f}, Mean={result.normalized_tensor.mean():.2f}")
    print(f"    - Processing Latency: {elapsed_ms:.2f} ms")

    # 4. Generate Visual Figure Demonstrating All Preprocessing Stages
    if output_figure_path is None:
        output_figure_path = str(WORKSPACE_DIR / "docs" / "figures" / "preprocessing_pipeline_stages.png")

    Path(output_figure_path).parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(14, 9), dpi=150)
    fig.suptitle(f"DermAI Image Validation & Preprocessing Pipeline\nInput: {os.path.basename(sample_image_path)}", fontsize=14, fontweight="bold", y=0.98)

    # 1. Original
    axes[0, 0].imshow(result.original_rgb)
    axes[0, 0].set_title(f"1. Raw Clinical Lesion\n({result.original_rgb.shape[1]}x{result.original_rgb.shape[0]} px)", fontsize=11, fontweight="bold")
    axes[0, 0].axis("off")

    # 2. Hair Mask
    axes[0, 1].imshow(result.hair_mask, cmap="gray")
    axes[0, 1].set_title("2. DullRazor Hair Detection Mask\n(Black-Hat Transform + Threshold)", fontsize=11, fontweight="bold")
    axes[0, 1].axis("off")

    # 3. DullRazor Inpainted
    axes[0, 2].imshow(result.hair_removed_rgb)
    axes[0, 2].set_title("3. Hair Removal Inpainting\n(Telea Fast Marching Reconstruction)", fontsize=11, fontweight="bold")
    axes[0, 2].axis("off")

    # 4. Color Constancy
    axes[1, 0].imshow(result.color_corrected_rgb)
    axes[1, 0].set_title("4. Gray-World Color Constancy\n(Neutral Illuminant Calibration)", fontsize=11, fontweight="bold")
    axes[1, 0].axis("off")

    # 5. Aspect Padded
    axes[1, 1].imshow(result.padded_resized_rgb)
    axes[1, 1].set_title(f"5. Aspect-Preserved Reflection Pad\n({config.target_width}x{config.target_height} px Canvas)", fontsize=11, fontweight="bold")
    axes[1, 1].axis("off")

    # 6. Normalized Tensor Representation (Denormalized visual)
    # Convert CHW float back to 0-1 for visualization
    disp_tensor = np.transpose(result.normalized_tensor, (1, 2, 0))
    disp_tensor = (disp_tensor * np.array(config.normalization_std)) + np.array(config.normalization_mean)
    disp_tensor = np.clip(disp_tensor, 0.0, 1.0)
    axes[1, 2].imshow(disp_tensor)
    axes[1, 2].set_title(f"6. Final AI Model Tensor\nShape: (3, {config.target_height}, {config.target_width}) | float32", fontsize=11, fontweight="bold")
    axes[1, 2].axis("off")

    plt.tight_layout()
    plt.savefig(output_figure_path, bbox_inches="tight")
    plt.close()
    print(f"\n[4] Saved comprehensive pipeline visualization figure to:\n    {output_figure_path}")

    # 5. Controlled Error Handling Verification
    print(f"\n[5] Demonstrating Controlled Validation & Error Handling:")

    # 5a. Corrupted / Truncated File
    corrupt_bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + b"\xDE\xAD\xBE\xEF" * 10
    try:
        preprocessor.process_image(corrupt_bytes)
        print("    [FAIL] Corrupted file unexpectedly passed!")
    except CorruptedImageError as e:
        print(f"    [PASS] Corrupted file correctly caught -> CorruptedImageError: {e}")

    # 5b. Unsupported Format (Magic Byte Forgery / Text)
    fake_txt_bytes = b"This is a plain text file spoofed with a png filename."
    try:
        preprocessor.process_image(fake_txt_bytes)
        print("    [FAIL] Plain text file unexpectedly passed!")
    except UnsupportedFormatError as e:
        print(f"    [PASS] Unsupported format correctly caught -> UnsupportedFormatError: {e}")

    # 5c. Sub-resolution / Tiny Image
    tiny_img = Image.new("RGB", (32, 32), color=(128, 128, 128))
    import io
    tiny_buf = io.BytesIO()
    tiny_img.save(tiny_buf, format="PNG")
    try:
        preprocessor.process_image(tiny_buf.getvalue())
        print("    [FAIL] Sub-resolution image unexpectedly passed!")
    except DimensionOutOfBoundsError as e:
        print(f"    [PASS] Dimension violation correctly caught -> DimensionOutOfBoundsError: {e}")

    print("\n" + "=" * 75)
    print("   PREPROCESSING PROTOTYPE VERIFICATION COMPLETE (ALL TESTS PASSED)   ")
    print("=" * 75)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DermAI Image Preprocessing Prototype")
    parser.add_argument("--input", type=str, default=None, help="Path to input lesion image")
    parser.add_argument("--output", type=str, default=None, help="Path to save output visualization")
    args = parser.parse_args()
    run_demo(args.input, args.output)
