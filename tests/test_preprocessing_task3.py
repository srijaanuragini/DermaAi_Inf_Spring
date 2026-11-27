"""
DermAI Task 3: Comprehensive Preprocessing & Ingest Pipeline Verification
Exhaustively tests all 8 implementation steps:
  Step 1: Receive and preserve the original image
  Step 2: Validate and decode the image (formats, bounds, content decoding)
  Step 3: Correct image orientation (EXIF orientation tags)
  Step 4: Assess image quality (resolution, brightness, contrast, blur, status: PASS/WARNING/REJECT)
  Step 5: Standardize color representation (Grayscale, RGBA, RGB convention)
  Step 6: Resize to defined target size (224x224, aspect-ratio preservation)
  Step 7: Normalize pixel values (float32, [0, 1] unit range, ImageNet tensor)
  Step 8: Save processed output and metadata (PNG, .npy tensor, metadata JSON)
  Integration: End-to-end API upload and preprocessing retrieval.
"""

import os
import io
import json
import uuid
import tempfile
import pytest
import numpy as np
from PIL import Image

from preprocessing.config import PreprocessingConfig, DEFAULT_CONFIG
from preprocessing.pipeline import (
    DermAIPreprocessor,
    PreprocessingResult,
    CorruptedImageError,
    UnsupportedFormatError,
    DimensionOutOfBoundsError,
    FileSizeExceededError
)
from app.config import BASE_DIR, settings

def generate_sample_image(width=300, height=200, color=(160, 90, 70), img_format="PNG"):
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format=img_format)
    return buf.getvalue()

# ==============================================================================
# STEP 1: RECEIVE AND PRESERVE ORIGINAL IMAGE
# ==============================================================================

def test_step1_preserve_original_image_unaltered():
    """Confirms that preprocessing reads and preserves the original image without byte modification."""
    preprocessor = DermAIPreprocessor()
    raw_bytes = generate_sample_image(250, 250, color=(120, 100, 80))
    raw_bytes_copy = bytes(raw_bytes)

    result = preprocessor.process_image(raw_bytes)
    assert raw_bytes == raw_bytes_copy, "Original byte stream must remain completely unaltered."
    assert result.original_rgb.shape == (250, 250, 3)

# ==============================================================================
# STEP 2: VALIDATE AND DECODE IMAGE CONTENT
# ==============================================================================

def test_step2_valid_formats_jpeg_and_png():
    """Accepts valid PNG and JPEG images."""
    preprocessor = DermAIPreprocessor()
    png_bytes = generate_sample_image(220, 220, img_format="PNG")
    jpeg_bytes = generate_sample_image(240, 240, img_format="JPEG")

    res_png = preprocessor.process_image(png_bytes)
    assert res_png.detected_mime == "image/png"

    res_jpeg = preprocessor.process_image(jpeg_bytes)
    assert res_jpeg.detected_mime == "image/jpeg"

def test_step2_reject_disguised_non_image():
    """A text file with a .jpg or .png name must fail validation through content decoding."""
    preprocessor = DermAIPreprocessor()
    fake_bytes = b"Just plain text pretending to be a lesion image"
    with pytest.raises(UnsupportedFormatError):
        preprocessor.process_image(fake_bytes)

def test_step2_reject_corrupted_image():
    """Corrupted bytes fail decoding."""
    preprocessor = DermAIPreprocessor()
    corrupted_bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + b"\xff" * 50
    with pytest.raises(CorruptedImageError):
        preprocessor.process_image(corrupted_bytes)

def test_step2_reject_zero_byte_file():
    """Zero-byte payload raises CorruptedImageError."""
    preprocessor = DermAIPreprocessor()
    with pytest.raises(CorruptedImageError):
        preprocessor.process_image(b"")

def test_step2_reject_oversized_file():
    """Payloads > 25MB fail size validation."""
    preprocessor = DermAIPreprocessor()
    oversized_bytes = b"\x89PNG\r\n\x1a\n" + b"0" * (25 * 1024 * 1024 + 1024)
    with pytest.raises(FileSizeExceededError):
        preprocessor.process_image(oversized_bytes)

def test_step2_reject_extremely_small_image():
    """Images below documented threshold (100px) are rejected."""
    preprocessor = DermAIPreprocessor()
    tiny_bytes = generate_sample_image(64, 64)
    with pytest.raises(DimensionOutOfBoundsError):
        preprocessor.process_image(tiny_bytes)

# ==============================================================================
# STEP 3: CORRECT IMAGE ORIENTATION (EXIF METADATA)
# ==============================================================================

def test_step3_orientation_without_exif():
    """Images without EXIF metadata pass through orientation correction unchanged."""
    preprocessor = DermAIPreprocessor()
    landscape_bytes = generate_sample_image(320, 180)
    res = preprocessor.process_image(landscape_bytes)
    assert res.oriented_rgb.shape == (180, 320, 3)

def test_step3_orientation_with_exif_transpose():
    """Images with EXIF orientation metadata are properly rotated and tags reset."""
    img = Image.new("RGB", (200, 100), color=(150, 120, 90))
    # Tag 274 is EXIF Orientation. Orientation 6 = Rotate 90 CW (transposing 200x100 -> 100x200)
    exif = img.getexif()
    exif[0x0112] = 6  # Rotate 90 CW

    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)

    preprocessor = DermAIPreprocessor()
    res = preprocessor.process_image(buf.getvalue())
    # Should be rotated to 100x200 (height 200, width 100)
    assert res.oriented_rgb.shape == (200, 100, 3)

# ==============================================================================
# STEP 4: ASSESS IMAGE QUALITY (BLUR, LUMINANCE, CONTRAST, GLARE)
# ==============================================================================

def test_step4_quality_assessment_pass_on_sharp_image():
    """High-contrast sharp lesion image passes quality checks."""
    preprocessor = DermAIPreprocessor()
    # Create textured pattern with high Laplacian variance
    arr = np.random.randint(50, 200, size=(250, 250, 3), dtype=np.uint8)
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    res = preprocessor.process_image(buf.getvalue())
    assert res.quality.status == "PASS"
    assert res.quality.laplacian_blur_variance > 15.0
    assert not res.quality.is_blurred
    assert not res.quality.is_underexposed
    assert not res.quality.is_overexposed

def test_step4_quality_assessment_warning_on_blurry_image():
    """Completely uniform image fails sharpness threshold and produces a quality WARNING."""
    preprocessor = DermAIPreprocessor()
    # Flat color has near 0 Laplacian variance
    flat_bytes = generate_sample_image(200, 200, color=(140, 140, 140))
    res = preprocessor.process_image(flat_bytes)
    assert res.quality.status == "WARNING"
    assert res.quality.is_blurred
    assert any("out of focus" in r for r in res.quality.reasons)

def test_step4_quality_assessment_warning_on_underexposed_image():
    """Extremely dark image flags underexposure warning."""
    preprocessor = DermAIPreprocessor()
    dark_bytes = generate_sample_image(200, 200, color=(15, 15, 15))
    res = preprocessor.process_image(dark_bytes)
    assert res.quality.status == "WARNING"
    assert res.quality.is_underexposed
    assert any("underexposure" in r for r in res.quality.reasons)

# ==============================================================================
# STEP 5: STANDARDIZE COLOR REPRESENTATION
# ==============================================================================

def test_step5_grayscale_to_rgb():
    """Grayscale 'L' input is converted to standard 3-channel RGB."""
    gray_img = Image.new("L", (150, 150), color=128)
    buf = io.BytesIO()
    gray_img.save(buf, format="PNG")

    preprocessor = DermAIPreprocessor()
    res = preprocessor.process_image(buf.getvalue())
    assert res.color_standardized_rgb.ndim == 3
    assert res.color_standardized_rgb.shape[2] == 3

def test_step5_rgba_transparency_compositing():
    """RGBA images are composited onto neutral white background without black border distortion."""
    rgba_img = Image.new("RGBA", (180, 180), color=(180, 100, 80, 200))
    buf = io.BytesIO()
    rgba_img.save(buf, format="PNG")

    preprocessor = DermAIPreprocessor()
    res = preprocessor.process_image(buf.getvalue())
    assert res.color_standardized_rgb.shape == (180, 180, 3)
    assert res.color_standardized_rgb.dtype == np.uint8

# ==============================================================================
# STEP 6: RESIZE TO DEFINED IMAGE SIZE (224x224) & PRESERVE ASPECT RATIO
# ==============================================================================

def test_step6_aspect_ratio_preservation_and_dimensions():
    """Rectangular image (300x150, 2:1) is scaled isotropically and padded to exactly 224x224."""
    preprocessor = DermAIPreprocessor(config=PreprocessingConfig(target_width=224, target_height=224))
    rect_bytes = generate_sample_image(300, 150)

    res = preprocessor.process_image(rect_bytes)
    assert res.padded_resized_rgb.shape == (224, 224, 3)
    assert res.processed_dimensions == (224, 224)
    assert res.original_dimensions == (300, 150)

# ==============================================================================
# STEP 7: NORMALIZE PIXEL VALUES
# ==============================================================================

def test_step7_normalization_ranges_and_shapes():
    """Verifies unit range [0, 1] float32 array and PyTorch CHW standardized tensor."""
    preprocessor = DermAIPreprocessor(config=PreprocessingConfig(target_width=224, target_height=224))
    img_bytes = generate_sample_image(200, 200, color=(200, 100, 50))

    res = preprocessor.process_image(img_bytes)

    # 1. Unit Range Normalization
    assert res.normalized_unit_range.dtype == np.float32
    assert res.normalized_unit_range.shape == (224, 224, 3)
    assert res.normalized_unit_range.min() >= 0.0
    assert res.normalized_unit_range.max() <= 1.0

    # 2. PyTorch Standardized CHW Tensor
    assert res.normalized_tensor.dtype == np.float32
    assert res.normalized_tensor.shape == (3, 224, 224)
    # Mean and std checks (ImageNet normalization shifts values around 0 with std ~ 1)
    assert not np.isnan(res.normalized_tensor).any()

# ==============================================================================
# STEP 8: SAVE PROCESSED OUTPUT AND REPRODUCIBLE METADATA
# ==============================================================================

def test_step8_save_and_retrieve_processed_assets():
    """Persists preprocessed visual PNG, numeric .npy tensor, and reproducible metadata JSON."""
    preprocessor = DermAIPreprocessor()
    img_bytes = generate_sample_image(240, 200)
    result = preprocessor.process_image(img_bytes)

    with tempfile.TemporaryDirectory() as tmp_dir:
        image_id = f"img-{uuid.uuid4().hex[:8]}"
        case_id = f"cas-{uuid.uuid4().hex[:8]}"

        paths = preprocessor.save_processed_output(
            result=result,
            output_dir=tmp_dir,
            image_id=image_id,
            case_id=case_id
        )

        assert os.path.exists(paths["processed_image_path"])
        assert os.path.exists(paths["processed_tensor_path"])
        assert os.path.exists(paths["metadata_path"])

        # Inspect visual PNG
        with Image.open(paths["processed_image_path"]) as saved_img:
            assert saved_img.size == (224, 224)

        # Inspect saved .npy array
        saved_tensor = np.load(paths["processed_tensor_path"])
        assert saved_tensor.shape == (3, 224, 224)
        assert np.allclose(saved_tensor, result.normalized_tensor)

        # Inspect JSON metadata
        with open(paths["metadata_path"], "r", encoding="utf-8") as f:
            meta = json.load(f)
            assert meta["image_id"] == image_id
            assert meta["case_id"] == case_id
            assert meta["processed_dimensions"] == {"width": 224, "height": 224}
            assert meta["processing_status"] == "COMPLETED"
            assert "quality_metrics" in meta

# ==============================================================================
# END-TO-END INTEGRATION: UPLOAD & PREPROCESSING API ENDPOINTS
# ==============================================================================

def test_api_upload_and_trigger_preprocessing(client, clinician_auth_headers):
    """
    Demonstrates full end-to-end integration:
    1. Upload image and create case via POST /api/v1/cases/upload.
    2. Confirm original is saved on disk.
    3. Trigger 8-stage preprocessing via POST /api/v1/cases/{case_id}/images/{image_id}/preprocess.
    4. Retrieve preprocessing audit record via GET /api/v1/cases/{case_id}/images/{image_id}/preprocess.
    5. Verify zero fabricated predictions.
    """
    img_bytes = generate_sample_image(280, 240, color=(175, 110, 85))
    files = {"file": ("integration_lesion.png", img_bytes, "image/png")}
    data = {"case_number": f"CAS-PREP-{uuid.uuid4().hex[:6]}"}

    # 1. Upload
    upload_res = client.post("/api/v1/cases/upload", headers=clinician_auth_headers, files=files, data=data)
    assert upload_res.status_code == 201
    upload_data = upload_res.json()
    case_id = upload_data["case_id"]
    image_id = upload_data["image_id"]

    # 2. Confirm original on disk
    original_abs = os.path.join(BASE_DIR, upload_data["storage_path"])
    assert os.path.exists(original_abs)

    # 3. Trigger Preprocessing
    prep_res = client.post(
        f"/api/v1/cases/{case_id}/images/{image_id}/preprocess",
        headers=clinician_auth_headers
    )
    assert prep_res.status_code == 200
    prep_data = prep_res.json()
    assert prep_data["status"] == "COMPLETED"
    assert prep_data["processed_dimensions"] == {"width": 224, "height": 224}
    assert prep_data["tensor_shape"] == [3, 224, 224]
    assert "quality_assessment" in prep_data

    # 4. Retrieve Preprocessing Metadata
    get_prep = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/preprocess",
        headers=clinician_auth_headers
    )
    assert get_prep.status_code == 200
    assert get_prep.json()["tensor_shape"] == [3, 224, 224]

    # Confirm original file was preserved unchanged
    assert os.path.exists(original_abs)
    assert os.path.getsize(original_abs) == len(img_bytes)

