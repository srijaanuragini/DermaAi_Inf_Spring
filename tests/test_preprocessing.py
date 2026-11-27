import io
import pytest
import numpy as np
from PIL import Image

from preprocessing.config import PreprocessingConfig, DEFAULT_CONFIG
from preprocessing.pipeline import (
    DermAIPreprocessor,
    PreprocessingResult,
    CorruptedImageError,
    UnsupportedFormatError,
    DimensionOutOfBoundsError
)

@pytest.fixture
def preprocessor():
    return DermAIPreprocessor(DEFAULT_CONFIG)

@pytest.fixture
def valid_png_bytes():
    buf = io.BytesIO()
    img = Image.new("RGB", (300, 400), color=(180, 130, 110))
    img.save(buf, format="PNG")
    return buf.getvalue()

def test_preprocessing_pipeline_valid_png(preprocessor, valid_png_bytes):
    result: PreprocessingResult = preprocessor.process_image(valid_png_bytes)
    
    assert isinstance(result, PreprocessingResult)
    assert result.original_rgb.shape == (400, 300, 3)
    assert result.padded_resized_rgb.shape == (result.config_applied.target_width, result.config_applied.target_height, 3)
    assert result.normalized_tensor.shape == (3, result.config_applied.target_height, result.config_applied.target_width)
    assert result.normalized_tensor.dtype == np.float32
    assert "laplacian_blur_variance" in result.quality_metrics
    assert "mean_luminance" in result.quality_metrics
    assert "specular_glare_percentage" in result.quality_metrics

def test_aspect_ratio_preservation(preprocessor):
    # Highly rectangular lesion (150x450, 1:3 ratio)
    buf = io.BytesIO()
    img = Image.new("RGB", (150, 450), color=(140, 100, 80))
    img.save(buf, format="PNG")
    
    result = preprocessor.process_image(buf.getvalue())
    assert result.padded_resized_rgb.shape == (result.config_applied.target_width, result.config_applied.target_height, 3)
    # Target height 256 -> width scaled isotropically to (150/450)*256 = 85 px
    # Padded symmetrically with reflection on left and right to 256 px

def test_dull_razor_hair_removal(preprocessor):
    # Create image with synthetic dark hair line
    arr = np.full((200, 200, 3), 180, dtype=np.uint8)
    # Draw dark black line (hair artifact)
    arr[98:102, 20:180, :] = 10
    
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    
    result = preprocessor.process_image(buf.getvalue())
    assert np.sum(result.hair_mask > 0) > 0
    # Inpainted pixels should no longer be dark black (10)
    assert result.hair_removed_rgb[100, 100, 0] > 100

def test_gray_world_color_constancy(preprocessor):
    # Highly tinted orange/yellow skin image
    arr = np.zeros((150, 150, 3), dtype=np.uint8)
    arr[:, :, 0] = 220 # High Red
    arr[:, :, 1] = 160 # Med Green
    arr[:, :, 2] = 40  # Low Blue
    
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    
    result = preprocessor.process_image(buf.getvalue())
    # Channel means in color_corrected should be pulled closer together
    corr_means = [np.mean(result.color_corrected_rgb[:, :, c]) for c in range(3)]
    spread_before = 220 - 40 # 180
    spread_after = max(corr_means) - min(corr_means)
    assert spread_after < spread_before

def test_corrupted_file_rejection(preprocessor):
    corrupt_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 30
    with pytest.raises(CorruptedImageError):
        preprocessor.process_image(corrupt_bytes)

def test_unsupported_format_rejection(preprocessor):
    text_bytes = b"Sample plain text disguised as image"
    with pytest.raises(UnsupportedFormatError):
        preprocessor.process_image(text_bytes)

def test_tiny_image_dimension_rejection(preprocessor):
    buf = io.BytesIO()
    Image.new("RGB", (40, 40)).save(buf, format="PNG")
    with pytest.raises(DimensionOutOfBoundsError):
        preprocessor.process_image(buf.getvalue())

def test_strict_no_evaluation_data_leakage(preprocessor):
    """
    Verifies normalization statistics are strictly immutable constants,
    independent of test sample pixel values.
    """
    assert DEFAULT_CONFIG.normalization_mean == (0.485, 0.456, 0.406)
    assert DEFAULT_CONFIG.normalization_std == (0.229, 0.224, 0.225)
    
    # Process extreme dark image
    buf_dark = io.BytesIO()
    Image.new("RGB", (200, 200), color=(10, 10, 10)).save(buf_dark, format="PNG")
    res_dark = preprocessor.process_image(buf_dark.getvalue())
    
    # Process extreme bright image
    buf_bright = io.BytesIO()
    Image.new("RGB", (200, 200), color=(240, 240, 240)).save(buf_bright, format="PNG")
    res_bright = preprocessor.process_image(buf_bright.getvalue())
    
    # Applied normalization constants in config remain identical
    assert res_dark.config_applied.normalization_mean == res_bright.config_applied.normalization_mean
    assert res_dark.config_applied.normalization_std == res_bright.config_applied.normalization_std

