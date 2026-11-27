"""
Tests for DermAI Real Inference Engine (Task 5)
Verifies:
1. Valid images produce real, un-fabricated predictions with normalized probabilities.
2. Predictions, probabilities, and model version strictly originate from loaded weights.
3. Unsupported file formats, non-existent files, and empty files raise explicit InferenceErrors.
4. Corrupted bytes fail cleanly without returning fabricated predictions or false success.
"""

import os
import sys
import tempfile
from pathlib import Path
import pytest
import numpy as np
from PIL import Image

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from models.inference import DermAIInferenceEngine, InferenceError, CLASS_NAMES
from models.classifiers import NUM_CLASSES

ARTIFACTS_MODELS_DIR = WORKSPACE_DIR / "artifacts" / "models"
PADUFES_DIR = WORKSPACE_DIR / "Padufes"


@pytest.fixture(scope="module")
def checkpoint_path():
    """Finds an available trained checkpoint for testing."""
    candidates = [
        ARTIFACTS_MODELS_DIR / "mobilenet_v3_large_best.pt",
        ARTIFACTS_MODELS_DIR / "efficientnet_b0_best.pt",
        ARTIFACTS_MODELS_DIR / "config_a_lr_3e4_best.pt",
        ARTIFACTS_MODELS_DIR / "resnet18_baseline.pt"
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    pytest.skip("No trained checkpoint found in artifacts/models to test inference.")


@pytest.fixture(scope="module")
def sample_valid_image():
    """Locates a real clinical image from PAD-UFES-20."""
    import glob
    matches = glob.glob(str(PADUFES_DIR / "imgs_part_*" / "**" / "*.png"), recursive=True)
    if matches:
        return matches[0]
    # Fallback: create a temporary valid synthetic image
    temp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    img = Image.new("RGB", (256, 256), color=(200, 150, 130))
    img.save(temp.name)
    return temp.name


def test_inference_initialization(checkpoint_path):
    """Verifies engine successfully loads checkpoint and sets eval mode."""
    engine = DermAIInferenceEngine(checkpoint_path)
    assert engine.model is not None
    assert not engine.model.training
    assert len(engine.class_names) == NUM_CLASSES
    assert engine.model_name in ["resnet18", "mobilenet_v2", "mobilenet_v3_large", "efficientnet_b0"]


def test_valid_image_inference(checkpoint_path, sample_valid_image):
    """Verifies that a valid image yields genuine class predictions and calibrated probabilities."""
    engine = DermAIInferenceEngine(checkpoint_path)
    result = engine.predict(sample_valid_image)

    # 1. Verification of top-level response structure
    assert result["success"] is True
    assert result["predicted_class"] in CLASS_NAMES
    assert isinstance(result["predicted_class_name"], str)
    assert 0.0 <= result["confidence"] <= 1.0

    # 2. Probability distribution integrity
    probs = result["class_probabilities"]
    assert len(probs) == NUM_CLASSES
    prob_sum = sum(probs.values())
    assert abs(prob_sum - 1.0) < 0.01, f"Probabilities must sum to 1.0, got {prob_sum}"

    # 3. Model metadata strictly non-fabricated
    meta = result["model_metadata"]
    assert meta["model_name"] == engine.model_name
    assert meta["checkpoint_file"] == checkpoint_path.name
    assert meta["device"] in ["cpu", "cuda"]

    # 4. Preprocessing details present
    prep = result["preprocessing_details"]
    assert len(prep["original_dimensions"]) == 2
    assert prep["processed_dimensions"] == [224, 224]
    assert prep["blur_laplacian_score"] > 0


def test_invalid_and_corrupt_inputs(checkpoint_path):
    """Verifies that invalid or corrupted inputs fail gracefully without fabricated predictions."""
    engine = DermAIInferenceEngine(checkpoint_path)

    # A. Non-existent file
    with pytest.raises(InferenceError, match="does not exist"):
        engine.predict("non_existent_lesion_file_99999.png")

    # B. Unsupported file extension
    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
        f.write(b"This is a text file, not a dermoscopy image.")
        txt_path = f.name
    with pytest.raises(InferenceError, match="Unsupported file extension"):
        engine.predict(txt_path)

    # C. Completely empty file (0 bytes)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        empty_path = f.name
    with pytest.raises(InferenceError, match="empty"):
        engine.predict(empty_path)

    # D. Corrupted / truncated image bytes
    corrupt_bytes = b"PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + b"\xff" * 50
    with pytest.raises(InferenceError, match="validation/preprocessing failed"):
        engine.predict(corrupt_bytes)


def test_in_memory_pil_and_bytes_inputs(checkpoint_path):
    """Verifies engine accepts PIL Image and raw bytes directly."""
    engine = DermAIInferenceEngine(checkpoint_path)

    # In-memory PIL Image
    pil_img = Image.new("RGB", (300, 300), color=(180, 120, 100))
    res_pil = engine.predict(pil_img)
    assert res_pil["success"] is True
    assert res_pil["predicted_class"] in CLASS_NAMES

    # In-memory valid bytes
    import io
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG")
    res_bytes = engine.predict(buf.getvalue())
    assert res_bytes["success"] is True
    assert res_bytes["predicted_class"] in CLASS_NAMES

