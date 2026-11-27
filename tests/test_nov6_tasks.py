"""
Unit and Integration Tests for Nov 6 Tasks:
1. Model packaging verification (model_package.json, checkpoint checksum, metadata).
2. Reusable inference function (predict_skin_lesion) with Top-3 output and error handling.
3. Verification of backend integration response schema.
"""

import json
import hashlib
from pathlib import Path
import pytest
import numpy as np
from PIL import Image

from models.inference import predict_skin_lesion, InferenceError, DermAIInferenceEngine


WORKSPACE_DIR = Path(__file__).resolve().parent.parent
MODEL_PACKAGE_PATH = WORKSPACE_DIR / "artifacts" / "models" / "model_package.json"
CHECKPOINT_PATH = WORKSPACE_DIR / "artifacts" / "models" / "mobilenet_v3_large_best.pt"
REAL_RESPONSE_PATH = WORKSPACE_DIR / "artifacts" / "models" / "real_backend_case_analysis_response.json"


def test_model_package_metadata_and_integrity():
    """Verify model package file exists, contains all required keys, and matches checkpoint SHA256."""
    assert MODEL_PACKAGE_PATH.exists(), f"Missing model package at {MODEL_PACKAGE_PATH}"
    with open(MODEL_PACKAGE_PATH, "r", encoding="utf-8") as f:
        pkg = json.load(f)

    meta = pkg["model_metadata"]
    assert meta["model_name"] == "mobilenet_v3_large"
    assert meta["model_version"] == "mobilenet_v3_large-v1.0.0"
    assert meta["checkpoint_filename"] == "mobilenet_v3_large_best.pt"

    arch = pkg["architecture"]
    assert arch["num_classes"] == 6
    assert arch["total_parameters"] == 4209782

    inp = pkg["input_specification"]
    assert inp["dimensions"]["channels"] == 3
    assert inp["dimensions"]["height"] == 224
    assert inp["dimensions"]["width"] == 224
    assert inp["normalization"]["mean"] == [0.485, 0.456, 0.406]
    assert inp["normalization"]["std"] == [0.229, 0.224, 0.225]

    # Verify class-to-index mapping
    mapping = pkg["class_mappings"]["class_to_index"]
    expected_classes = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
    for idx, c in enumerate(expected_classes):
        assert mapping[c] == idx

    # Verify checkpoint file exists and SHA256 checksum matches
    assert CHECKPOINT_PATH.exists(), f"Missing checkpoint at {CHECKPOINT_PATH}"
    hasher = hashlib.sha256()
    with open(CHECKPOINT_PATH, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    actual_sha = hasher.hexdigest()
    assert meta["checkpoint_sha256"] == actual_sha


def test_predict_skin_lesion_valid_image():
    """Verify predict_skin_lesion produces Top-3 predictions with valid class names and scores."""
    # Find a real image in the dataset
    img_candidates = list(WORKSPACE_DIR.glob("Padufes/**/*.png"))
    assert len(img_candidates) > 0, "No PAD-UFES images found"
    test_img_path = str(img_candidates[0])

    res = predict_skin_lesion(
        image_input=test_img_path,
        top_n=3,
        case_id="TEST-CASE-001"
    )

    assert res["status"] == "SUCCESS"
    assert res["case_id"] == "TEST-CASE-001"
    assert res["model_architecture"] == "mobilenet_v3_large"
    assert res["predicted_class"] in ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
    assert isinstance(res["predicted_class_name"], str)
    assert 0.0 <= res["confidence"] <= 1.0

    # Verify Top-3 structure
    top_3 = res["top_3_predictions"]
    assert len(top_3) == 3
    for i, item in enumerate(top_3):
        assert item["rank"] == i + 1
        assert item["class_name"] in ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
        assert 0.0 <= item["score"] <= 1.0
        assert item["score"] <= 1.0
    # Verify ranking is sorted descending
    assert top_3[0]["score"] >= top_3[1]["score"] >= top_3[2]["score"]

    # Verify all 6 class probabilities are returned
    all_probs = res["all_probabilities"]
    assert len(all_probs) == 6
    assert pytest.approx(sum(all_probs.values()), abs=1e-2) == 1.0


def test_predict_skin_lesion_input_types():
    """Verify predict_skin_lesion supports PIL Image, bytes, and numpy array inputs."""
    img_candidates = list(WORKSPACE_DIR.glob("Padufes/**/*.png"))
    test_img_path = img_candidates[0]

    # 1. PIL Image
    pil_img = Image.open(test_img_path)
    res_pil = predict_skin_lesion(image_input=pil_img, top_n=3)
    assert res_pil["status"] == "SUCCESS"

    # 2. Bytes
    with open(test_img_path, "rb") as f:
        raw_bytes = f.read()
    res_bytes = predict_skin_lesion(image_input=raw_bytes, top_n=3)
    assert res_bytes["status"] == "SUCCESS"

    # 3. Numpy array
    np_arr = np.array(pil_img)
    res_np = predict_skin_lesion(image_input=np_arr, top_n=3)
    assert res_np["status"] == "SUCCESS"


def test_predict_skin_lesion_invalid_input_error_handling():
    """Verify predict_skin_lesion handles corrupted bytes and invalid paths without crashing."""
    # Corrupted / random bytes
    corrupt_bytes = b"NOT_A_VALID_IMAGE_DATA_0123456789"
    res_corrupt = predict_skin_lesion(image_input=corrupt_bytes)
    assert res_corrupt["status"] == "FAILED"
    assert "error" in res_corrupt
    assert res_corrupt.get("predicted_class") is None

    # Non-existent file path
    res_missing = predict_skin_lesion(image_input="non_existent_file_path_12345.png")
    assert res_missing["status"] == "FAILED"
    assert "error" in res_missing


def test_backend_case_analysis_response_structure():
    """Verify the saved real backend response contains required clinical and inference fields."""
    assert REAL_RESPONSE_PATH.exists(), f"Missing real backend response at {REAL_RESPONSE_PATH}"
    with open(REAL_RESPONSE_PATH, "r", encoding="utf-8") as f:
        resp = json.load(f)

    # Required backend fields
    assert "case_id" in resp and len(resp["case_id"]) > 10
    assert "predicted_class" in resp and resp["predicted_class"] in ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
    assert "predicted_class_name" in resp
    assert "confidence" in resp and 0.0 <= resp["confidence"] <= 1.0
    assert "model_version" in resp and resp["model_version"] == "mobilenet_v3_large"
    assert resp["analysis_status"] == "ANALYZED"

    # Verify Top-3 predictions
    assert "top_3_predictions" in resp
    assert len(resp["top_3_predictions"]) == 3
    for p in resp["top_3_predictions"]:
        assert "rank" in p
        assert "class_name" in p
        assert "score" in p
