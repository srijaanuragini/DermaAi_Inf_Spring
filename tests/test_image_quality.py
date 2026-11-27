"""
DermAI Image Quality Assessment Test Suite
Verifies:
1. Technical validation (file existence, decoding, supported formats, empty/corrupt files).
2. Image quality metric extraction (resolution, blur score, brightness, dark/bright fractions, contrast).
3. Rule-based categorization ('good_quality', 'acceptable_quality', 'poor_quality', 'invalid').
4. Actionable messages ('PROCEED' vs 'RECAPTURE').
5. Prevention of poor-quality images from proceeding to AI disease prediction.
6. Module strictly assesses suitability without predicting disease.
"""

import io
import os
import pytest
import numpy as np
import cv2
from PIL import Image

from app.services.image_quality import (
    assess_image_quality,
    ImageQualityAssessor,
    QualityConfig,
    DEFAULT_QUALITY_CONFIG
)
from app.schemas.image_quality import ImageQualityResponse, ImageQualityMetrics


@pytest.fixture
def synthetic_good_image():
    """Generates a high-quality, sharp, well-exposed synthetic skin lesion photo."""
    # 512x512 with distinct texture/edges and balanced mid-tone brightness (around 120-140)
    img_arr = np.full((512, 512, 3), 140, dtype=np.uint8)
    # Add varied skin and lesion features (high contrast edges for sharp focus)
    cv2.circle(img_arr, (256, 256), 80, (80, 50, 40), -1)
    # Add fine texture noise to yield high Laplacian variance (> 150)
    noise = np.random.RandomState(42).randint(-30, 30, (512, 512, 3)).astype(np.int16)
    noisy_img = np.clip(img_arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return noisy_img


@pytest.fixture
def synthetic_blurred_image(synthetic_good_image):
    """Generates an image with severe motion/focus blur (Laplacian variance < 50)."""
    # Heavy Gaussian blur removes edges completely
    return cv2.GaussianBlur(synthetic_good_image, (45, 45), 15.0)


@pytest.fixture
def synthetic_dark_image():
    """Generates a severely underexposed image (mean brightness < 40)."""
    return np.full((300, 300, 3), 18, dtype=np.uint8)


@pytest.fixture
def synthetic_bright_image():
    """Generates a severely overexposed image with glare (mean brightness > 215)."""
    return np.full((300, 300, 3), 235, dtype=np.uint8)


@pytest.fixture
def synthetic_low_res_image():
    """Generates an image below minimum resolution (< 224x224)."""
    return np.full((128, 128, 3), 130, dtype=np.uint8)


# =========================================================================
# Requirement 1: Validate Image File
# =========================================================================

class TestRequirement1Validation:
    def test_file_not_found(self):
        result = assess_image_quality("non_existent_path_derm_12345.png")
        assert result["status"] == "invalid"
        assert result["is_valid"] is False
        assert "file_not_found" in result["issues"]
        assert result["actionable_recommendation"] == "RECAPTURE"

    def test_unsupported_format_extension(self, tmp_path):
        bad_file = tmp_path / "notes.txt"
        bad_file.write_text("This is not an image")
        result = assess_image_quality(str(bad_file))
        assert result["status"] == "invalid"
        assert result["is_valid"] is False
        assert "unsupported_format" in result["issues"]
        assert result["actionable_recommendation"] == "RECAPTURE"

    def test_empty_file_bytes(self):
        result = assess_image_quality(b"")
        assert result["status"] == "invalid"
        assert result["is_valid"] is False
        assert "empty_file" in result["issues"]
        assert result["actionable_recommendation"] == "RECAPTURE"

    def test_corrupted_image_bytes(self):
        corrupt_bytes = b"\x89PNG\r\n\x1a\nCorruptedGarbagePayloadNotValidImageData12345"
        result = assess_image_quality(corrupt_bytes)
        assert result["status"] == "invalid"
        assert result["is_valid"] is False
        assert "unreadable_image" in result["issues"]
        assert result["actionable_recommendation"] == "RECAPTURE"

    def test_file_size_exceeded(self):
        config = QualityConfig(max_file_size_bytes=1024)  # 1 KB limit
        large_bytes = b"0" * 2048
        result = assess_image_quality(large_bytes, config=config)
        assert result["status"] == "invalid"
        assert result["is_valid"] is False
        assert "file_size_exceeded" in result["issues"]


# =========================================================================
# Requirement 2: Measure Image Quality Metrics
# =========================================================================

class TestRequirement2Metrics:
    def test_metric_extraction_sanity(self, synthetic_good_image):
        result = assess_image_quality(synthetic_good_image)
        assert result["is_valid"] is True
        assert result["width"] == 512
        assert result["height"] == 512
        assert isinstance(result["blur_score"], float)
        assert result["blur_score"] > 50.0  # Sharp synthetic texture
        assert 0.0 <= result["brightness"] <= 255.0
        assert 0.0 <= result["dark_fraction"] <= 1.0
        assert 0.0 <= result["bright_fraction"] <= 1.0
        assert result["contrast"] > 0.0

    def test_pydantic_schema_serialization(self, synthetic_good_image):
        result = assess_image_quality(synthetic_good_image)
        response_model = ImageQualityResponse(**result)
        dump = response_model.model_dump()
        assert dump["status"] in ["good_quality", "acceptable_quality", "poor_quality", "invalid"]
        assert dump["actionable_recommendation"] in ["PROCEED", "RECAPTURE"]
        assert "melanoma" not in str(dump).lower()
        assert "carcinoma" not in str(dump).lower()


# =========================================================================
# Requirement 3: Quality Decision Rules & Statuses
# =========================================================================

class TestRequirement3DecisionRules:
    def test_good_quality_assignment(self, synthetic_good_image):
        result = assess_image_quality(synthetic_good_image)
        assert result["status"] == "good_quality"
        assert result["actionable_recommendation"] == "PROCEED"
        assert len(result["issues"]) == 0

    def test_low_resolution_poor_quality(self, synthetic_low_res_image):
        result = assess_image_quality(synthetic_low_res_image)
        assert result["status"] == "poor_quality"
        assert "low_resolution" in result["issues"]
        assert result["actionable_recommendation"] == "RECAPTURE"

    def test_severe_blur_poor_quality(self, synthetic_blurred_image):
        result = assess_image_quality(synthetic_blurred_image)
        assert result["status"] == "poor_quality"
        assert "possible_blur" in result["issues"]
        assert result["actionable_recommendation"] == "RECAPTURE"
        assert result["blur_score"] < DEFAULT_QUALITY_CONFIG.min_blur_score

    def test_underexposure_poor_quality(self, synthetic_dark_image):
        result = assess_image_quality(synthetic_dark_image)
        assert result["status"] == "poor_quality"
        assert "possible_underexposure" in result["issues"]
        assert result["actionable_recommendation"] == "RECAPTURE"

    def test_overexposure_poor_quality(self, synthetic_bright_image):
        result = assess_image_quality(synthetic_bright_image)
        assert result["status"] == "poor_quality"
        assert "possible_overexposure" in result["issues"]
        assert result["actionable_recommendation"] == "RECAPTURE"

    def test_acceptable_quality_minor_issue(self):
        # Image with adequate resolution and exposure, but slight contrast or borderline blur
        # 300x300, flat texture but slight gradient: contrast between 10 and 20, blur between 50 and 100
        x = np.linspace(90, 140, 300, dtype=np.uint8)
        smooth_grad = np.repeat(x[:, np.newaxis], 300, axis=1)
        smooth_bgr = cv2.cvtColor(smooth_grad, cv2.COLOR_GRAY2BGR)
        # Custom config where warning_blur_score = 100 and image blur is ~0, but let's test directly with custom config
        custom_cfg = QualityConfig(min_blur_score=0.0, warning_blur_score=50.0, min_contrast=25.0)
        result = assess_image_quality(smooth_bgr, config=custom_cfg)
        assert result["status"] == "acceptable_quality"
        assert result["actionable_recommendation"] == "PROCEED"
        assert "low_contrast" in result["issues"] or "borderline_sharpness" in result["issues"]

    def test_padufes_real_clinical_image(self):
        """Tests assessment on a real clinical smartphone skin lesion photograph from PAD-UFES-20."""
        real_img_path = "Padufes/imgs_part_1/imgs_part_1/PAT_1516_1765_530.png"
        if os.path.exists(real_img_path):
            result = assess_image_quality(real_img_path)
            assert result["is_valid"] is True
            assert result["status"] in ["good_quality", "acceptable_quality"]
            assert result["actionable_recommendation"] == "PROCEED"
            assert result["width"] >= 224
            assert result["height"] >= 224


# =========================================================================
# Requirement 4: Prevent Poor Quality from Proceeding to Disease Prediction
# =========================================================================

class TestRequirement4ClinicalSafetyGate:
    def test_api_quality_check_endpoint(self, client, clinician_auth_headers, synthetic_good_image):
        """Validates POST /api/v1/images/quality-check standalone assessment."""
        success, encoded = cv2.imencode(".png", synthetic_good_image)
        assert success
        buf = encoded.tobytes()

        resp = client.post(
            "/api/v1/images/quality-check",
            files={"file": ("good_skin.png", buf, "image/png")},
            headers=clinician_auth_headers
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "good_quality"
        assert data["actionable_recommendation"] == "PROCEED"
        assert data["is_valid"] is True

    def test_api_quality_check_blurred_rejection(self, client, clinician_auth_headers, synthetic_blurred_image):
        """Validates that a blurred image receives RECAPTURE recommendation."""
        success, encoded = cv2.imencode(".png", synthetic_blurred_image)
        assert success
        buf = encoded.tobytes()

        resp = client.post(
            "/api/v1/images/quality-check",
            files={"file": ("blurred_skin.png", buf, "image/png")},
            headers=clinician_auth_headers
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "poor_quality"
        assert data["actionable_recommendation"] == "RECAPTURE"
        assert "possible_blur" in data["issues"]

    def test_safety_gate_blocks_poor_quality_in_analyze_case(
        self,
        client,
        clinician_auth_headers,
        synthetic_blurred_image
    ):
        """
        Critical Clinical Safety Check:
        Verifies that when a case has a poor_quality image (e.g. heavily blurred),
        calling POST /api/v1/cases/{case_id}/analyze refuses to run disease inference,
        raises HTTP 422, and requires image recapture.
        """
        success, encoded = cv2.imencode(".png", synthetic_blurred_image)
        assert success
        buf = encoded.tobytes()

        # 1. Create a case with blurred image
        upload_resp = client.post(
            "/api/v1/cases/upload",
            files={"file": ("blurred_lesion.png", buf, "image/png")},
            data={"anatomical_region": "ARM", "patient_pseudo_id": "PAT_TEST_BLUR"},
            headers=clinician_auth_headers
        )
        assert upload_resp.status_code == 201
        case_id = upload_resp.json()["case_id"]

        # 2. Attempt to trigger AI disease prediction
        analyze_resp = client.post(
            f"/api/v1/cases/{case_id}/analyze",
            headers=clinician_auth_headers
        )

        # 3. Must be blocked with HTTP 422 Unprocessable Entity
        assert analyze_resp.status_code == 422
        detail = analyze_resp.json()["detail"]
        assert "Image quality is insufficient" in detail
        assert "possible_blur" in detail
        assert "recapture" in detail.lower()


# =========================================================================
# Separation of Concerns: No Disease Classification in Quality Module
# =========================================================================

class TestSeparationOfConcerns:
    def test_no_disease_prediction_in_output(self, synthetic_good_image):
        result = assess_image_quality(synthetic_good_image)
        keys = set(result.keys())
        # Assure disease prediction terms are strictly absent
        forbidden_keys = {
            "prediction", "disease", "predicted_class", "diagnosis",
            "malignancy_risk", "melanoma", "carcinoma", "probabilities"
        }
        intersection = keys.intersection(forbidden_keys)
        assert len(intersection) == 0, f"Quality module illegally returned disease keys: {intersection}"

