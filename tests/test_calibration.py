"""
DermAI Confidence Calibration & Top-N Prediction Test Suite
Verifies:
1. Top-N prediction generation (supporting Top-3 and Top-5).
2. Verification of class-to-index mapping.
3. Temperature scaling fitting (T > 0, monotonicity preservation).
4. Expected Calibration Error (ECE), MCE, and Brier Score computation.
5. Saving of model version and UTC inference timestamp.
6. Clear distinction between raw model scores and clinically calibrated probabilities.
"""

import os
from pathlib import Path
import pytest
import numpy as np
import torch
import torch.nn.functional as F

from models.inference import get_top_predictions, DermAIInferenceEngine
from models.calibration import TemperatureScaler, compute_calibration_metrics
from models.classifiers import CLASS_NAMES

ARTIFACTS_MODELS_DIR = Path(__file__).resolve().parent.parent / "artifacts" / "models"


class TestTopNPredictions:
    def test_top_3_predictions_structure(self):
        # 6 class logits
        logits = torch.tensor([[2.5, 0.1, -1.0, 3.2, 0.5, -0.2]])
        top_3 = get_top_predictions(logits, CLASS_NAMES, top_n=3)

        assert len(top_3) == 3
        # Class at index 3 (NEV) has highest logit (3.2), then index 0 (ACK) with 2.5
        assert top_3[0]["class_name"] == "NEV"
        assert top_3[0]["rank"] == 1
        assert top_3[1]["class_name"] == "ACK"
        assert top_3[1]["rank"] == 2
        assert "full_name" in top_3[0]
        assert "score" in top_3[0]
        assert "percentage" in top_3[0]
        assert top_3[0]["score"] > top_3[1]["score"] > top_3[2]["score"]

    def test_top_5_predictions_structure(self):
        logits = torch.tensor([[2.5, 0.1, -1.0, 3.2, 0.5, -0.2]])
        top_5 = get_top_predictions(logits, CLASS_NAMES, top_n=5)

        assert len(top_5) == 5
        assert [item["rank"] for item in top_5] == [1, 2, 3, 4, 5]
        # Probabilities should sum to approximately <= 1.0
        total_prob = sum(item["score"] for item in top_5)
        assert 0.8 <= total_prob <= 1.0


class TestTemperatureScaling:
    def test_temperature_scaling_preserves_argmax(self):
        """Temperature scaling is strictly monotonic and never changes the predicted class."""
        scaler = TemperatureScaler(init_temperature=1.8)
        logits = torch.tensor([[1.2, 3.8, 0.4, 2.1, -0.5, 1.0]])

        orig_pred = torch.argmax(logits, dim=1).item()
        scaled_logits = scaler(logits)
        scaled_pred = torch.argmax(scaled_logits, dim=1).item()

        assert orig_pred == scaled_pred

    def test_temperature_scaling_softens_overconfidence(self):
        """T > 1.0 reduces peak confidence and spreads entropy."""
        scaler = TemperatureScaler(init_temperature=2.0)
        logits = torch.tensor([[0.0, 5.0, 0.0, 0.0, 0.0, 0.0]])

        raw_probs = F.softmax(logits, dim=1)
        scaled_probs = F.softmax(scaler(logits), dim=1)

        raw_conf = torch.max(raw_probs).item()
        scaled_conf = torch.max(scaled_probs).item()

        assert scaled_conf < raw_conf


class TestCalibrationMetrics:
    def test_perfect_calibration_gives_zero_ece(self):
        """When accuracy equals confidence across all bins, ECE must be zero."""
        # 10 samples with confidence 1.0 and 100% accuracy
        probs = np.zeros((10, 6))
        probs[:, 0] = 1.0
        labels = np.zeros(10, dtype=int)

        metrics = compute_calibration_metrics(probs, labels, num_bins=10)
        assert metrics["ece"] == 0.0
        assert metrics["mce"] == 0.0
        assert metrics["top1_accuracy"] == 1.0

    def test_overconfident_model_has_positive_ece(self):
        """When model is 100% confident but only 50% accurate, ECE is positive."""
        probs = np.zeros((10, 6))
        probs[:, 0] = 1.0
        # Only 5 are actually class 0; other 5 are class 1
        labels = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

        metrics = compute_calibration_metrics(probs, labels, num_bins=10)
        assert metrics["ece"] > 0.40
        assert metrics["brier_score"] > 0.0


class TestInferenceIntegration:
    def test_inference_returns_calibrated_and_top_n_fields(self):
        ckpt_path = ARTIFACTS_MODELS_DIR / "mobilenet_v3_large_best.pt"
        if not ckpt_path.exists():
            pytest.skip("Checkpoint not present.")

        engine = DermAIInferenceEngine(ckpt_path)

        # Create dummy image
        img = np.full((256, 256, 3), 140, dtype=np.uint8)
        import cv2
        cv2.circle(img, (128, 128), 50, (60, 40, 30), -1)

        res = engine.predict(img)

        # Check top-3 and top-5
        assert "top_3_predictions" in res
        assert len(res["top_3_predictions"]) == 3
        assert "top_5_predictions" in res
        assert len(res["top_5_predictions"]) == 5

        # Check calibrated confidence
        assert "calibrated_confidence" in res
        assert "temperature" in res
        assert res["temperature"] > 0.0

        # Check model version and timestamp
        assert "model_version" in res["model_metadata"]
        assert "inference_timestamp" in res["model_metadata"]
        assert "T" in res["model_metadata"]["inference_timestamp"]  # ISO format

        # Check class index mapping
        assert "class_index_mapping" in res
        assert res["class_index_mapping"]["0"] == "ACK"
        assert res["class_index_mapping"]["1"] == "BCC"

        # Check clinical disclaimer
        assert "clinical_disclaimer" in res
        assert "Notice" in res["clinical_disclaimer"]

