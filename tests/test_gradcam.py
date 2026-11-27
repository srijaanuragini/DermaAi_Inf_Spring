"""
DermAI Grad-CAM Explainability Test Suite
Verifies:
1. Target convolutional layer selection (model.backbone.features[-1]).
2. Grad-CAM forward/backward hook registration and gradient backpropagation.
3. Heatmap normalization and RGB/BGR color ordering preservation.
4. 3-panel visualization generation (Original | Heatmap | Overlay).
5. Heatmaps dynamically change across different input images.
6. Heatmaps are non-blank, non-saturated, and remain spatially aligned.
"""

import os
from pathlib import Path
import pytest
import numpy as np
import cv2
import torch
from PIL import Image

from models.gradcam import (
    overlay_gradcam,
    GradCAMExplainer,
    generate_gradcam_triple
)
from models.classifiers import create_classifier, CLASS_NAMES

ARTIFACTS_MODELS_DIR = Path(__file__).resolve().parent.parent / "artifacts" / "models"


@pytest.fixture
def synthetic_lesion_image():
    """Creates a 300x300 RGB synthetic lesion image."""
    img = np.full((300, 300, 3), 160, dtype=np.uint8)
    cv2.circle(img, (150, 150), 60, (50, 35, 25), -1)
    noise = np.random.RandomState(42).randint(-15, 15, (300, 300, 3)).astype(np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


@pytest.fixture
def second_synthetic_image():
    """Creates an alternate 300x300 RGB image with an off-center lesion to verify dynamic change."""
    img = np.full((300, 300, 3), 140, dtype=np.uint8)
    cv2.circle(img, (80, 80), 40, (30, 20, 15), -1)
    noise = np.random.RandomState(99).randint(-15, 15, (300, 300, 3)).astype(np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


class TestOverlayGradCAM:
    def test_overlay_gradcam_dimensions_and_types(self, synthetic_lesion_image):
        dummy_cam = np.random.rand(300, 300).astype(np.float32)
        overlay, heatmap_rgb = overlay_gradcam(synthetic_lesion_image, dummy_cam, alpha=0.6, beta=0.4)

        assert overlay.shape == (300, 300, 3)
        assert heatmap_rgb.shape == (300, 300, 3)
        assert overlay.dtype == np.uint8
        assert heatmap_rgb.dtype == np.uint8

    def test_color_channel_preservation(self, synthetic_lesion_image):
        """Verifies RGB skin tones do not turn blue after colormap overlay."""
        dummy_cam = np.zeros((300, 300), dtype=np.float32)
        overlay, heatmap_rgb = overlay_gradcam(synthetic_lesion_image, dummy_cam, alpha=1.0, beta=0.0)
        # With beta=0, overlay should exactly equal original image
        np.testing.assert_array_equal(overlay, synthetic_lesion_image)


class TestGradCAMExplainer:
    def test_explainer_target_layer_resolution(self):
        ckpt_path = ARTIFACTS_MODELS_DIR / "mobilenet_v3_large_best.pt"
        if not ckpt_path.exists():
            pytest.skip("Checkpoint not found.")

        explainer = GradCAMExplainer(ckpt_path)
        assert "features[-1]" in explainer.target_layer_name
        assert explainer.model_name == "mobilenet_v3_large"
        explainer.close()

    def test_generate_explanation_output_structure(self, synthetic_lesion_image):
        ckpt_path = ARTIFACTS_MODELS_DIR / "mobilenet_v3_large_best.pt"
        if not ckpt_path.exists():
            pytest.skip("Checkpoint not found.")

        explainer = GradCAMExplainer(ckpt_path)
        res = explainer.generate_explanation(synthetic_lesion_image)

        assert "predicted_class" in res
        assert res["predicted_class"] in CLASS_NAMES
        assert "confidence" in res
        assert 0.0 <= res["confidence"] <= 1.0
        assert "heatmap_diagnostics" in res
        assert res["heatmap_diagnostics"]["resolution"] == [300, 300]
        assert not res["heatmap_diagnostics"]["is_blank"]
        assert not res["heatmap_diagnostics"]["is_saturated"]
        assert res["raw_heatmap"].shape == (300, 300)
        assert res["overlay_rgb"].shape == (300, 300, 3)
        explainer.close()

    def test_heatmaps_change_dynamically_across_different_images(
        self,
        synthetic_lesion_image,
        second_synthetic_image
    ):
        """Verifies heatmaps are not hardcoded and change based on image input."""
        ckpt_path = ARTIFACTS_MODELS_DIR / "mobilenet_v3_large_best.pt"
        if not ckpt_path.exists():
            pytest.skip("Checkpoint not found.")

        explainer = GradCAMExplainer(ckpt_path)
        res1 = explainer.generate_explanation(synthetic_lesion_image)
        res2 = explainer.generate_explanation(second_synthetic_image)

        # Difference between raw heatmaps should be strictly positive
        diff = np.abs(res1["raw_heatmap"] - res2["raw_heatmap"])
        assert np.mean(diff) > 0.05
        explainer.close()

    def test_generate_gradcam_triple_panel(self, synthetic_lesion_image):
        ckpt_path = ARTIFACTS_MODELS_DIR / "mobilenet_v3_large_best.pt"
        if not ckpt_path.exists():
            pytest.skip("Checkpoint not found.")

        explainer = GradCAMExplainer(ckpt_path)
        res = explainer.generate_explanation(synthetic_lesion_image)
        triple = generate_gradcam_triple(res)

        assert triple.ndim == 3
        # 3 panels of 320x320 horizontally stacked
        assert triple.shape == (320, 320 * 3, 3)
        explainer.close()

