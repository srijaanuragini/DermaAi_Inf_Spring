"""
DermAI Lesion Localization Test Suite
Verifies:
1. Dataset annotation audit (documents missing bounding boxes and pixel masks).
2. Grad-CAM class activation mapping from convolutional backbones.
3. Weakly-supervised bounding box extraction [x_min, y_min, x_max, y_max].
4. Binary lesion segmentation mask extraction.
5. Localization energy metrics (energy inside box vs total).
6. Multi-panel visual comparison rendering.
"""

import os
import pytest
import numpy as np
import cv2
import torch
from pathlib import Path
from PIL import Image

from models.localization import (
    DatasetAnnotationAudit,
    DermAILocalizationEngine,
    create_localization_engine_from_checkpoint,
    render_localization_panel,
    resolve_padufes_image_path
)
from models.classifiers import CLASS_NAMES, create_classifier

ARTIFACTS_MODELS_DIR = Path(__file__).resolve().parent.parent / "artifacts" / "models"


@pytest.fixture
def synthetic_skin_image():
    """Generates synthetic image with centered circular dark lesion and texture."""
    img = np.full((300, 300, 3), 150, dtype=np.uint8)
    cv2.circle(img, (150, 150), 55, (60, 40, 30), -1)
    noise = np.random.RandomState(42).randint(-20, 20, (300, 300, 3)).astype(np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


@pytest.fixture
def dummy_engine():
    """Creates an engine with an initialized MobileNetV3-Large model."""
    model = create_classifier("mobilenet_v3_large", num_classes=6, pretrained=False)
    engine = DermAILocalizationEngine(model, model_name="mobilenet_v3_large")
    yield engine
    engine.close()


class TestDatasetAnnotationAudit:
    def test_audit_flags_missing_spatial_annotations(self):
        audit = DatasetAnnotationAudit.audit_padufes()
        assert audit["dataset_name"] == "PAD-UFES-20"
        assert audit["total_samples"] == 2298
        assert audit["image_level_diagnostic_labels"] is True
        assert audit["bounding_box_coordinates"] is False
        assert audit["pixel_level_segmentation_masks"] is False
        assert "Weakly Supervised Object Localization" in audit["feasible_approach"]


class TestGradCAMLocalization:
    def test_localization_output_structure(self, dummy_engine, synthetic_skin_image):
        res = dummy_engine.localize(synthetic_skin_image)
        assert "predicted_class" in res
        assert res["predicted_class"] in CLASS_NAMES
        assert 0.0 <= res["confidence"] <= 1.0
        assert res["original_dimensions"] == [300, 300]
        assert "bbox" in res
        assert len(res["bbox"]) == 4
        assert "bbox_normalized" in res
        assert len(res["bbox_normalized"]) == 4

    def test_bounding_box_within_image_bounds(self, dummy_engine, synthetic_skin_image):
        res = dummy_engine.localize(synthetic_skin_image)
        bbox = res["bbox"]
        x1, y1, x2, y2 = bbox
        assert 0 <= x1 < x2 <= 300
        assert 0 <= y1 < y2 <= 300
        assert 0.0 < res["area_ratio"] <= 1.0

    def test_normalized_bounding_box_coordinates(self, dummy_engine, synthetic_skin_image):
        res = dummy_engine.localize(synthetic_skin_image)
        norm_box = res["bbox_normalized"]
        assert all(0.0 <= coord <= 1.0 for coord in norm_box)
        assert norm_box[0] < norm_box[2]
        assert norm_box[1] < norm_box[3]

    def test_heatmap_properties(self, dummy_engine, synthetic_skin_image):
        res = dummy_engine.localize(synthetic_skin_image)
        heatmap = res["heatmap"]
        assert heatmap.shape == (300, 300)
        assert 0.0 <= np.min(heatmap)
        assert np.max(heatmap) <= 1.0
        assert 0.0 < res["energy_inside_box"] <= 1.0

    def test_binary_mask_properties(self, dummy_engine, synthetic_skin_image):
        res = dummy_engine.localize(synthetic_skin_image)
        mask = res["mask"]
        assert mask.shape == (300, 300)
        unique_vals = set(np.unique(mask))
        assert unique_vals.issubset({0, 255})

    def test_render_localization_panel(self, dummy_engine, synthetic_skin_image):
        res = dummy_engine.localize(synthetic_skin_image)
        panel = render_localization_panel(res)
        assert panel.ndim == 3
        assert panel.shape[2] == 3
        # 4 panels of 320x320 horizontally stacked
        assert panel.shape[1] == 320 * 4
        assert panel.shape[0] == 320

    def test_real_checkpoint_localization(self):
        ckpt_path = ARTIFACTS_MODELS_DIR / "mobilenet_v3_large_best.pt"
        if ckpt_path.exists():
            engine = create_localization_engine_from_checkpoint(ckpt_path)
            # Create a 256x256 test image
            img = np.full((256, 256, 3), 130, dtype=np.uint8)
            cv2.circle(img, (128, 128), 40, (50, 30, 20), -1)
            res = engine.localize(img)
            assert res["predicted_class"] in CLASS_NAMES
            assert res["energy_inside_box"] > 0.40
            engine.close()

