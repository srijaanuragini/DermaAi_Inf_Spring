"""
Automated Test Suite for Model Architecture, Training Pipeline, Evaluation, and Detection Prototypes:
- Verifies ResNet-18 baseline and MobileNet-V2 model creation and parameter counts
- Verifies forward pass, logits dimensions, and class weights
- Verifies Grad-CAM feature map extraction and bounding box derivation
- Verifies annotation audit accuracy for PAD-UFES-20
"""

import os
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from models.classifiers import create_classifier, DermAIResNet18, DermAIMobileNetV2, CLASS_NAMES, NUM_CLASSES
from models.train import compute_class_weights
from detection.lesion_detection import audit_padufes_annotations, GradCAMLocalizer, MorphologicalLesionSegmenter

WORKSPACE_DIR = Path(__file__).resolve().parent.parent


def test_resnet18_baseline_architecture():
    """Verify ResNet-18 baseline model properties, input/output dimensions, and parameter counts."""
    model = create_classifier("resnet18", pretrained=False)
    assert isinstance(model, DermAIResNet18)
    assert model.num_classes == 6

    # Test forward pass with synthetic batch (4, 3, 224, 224)
    x = torch.randn(4, 3, 224, 224)
    out = model(x)
    assert out.shape == (4, 6), f"Expected logits shape (4, 6), got {out.shape}"

    # Verify parameter counts
    params = model.get_parameter_counts()
    assert params["total_parameters"] == 11179590
    assert params["trainable_parameters"] == 11179590

    # Test backbone freezing
    model.freeze_backbone()
    frozen_params = model.get_parameter_counts()
    assert frozen_params["trainable_parameters"] < params["total_parameters"]
    assert frozen_params["trainable_parameters"] == (512 * 6 + 6) # FC layer params


def test_mobilenetv2_comparison_architecture():
    """Verify MobileNet-V2 architecture properties, input/output dimensions, and parameter counts."""
    model = create_classifier("mobilenet_v2", pretrained=False)
    assert isinstance(model, DermAIMobileNetV2)
    assert model.num_classes == 6

    x = torch.randn(4, 3, 224, 224)
    out = model(x)
    assert out.shape == (4, 6), f"Expected logits shape (4, 6), got {out.shape}"

    params = model.get_parameter_counts()
    assert params["total_parameters"] == 2231558
    assert params["trainable_parameters"] == 2231558

    # Verify MobileNet-V2 is significantly lighter than ResNet-18
    assert params["total_parameters"] < 11179590 / 4


def test_balanced_class_weights_computation():
    """Verify class weights inversely balance class frequencies."""
    dummy_df = pd.DataFrame({
        "diagnostic": ["BCC"] * 50 + ["ACK"] * 30 + ["MEL"] * 5 + ["NEV"] * 10 + ["SCC"] * 8 + ["SEK"] * 12
    })
    weights = compute_class_weights(dummy_df, CLASS_NAMES)
    assert weights.shape == (6,)
    
    # MEL (rarest) must have highest weight, BCC (most frequent) lowest weight
    mel_idx = CLASS_NAMES.index("MEL")
    bcc_idx = CLASS_NAMES.index("BCC")
    assert weights[mel_idx] > weights[bcc_idx]


def test_padufes_annotation_audit():
    """Verify annotation audit accurately reflects the absence of masks and bounding boxes."""
    audit = audit_padufes_annotations()
    assert audit["pixel_segmentation_masks_exist"] is False
    assert audit["bounding_box_coordinates_exist"] is False
    assert audit["annotations_provided"]["image_level_diagnostic_ground_truth"] is True
    assert "diameter_1" in audit["annotations_provided"]["physical_lesion_diameter_mm"]


def test_gradcam_and_morphological_detection_prototypes():
    """Verify Grad-CAM and morphological segmentation prototypes on synthetic image."""
    model = create_classifier("resnet18", pretrained=False)
    gradcam = GradCAMLocalizer(model, model.backbone.layer4)
    morph_segmenter = MorphologicalLesionSegmenter()

    dummy_input = torch.randn(1, 3, 224, 224)
    cam = gradcam.generate_cam(dummy_input, class_idx=1)
    assert cam.shape == (224, 224)
    assert 0.0 <= cam.min() <= cam.max() <= 1.0

    x1, y1, x2, y2 = gradcam.derive_bounding_box(cam, threshold=0.3)
    assert 0 <= x1 < x2 <= 224
    assert 0 <= y1 < y2 <= 224

    # Morphological segmentation
    dummy_rgb = np.full((224, 224, 3), 180, dtype=np.uint8) # skin tone
    cv2.circle(dummy_rgb, (112, 112), 30, (50, 40, 30), -1) # dark lesion center
    mask, (mx1, my1, mx2, my2) = morph_segmenter.segment_lesion(dummy_rgb)
    assert mask.shape == (224, 224)
    assert 0 <= mx1 < mx2 <= 224
    assert 0 <= my1 < my2 <= 224
