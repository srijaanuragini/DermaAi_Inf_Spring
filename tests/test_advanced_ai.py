"""
Unit tests for Advanced AI Model Architectures:
- DenseNet-121 (Advanced CNN with dense feature reuse)
- Vision Transformer (ViT with patch self-attention)
- Multi-Paradigm Ensemble (Soft-voting probability averaging)
"""

import pytest
import torch
import numpy as np

from models.classifiers import (
    create_classifier, DermAIDenseNet121, DermAIVisionTransformer, DermAIEnsemble, CLASS_NAMES, NUM_CLASSES
)


def test_densenet121_instantiation_and_forward():
    model = create_classifier("densenet121", pretrained=False)
    assert isinstance(model, DermAIDenseNet121)
    assert model.num_classes == 6

    x = torch.randn(2, 3, 224, 224)
    logits = model(x)
    assert logits.shape == (2, 6)

    # Feature maps extraction for Grad-CAM
    feat_maps = model.extract_feature_maps(x)
    assert feat_maps.shape == (2, 1024, 7, 7)

    # Parameter counts
    params = model.get_parameter_counts()
    assert params["total_parameters"] > 6_000_000


def test_vision_transformer_instantiation_and_forward():
    model = create_classifier("vit")
    assert isinstance(model, DermAIVisionTransformer)
    assert model.num_classes == 6
    assert model.num_patches == 196

    x = torch.randn(2, 3, 224, 224)
    logits = model(x)
    assert logits.shape == (2, 6)

    # Self-attention extraction
    _, attn = model.extract_attention_maps(x)
    assert attn.shape == (2, 1, 14, 14)

    # Spatial token feature maps
    feat_maps = model.extract_feature_maps(x)
    assert feat_maps.shape == (2, model.embed_dim, 14, 14)

    params = model.get_parameter_counts()
    assert params["total_parameters"] > 4_000_000


def test_ensemble_soft_voting_and_probabilities():
    m1 = create_classifier("mobilenet_v3_large", pretrained=False)
    m2 = create_classifier("densenet121", pretrained=False)
    m3 = create_classifier("vit")

    weights = {"m1": 0.5, "m2": 0.3, "m3": 0.2}
    ensemble = DermAIEnsemble(
        models_dict={"m1": m1, "m2": m2, "m3": m3},
        weights=weights,
        num_classes=6
    )

    x = torch.randn(2, 3, 224, 224)
    logits = ensemble(x)
    assert logits.shape == (2, 6)

    # Test detailed predictions
    detailed = ensemble.predict_detailed(x)
    ens_probs = detailed["ensemble_probabilities"]
    assert ens_probs.shape == (2, 6)
    # Check that probabilities sum to 1.0
    prob_sums = ens_probs.sum(dim=1).detach().numpy()
    np.testing.assert_allclose(prob_sums, [1.0, 1.0], atol=1e-5)

    assert "m1" in detailed["individual_probabilities"]
    assert "m2" in detailed["individual_probabilities"]
    assert "m3" in detailed["individual_probabilities"]

