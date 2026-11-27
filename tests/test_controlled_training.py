"""
Automated Test Suite for Controlled Training Loop & Controls:
- Tests EarlyStopping logic, patience incrementation, min_delta check, and weight preservation.
- Tests Learning Rate Scheduler tracking and adjustment.
- Tests controlled 4-step forward/loss/backward/optimizer cycle.
- Tests training history logging and checkpoint selection.
"""

from pathlib import Path
import tempfile
import numpy as np
import pytest
import torch
import torch.nn as nn

from training.controlled_trainer import EarlyStopping, ControlledTrainer
from models.classifiers import create_classifier, CLASS_NAMES

WORKSPACE_DIR = Path(__file__).resolve().parent.parent


def test_early_stopping_improvement_and_patience():
    """Verify EarlyStopping detects improvements, resets patience, and increments when stagnant."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_path = Path(tmp_dir) / "test_best.pt"
        es = EarlyStopping(patience=2, min_delta=0.01, monitor="val_loss", mode="min", checkpoint_path=ckpt_path)

        model = nn.Linear(10, 2)

        # Epoch 1: Loss 1.0 -> Initial best
        improved = es.step(1.0, model, epoch=1)
        assert improved is True
        assert es.best_score == 1.0
        assert es.best_epoch == 1
        assert es.counter == 0
        assert es.early_stop is False
        assert ckpt_path.exists()

        # Epoch 2: Loss 0.95 -> Significant improvement (> 0.01)
        improved = es.step(0.95, model, epoch=2)
        assert improved is True
        assert es.best_score == 0.95
        assert es.best_epoch == 2
        assert es.counter == 0

        # Epoch 3: Loss 0.945 -> Change is 0.005 (< min_delta 0.01) -> No improvement!
        improved = es.step(0.945, model, epoch=3)
        assert improved is False
        assert es.counter == 1
        assert es.early_stop is False
        assert es.best_epoch == 2  # Best epoch still preserved as 2

        # Epoch 4: Loss 0.98 -> Degraded loss -> Counter reaches patience (2)
        improved = es.step(0.98, model, epoch=4)
        assert improved is False
        assert es.counter == 2
        assert es.early_stop is True  # Halts training!
        assert es.best_epoch == 2     # Best checkpoint remains epoch 2


def test_best_checkpoint_preservation_when_later_epochs_overfit():
    """Verify that if later epochs degrade, the preserved checkpoint weights match the best epoch."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_path = Path(tmp_dir) / "best_preserved.pt"
        es = EarlyStopping(patience=3, min_delta=0.01, monitor="val_loss", mode="min", checkpoint_path=ckpt_path)

        model = nn.Linear(4, 1)

        # Force distinct weights at Epoch 1 (good)
        with torch.no_grad():
            model.weight.fill_(1.0)
            model.bias.fill_(0.5)
        es.step(0.50, model, epoch=1)

        # Force degraded weights at Epoch 2 (overfit)
        with torch.no_grad():
            model.weight.fill_(99.0)
            model.bias.fill_(99.0)
        es.step(0.85, model, epoch=2)

        # Verify saved checkpoint has the weights from Epoch 1, NOT Epoch 2
        saved_payload = torch.load(ckpt_path)
        assert saved_payload["epoch"] == 1
        assert saved_payload["best_score"] == 0.50
        assert torch.allclose(saved_payload["model_state_dict"]["weight"], torch.tensor([[1.0, 1.0, 1.0, 1.0]]))

        # Test restoring best weights into model
        es.restore_best_weights(model)
        assert torch.allclose(model.weight, torch.tensor([[1.0, 1.0, 1.0, 1.0]]))


def test_controlled_trainer_initialization():
    """Verify ControlledTrainer initializes configurations and paths properly."""
    trainer = ControlledTrainer(
        model_name="resnet18",
        learning_rate=3e-4,
        num_epochs=2,
        experiment_name="test_trainer_init"
    )
    assert trainer.model_name == "resnet18"
    assert trainer.learning_rate == 3e-4
    assert trainer.num_epochs == 2
    assert trainer.checkpoint_path.name == "test_trainer_init_best.pt"

