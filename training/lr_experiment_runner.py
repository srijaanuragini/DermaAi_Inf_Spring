"""
DermAI Controlled Learning-Rate Experiment Runner
Evaluates 3 candidate learning rates on the MobileNetV3-Large architecture:
- Run 1 (EXP_LR_1E3): lr = 1.0e-3 (Current baseline rate; aggressive)
- Run 2 (EXP_LR_1E4): lr = 1.0e-4 (Standard transfer learning rate; balanced)
- Run 3 (EXP_LR_1E5): lr = 1.0e-5 (Conservative fine-tuning rate; gentle)

Controlled Experimental Protocol:
- Strictly identical patient-stratified dataset split (Train N=1609, Val N=345, Test N=344).
- Test set remains strictly untouched (hyperparameter selection on Validation set only).
- Identical random seed (42), batch size (32), optimizer (AdamW, weight_decay=0.01).
- Identical loss function: CrossEntropyLoss with inverse frequency class weights.
- Identical layer freezing strategy: Head warmup (Epoch 1) + Top-3 blocks unfreezing (Epochs 2-6).
- Early stopping monitored on validation loss (patience=2, min_delta=0.005).
"""

import os
import sys
import json
from pathlib import Path
from typing import Dict, Any, List

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from training.controlled_trainer import ControlledTrainer

ARTIFACTS_MODELS_DIR = WORKSPACE_DIR / "artifacts" / "models"
SPLITS_DIR = WORKSPACE_DIR / "preprocessing" / "splits"

EXPERIMENT_MATRIX = [
    {
        "experiment_id": "EXP_MOBILENET_LR_1E3",
        "description": "Aggressive baseline rate (current model setup)",
        "learning_rate": 1e-3,
        "rationale": "Evaluates fast convergence; tests whether high gradient steps cause early validation divergence."
    },
    {
        "experiment_id": "EXP_MOBILENET_LR_1E4",
        "description": "Standard transfer learning rate",
        "learning_rate": 1e-4,
        "rationale": "Balances gradient magnitude; allows smooth adaptation of classification head and top residual blocks without weight shock."
    },
    {
        "experiment_id": "EXP_MOBILENET_LR_1E5",
        "description": "Conservative fine-tuning rate",
        "learning_rate": 1e-5,
        "rationale": "Prevents catastrophic forgetting of ImageNet features; tests whether gentle updates stabilize validation loss across epochs."
    }
]


def print_experiment_plan():
    """Prints structured markdown table of the proposed experiment matrix."""
    print("=" * 90)
    print("      DERMAI CONTROLLED LEARNING-RATE EXPERIMENT MATRIX      ")
    print("=" * 90)
    for exp in EXPERIMENT_MATRIX:
        print(f"ID:            {exp['experiment_id']}")
        print(f"Learning Rate: {exp['learning_rate']:.1e}")
        print(f"Description:   {exp['description']}")
        print(f"Rationale:     {exp['rationale']}")
        print("-" * 90)


if __name__ == "__main__":
    print_experiment_plan()

