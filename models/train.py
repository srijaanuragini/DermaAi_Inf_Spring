"""
DermAI Model Training Engine
Supports Transfer Learning with Pretrained ResNet-18 and MobileNet-V2.
Implements:
  - Class-weighted Cross-Entropy loss for handling extreme dermatological imbalance
  - Phased transfer learning (warmup head training + top-layer fine-tuning)
  - AdamW optimizer with Cosine Annealing learning rate schedule
  - Validation Macro-F1 checkpointing
  - Comprehensive history and configuration logging
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from models.classifiers import create_classifier, CLASS_NAMES, NUM_CLASSES
from preprocessing.dataset import DermAIDataset, DermAITorchDataset

SPLITS_DIR = WORKSPACE_DIR / "preprocessing" / "splits"
ARTIFACTS_MODELS_DIR = WORKSPACE_DIR / "artifacts" / "models"
ARTIFACTS_MODELS_DIR.mkdir(parents=True, exist_ok=True)


def compute_class_weights(df: pd.DataFrame, class_names: List[str] = CLASS_NAMES) -> torch.Tensor:
    """
    Computes balanced class weights:
    w_c = N_total / (N_classes * N_c)
    """
    counts = df["diagnostic"].value_counts().to_dict()
    total = len(df)
    n_classes = len(class_names)
    weights = []
    for cls in class_names:
        count = counts.get(cls, 1)
        w = total / (n_classes * count)
        weights.append(w)
    return torch.tensor(weights, dtype=torch.float32)


def evaluate_model(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Dict[str, float]:
    """
    Evaluates model on validation data.
    Returns: val_loss, accuracy, balanced_accuracy, macro_f1, weighted_f1, macro_precision, macro_recall
    """
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for inputs, targets, _ in val_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, targets)
            total_loss += loss.item() * inputs.size(0)

            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    dataset_size = len(val_loader.dataset)
    val_loss = total_loss / max(1, dataset_size)

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)

    acc = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    macro_prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_rec = recall_score(y_true, y_pred, average="macro", zero_division=0)

    return {
        "val_loss": float(val_loss),
        "val_accuracy": float(acc),
        "val_balanced_accuracy": float(bacc),
        "val_macro_f1": float(macro_f1),
        "val_weighted_f1": float(weighted_f1),
        "val_macro_precision": float(macro_prec),
        "val_macro_recall": float(macro_rec)
    }


def train_classifier(
    model_name: str = "resnet18",
    num_epochs: int = 5,
    warmup_epochs: int = 1,
    batch_size: int = 32,
    learning_rate: float = 3e-4,
    weight_decay: float = 1e-2,
    device_name: str = "cpu",
    seed: int = 42
) -> Dict[str, Any]:
    """
    Trains and saves a CNN classifier on PAD-UFES-20 splits.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_name)

    print("=" * 75)
    print(f"   DermAI Training: {model_name.upper()} Transfer Learning Classifier   ")
    print("=" * 75)
    print(f"Device: {device} | Batch Size: {batch_size} | Epochs: {num_epochs} (Warmup: {warmup_epochs})")

    # 1. Load Data Splits
    train_df = pd.read_csv(SPLITS_DIR / "train_split.csv")
    val_df = pd.read_csv(SPLITS_DIR / "val_split.csv")
    images_dir = str(WORKSPACE_DIR / "Padufes")

    print(f"\n[1] Loaded Splits: Train={len(train_df)}, Val={len(val_df)}")
    class_weights = compute_class_weights(train_df).to(device)
    print(f"    - Computed Balanced Class Weights:")
    for cls, w in zip(CLASS_NAMES, class_weights.cpu().numpy()):
        print(f"      {cls}: {w:.3f}")

    # 2. Build Datasets & DataLoaders
    print("\n[2] Initializing Datasets and DataLoaders...")
    train_dermai = DermAIDataset(train_df, images_dir=images_dir, mode="train", use_cache=True)
    val_dermai = DermAIDataset(val_df, images_dir=images_dir, mode="eval", use_cache=True)

    # Pre-cache validation dataset to accelerate evaluation loops
    print("    - Pre-caching validation split...")
    for i in range(len(val_dermai)):
        _ = val_dermai[i]

    train_torch = DermAITorchDataset(train_dermai)
    val_torch = DermAITorchDataset(val_dermai)

    train_loader = DataLoader(train_torch, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_torch, batch_size=batch_size, shuffle=False, num_workers=0)

    # 3. Instantiate Model
    print(f"\n[3] Instantiating Model: {model_name}...")
    model = create_classifier(model_name, pretrained=True, dropout=0.3).to(device)
    param_counts = model.get_parameter_counts()
    print(f"    - Total Parameters: {param_counts['total_parameters']:,}")

    # Phase 1: Warmup with frozen backbone
    if warmup_epochs > 0:
        print(f"    - Freezing backbone for {warmup_epochs} warmup epoch(s)...")
        model.freeze_backbone()

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate,
        weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)

    # 4. Training Loop
    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_balanced_accuracy": [],
        "val_macro_f1": [],
        "val_weighted_f1": []
    }

    best_val_f1 = -1.0
    best_epoch = 0
    best_checkpoint_path = ARTIFACTS_MODELS_DIR / f"{model_name}_baseline.pt" if model_name == "resnet18" else ARTIFACTS_MODELS_DIR / f"{model_name}_comparison.pt"

    start_time = time.time()

    for epoch in range(1, num_epochs + 1):
        epoch_start = time.time()

        # Unfreeze top layers after warmup
        if epoch == warmup_epochs + 1:
            print(f"\n    [Phase 2] Unfreezing top layers for fine-tuning...")
            model.unfreeze_top_layers()
            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=learning_rate * 0.5,
                weight_decay=weight_decay
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs - warmup_epochs, eta_min=1e-6)

        # Train Epoch
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (inputs, targets, _) in enumerate(train_loader):
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)

        scheduler.step()

        train_loss = running_loss / max(1, total)
        train_acc = correct / max(1, total)

        # Evaluate on Validation Set
        val_metrics = evaluate_model(model, val_loader, criterion, device)
        epoch_time = time.time() - epoch_start

        history["train_loss"].append(float(train_loss))
        history["train_acc"].append(float(train_acc))
        history["val_loss"].append(val_metrics["val_loss"])
        history["val_accuracy"].append(val_metrics["val_accuracy"])
        history["val_balanced_accuracy"].append(val_metrics["val_balanced_accuracy"])
        history["val_macro_f1"].append(val_metrics["val_macro_f1"])
        history["val_weighted_f1"].append(val_metrics["val_weighted_f1"])

        print(
            f"Epoch [{epoch}/{num_epochs}] ({epoch_time:.1f}s) | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.3f} | "
            f"Val Loss: {val_metrics['val_loss']:.4f}, Acc: {val_metrics['val_accuracy']:.3f}, "
            f"Macro-F1: {val_metrics['val_macro_f1']:.3f}, Bal-Acc: {val_metrics['val_balanced_accuracy']:.3f}"
        )

        # Checkpoint Best Model
        if val_metrics["val_macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["val_macro_f1"]
            best_epoch = epoch

            checkpoint_payload = {
                "epoch": epoch,
                "model_name": model_name,
                "model_state_dict": model.state_dict(),
                "val_macro_f1": best_val_f1,
                "val_accuracy": val_metrics["val_accuracy"],
                "val_balanced_accuracy": val_metrics["val_balanced_accuracy"],
                "class_names": CLASS_NAMES,
                "class_weights": class_weights.cpu().tolist(),
                "hyperparameters": {
                    "batch_size": batch_size,
                    "learning_rate": learning_rate,
                    "weight_decay": weight_decay,
                    "num_epochs": num_epochs,
                    "warmup_epochs": warmup_epochs
                }
            }
            torch.save(checkpoint_payload, best_checkpoint_path)
            print(f"    --> Saved new best checkpoint to: {best_checkpoint_path.name} (Val Macro-F1: {best_val_f1:.4f})")

    total_training_time = time.time() - start_time
    print(f"\n[Training Complete] Total time: {total_training_time:.1f}s. Best Epoch: {best_epoch} with Val Macro-F1: {best_val_f1:.4f}")

    # 5. Save Training Configuration & History
    config_path = ARTIFACTS_MODELS_DIR / f"{model_name}_config.json"
    summary_data = {
        "model_name": model_name,
        "best_epoch": best_epoch,
        "best_val_macro_f1": float(best_val_f1),
        "total_training_time_seconds": round(total_training_time, 2),
        "parameters": param_counts,
        "hyperparameters": {
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "num_epochs": num_epochs,
            "warmup_epochs": warmup_epochs,
            "device": str(device)
        },
        "history": history
    }
    with open(config_path, "w") as f:
        json.dump(summary_data, f, indent=2)
    print(f"Saved training configuration and history to: {config_path}")

    return {
        "checkpoint_path": str(best_checkpoint_path),
        "config_path": str(config_path),
        "summary": summary_data
    }


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "resnet18"
    train_classifier(model_name=target, num_epochs=5, warmup_epochs=1, batch_size=32)

