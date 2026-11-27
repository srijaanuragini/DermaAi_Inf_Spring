"""
DermAI Controlled Training Engine
Implements:
1. Controlled 4-step batch execution (Forward pass -> Loss -> Backprop -> Optimizer update).
2. Early Stopping with configurable patience, min_delta, and best checkpoint preservation.
3. Adaptive Learning Rate Scheduling (ReduceLROnPlateau) with per-epoch rate tracking.
4. Comprehensive per-epoch metrics recording (Loss, Accuracy, Balanced Accuracy, Macro F1).
5. Visual training history plotting (overfitting inflection visualization).
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List
import copy
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(WORKSPACE_DIR / ".matplotlib"))
(WORKSPACE_DIR / ".matplotlib").mkdir(parents=True, exist_ok=True)

if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from models.classifiers import create_classifier, CLASS_NAMES, NUM_CLASSES
from preprocessing.dataset import DermAIDataset, DermAITorchDataset

SPLITS_DIR = WORKSPACE_DIR / "preprocessing" / "splits"
ARTIFACTS_MODELS_DIR = WORKSPACE_DIR / "artifacts" / "models"
FIGURES_DIR = WORKSPACE_DIR / "docs" / "figures"
ARTIFACTS_MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


class EarlyStopping:
    """
    Early Stopping monitor to halt training when the validation criterion plateaus or degrades,
    guaranteeing that the best model checkpoint is preserved even if subsequent epochs overfit.
    """
    def __init__(
        self,
        patience: int = 3,
        min_delta: float = 0.005,
        monitor: str = "val_loss",
        mode: str = "min",
        checkpoint_path: Optional[Path] = None,
        verbose: bool = True
    ):
        """
        Args:
            patience: Number of epochs to wait for an improvement before stopping.
            min_delta: Minimum change in monitored quantity to qualify as an improvement.
            monitor: Metric name being watched ("val_loss" or "val_macro_f1").
            mode: "min" (lower is better, e.g. loss) or "max" (higher is better, e.g. F1).
            checkpoint_path: File path to persist the best model weights.
            verbose: Whether to log checkpoint and stopping events.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.monitor = monitor
        self.mode = mode.lower()
        self.checkpoint_path = checkpoint_path
        self.verbose = verbose

        self.counter = 0
        self.best_score: Optional[float] = None
        self.best_epoch = 0
        self.early_stop = False
        self.best_state_dict: Optional[Dict[str, Any]] = None

        if self.mode not in ["min", "max"]:
            raise ValueError(f"Unsupported mode: {self.mode}. Must be 'min' or 'max'.")

    def _is_improvement(self, current_score: float) -> bool:
        if self.best_score is None:
            return True
        if self.mode == "min":
            return (self.best_score - current_score) > self.min_delta
        else:
            return (current_score - self.best_score) > self.min_delta

    def step(
        self,
        current_score: float,
        model: nn.Module,
        epoch: int,
        extra_metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Evaluates the current epoch score.
        Returns True if a new best checkpoint was saved, False otherwise.
        """
        improved = self._is_improvement(current_score)

        if improved:
            self.best_score = current_score
            self.best_epoch = epoch
            self.counter = 0
            self.best_state_dict = copy.deepcopy(model.state_dict())

            if self.checkpoint_path:
                payload = {
                    "epoch": epoch,
                    "model_name": extra_metadata.get("model_name", "resnet18") if extra_metadata else "resnet18",
                    "monitored_metric": self.monitor,
                    "best_score": self.best_score,
                    "model_state_dict": self.best_state_dict,
                    "class_names": CLASS_NAMES,
                    "metadata": extra_metadata or {}
                }
                torch.save(payload, self.checkpoint_path)
                if self.verbose:
                    print(f"    --> [Checkpoint Preserved] Epoch {epoch}: {self.monitor} improved to {current_score:.4f}. Saved to {self.checkpoint_path.name}")
            return True
        else:
            self.counter += 1
            if self.verbose:
                print(f"    --> [No Improvement] Patience {self.counter}/{self.patience} (Best {self.monitor}: {self.best_score:.4f} at Epoch {self.best_epoch})")
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print(f"\n[Early Stopping Triggered] Halting training. Best checkpoint preserved from Epoch {self.best_epoch} ({self.monitor}={self.best_score:.4f}).")
            return False

    def restore_best_weights(self, model: nn.Module) -> None:
        """Restores model parameters to the best recorded checkpoint in memory."""
        if self.best_state_dict is not None:
            model.load_state_dict(self.best_state_dict)
            if self.verbose:
                print(f"Restored model parameters to best checkpoint from Epoch {self.best_epoch}.")


class ControlledTrainer:
    """
    Controlled Training Loop manager implementing:
    - 4-step batch cycle
    - Early stopping
    - ReduceLROnPlateau learning rate scheduling
    - Comprehensive epoch history logging
    """
    def __init__(
        self,
        model_name: str = "resnet18",
        learning_rate: float = 3e-4,
        weight_decay: float = 1e-2,
        batch_size: int = 32,
        num_epochs: int = 6,
        warmup_epochs: int = 1,
        early_stopping_patience: int = 3,
        early_stopping_min_delta: float = 0.005,
        early_stopping_monitor: str = "val_loss",
        early_stopping_mode: str = "min",
        lr_scheduler_factor: float = 0.5,
        lr_scheduler_patience: int = 1,
        min_lr: float = 1e-6,
        use_class_weights: bool = True,
        experiment_name: str = "baseline_controlled",
        seed: int = 42,
        device_name: str = "cpu"
    ):
        self.model_name = model_name
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.warmup_epochs = warmup_epochs
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_min_delta = early_stopping_min_delta
        self.early_stopping_monitor = early_stopping_monitor
        self.early_stopping_mode = early_stopping_mode
        self.lr_scheduler_factor = lr_scheduler_factor
        self.lr_scheduler_patience = lr_scheduler_patience
        self.min_lr = min_lr
        self.use_class_weights = use_class_weights
        self.experiment_name = experiment_name
        self.seed = seed
        self.device = torch.device(device_name)

        # Output paths
        self.checkpoint_path = ARTIFACTS_MODELS_DIR / f"{self.experiment_name}_best.pt"
        self.config_path = ARTIFACTS_MODELS_DIR / f"{self.experiment_name}_config.json"
        self.plot_path = FIGURES_DIR / f"{self.experiment_name}_training_history.png"

        # Initialize History Container
        self.history: Dict[str, List[Any]] = {
            "epoch": [],
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_accuracy": [],
            "val_balanced_accuracy": [],
            "val_macro_f1": [],
            "val_weighted_f1": [],
            "learning_rate": [],
            "checkpoint_saved": [],
            "patience_counter": []
        }

    def _prepare_data(self) -> Tuple[DataLoader, DataLoader, Optional[torch.Tensor]]:
        """Loads splits and constructs cached DataLoaders."""
        train_df = pd.read_csv(SPLITS_DIR / "train_split.csv")
        val_df = pd.read_csv(SPLITS_DIR / "val_split.csv")
        images_dir = str(WORKSPACE_DIR / "Padufes")

        train_dermai = DermAIDataset(train_df, images_dir=images_dir, mode="train", use_cache=True)
        val_dermai = DermAIDataset(val_df, images_dir=images_dir, mode="eval", use_cache=True)

        train_torch = DermAITorchDataset(train_dermai)
        val_torch = DermAITorchDataset(val_dermai)

        train_loader = DataLoader(train_torch, batch_size=self.batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_torch, batch_size=self.batch_size, shuffle=False, num_workers=0)

        class_weights = None
        if self.use_class_weights:
            counts = train_df["diagnostic"].value_counts().to_dict()
            total = len(train_df)
            n_classes = len(CLASS_NAMES)
            weights = [total / (n_classes * counts.get(cls, 1)) for cls in CLASS_NAMES]
            class_weights = torch.tensor(weights, dtype=torch.float32).to(self.device)

        return train_loader, val_loader, class_weights

    def evaluate(self, model: nn.Module, val_loader: DataLoader, criterion: nn.Module) -> Dict[str, float]:
        """Evaluates model performance on the validation split."""
        model.eval()
        total_loss = 0.0
        all_preds, all_targets = [], []

        with torch.no_grad():
            for inputs, targets, _ in val_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                total_loss += loss.item() * inputs.size(0)

                preds = torch.argmax(outputs, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())

        val_size = len(val_loader.dataset)
        val_loss = total_loss / max(1, val_size)

        y_true = np.array(all_targets)
        y_pred = np.array(all_preds)

        return {
            "val_loss": float(val_loss),
            "val_accuracy": float(accuracy_score(y_true, y_pred)),
            "val_balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "val_macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "val_weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
        }

    def train(self) -> Dict[str, Any]:
        """
        Executes controlled training loop with early stopping and learning rate scheduling.
        """
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        print("=" * 80)
        print(f"   DermAI Controlled Training Run: {self.experiment_name.upper()}   ")
        print("=" * 80)
        print(f"Model: {self.model_name} | Initial LR: {self.learning_rate} | Batch Size: {self.batch_size}")
        print(f"Early Stopping: Monitor={self.early_stopping_monitor} (Mode={self.early_stopping_mode}, Patience={self.early_stopping_patience}, MinDelta={self.early_stopping_min_delta})")
        print(f"Scheduler: ReduceLROnPlateau (Factor={self.lr_scheduler_factor}, Patience={self.lr_scheduler_patience}, MinLR={self.min_lr})")

        # 1. Data Setup
        train_loader, val_loader, class_weights = self._prepare_data()

        # 2. Model & Loss Setup
        model = create_classifier(self.model_name, pretrained=True, dropout=0.3).to(self.device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)

        # Warmup backbone freezing
        if self.warmup_epochs > 0:
            model.freeze_backbone()
            print(f"Phase 1: Backbone frozen for {self.warmup_epochs} warmup epoch(s).")

        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=self.early_stopping_mode,
            factor=self.lr_scheduler_factor,
            patience=self.lr_scheduler_patience,
            min_lr=self.min_lr
        )

        early_stopping = EarlyStopping(
            patience=self.early_stopping_patience,
            min_delta=self.early_stopping_min_delta,
            monitor=self.early_stopping_monitor,
            mode=self.early_stopping_mode,
            checkpoint_path=self.checkpoint_path,
            verbose=True
        )

        start_time = time.time()

        for epoch in range(1, self.num_epochs + 1):
            epoch_start = time.time()
            current_lr = optimizer.param_groups[0]["lr"]

            # Unfreeze top layers after warmup
            if epoch == self.warmup_epochs + 1:
                print(f"\nPhase 2: Unfreezing top convolutional layers for fine-tuning...")
                model.unfreeze_top_layers()
                optimizer = torch.optim.AdamW(
                    filter(lambda p: p.requires_grad, model.parameters()),
                    lr=self.learning_rate * 0.5,
                    weight_decay=self.weight_decay
                )
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer,
                    mode=self.early_stopping_mode,
                    factor=self.lr_scheduler_factor,
                    patience=self.lr_scheduler_patience,
                    min_lr=self.min_lr
                )
                current_lr = optimizer.param_groups[0]["lr"]

            # Step 1-4: Controlled Batch Execution
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0

            for inputs, targets, _ in train_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                # 1. Forward Pass
                outputs = model(inputs)

                # 2. Calculate Loss
                loss = criterion(outputs, targets)

                # 3. Backpropagation
                optimizer.zero_grad()
                loss.backward()

                # 4. Optimizer Updates Weights
                optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                preds = torch.argmax(outputs, dim=1)
                correct += (preds == targets).sum().item()
                total += targets.size(0)

            train_loss = running_loss / max(1, total)
            train_acc = correct / max(1, total)

            # Validation Evaluation
            val_metrics = self.evaluate(model, val_loader, criterion)
            epoch_time = time.time() - epoch_start

            # Step Scheduler
            monitor_val = val_metrics[self.early_stopping_monitor]
            scheduler.step(monitor_val)
            next_lr = optimizer.param_groups[0]["lr"]

            # Step Early Stopping
            is_best = early_stopping.step(
                current_score=monitor_val,
                model=model,
                epoch=epoch,
                extra_metadata={
                    "model_name": self.model_name,
                    "val_metrics": val_metrics,
                    "hyperparameters": {
                        "learning_rate": self.learning_rate,
                        "batch_size": self.batch_size,
                        "weight_decay": self.weight_decay
                    }
                }
            )

            # Record History
            self.history["epoch"].append(epoch)
            self.history["train_loss"].append(float(train_loss))
            self.history["train_acc"].append(float(train_acc))
            self.history["val_loss"].append(val_metrics["val_loss"])
            self.history["val_accuracy"].append(val_metrics["val_accuracy"])
            self.history["val_balanced_accuracy"].append(val_metrics["val_balanced_accuracy"])
            self.history["val_macro_f1"].append(val_metrics["val_macro_f1"])
            self.history["val_weighted_f1"].append(val_metrics["val_weighted_f1"])
            self.history["learning_rate"].append(float(current_lr))
            self.history["checkpoint_saved"].append(bool(is_best))
            self.history["patience_counter"].append(int(early_stopping.counter))

            lr_change_msg = f" (LR adapted: {current_lr:.1e} -> {next_lr:.1e})" if next_lr != current_lr else ""
            print(
                f"Epoch [{epoch}/{self.num_epochs}] ({epoch_time:.1f}s) | "
                f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.3f} | "
                f"Val Loss: {val_metrics['val_loss']:.4f}, Acc: {val_metrics['val_accuracy']:.3f}, "
                f"Macro-F1: {val_metrics['val_macro_f1']:.3f} | LR: {current_lr:.1e}{lr_change_msg}"
            )

            if early_stopping.early_stop:
                break

        total_time = time.time() - start_time

        # Restore Best Weights into model
        early_stopping.restore_best_weights(model)

        # Save Configuration & Summary JSON
        run_summary = {
            "experiment_name": self.experiment_name,
            "model_name": self.model_name,
            "total_epochs_trained": len(self.history["epoch"]),
            "best_epoch": early_stopping.best_epoch,
            "best_score": early_stopping.best_score,
            "early_stopping_triggered": early_stopping.early_stop,
            "monitored_metric": self.early_stopping_monitor,
            "total_time_seconds": round(total_time, 2),
            "hyperparameters": {
                "initial_learning_rate": self.learning_rate,
                "weight_decay": self.weight_decay,
                "batch_size": self.batch_size,
                "num_epochs": self.num_epochs,
                "warmup_epochs": self.warmup_epochs,
                "early_stopping_patience": self.early_stopping_patience,
                "early_stopping_min_delta": self.early_stopping_min_delta,
                "lr_scheduler_factor": self.lr_scheduler_factor,
                "lr_scheduler_patience": self.lr_scheduler_patience,
                "use_class_weights": self.use_class_weights,
                "seed": self.seed
            },
            "history": self.history
        }

        with open(self.config_path, "w") as f:
            json.dump(run_summary, f, indent=2)
        print(f"\nSaved configuration & history to: {self.config_path}")

        # Plot Training History
        self.plot_training_history()

        return run_summary

    def plot_training_history(self) -> Path:
        """
        Generates publication-quality 4-panel training history plot matching assignment requirements:
        1. Training vs Validation Loss with Overfitting Inflection & Best Checkpoint marker.
        2. Training vs Validation Accuracy.
        3. Validation Macro-F1 & Balanced Accuracy.
        4. Learning Rate Schedule Progression.
        """
        epochs = self.history["epoch"]
        train_loss = self.history["train_loss"]
        val_loss = self.history["val_loss"]
        train_acc = self.history["train_acc"]
        val_acc = self.history["val_accuracy"]
        val_f1 = self.history["val_macro_f1"]
        lrs = self.history["learning_rate"]

        best_idx = int(np.argmin(val_loss)) if self.early_stopping_mode == "min" else int(np.argmax(val_f1))
        best_epoch = epochs[best_idx]
        best_val_loss = val_loss[best_idx]

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Panel 1: Loss Curves (The Overfitting Inflection Diagnostic)
        axes[0, 0].plot(epochs, train_loss, "o-", color="#D81B60", label="Training Loss", linewidth=2.2, markersize=6)
        axes[0, 0].plot(epochs, val_loss, "s-", color="#1E88E5", label="Validation Loss", linewidth=2.2, markersize=6)
        axes[0, 0].scatter([best_epoch], [best_val_loss], color="#004D40", s=180, zorder=5, marker="*", label=f"Best Checkpoint (Epoch {best_epoch})")
        axes[0, 0].set_title("1. Training vs Validation Loss (Overfitting Diagnostic)", fontsize=12, fontweight="bold")
        axes[0, 0].set_xlabel("Epoch", fontsize=11, fontweight="bold")
        axes[0, 0].set_ylabel("Cross-Entropy Loss", fontsize=11, fontweight="bold")
        axes[0, 0].grid(True, linestyle="--", alpha=0.6)
        axes[0, 0].legend(fontsize=10)

        # Highlight potential overfitting zone if validation loss rises after min
        if best_idx < len(epochs) - 1:
            axes[0, 0].axvspan(best_epoch, epochs[-1], color="#FFEBEE", alpha=0.5, label="Overfitting Zone")

        # Panel 2: Accuracy Curves
        axes[0, 1].plot(epochs, [a * 100 for a in train_acc], "o-", color="#43A047", label="Training Accuracy", linewidth=2.2, markersize=6)
        axes[0, 1].plot(epochs, [a * 100 for a in val_acc], "s-", color="#FB8C00", label="Validation Accuracy", linewidth=2.2, markersize=6)
        axes[0, 1].set_title("2. Training vs Validation Accuracy", fontsize=12, fontweight="bold")
        axes[0, 1].set_xlabel("Epoch", fontsize=11, fontweight="bold")
        axes[0, 1].set_ylabel("Accuracy (%)", fontsize=11, fontweight="bold")
        axes[0, 1].grid(True, linestyle="--", alpha=0.6)
        axes[0, 1].legend(fontsize=10)

        # Panel 3: Validation Diagnostic Metrics
        axes[1, 0].plot(epochs, [f * 100 for f in val_f1], "d-", color="#8E24AA", label="Val Macro F1-Score", linewidth=2.2, markersize=6)
        axes[1, 0].plot(epochs, [b * 100 for b in self.history["val_balanced_accuracy"]], "^-", color="#00ACC1", label="Val Balanced Accuracy", linewidth=2.2, markersize=6)
        axes[1, 0].set_title("3. Validation Macro F1 & Balanced Accuracy", fontsize=12, fontweight="bold")
        axes[1, 0].set_xlabel("Epoch", fontsize=11, fontweight="bold")
        axes[1, 0].set_ylabel("Metric Score (%)", fontsize=11, fontweight="bold")
        axes[1, 0].grid(True, linestyle="--", alpha=0.6)
        axes[1, 0].legend(fontsize=10)

        # Panel 4: Learning Rate Schedule
        axes[1, 1].plot(epochs, lrs, "v-", color="#3949AB", label="Effective Learning Rate", linewidth=2.2, markersize=6)
        axes[1, 1].set_title("4. Learning Rate Schedule Progression", fontsize=12, fontweight="bold")
        axes[1, 1].set_xlabel("Epoch", fontsize=11, fontweight="bold")
        axes[1, 1].set_ylabel("Learning Rate", fontsize=11, fontweight="bold")
        axes[1, 1].set_yscale("log")
        axes[1, 1].grid(True, linestyle="--", alpha=0.6)
        axes[1, 1].legend(fontsize=10)

        plt.suptitle(f"DermAI Controlled Training History: {self.experiment_name}", fontsize=15, fontweight="bold", y=1.02)
        plt.tight_layout()
        plt.savefig(self.plot_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved training history visualization to: {self.plot_path}")
        return self.plot_path


if __name__ == "__main__":
    trainer = ControlledTrainer(
        model_name="resnet18",
        learning_rate=3e-4,
        num_epochs=6,
        warmup_epochs=1,
        early_stopping_patience=2,
        experiment_name="baseline_controlled"
    )
    trainer.train()
