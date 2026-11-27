"""
DermAI Model Calibration & Confidence Assessment Engine
Implements:
1. Temperature Scaling for post-hoc calibration of deep neural network classifiers.
2. Calibration evaluation on Validation split (fitting T*) and Test split (held-out evaluation).
3. Quantitative calibration metrics:
   - Expected Calibration Error (ECE)
   - Maximum Calibration Error (MCE)
   - Multi-class Brier Score
   - Negative Log-Likelihood (NLL)
4. Reliability Diagrams (Calibration Curves) with confidence histograms.
5. Strict distinction between raw model scores and clinically validated probabilities.
"""

import os
import sys
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Union
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import matplotlib.pyplot as plt

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from models.classifiers import create_classifier, CLASS_NAMES
from preprocessing.config import PreprocessingConfig, DEFAULT_CONFIG
from preprocessing.pipeline import DermAIPreprocessor
from models.localization import resolve_padufes_image_path

ARTIFACTS_MODELS_DIR = WORKSPACE_DIR / "artifacts" / "models"
ARTIFACTS_FIGURES_DIR = WORKSPACE_DIR / "artifacts" / "figures"
DOCS_FIGURES_DIR = WORKSPACE_DIR / "docs" / "figures"


class TemperatureScaler(nn.Module):
    """
    Applies temperature scaling to neural network logits:
    p_i = exp(z_i / T) / sum_j exp(z_j / T)
    where T > 0 is learned on the validation set only.
    Preserves model accuracy (monotonic transformation) while calibrating confidence.
    """
    def __init__(self, init_temperature: float = 1.5):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * init_temperature)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        # Scale logits by temperature (clamped to prevent numerical instability)
        temp = torch.clamp(self.temperature, min=0.01, max=100.0)
        return logits / temp

    def get_temperature(self) -> float:
        return float(self.temperature.item())

    def fit(self, val_logits: torch.Tensor, val_labels: torch.Tensor, max_iter: int = 100) -> float:
        """
        Learns optimal temperature T* on validation set by minimizing cross-entropy (NLL).
        Uses L-BFGS optimizer.
        """
        nll_criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.LBFGS([self.temperature], lr=0.05, max_iter=max_iter)

        def eval_loss():
            optimizer.zero_grad()
            temp = torch.clamp(self.temperature, min=0.01, max=100.0)
            scaled_logits = val_logits / temp
            loss = nll_criterion(scaled_logits, val_labels)
            loss.backward()
            return loss

        optimizer.step(eval_loss)
        return self.get_temperature()


class SimpleSplitDataset(Dataset):
    """Loads images from split dataframe and applies standard DermAI preprocessing."""
    def __init__(self, df: pd.DataFrame, class_to_idx: Dict[str, int]):
        self.records = []
        self.preprocessor = DermAIPreprocessor(DEFAULT_CONFIG)

        for _, row in df.iterrows():
            img_id = row["img_id"]
            diag = row["diagnostic"]
            if diag in class_to_idx:
                img_path = resolve_padufes_image_path(img_id)
                if img_path and img_path.exists():
                    self.records.append((img_path, class_to_idx[diag], img_id))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        img_path, label_idx, img_id = self.records[idx]
        with open(img_path, "rb") as f:
            raw_bytes = f.read()
        prep = self.preprocessor.process_image(raw_bytes)
        return torch.from_numpy(prep.normalized_tensor).float(), label_idx, img_id


def extract_logits_and_labels(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    """Runs forward pass across dataloader to collect all logits, labels, and image IDs."""
    model.eval()
    all_logits = []
    all_labels = []
    all_ids = []

    with torch.no_grad():
        for inputs, labels, img_ids in dataloader:
            inputs = inputs.to(device)
            logits = model(inputs)
            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())
            all_ids.extend(img_ids)

    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0), all_ids


def compute_calibration_metrics(
    probabilities: np.ndarray,
    labels: np.ndarray,
    num_bins: int = 10
) -> Dict[str, Any]:
    """
    Computes ECE, MCE, Brier score, NLL, and per-bin stats for reliability diagrams.
    Args:
        probabilities: (N, K) float array of predicted probabilities
        labels: (N,) int array of ground truth class indices
        num_bins: number of confidence bins (default 10)
    """
    num_samples, num_classes = probabilities.shape
    confidences = np.max(probabilities, axis=1)
    predictions = np.argmax(probabilities, axis=1)
    accuracies = (predictions == labels).astype(float)

    # 1. Expected Calibration Error (ECE) & Maximum Calibration Error (MCE)
    bin_boundaries = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    mce = 0.0
    bin_data = []

    for i in range(num_bins):
        bin_low = bin_boundaries[i]
        bin_high = bin_boundaries[i + 1]

        if i == num_bins - 1:
            in_bin = (confidences >= bin_low) & (confidences <= bin_high)
        else:
            in_bin = (confidences >= bin_low) & (confidences < bin_high)

        bin_count = int(np.sum(in_bin))

        if bin_count > 0:
            bin_acc = float(np.mean(accuracies[in_bin]))
            bin_conf = float(np.mean(confidences[in_bin]))
            bin_diff = abs(bin_acc - bin_conf)
            ece += (bin_count / num_samples) * bin_diff
            mce = max(mce, bin_diff)
        else:
            bin_acc = 0.0
            bin_conf = (bin_low + bin_high) / 2.0
            bin_diff = 0.0

        bin_data.append({
            "bin_index": i + 1,
            "bin_range": [round(bin_low, 2), round(bin_high, 2)],
            "count": bin_count,
            "accuracy": round(bin_acc, 4),
            "confidence": round(bin_conf, 4),
            "error_gap": round(bin_diff, 4)
        })

    # 2. Multi-class Brier Score: (1/N) * sum_i sum_k (p_ik - y_ik)^2
    one_hot_labels = np.zeros_like(probabilities)
    for idx, lbl in enumerate(labels):
        one_hot_labels[idx, lbl] = 1.0
    brier_score = float(np.mean(np.sum((probabilities - one_hot_labels) ** 2, axis=1)))

    # 3. Negative Log-Likelihood (NLL)
    eps = 1e-12
    nll = float(-np.mean(np.log(np.clip(probabilities[np.arange(num_samples), labels], eps, 1.0))))

    # 4. Top-1 Accuracy
    overall_acc = float(np.mean(accuracies))

    return {
        "num_samples": num_samples,
        "num_classes": num_classes,
        "top1_accuracy": round(overall_acc, 4),
        "ece": round(ece, 4),
        "ece_percentage": f"{ece * 100:.2f}%",
        "mce": round(mce, 4),
        "mce_percentage": f"{mce * 100:.2f}%",
        "brier_score": round(brier_score, 4),
        "negative_log_likelihood": round(nll, 4),
        "bin_details": bin_data
    }


def plot_reliability_diagrams(
    uncalibrated_metrics: Dict[str, Any],
    calibrated_metrics: Dict[str, Any],
    temperature: float,
    output_path: Path
):
    """Generates dual-panel publication-grade Reliability Diagrams comparing pre- vs post-calibration."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), gridspec_kw={"height_ratios": [3, 1]})
    plt.subplots_adjust(wspace=0.25, hspace=0.25)

    cases = [
        ("Uncalibrated Model (T = 1.00)", uncalibrated_metrics, axes[0, 0], axes[1, 0], "#e74c3c"),
        (f"Temperature-Scaled Model (T = {temperature:.2f})", calibrated_metrics, axes[0, 1], axes[1, 1], "#2ecc71")
    ]

    for title, metrics, ax_curve, ax_hist, color in cases:
        bins = metrics["bin_details"]
        bin_confs = [b["confidence"] for b in bins if b["count"] > 0]
        bin_accs = [b["accuracy"] for b in bins if b["count"] > 0]
        bin_counts = [b["count"] for b in bins]
        bin_centers = [(b["bin_range"][0] + b["bin_range"][1]) / 2.0 for b in bins]

        # Reliability Diagram (Top Panel)
        ax_curve.plot([0, 1], [0, 1], "--", color="#7f8c8d", linewidth=1.5, label="Perfect Calibration (acc = conf)")

        # Bar chart showing gap
        widths = 0.08
        for b in bins:
            if b["count"] > 0:
                center = (b["bin_range"][0] + b["bin_range"][1]) / 2.0
                acc = b["accuracy"]
                conf = b["confidence"]
                # Bar for accuracy
                ax_curve.bar(center, acc, width=widths, alpha=0.6, color="#3498db", edgecolor="#2980b9", align="center")
                # Bar for gap (over/under confidence)
                gap = conf - acc
                if gap > 0:
                    # Overconfidence
                    ax_curve.bar(center, gap, bottom=acc, width=widths, alpha=0.4, color="#e74c3c", edgecolor="#c0392b", hatch="//", label="Calibration Error (Overconfident)" if "Overconfident" not in ax_curve.get_legend_handles_labels()[1] else "")
                else:
                    # Underconfidence
                    ax_curve.bar(center, -gap, bottom=conf, width=widths, alpha=0.4, color="#f39c12", edgecolor="#d35400", hatch="\\\\", label="Calibration Error (Underconfident)" if "Underconfident" not in ax_curve.get_legend_handles_labels()[1] else "")

        ax_curve.set_xlim(0.0, 1.0)
        ax_curve.set_ylim(0.0, 1.05)
        ax_curve.set_xlabel("Predicted Confidence", fontsize=11, fontweight="semibold")
        ax_curve.set_ylabel("Empirical Accuracy", fontsize=11, fontweight="semibold")
        ax_curve.set_title(title, fontsize=13, fontweight="bold")
        ax_curve.grid(True, linestyle=":", alpha=0.6)

        # Annotations Box
        stats_text = (
            f"ECE: {metrics['ece_percentage']}\n"
            f"MCE: {metrics['mce_percentage']}\n"
            f"Brier: {metrics['brier_score']:.4f}\n"
            f"NLL: {metrics['negative_log_likelihood']:.4f}\n"
            f"Accuracy: {metrics['top1_accuracy'] * 100:.2f}%"
        )
        ax_curve.text(
            0.05, 0.72, stats_text,
            transform=ax_curve.transAxes,
            fontsize=10,
            fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#ffffff", edgecolor="#bdc3c7", alpha=0.9)
        )
        ax_curve.legend(loc="upper left", fontsize=8.5)

        # Confidence Histogram (Bottom Panel)
        ax_hist.bar(bin_centers, bin_counts, width=widths, color="#34495e", alpha=0.7, edgecolor="#2c3e50")
        ax_hist.set_xlim(0.0, 1.0)
        ax_hist.set_xlabel("Predicted Confidence Bin", fontsize=10)
        ax_hist.set_ylabel("Sample Count", fontsize=10)
        ax_hist.grid(True, linestyle=":", alpha=0.4)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved reliability diagram to: {output_path}")


def execute_confidence_calibration(
    checkpoint_path: Union[str, Path] = ARTIFACTS_MODELS_DIR / "mobilenet_v3_large_best.pt",
    val_csv: Union[str, Path] = WORKSPACE_DIR / "preprocessing" / "splits" / "val_split.csv",
    test_csv: Union[str, Path] = WORKSPACE_DIR / "preprocessing" / "splits" / "test_split.csv",
    batch_size: int = 32,
    device: str = "cpu"
) -> Dict[str, Any]:
    """
    Complete calibration pipeline:
    1. Loads model checkpoint.
    2. Collects validation set logits (N=345).
    3. Fits optimal Temperature T* on validation set ONLY.
    4. Collects test set logits (N=344).
    5. Evaluates test set calibration before (T=1.0) and after (T=T*).
    6. Generates reliability diagram and persists results.
    """
    ckpt_path = Path(checkpoint_path)
    dev = torch.device(device)
    ckpt = torch.load(ckpt_path, map_location=dev)
    model_name = ckpt.get("model_name", "mobilenet_v3_large")
    class_names = ckpt.get("class_names", CLASS_NAMES)
    class_to_idx = {cls: idx for idx, cls in enumerate(class_names)}

    model = create_classifier(model_name, num_classes=len(class_names), pretrained=False).to(dev)
    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)
    model.eval()

    # Datasets
    val_df = pd.read_csv(val_csv)
    test_df = pd.read_csv(test_csv)

    val_dataset = SimpleSplitDataset(val_df, class_to_idx)
    test_dataset = SimpleSplitDataset(test_df, class_to_idx)

    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    print(f"Extracting validation logits ({len(val_dataset)} samples)...")
    val_logits, val_labels, _ = extract_logits_and_labels(model, val_loader, dev)

    print(f"Extracting test logits ({len(test_dataset)} samples)...")
    test_logits, test_labels, _ = extract_logits_and_labels(model, test_loader, dev)

    # Fit Temperature Scaler on Validation Data ONLY
    scaler = TemperatureScaler(init_temperature=1.5)
    best_temperature = scaler.fit(val_logits, val_labels)
    print(f"Learned optimal temperature T* on validation split: {best_temperature:.4f}")

    # Uncalibrated Evaluation on Test Set (T = 1.0)
    uncal_probs = F.softmax(test_logits, dim=1).numpy()
    uncal_metrics = compute_calibration_metrics(uncal_probs, test_labels.numpy(), num_bins=10)

    # Calibrated Evaluation on Test Set (T = T*)
    cal_logits = scaler(test_logits)
    cal_probs = F.softmax(cal_logits, dim=1).detach().numpy()
    cal_metrics = compute_calibration_metrics(cal_probs, test_labels.numpy(), num_bins=10)

    # Summary
    summary = {
        "model_name": model_name,
        "checkpoint_file": ckpt_path.name,
        "trained_epoch": ckpt.get("epoch", 1),
        "validation_samples": len(val_dataset),
        "test_samples": len(test_dataset),
        "class_index_mapping": class_to_idx,
        "optimal_temperature_T": round(best_temperature, 4),
        "test_evaluation": {
            "uncalibrated_T1": uncal_metrics,
            "calibrated_T_star": cal_metrics,
            "ece_reduction": round(uncal_metrics["ece"] - cal_metrics["ece"], 4),
            "ece_reduction_percentage": f"{(uncal_metrics['ece'] - cal_metrics['ece']) * 100:.2f}%",
            "brier_reduction": round(uncal_metrics["brier_score"] - cal_metrics["brier_score"], 4)
        },
        "clinical_guidance": {
            "distinction": (
                "Raw model softmax scores reflect internal neural feature activation strength within a closed 6-class space. "
                "They must NOT be interpreted as true epidemiological or Bayesian disease probabilities. "
                "Temperature scaling calibrates confidence values so that predicted confidence matches empirical accuracy, "
                "mitigating dangerous overconfidence in clinical decision support."
            )
        }
    }

    # Save Reliability Diagram
    fig_path = ARTIFACTS_FIGURES_DIR / "calibration_reliability_diagram.png"
    plot_reliability_diagrams(uncal_metrics, cal_metrics, best_temperature, fig_path)

    docs_fig_path = DOCS_FIGURES_DIR / "calibration_reliability_diagram.png"
    docs_fig_path.parent.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copy(fig_path, docs_fig_path)

    # Save summary JSON
    summary_path = ARTIFACTS_MODELS_DIR / "calibration_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved calibration summary to: {summary_path}")

    return summary


if __name__ == "__main__":
    execute_confidence_calibration()

