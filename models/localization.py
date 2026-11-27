"""
DermAI Lesion Localization & Saliency Engine
Weakly Supervised Object Localization (WSOL) via Class Activation Mapping (Grad-CAM):
1. Audits dataset annotation availability (class labels vs bounding boxes vs pixel masks).
2. Generates Grad-CAM spatial activation maps from CNN convolutional backbones.
3. Derives estimated lesion bounding boxes [x_min, y_min, x_max, y_max].
4. Generates binary lesion segmentation masks via adaptive energy thresholding.
5. Computes energy concentration metrics (pointing game / energy inside box).
6. Generates visual comparison figures (Original | Grad-CAM | Bounding Box | Segmented Mask).

Important: PAD-UFES-20 provides image-level diagnostic labels only. Bounding-box and
pixel-level segmentation annotations are completely absent. Supervised detection or
segmentation cannot be claimed without external ground truth. WSOL is the scientifically
grounded, data-supported alternative.
"""

import io
import os
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from models.classifiers import create_classifier, CLASS_NAMES
from preprocessing.config import PreprocessingConfig, DEFAULT_CONFIG
from preprocessing.pipeline import DermAIPreprocessor

CLASS_FULL_NAMES = {
    "BCC": "Basal Cell Carcinoma",
    "ACK": "Actinic Keratosis",
    "NEV": "Melanocytic Nevus",
    "SEK": "Seborrheic Keratosis",
    "SCC": "Squamous Cell Carcinoma",
    "MEL": "Melanoma"
}


def resolve_padufes_image_path(img_id: str, base_dir: Union[str, Path] = WORKSPACE_DIR / "Padufes") -> Optional[Path]:
    """Locates an image file across the three PAD-UFES-20 image subdirectories."""
    b_path = Path(base_dir)
    # Check directly
    if (b_path / img_id).exists():
        return b_path / img_id
    # Check subfolders
    for part in ["imgs_part_1/imgs_part_1", "imgs_part_2/imgs_part_2", "imgs_part_3/imgs_part_3"]:
        cand = b_path / part / img_id
        if cand.exists():
            return cand
    return None


class DatasetAnnotationAudit:
    """Verifies and documents available annotation modalities in the selected dataset."""
    @staticmethod
    def audit_padufes() -> Dict[str, Any]:
        return {
            "dataset_name": "PAD-UFES-20",
            "total_samples": 2298,
            "unique_patients": 1373,
            "image_level_diagnostic_labels": True,
            "biopsy_verified_gold_standard": True,
            "bounding_box_coordinates": False,
            "pixel_level_segmentation_masks": False,
            "polygon_contours": False,
            "clinical_metadata": ["diameter_1", "diameter_2", "region", "itch", "grew", "hurt", "changed", "bleed", "elevation"],
            "annotation_limitation": (
                "PAD-UFES-20 provides clinical smartphone photographs annotated with image-level disease classes, "
                "physical diameter measurements (mm), and patient metadata. Spatial coordinates (bounding boxes [x_min, y_min, x_max, y_max]) "
                "and pixel-level ground truth binary masks are entirely absent from the dataset. "
                "Consequently, supervised object detection (Faster R-CNN, YOLO) and supervised segmentation (U-Net, DeepLab) "
                "cannot be trained directly on PAD-UFES-20 without ungrounded fabrication. "
                "Weakly Supervised Object Localization (WSOL) via Grad-CAM is the appropriate, data-supported approach."
            ),
            "feasible_approach": "Weakly Supervised Object Localization (WSOL) via Grad-CAM & Morphological Refinement"
        }


class GradCAMHook:
    """Manages PyTorch forward and backward hooks for extracting convolutional activations and gradients."""
    def __init__(self, target_layer: nn.Module):
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._handles = []
        self._register()

    def _register(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self._handles.append(self.target_layer.register_forward_hook(forward_hook))
        self._handles.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()


class DermAILocalizationEngine:
    """
    Weakly-Supervised Lesion Localization and Saliency Engine for DermAI.
    Hooks into the final convolutional feature extraction stage to generate
    class-discriminative activation heatmaps, bounding boxes, and binary masks.
    """
    def __init__(
        self,
        model: nn.Module,
        model_name: str,
        class_names: List[str] = CLASS_NAMES,
        device: Union[str, torch.device] = "cpu"
    ):
        self.model = model
        self.model_name = model_name
        self.class_names = class_names
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()

        self.target_layer = self._resolve_target_layer()
        self.hook = GradCAMHook(self.target_layer)
        self.preprocessor = DermAIPreprocessor(DEFAULT_CONFIG)

    def _resolve_target_layer(self) -> nn.Module:
        """Finds the last convolutional layer in the backbone for spatial feature extraction."""
        if hasattr(self.model, "backbone"):
            bb = self.model.backbone
            if hasattr(bb, "features") and len(bb.features) > 0:
                # MobileNetV2, MobileNetV3, EfficientNet-B0
                return bb.features[-1]
            elif hasattr(bb, "layer4") and len(bb.layer4) > 0:
                # ResNet-18, ResNet-50
                return bb.layer4[-1]

        # Generic fallback: search child modules backwards for Conv2d
        conv_layers = [m for m in self.model.modules() if isinstance(m, nn.Conv2d)]
        if conv_layers:
            return conv_layers[-1]
        raise ValueError(f"Could not automatically resolve target convolutional layer for model '{self.model_name}'.")

    def localize(
        self,
        image_input: Union[str, Path, bytes, np.ndarray, Image.Image],
        target_class_idx: Optional[int] = None,
        energy_threshold: float = 0.25
    ) -> Dict[str, Any]:
        """
        Executes Grad-CAM Weakly Supervised Object Localization on a single image.
        Returns:
            - predicted_class: Class code
            - confidence: Softmax probability
            - heatmap: 2D float array [0, 1] at original image resolution
            - bbox: [x_min, y_min, x_max, y_max] in pixel coordinates
            - bbox_normalized: [x1, y1, x2, y2] in [0, 1] relative coordinates
            - mask: 2D binary uint8 array (0 or 255)
            - energy_inside_box: Fraction of CAM energy inside the bounding box
            - area_ratio: Bounding box area divided by total image area
        """
        # Step 1: Decode image and extract raw RGB array & raw bytes
        raw_bytes: bytes
        if isinstance(image_input, (str, Path)):
            path = Path(image_input)
            if not path.exists():
                resolved = resolve_padufes_image_path(str(image_input))
                if resolved and resolved.exists():
                    path = resolved
                else:
                    raise FileNotFoundError(f"Image not found: {path}")
            with open(path, "rb") as f:
                raw_bytes = f.read()
            orig_pil = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            orig_rgb = np.array(orig_pil)
        elif isinstance(image_input, bytes):
            raw_bytes = image_input
            orig_pil = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            orig_rgb = np.array(orig_pil)
        elif isinstance(image_input, np.ndarray):
            if len(image_input.shape) == 2:
                orig_rgb = cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
            elif image_input.shape[2] == 3:
                orig_rgb = image_input.copy()
            else:
                orig_rgb = image_input[:, :, :3]
            orig_pil = Image.fromarray(orig_rgb)
            buf = io.BytesIO()
            orig_pil.save(buf, format="PNG")
            raw_bytes = buf.getvalue()
        elif isinstance(image_input, Image.Image):
            orig_pil = image_input.convert("RGB")
            orig_rgb = np.array(orig_pil)
            buf = io.BytesIO()
            orig_pil.save(buf, format="PNG")
            raw_bytes = buf.getvalue()
        else:
            raise ValueError(f"Unsupported image input type: {type(image_input)}")

        orig_h, orig_w = orig_rgb.shape[:2]

        # Step 2: Preprocess into normalized tensor batch (1, 3, 224, 224)
        prep = self.preprocessor.process_image(raw_bytes)
        tensor_batch = torch.from_numpy(prep.normalized_tensor).unsqueeze(0).float().to(self.device)
        tensor_batch.requires_grad_(True)

        # Step 3: Forward Pass
        self.model.zero_grad()
        logits = self.model(tensor_batch)
        probs = F.softmax(logits, dim=1).squeeze(0)

        if target_class_idx is None:
            target_class_idx = int(torch.argmax(probs).item())

        predicted_class = self.class_names[target_class_idx]
        confidence = float(probs[target_class_idx].item())

        # Step 4: Backward Pass on Target Logit
        target_score = logits[0, target_class_idx]
        target_score.backward()

        # Step 5: Compute Grad-CAM
        # activations: (1, C, H_feat, W_feat), gradients: (1, C, H_feat, W_feat)
        acts = self.hook.activations[0]       # (C, H_feat, W_feat)
        grads = self.hook.gradients[0]       # (C, H_feat, W_feat)

        # Global average pooling of gradients: alpha_k = mean(grads_k)
        weights = torch.mean(grads, dim=(1, 2))  # (C,)

        # Linear combination: L = sum(alpha_k * A_k)
        cam = torch.zeros(acts.shape[1:], dtype=torch.float32, device=self.device)
        for i, w in enumerate(weights):
            cam += w * acts[i]

        # Apply ReLU to retain only features that positively contribute to target class
        cam = F.relu(cam).cpu().numpy()

        # Normalize CAM to [0, 1]
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        # Resize heatmap to original image dimensions (W, H)
        heatmap_full = cv2.resize(cam, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
        heatmap_full = np.clip(heatmap_full, 0.0, 1.0)

        # Step 6: Extract Bounding Box & Binary Saliency Mask
        # Binary thresholding on CAM
        threshold_val = energy_threshold * float(np.max(heatmap_full))
        binary_cam = (heatmap_full >= threshold_val).astype(np.uint8) * 255

        # Morphological cleanup (close small holes, open to detach noise)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(5, orig_w // 50), max(5, orig_h // 50)))
        cleaned_mask = cv2.morphologyEx(binary_cam, cv2.MORPH_CLOSE, kernel)
        cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_OPEN, kernel)

        # Find connected components to isolate primary lesion region
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cleaned_mask, connectivity=8)

        if num_labels > 1:
            # Index 0 is background; find largest foreground component
            largest_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            x = int(stats[largest_idx, cv2.CC_STAT_LEFT])
            y = int(stats[largest_idx, cv2.CC_STAT_TOP])
            w = int(stats[largest_idx, cv2.CC_STAT_WIDTH])
            h = int(stats[largest_idx, cv2.CC_STAT_HEIGHT])
            bbox = [x, y, x + w, y + h]
            lesion_mask = (labels == largest_idx).astype(np.uint8) * 255
        else:
            # Fallback: full image if no component passed threshold
            bbox = [0, 0, orig_w, orig_h]
            lesion_mask = np.ones((orig_h, orig_w), dtype=np.uint8) * 255

        # Bounding box coordinates normalized to [0, 1]
        bbox_norm = [
            round(bbox[0] / orig_w, 4),
            round(bbox[1] / orig_h, 4),
            round(bbox[2] / orig_w, 4),
            round(bbox[3] / orig_h, 4)
        ]

        # Step 7: Localization Quality Metrics
        total_energy = float(np.sum(heatmap_full))
        if total_energy > 0:
            box_energy = float(np.sum(heatmap_full[bbox[1]:bbox[3], bbox[0]:bbox[2]]))
            energy_ratio = round(box_energy / total_energy, 4)
        else:
            energy_ratio = 1.0

        box_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        area_ratio = round(box_area / float(orig_w * orig_h), 4)

        return {
            "predicted_class": predicted_class,
            "predicted_class_name": CLASS_FULL_NAMES.get(predicted_class, predicted_class),
            "confidence": round(confidence, 4),
            "original_dimensions": [orig_w, orig_h],
            "bbox": bbox,
            "bbox_normalized": bbox_norm,
            "energy_inside_box": energy_ratio,
            "area_ratio": area_ratio,
            "heatmap": heatmap_full,
            "mask": lesion_mask,
            "original_rgb": orig_rgb
        }

    def close(self):
        """Removes PyTorch forward/backward hooks."""
        self.hook.remove()


def render_localization_panel(res: Dict[str, Any]) -> np.ndarray:
    """
    Renders a 4-panel visual comparison:
    [Original Image | Grad-CAM Heatmap Overlay | Bounding Box Overlay | Binary Lesion Mask]
    """
    orig_rgb = res["original_rgb"]
    orig_h, orig_w = orig_rgb.shape[:2]

    # Panel 1: Original
    p1 = orig_rgb.copy()

    # Panel 2: Heatmap Overlay
    heatmap = res["heatmap"]
    heatmap_u8 = (heatmap * 255).astype(np.uint8)
    heatmap_colored = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
    heatmap_colored_rgb = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    p2 = cv2.addWeighted(orig_rgb, 0.55, heatmap_colored_rgb, 0.45, 0)

    # Panel 3: Bounding Box Overlay
    p3 = orig_rgb.copy()
    bbox = res["bbox"]
    cls_tag = f"{res['predicted_class']} ({res['confidence'] * 100:.1f}%)"
    cv2.rectangle(p3, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), max(2, orig_w // 250))
    cv2.putText(
        p3,
        cls_tag,
        (bbox[0], max(25, bbox[1] - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.6, orig_w / 800),
        (0, 255, 0),
        2,
        cv2.LINE_AA
    )

    # Panel 4: Binary Mask Overlay on dark background
    mask = res["mask"]
    mask_rgb = np.zeros_like(orig_rgb)
    mask_rgb[mask > 0] = [255, 180, 60]  # Distinct lesion tint
    p4 = cv2.addWeighted(orig_rgb, 0.4, mask_rgb, 0.6, 0)
    # Draw contour outline
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(p4, contours, -1, (255, 255, 255), max(1, orig_w // 300))

    # Standardize panel sizes (e.g. 300x300 for composite display)
    target_dim = 320
    p1_r = cv2.resize(p1, (target_dim, target_dim))
    p2_r = cv2.resize(p2, (target_dim, target_dim))
    p3_r = cv2.resize(p3, (target_dim, target_dim))
    p4_r = cv2.resize(p4, (target_dim, target_dim))

    composite = np.hstack([p1_r, p2_r, p3_r, p4_r])
    return composite


def evaluate_localization_prototype(
    checkpoint_path: Union[str, Path],
    dataset_csv: Union[str, Path] = WORKSPACE_DIR / "preprocessing" / "splits" / "test_split.csv",
    num_samples_per_class: int = 1,
    output_figure_path: Optional[Path] = None,
    output_metrics_path: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Evaluates the WSOL localization engine on representative test samples across classes.
    Computes energy concentration, bounding box area ratios, and saves multi-panel figure.
    """
    import pandas as pd
    import matplotlib.pyplot as plt

    engine = create_localization_engine_from_checkpoint(checkpoint_path)
    df = pd.read_csv(dataset_csv)

    results_by_class: Dict[str, List[Dict[str, Any]]] = {cls: [] for cls in CLASS_NAMES}
    selected_panels: List[Tuple[str, str, np.ndarray, Dict[str, Any]]] = []

    # Process samples across classes
    for cls in CLASS_NAMES:
        cls_df = df[df["diagnostic"] == cls]
        sample_count = 0
        for _, row in cls_df.iterrows():
            img_id = row["img_id"]
            img_path = resolve_padufes_image_path(img_id)
            if not img_path:
                continue

            try:
                res = engine.localize(img_path)
                results_by_class[cls].append({
                    "img_id": img_id,
                    "true_class": cls,
                    "pred_class": res["predicted_class"],
                    "confidence": res["confidence"],
                    "energy_inside_box": res["energy_inside_box"],
                    "area_ratio": res["area_ratio"],
                    "bbox": res["bbox"],
                    "bbox_normalized": res["bbox_normalized"]
                })

                if sample_count < num_samples_per_class:
                    panel = render_localization_panel(res)
                    selected_panels.append((img_id, cls, panel, res))
                    sample_count += 1
            except Exception as e:
                print(f"[WARN] Localization failed for {img_id}: {e}")

    engine.close()

    # Aggregate Metrics
    all_energy = [item["energy_inside_box"] for cls_list in results_by_class.values() for item in cls_list]
    all_area = [item["area_ratio"] for cls_list in results_by_class.values() for item in cls_list]

    class_metrics = {}
    for cls, items in results_by_class.items():
        if items:
            class_metrics[cls] = {
                "num_samples": len(items),
                "mean_energy_inside_box": round(float(np.mean([x["energy_inside_box"] for x in items])), 4),
                "mean_area_ratio": round(float(np.mean([x["area_ratio"] for x in items])), 4)
            }
        else:
            class_metrics[cls] = {"num_samples": 0, "mean_energy_inside_box": 0.0, "mean_area_ratio": 0.0}

    summary_metrics = {
        "model_name": engine.model_name,
        "checkpoint": Path(checkpoint_path).name,
        "total_evaluated_samples": len(all_energy),
        "overall_mean_energy_inside_box": round(float(np.mean(all_energy)), 4) if all_energy else 0.0,
        "overall_mean_area_ratio": round(float(np.mean(all_area)), 4) if all_area else 0.0,
        "per_class_localization_metrics": class_metrics
    }

    # Generate Publication Comparison Montage
    if output_figure_path and len(selected_panels) > 0:
        fig, axes = plt.subplots(len(selected_panels), 4, figsize=(16, 3.2 * len(selected_panels)))
        if len(selected_panels) == 1:
            axes = np.expand_dims(axes, 0)

        plt.subplots_adjust(wspace=0.04, hspace=0.18, left=0.02, right=0.98, top=0.95, bottom=0.03)

        col_titles = [
            "Original Clinical Photo",
            "Grad-CAM Heatmap",
            "Weakly-Supervised Bounding Box",
            "Derived Lesion Mask"
        ]

        for col_idx, title in enumerate(col_titles):
            axes[0, col_idx].set_title(title, fontsize=12, fontweight="bold", pad=8)

        for row_idx, (img_id, cls, _, res) in enumerate(selected_panels):
            orig_rgb = res["original_rgb"]
            orig_h, orig_w = orig_rgb.shape[:2]

            # 1. Original
            axes[row_idx, 0].imshow(orig_rgb)
            axes[row_idx, 0].set_ylabel(
                f"{cls} ({res['predicted_class']})\nConf: {res['confidence']*100:.1f}%\nEnergy: {res['energy_inside_box']*100:.1f}%",
                fontsize=10,
                fontweight="semibold",
                labelpad=6
            )

            # 2. Heatmap overlay
            heatmap = res["heatmap"]
            heatmap_u8 = (heatmap * 255).astype(np.uint8)
            heatmap_colored = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
            heatmap_colored_rgb = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
            overlay = cv2.addWeighted(orig_rgb, 0.55, heatmap_colored_rgb, 0.45, 0)
            axes[row_idx, 1].imshow(overlay)

            # 3. Bounding box overlay
            bbox_img = orig_rgb.copy()
            bbox = res["bbox"]
            cv2.rectangle(bbox_img, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), max(2, orig_w // 250))
            axes[row_idx, 2].imshow(bbox_img)

            # 4. Mask
            mask = res["mask"]
            mask_overlay = orig_rgb.copy()
            mask_rgb = np.zeros_like(orig_rgb)
            mask_rgb[mask > 0] = [255, 160, 40]
            mask_blend = cv2.addWeighted(orig_rgb, 0.45, mask_rgb, 0.55, 0)
            axes[row_idx, 3].imshow(mask_blend)

            for ax in axes[row_idx]:
                ax.set_xticks([])
                ax.set_yticks([])

        output_figure_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_figure_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved localization figure to: {output_figure_path}")

    if output_metrics_path:
        import json
        output_metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_metrics_path, "w", encoding="utf-8") as f:
            json.dump(summary_metrics, f, indent=2)
        print(f"Saved localization metrics to: {output_metrics_path}")

    return summary_metrics


def create_localization_engine_from_checkpoint(
    checkpoint_path: Union[str, Path],
    device: str = "cpu"
) -> DermAILocalizationEngine:
    """Factory creating a localization engine from a saved checkpoint file."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device)
    model_name = ckpt.get("model_name", "mobilenet_v3_large")
    class_names = ckpt.get("class_names", CLASS_NAMES)

    model = create_classifier(model_name, num_classes=len(class_names), pretrained=False)
    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)

    return DermAILocalizationEngine(model, model_name=model_name, class_names=class_names, device=device)
