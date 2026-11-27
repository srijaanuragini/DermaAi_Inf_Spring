"""
DermAI Real Inference Engine
Loads trained model checkpoints from disk and executes real, reproducible inference:
1. Validates input image format, decoding integrity, and dimensions.
2. Applies the standard 8-stage deterministic DermAI preprocessing pipeline.
3. Generates real logits, softmax class probabilities, and top prediction.
4. Returns structured prediction responses without fabricated data.
5. Gracefully handles corrupted, empty, or unsupported files.
"""

import os
import sys
import json
import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Union, Optional, Tuple, List
from PIL import Image
import numpy as np

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.classifiers import create_classifier, CLASS_NAMES, NUM_CLASSES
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

ARTIFACTS_MODELS_DIR = WORKSPACE_DIR / "artifacts" / "models"


def get_top_predictions(
    logits: torch.Tensor,
    class_names: List[str],
    top_n: int = 3
) -> List[Dict[str, Any]]:
    """
    Standardized Top-N prediction extractor matching DermAI confidence specification.
    Returns ranked class names, full descriptions, scores, and formatted percentages.
    """
    probabilities = F.softmax(logits, dim=1)

    top_probs, top_indices = torch.topk(
        probabilities,
        k=min(top_n, len(class_names)),
        dim=1
    )

    results = []
    for rank, (probability, index) in enumerate(zip(top_probs[0], top_indices[0])):
        cls_code = class_names[index.item()]
        results.append({
            "rank": rank + 1,
            "class_name": cls_code,
            "full_name": CLASS_FULL_NAMES.get(cls_code, cls_code),
            "score": round(probability.item(), 4),
            "percentage": f"{probability.item() * 100:.2f}%"
        })

    return results


class InferenceError(Exception):
    """Custom exception raised when inference input is corrupted or invalid."""
    pass


class DermAIInferenceEngine:
    """
    Production-grade inference engine for DermAI classification checkpoints.
    Ensures that predictions and probabilities strictly originate from the loaded neural network.
    """
    def __init__(
        self,
        checkpoint_path: Union[str, Path],
        device_name: str = "cpu",
        config: PreprocessingConfig = DEFAULT_CONFIG
    ):
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {self.checkpoint_path}")

        self.device = torch.device(device_name)
        self.config = config
        self.preprocessor = DermAIPreprocessor(config=config)

        # 1. Load Checkpoint Payload
        self.checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        self.model_name = self.checkpoint.get(
            "model_name",
            self.checkpoint.get("metadata", {}).get("model_name", "resnet18")
        )
        self.saved_epoch = self.checkpoint.get("epoch", "unknown")
        self.monitored_metric = self.checkpoint.get("monitored_metric", "val_loss")
        self.best_score = self.checkpoint.get("best_score", None)
        self.class_names = self.checkpoint.get("class_names", CLASS_NAMES)

        # 2. Reconstruct Architecture & Load State Dict
        self.model = create_classifier(
            self.model_name,
            num_classes=len(self.class_names),
            pretrained=False
        ).to(self.device)

        if "model_state_dict" in self.checkpoint:
            self.model.load_state_dict(self.checkpoint["model_state_dict"])
        else:
            self.model.load_state_dict(self.checkpoint)

        self.model.eval()

        # 3. Load Calibrated Temperature
        self.calibrated_temperature = 1.0
        cal_path = ARTIFACTS_MODELS_DIR / "calibration_summary.json"
        if cal_path.exists():
            try:
                import json
                with open(cal_path, "r", encoding="utf-8") as f:
                    cal_data = json.load(f)
                    self.calibrated_temperature = float(cal_data.get("optimal_temperature_T", 1.0))
            except Exception:
                self.calibrated_temperature = 1.0

    def predict(
        self,
        image_input: Union[str, Path, bytes, Image.Image],
        image_identifier: Optional[str] = None,
        temperature: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Runs complete inference pipeline on an image.
        Returns: Structured dictionary with predicted class, Top-3, Top-5,
                 uncalibrated & calibrated probabilities, class index mapping,
                 model metadata, and UTC inference timestamp.
        Raises: InferenceError if input is invalid or decoding fails.
        """
        # Step 1: Read raw bytes
        if isinstance(image_input, (str, Path)):
            img_path = Path(image_input)
            if not img_path.exists():
                raise InferenceError(f"Image file does not exist: {img_path}")
            if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
                raise InferenceError(f"Unsupported file extension: {img_path.suffix}. Allowed: .jpg, .jpeg, .png, .bmp, .webp")
            with open(img_path, "rb") as f:
                raw_bytes = f.read()
            if image_identifier is None:
                image_identifier = img_path.name
        elif isinstance(image_input, bytes):
            raw_bytes = image_input
            if image_identifier is None:
                image_identifier = "in_memory_bytes"
        elif isinstance(image_input, Image.Image):
            import io
            buf = io.BytesIO()
            image_input.save(buf, format="PNG")
            raw_bytes = buf.getvalue()
            if image_identifier is None:
                image_identifier = "pil_image"
        elif isinstance(image_input, np.ndarray):
            import io
            if len(image_input.shape) == 2:
                pil_img = Image.fromarray(image_input).convert("RGB")
            else:
                pil_img = Image.fromarray(image_input[:, :, :3])
            buf = io.BytesIO()
            pil_img.save(buf, format="PNG")
            raw_bytes = buf.getvalue()
            if image_identifier is None:
                image_identifier = "numpy_array"
        else:
            raise InferenceError(f"Unsupported input type: {type(image_input)}")

        if len(raw_bytes) == 0:
            raise InferenceError("Input image file is completely empty (0 bytes).")

        # Step 2: Validate and Preprocess Image
        try:
            prep_result = self.preprocessor.process_image(raw_bytes)
        except Exception as e:
            raise InferenceError(f"Image validation/preprocessing failed: {str(e)}")

        # Step 3: Prepare Tensor Batch (1, 3, 224, 224)
        tensor_chw = prep_result.normalized_tensor
        tensor_batch = torch.from_numpy(tensor_chw).unsqueeze(0).float().to(self.device)

        # Step 4: Neural Network Forward Pass (Raw & Calibrated)
        cal_temp = temperature if temperature is not None else self.calibrated_temperature
        with torch.no_grad():
            logits = self.model(tensor_batch)
            raw_probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
            cal_logits = logits / max(0.01, cal_temp)
            cal_probs = torch.softmax(cal_logits, dim=1).squeeze(0).cpu().numpy()

        pred_idx = int(np.argmax(raw_probs))
        pred_class = self.class_names[pred_idx]
        confidence = float(raw_probs[pred_idx])
        calibrated_confidence = float(cal_probs[pred_idx])

        # Step 5: Top-3 and Top-5 Predictions via get_top_predictions
        top_3 = get_top_predictions(logits, self.class_names, top_n=3)
        top_5 = get_top_predictions(logits, self.class_names, top_n=5)
        calibrated_top_3 = get_top_predictions(cal_logits, self.class_names, top_n=3)
        calibrated_top_5 = get_top_predictions(cal_logits, self.class_names, top_n=5)

        # Full distributions & Class Index Mapping
        all_probs = {cls_name: round(float(raw_probs[i]), 4) for i, cls_name in enumerate(self.class_names)}
        all_cal_probs = {cls_name: round(float(cal_probs[i]), 4) for i, cls_name in enumerate(self.class_names)}
        class_mapping = {str(i): cls for i, cls in enumerate(self.class_names)}
        inference_timestamp = datetime.now(timezone.utc).isoformat()

        return {
            "success": True,
            "image_id": image_identifier,
            "predicted_class": pred_class,
            "predicted_class_name": CLASS_FULL_NAMES.get(pred_class, pred_class),
            "confidence": round(confidence, 4),
            "confidence_percentage": f"{confidence * 100:.2f}%",
            "calibrated_confidence": round(calibrated_confidence, 4),
            "calibrated_confidence_percentage": f"{calibrated_confidence * 100:.2f}%",
            "temperature": round(cal_temp, 4),
            "is_calibrated": cal_temp != 1.0,
            "class_probabilities": all_probs,
            "calibrated_probabilities": all_cal_probs,
            "top_predictions": [
                {
                    "rank": item["rank"],
                    "class": item["class_name"],
                    "class_name": item["full_name"],
                    "probability": item["score"],
                    "percentage": item["percentage"]
                }
                for item in top_5
            ],
            "top_3_predictions": top_3,
            "top_5_predictions": top_5,
            "calibrated_top_3_predictions": calibrated_top_3,
            "calibrated_top_5_predictions": calibrated_top_5,
            "class_index_mapping": class_mapping,
            "model_metadata": {
                "model_name": self.model_name,
                "model_version": f"{self.model_name}-ep{self.saved_epoch}",
                "checkpoint_file": self.checkpoint_path.name,
                "trained_epoch": self.saved_epoch,
                "monitored_criterion": self.monitored_metric,
                "validation_score": round(self.best_score, 4) if self.best_score else None,
                "device": str(self.device),
                "temperature": round(cal_temp, 4),
                "inference_timestamp": inference_timestamp
            },
            "preprocessing_details": {
                "original_dimensions": list(prep_result.original_dimensions),
                "processed_dimensions": list(prep_result.processed_dimensions),
                "blur_laplacian_score": round(prep_result.quality.laplacian_blur_variance, 2),
                "aspect_ratio": round(prep_result.original_dimensions[0] / max(1, prep_result.original_dimensions[1]), 3)
            },
            "clinical_disclaimer": (
                "Notice: Model scores reflect neural network class activation strength over a closed set of 6 lesion classes. "
                "They do not represent epidemiological disease prevalence or standalone diagnostic probabilities. "
                "Temperature-scaled confidence reduces overconfidence, but clinical diagnosis requires comprehensive "
                "dermatological examination and histopathological correlation."
            )
        }


_cached_engines: Dict[str, DermAIInferenceEngine] = {}


def predict_skin_lesion(
    image_input: Union[str, Path, bytes, np.ndarray, Image.Image],
    checkpoint_path: Optional[Union[str, Path]] = None,
    top_n: int = 3,
    case_id: Optional[str] = None
) -> Dict[str, Any]:
    """
    Reusable, production-grade skin lesion inference function matching Nov 6 Task specifications.
    - Loads the trained model checkpoint (defaults to mobilenet_v3_large_best.pt).
    - Accepts actual images (path, bytes, ndarray, or PIL Image).
    - Applies standard deterministic 8-stage DermAI preprocessing.
    - Generates real neural predictions and Top-N alternatives (default Top-3).
    - Returns correct class codes, full medical names, and scores.
    - Handles corrupted, empty, or unreadable inputs gracefully with structured error reporting.
    """
    if checkpoint_path is None:
        cand = ARTIFACTS_MODELS_DIR / "mobilenet_v3_large_best.pt"
        if not cand.exists():
            cand = ARTIFACTS_MODELS_DIR / "config_a_lr_3e4_best.pt"
        checkpoint_path = cand
    else:
        checkpoint_path = Path(checkpoint_path)

    ckpt_key = str(checkpoint_path.resolve()) if checkpoint_path.exists() else str(checkpoint_path)
    if ckpt_key not in _cached_engines:
        try:
            _cached_engines[ckpt_key] = DermAIInferenceEngine(checkpoint_path)
        except Exception as e:
            return {
                "case_id": case_id,
                "status": "FAILED",
                "inference_status": "FAILED",
                "error": f"Failed to load checkpoint '{checkpoint_path}': {str(e)}",
                "model_version": "unknown",
                "timestamp": datetime.now(timezone.utc).isoformat()
            }

    engine = _cached_engines[ckpt_key]

    try:
        res = engine.predict(image_input, image_identifier=f"case_{case_id}" if case_id else None)
        top_list = res["top_3_predictions"] if top_n == 3 else (res["top_5_predictions"] if top_n == 5 else res["top_predictions"][:top_n])

        return {
            "case_id": case_id,
            "status": "SUCCESS",
            "inference_status": "COMPLETED",
            "predicted_class": res["predicted_class"],
            "predicted_class_name": res["predicted_class_name"],
            "confidence": res["confidence"],
            "confidence_percentage": res["confidence_percentage"],
            "calibrated_confidence": res["calibrated_confidence"],
            "calibrated_confidence_percentage": res["calibrated_confidence_percentage"],
            "temperature": res["temperature"],
            "top_predictions": top_list,
            "top_3_predictions": res["top_3_predictions"],
            "all_probabilities": res["class_probabilities"],
            "calibrated_probabilities": res["calibrated_probabilities"],
            "model_version": res["model_metadata"]["model_version"],
            "model_architecture": res["model_metadata"]["model_name"],
            "checkpoint_file": res["model_metadata"]["checkpoint_file"],
            "class_index_mapping": res["class_index_mapping"],
            "preprocessing": res["preprocessing_details"],
            "timestamp": res["model_metadata"]["inference_timestamp"],
            "clinical_disclaimer": res["clinical_disclaimer"]
        }
    except InferenceError as e:
        return {
            "case_id": case_id,
            "status": "FAILED",
            "inference_status": "FAILED",
            "error": str(e),
            "model_version": engine.model_name,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    except Exception as e:
        return {
            "case_id": case_id,
            "status": "FAILED",
            "inference_status": "FAILED",
            "error": f"Unexpected inference exception: {str(e)}",
            "model_version": engine.model_name,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }



def run_inference_cli():
    parser = argparse.ArgumentParser(description="DermAI Production Inference Engine")
    parser.add_argument("--image", type=str, required=True, help="Path to clinical dermoscopy image")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint (.pt)")
    parser.add_argument("--model", type=str, default="mobilenet_v3_large", help="Default model name if checkpoint not specified")
    parser.add_argument("--json", action="store_true", help="Print raw JSON response")

    args = parser.parse_args()

    # Locate checkpoint
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
    else:
        # Default fallback
        cand = ARTIFACTS_MODELS_DIR / f"{args.model}_best.pt"
        if not cand.exists():
            cand = ARTIFACTS_MODELS_DIR / "config_a_lr_3e4_best.pt"
        ckpt_path = cand

    print(f"Loading checkpoint: {ckpt_path}")
    engine = DermAIInferenceEngine(ckpt_path)

    try:
        res = engine.predict(args.image)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print("\n" + "=" * 60)
            print(f"      DERMAI CLINICAL INFERENCE REPORT      ")
            print("=" * 60)
            print(f"Image Identifier:       {res['image_id']}")
            print(f"Model Architecture:     {res['model_metadata']['model_name']} (Epoch {res['model_metadata']['trained_epoch']})")
            print(f"Primary Diagnosis:      {res['predicted_class']} ({res['predicted_class_name']})")
            print(f"Diagnostic Confidence:  {res['confidence_percentage']}")
            print(f"Image Dimensions:       {res['preprocessing_details']['original_dimensions']} -> {res['preprocessing_details']['processed_dimensions']}")
            print("\nAll Class Probabilities:")
            for item in res["top_predictions"]:
                bar = "█" * int(item["probability"] * 25)
                print(f"  [{item['rank']}] {item['class']:<4} ({item['class_name']:<24}): {item['percentage']:>6}  {bar}")
            print("=" * 60)
    except InferenceError as e:
        print(f"\n[INFERENCE ERROR] {str(e)}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    run_inference_cli()
