"""
DermAI Image Quality Assessment Service
Assesses clinical suitability of skin lesion photographs:
1. Validates file existence, format integrity, file size, and decoding.
2. Extracts quantitative proxies: resolution, blur (Laplacian variance), brightness, and exposure fractions.
3. Applies configurable decision rules to assign:
   - 'good_quality'
   - 'acceptable_quality'
   - 'poor_quality'
   - 'invalid'
4. Produces actionable guidance (PROCEED vs RECAPTURE) to prevent poor photos from silently entering AI inference.

IMPORTANT: Assesses photographic suitability only. Does NOT classify or predict disease.
"""

import io
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Union
import cv2
import numpy as np
from PIL import Image

# Allowed image extensions
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
MAGIC_PNG = b"\x89PNG\r\n\x1a\n"
MAGIC_JPEG = b"\xff\xd8\xff"


@dataclass
class QualityConfig:
    """Configurable decision thresholds for dermatological image assessment."""
    min_width: int = 224
    min_height: int = 224
    max_width: int = 4096
    max_height: int = 4096
    max_file_size_bytes: int = 15 * 1024 * 1024  # 15 MB
    min_blur_score: float = 50.0                # Severe blur threshold (Laplacian variance)
    warning_blur_score: float = 100.0           # Moderate focus warning threshold
    min_brightness: float = 40.0                # Severe underexposure threshold [0, 255]
    max_brightness: float = 215.0               # Severe overexposure threshold [0, 255]
    dark_fraction_threshold: float = 0.50       # Fraction of pixels <= 10
    bright_fraction_threshold: float = 0.50     # Fraction of pixels >= 245
    min_contrast: float = 20.0                  # RMS contrast (std dev of grayscale)


DEFAULT_QUALITY_CONFIG = QualityConfig()


class ImageQualityAssessor:
    """Production quality engine for evaluating skin lesion images."""

    def __init__(self, config: Optional[QualityConfig] = None):
        self.config = config or DEFAULT_QUALITY_CONFIG

    def assess(self, image_input: Union[str, Path, bytes, np.ndarray, Image.Image]) -> Dict[str, Any]:
        """
        Executes complete quality validation pipeline on the given input.
        Returns a structured dictionary with status, metrics, issues, and actionable recommendation.
        Guaranteed not to raise uncaught exceptions or crash on corrupted inputs.
        """
        # -------------------------------------------------------------
        # Requirement 1: Validate Image File & Decompress
        # -------------------------------------------------------------
        raw_bytes: Optional[bytes] = None
        cv_image: Optional[np.ndarray] = None

        if isinstance(image_input, (str, Path)):
            path = Path(image_input)
            if not path.is_file():
                return {
                    "status": "invalid",
                    "is_valid": False,
                    "width": None,
                    "height": None,
                    "blur_score": None,
                    "brightness": None,
                    "dark_fraction": None,
                    "bright_fraction": None,
                    "contrast": None,
                    "issues": ["file_not_found"],
                    "actionable_recommendation": "RECAPTURE",
                    "message": "Image file does not exist on disk."
                }

            if path.suffix.lower() not in ALLOWED_EXTENSIONS:
                return {
                    "status": "invalid",
                    "is_valid": False,
                    "width": None,
                    "height": None,
                    "blur_score": None,
                    "brightness": None,
                    "dark_fraction": None,
                    "bright_fraction": None,
                    "contrast": None,
                    "issues": ["unsupported_format"],
                    "actionable_recommendation": "RECAPTURE",
                    "message": f"Unsupported file extension '{path.suffix}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
                }

            try:
                with open(path, "rb") as f:
                    raw_bytes = f.read()
            except Exception as e:
                return {
                    "status": "invalid",
                    "is_valid": False,
                    "width": None,
                    "height": None,
                    "blur_score": None,
                    "brightness": None,
                    "dark_fraction": None,
                    "bright_fraction": None,
                    "contrast": None,
                    "issues": ["unreadable_image"],
                    "actionable_recommendation": "RECAPTURE",
                    "message": f"Failed to read file from disk: {str(e)}"
                }

        elif isinstance(image_input, bytes):
            raw_bytes = image_input

        elif isinstance(image_input, np.ndarray):
            cv_image = image_input

        elif isinstance(image_input, Image.Image):
            try:
                cv_image = cv2.cvtColor(np.array(image_input.convert("RGB")), cv2.COLOR_RGB2BGR)
            except Exception as e:
                return {
                    "status": "invalid",
                    "is_valid": False,
                    "width": None,
                    "height": None,
                    "blur_score": None,
                    "brightness": None,
                    "dark_fraction": None,
                    "bright_fraction": None,
                    "contrast": None,
                    "issues": ["unreadable_image"],
                    "actionable_recommendation": "RECAPTURE",
                    "message": f"Failed to convert PIL Image: {str(e)}"
                }
        else:
            return {
                "status": "invalid",
                "is_valid": False,
                "width": None,
                "height": None,
                "blur_score": None,
                "brightness": None,
                "dark_fraction": None,
                "bright_fraction": None,
                "contrast": None,
                "issues": ["unsupported_input_type"],
                "actionable_recommendation": "RECAPTURE",
                "message": f"Input type '{type(image_input)}' is not supported."
            }

        # Check raw bytes constraints
        if raw_bytes is not None:
            if len(raw_bytes) == 0:
                return {
                    "status": "invalid",
                    "is_valid": False,
                    "width": None,
                    "height": None,
                    "blur_score": None,
                    "brightness": None,
                    "dark_fraction": None,
                    "bright_fraction": None,
                    "contrast": None,
                    "issues": ["empty_file"],
                    "actionable_recommendation": "RECAPTURE",
                    "message": "Uploaded image file is empty (0 bytes)."
                }

            if len(raw_bytes) > self.config.max_file_size_bytes:
                max_mb = self.config.max_file_size_bytes / (1024 * 1024)
                actual_mb = len(raw_bytes) / (1024 * 1024)
                return {
                    "status": "invalid",
                    "is_valid": False,
                    "width": None,
                    "height": None,
                    "blur_score": None,
                    "brightness": None,
                    "dark_fraction": None,
                    "bright_fraction": None,
                    "contrast": None,
                    "issues": ["file_size_exceeded"],
                    "actionable_recommendation": "RECAPTURE",
                    "message": f"File size ({actual_mb:.2f} MB) exceeds maximum allowed limit ({max_mb:.0f} MB)."
                }

            # Decode bytes via OpenCV / Pillow
            try:
                np_arr = np.frombuffer(raw_bytes, np.uint8)
                cv_image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            except Exception:
                cv_image = None

            # Fallback to Pillow if OpenCV imdecode failed
            if cv_image is None:
                try:
                    with Image.open(io.BytesIO(raw_bytes)) as pil_img:
                        pil_img.verify()
                    with Image.open(io.BytesIO(raw_bytes)) as pil_img:
                        rgb = pil_img.convert("RGB")
                        cv_image = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
                except Exception:
                    cv_image = None

            if cv_image is None:
                return {
                    "status": "invalid",
                    "is_valid": False,
                    "width": None,
                    "height": None,
                    "blur_score": None,
                    "brightness": None,
                    "dark_fraction": None,
                    "bright_fraction": None,
                    "contrast": None,
                    "issues": ["unreadable_image"],
                    "actionable_recommendation": "RECAPTURE",
                    "message": "Image is unsupported, truncated, or cannot be decoded."
                }

        if cv_image is None or cv_image.size == 0:
            return {
                "status": "invalid",
                "is_valid": False,
                "width": None,
                "height": None,
                "blur_score": None,
                "brightness": None,
                "dark_fraction": None,
                "bright_fraction": None,
                "contrast": None,
                "issues": ["unreadable_image"],
                "actionable_recommendation": "RECAPTURE",
                "message": "Image decoded to an empty pixel matrix."
            }

        # -------------------------------------------------------------
        # Requirement 2: Measure Quantitative Image Quality Proxies
        # -------------------------------------------------------------
        height, width = cv_image.shape[:2]

        if len(cv_image.shape) == 3:
            gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = cv_image

        # 1. Blur Score: Variance of the Laplacian
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        blur_score = float(laplacian.var())

        # 2. Brightness: Mean grayscale intensity
        brightness = float(gray.mean())

        # 3. Exposure Fractions
        dark_fraction = float(np.mean(gray <= 10))
        bright_fraction = float(np.mean(gray >= 245))

        # 4. Contrast: Standard deviation of pixel intensities
        contrast = float(gray.std())

        # -------------------------------------------------------------
        # Requirement 3: Make Quality Decision Based on Rules
        # -------------------------------------------------------------
        issues: List[str] = []

        # Resolution checks
        if width < self.config.min_width or height < self.config.min_height:
            issues.append("low_resolution")
        elif width > self.config.max_width or height > self.config.max_height:
            issues.append("oversized_dimension")

        # Blur / Focus check
        if blur_score < self.config.min_blur_score:
            issues.append("possible_blur")
        elif blur_score < self.config.warning_blur_score:
            issues.append("borderline_sharpness")

        # Exposure & Lighting checks
        if brightness < self.config.min_brightness:
            issues.append("possible_underexposure")
        elif brightness > self.config.max_brightness:
            issues.append("possible_overexposure")

        if dark_fraction > self.config.dark_fraction_threshold:
            issues.append("large_dark_region")

        if bright_fraction > self.config.bright_fraction_threshold:
            issues.append("large_bright_region")

        if contrast < self.config.min_contrast:
            issues.append("low_contrast")

        # Categorize Severity
        serious_issues = {
            "low_resolution",
            "possible_blur",
            "possible_underexposure",
            "possible_overexposure",
            "large_dark_region",
            "large_bright_region"
        }

        has_serious = any(issue in serious_issues for issue in issues)

        if has_serious:
            status = "poor_quality"
            recommendation = "RECAPTURE"
            issue_str = ", ".join(issues)
            message = (
                f"Image quality is insufficient for clinical assessment (detected: {issue_str}). "
                "Image requires recapture or replacement under improved focus and lighting."
            )
        elif issues:
            status = "acceptable_quality"
            recommendation = "PROCEED"
            issue_str = ", ".join(issues)
            message = (
                f"Image passed initial technical checks with minor quality notices ({issue_str}). "
                "Suitable to proceed, but optimal lighting is recommended."
            )
        else:
            status = "good_quality"
            recommendation = "PROCEED"
            message = "Image passed all technical quality checks. Suitable for clinical analysis."

        return {
            "status": status,
            "is_valid": True,
            "width": width,
            "height": height,
            "blur_score": round(blur_score, 2),
            "brightness": round(brightness, 2),
            "dark_fraction": round(dark_fraction, 3),
            "bright_fraction": round(bright_fraction, 3),
            "contrast": round(contrast, 2),
            "issues": issues,
            "actionable_recommendation": recommendation,
            "message": message,
        }


# Global singleton instance for module-level convenience
_default_assessor = ImageQualityAssessor()


def assess_image_quality(
    image_input: Union[str, Path, bytes, np.ndarray, Image.Image],
    config: Optional[QualityConfig] = None
) -> Dict[str, Any]:
    """
    Convenience function matching user specification:
    Accepts an image path, bytes, or array, and returns a dictionary with status,
    measurements, detected issues, and an actionable message.
    """
    assessor = ImageQualityAssessor(config) if config else _default_assessor
    return assessor.assess(image_input)

