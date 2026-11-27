"""
DermAI Image Preprocessing Pipeline
Implements the 8-stage clinical image preprocessing workflow:
  Step 1: Receive and preserve the original image
  Step 2: Validate and decode the image (JPEG/PNG, size, min/max dimensions)
  Step 3: Correct image orientation via EXIF orientation tags
  Step 4: Assess image quality (Resolution, Brightness, Contrast, Blur, Glare, Status)
  Step 5: Standardize color representation (Grayscale/RGBA -> 3-channel RGB)
  Step 6: Resize to defined image size (224x224, aspect-ratio preserved via padding)
  Step 7: Normalize pixel values (float32 [0, 1] or ImageNet standardized CHW tensor)
  Step 8: Save processed output and metadata
"""

import io
import os
import json
import hashlib
from dataclasses import dataclass, asdict
from typing import Tuple, Dict, Any, Union, Optional, List
from pathlib import Path
from PIL import Image, ImageOps
import cv2
import numpy as np

from preprocessing.config import PreprocessingConfig, DEFAULT_CONFIG

# -------------------------------------------------------------
# Custom Preprocessing Exceptions
# -------------------------------------------------------------

class PreprocessingError(Exception):
    """Base exception for all preprocessing failures."""
    pass

class CorruptedImageError(PreprocessingError):
    """Raised when image bytes cannot be decompressed or headers are broken."""
    pass

class UnsupportedFormatError(PreprocessingError):
    """Raised when file format is not supported (e.g. text, pdf, tiff)."""
    pass

class DimensionOutOfBoundsError(PreprocessingError):
    """Raised when image resolution fails minimum or maximum boundaries."""
    pass

class FileSizeExceededError(PreprocessingError):
    """Raised when raw payload exceeds maximum byte budget."""
    pass

# -------------------------------------------------------------
# Quality Assessment Result
# -------------------------------------------------------------

@dataclass
class QualityAssessment:
    """Standardized Clinical Image Quality Report (Step 4)."""
    status: str                         # "PASS", "WARNING", or "REJECT"
    reasons: List[str]                  # Detailed diagnostic explanations
    laplacian_blur_variance: float      # Sharpness metric
    is_blurred: bool
    mean_luminance: float               # Brightness metric [0, 255]
    is_underexposed: bool
    is_overexposed: bool
    rms_contrast: float                 # Contrast intensity-spread metric
    is_low_contrast: bool
    specular_glare_percentage: float    # Flash artifact reflection %
    has_heavy_glare: bool
    lesion_visibility: str              # Clinical review indicator
    background_interference: str        # Hair / ruler / border occlusion note

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

# -------------------------------------------------------------
# Preprocessing Result Dataclass
# -------------------------------------------------------------

@dataclass
class PreprocessingResult:
    """Holds all intermediate representations, final normalized tensor, and audit trail."""
    original_rgb: np.ndarray             # Step 1 & 2: H_orig x W_orig x 3 (uint8)
    oriented_rgb: np.ndarray             # Step 3: H_orig x W_orig x 3 (uint8, EXIF corrected)
    quality: QualityAssessment           # Step 4: Quality measurements & pass/warning status
    hair_removed_rgb: np.ndarray         # DullRazor inpaint (uint8)
    hair_mask: np.ndarray                # Hair detection mask (uint8: 0 or 255)
    color_standardized_rgb: np.ndarray   # Step 5: Standardized RGB (uint8)
    color_corrected_rgb: np.ndarray      # Photometric calibrated RGB (uint8)
    padded_resized_rgb: np.ndarray       # Step 6: 224 x 224 x 3 (uint8)
    normalized_tensor: np.ndarray        # Step 7: 3 x 224 x 224 (float32, PyTorch CHW)
    normalized_unit_range: np.ndarray    # Step 7: 224 x 224 x 3 (float32 in [0.0, 1.0])
    original_dimensions: Tuple[int, int] # (width, height)
    processed_dimensions: Tuple[int, int]# (224, 224)
    detected_mime: str
    config_applied: PreprocessingConfig

    @property
    def quality_metrics(self) -> Dict[str, Any]:
        return self.quality.to_dict()

# -------------------------------------------------------------
# DermAI Preprocessing Engine
# -------------------------------------------------------------

class DermAIPreprocessor:
    PNG_MAGIC_BYTES = b"\x89PNG\r\n\x1a\n"
    JPEG_MAGIC_BYTES = b"\xff\xd8\xff"

    def __init__(self, config: PreprocessingConfig = DEFAULT_CONFIG):
        self.config = config

    # ---------------------------------------------------------
    # Step 1 & 2: Receive, Preserve & Validate Image Content
    # ---------------------------------------------------------
    def validate_file_bytes(self, file_bytes: bytes, filename: str = "upload") -> str:
        """
        Step 2: Validates payload size, magic bytes, and PIL header integrity.
        Ensures a renamed non-image (e.g. text.jpg) is rejected before decoding.
        """
        if not file_bytes:
            raise CorruptedImageError(f"File '{filename}' contains 0 bytes.")
        if len(file_bytes) > self.config.max_file_size_bytes:
            mb = len(file_bytes) / (1024 * 1024)
            limit_mb = self.config.max_file_size_bytes / (1024 * 1024)
            raise FileSizeExceededError(
                f"File '{filename}' ({mb:.2f} MB) exceeds maximum allowed size ({limit_mb:.0f} MB)."
            )

        # Magic byte check
        if file_bytes.startswith(self.PNG_MAGIC_BYTES):
            detected_mime = "image/png"
        elif file_bytes.startswith(self.JPEG_MAGIC_BYTES):
            detected_mime = "image/jpeg"
        else:
            raise UnsupportedFormatError(
                f"Unsupported format for '{filename}'. Magic byte check failed. Allowed formats: PNG, JPEG."
            )

        # Header integrity verification
        try:
            with Image.open(io.BytesIO(file_bytes)) as im:
                im.verify()
        except Exception as e:
            raise CorruptedImageError(f"Decompression validation failed for '{filename}': {str(e)}")

        return detected_mime

    def load_image(self, source: Union[bytes, str]) -> Tuple[np.ndarray, str, Image.Image]:
        """
        Step 1 & 2: Decodes raw image without altering original source bytes.
        Returns (raw_rgb_array, detected_mime, pil_image).
        """
        if isinstance(source, str):
            if not os.path.isfile(source):
                raise PreprocessingError(f"Source file not found at path: {source}")
            with open(source, "rb") as f:
                raw_bytes = f.read()
            filename = os.path.basename(source)
        else:
            raw_bytes = source
            filename = "memory_buffer"

        detected_mime = self.validate_file_bytes(raw_bytes, filename)

        try:
            pil_img = Image.open(io.BytesIO(raw_bytes))
            # Keep copy so underlying buffer is preserved
            pil_img.load()
        except Exception as e:
            raise CorruptedImageError(f"Raster decoding failed for '{filename}': {str(e)}")

        w, h = pil_img.size
        if w < self.config.min_input_dimension or h < self.config.min_input_dimension:
            raise DimensionOutOfBoundsError(
                f"Image dimensions ({w}x{h}) smaller than required minimum ({self.config.min_input_dimension}x{self.config.min_input_dimension})."
            )
        if w > self.config.max_input_dimension or h > self.config.max_input_dimension:
            raise DimensionOutOfBoundsError(
                f"Image dimensions ({w}x{h}) exceed maximum allowable size ({self.config.max_input_dimension}x{self.config.max_input_dimension})."
            )

        return np.array(pil_img), detected_mime, pil_img

    # ---------------------------------------------------------
    # Step 3: Correct Image Orientation (EXIF Transpose)
    # ---------------------------------------------------------
    def correct_orientation(self, pil_img: Image.Image) -> Image.Image:
        """
        Step 3: Reads and applies EXIF orientation metadata (tags 1 to 8).
        Rotates or flips mobile smartphone photos to true upright orientation.
        Safely handles images without EXIF metadata without double rotation.
        """
        if not self.config.apply_exif_orientation:
            return pil_img

        try:
            # ImageOps.exif_transpose reads the orientation tag, transforms the image,
            # and strips/resets the orientation tag so it cannot be applied twice.
            oriented = ImageOps.exif_transpose(pil_img)
            return oriented if oriented is not None else pil_img
        except Exception:
            return pil_img

    # ---------------------------------------------------------
    # Step 4: Assess Image Quality
    # ---------------------------------------------------------
    def assess_quality(self, img_rgb: np.ndarray) -> QualityAssessment:
        """
        Step 4: Computes quantitative quality metrics across resolution,
        brightness, contrast, blur, and flash glare.
        Returns a structured QualityAssessment with status: 'PASS', 'WARNING', or 'REJECT'.
        """
        h, w = img_rgb.shape[:2]
        if img_rgb.ndim == 2:
            gray = img_rgb
        elif img_rgb.ndim == 3 and img_rgb.shape[2] == 1:
            gray = img_rgb[:, :, 0]
        elif img_rgb.ndim == 3 and img_rgb.shape[2] >= 3:
            gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_rgb

        # 1. Blur via Laplacian variance
        laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        is_blurred = laplacian_var < self.config.min_laplacian_sharpness

        # 2. Brightness (mean pixel intensity)
        mean_lum = float(np.mean(gray))
        is_underexposed = mean_lum < self.config.min_brightness
        is_overexposed = mean_lum > self.config.max_brightness

        # 3. Contrast (RMS intensity spread)
        rms_contrast = float(np.sqrt(np.mean((gray.astype(np.float32) - mean_lum) ** 2)))
        is_low_contrast = rms_contrast < self.config.min_contrast

        # 4. Specular flash glare %
        glare_pixels = np.sum(gray >= self.config.glare_luminance_threshold)
        glare_pct = float(glare_pixels / gray.size * 100.0)
        has_heavy_glare = glare_pct > self.config.max_glare_percentage

        # Evaluate clinical quality status
        reasons = []
        if w < self.config.min_input_dimension or h < self.config.min_input_dimension:
            reasons.append(f"Resolution ({w}x{h}) is below documented threshold ({self.config.min_input_dimension}px).")
        if is_blurred:
            reasons.append(f"Laplacian blur score ({laplacian_var:.1f}) is below threshold ({self.config.min_laplacian_sharpness:.1f}); image is out of focus.")
        if is_underexposed:
            reasons.append(f"Mean luminance ({mean_lum:.1f}) indicates severe underexposure (< {self.config.min_brightness:.1f}).")
        if is_overexposed:
            reasons.append(f"Mean luminance ({mean_lum:.1f}) indicates severe overexposure (> {self.config.max_brightness:.1f}).")
        if is_low_contrast:
            reasons.append(f"RMS contrast ({rms_contrast:.1f}) is low (< {self.config.min_contrast:.1f}); diagnostic features may be indistinct.")
        if has_heavy_glare:
            reasons.append(f"Specular flash glare covers {glare_pct:.1f}% of image (> {self.config.max_glare_percentage:.1f}%).")

        if any("Resolution" in r for r in reasons):
            status = "REJECT"
        elif len(reasons) > 0:
            status = "WARNING"
        else:
            status = "PASS"

        return QualityAssessment(
            status=status,
            reasons=reasons,
            laplacian_blur_variance=round(laplacian_var, 2),
            is_blurred=is_blurred,
            mean_luminance=round(mean_lum, 2),
            is_underexposed=is_underexposed,
            is_overexposed=is_overexposed,
            rms_contrast=round(rms_contrast, 2),
            is_low_contrast=is_low_contrast,
            specular_glare_percentage=round(glare_pct, 2),
            has_heavy_glare=has_heavy_glare,
            lesion_visibility="Suspected lesion present; requires attending clinician verification.",
            background_interference="Potential hair or skin marker artifacts; hair suppression applied."
        )

    # ---------------------------------------------------------
    # Step 5: Standardize Color Representation
    # ---------------------------------------------------------
    def standardize_color(self, pil_img: Image.Image) -> np.ndarray:
        """
        Step 5: Enforces uniform 3-channel RGB uint8 convention:
        - Grayscale ('L') converted to 3-channel RGB.
        - RGBA transparency composited onto clean neutral white background.
        - OpenCV BGR converted to RGB.
        - Leaves original image unchanged.
        """
        if pil_img.mode == "RGBA":
            # Composite over neutral white background to avoid black boundary corruption
            background = Image.new("RGB", pil_img.size, (255, 255, 255))
            background.paste(pil_img, mask=pil_img.split()[3])
            rgb_img = background
        elif pil_img.mode == "L":
            rgb_img = pil_img.convert("RGB")
        elif pil_img.mode != "RGB":
            rgb_img = pil_img.convert("RGB")
        else:
            rgb_img = pil_img

        return np.array(rgb_img, dtype=np.uint8)

    # ---------------------------------------------------------
    # Hair Removal & Artifact Reduction (DullRazor)
    # ---------------------------------------------------------
    def dull_razor_hair_removal(self, img_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        DullRazor Algorithm:
        1. Morphological black-hat transform detects dark hair strands.
        2. Binary thresholding creates hair mask.
        3. Telea inpainting restores underlying lesion texture.
        """
        if not self.config.enable_hair_removal:
            return img_rgb.copy(), np.zeros(img_rgb.shape[:2], dtype=np.uint8)

        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        k_size = self.config.hair_closing_kernel_size
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_size, k_size))
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

        _, hair_mask = cv2.threshold(
            blackhat, self.config.hair_threshold_delta, 255, cv2.THRESH_BINARY
        )

        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        inpainted_bgr = cv2.inpaint(
            img_bgr, hair_mask, inpaintRadius=self.config.hair_inpaint_radius, flags=cv2.INPAINT_TELEA
        )
        inpainted_rgb = cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)

        return inpainted_rgb, hair_mask

    def gray_world_color_constancy(self, img_rgb: np.ndarray) -> np.ndarray:
        """
        Von Kries Diagonal Gray-World Color Constancy:
        Normalizes illuminant color cast across diverse clinical camera sensors.
        """
        if not self.config.enable_color_constancy:
            return img_rgb.copy()

        img_float = img_rgb.astype(np.float32)
        mean_r = max(float(np.mean(img_float[:, :, 0])), 1e-5)
        mean_g = max(float(np.mean(img_float[:, :, 1])), 1e-5)
        mean_b = max(float(np.mean(img_float[:, :, 2])), 1e-5)

        mean_gray = (mean_r + mean_g + mean_b) / 3.0
        scale_r = mean_gray / mean_r
        scale_g = mean_gray / mean_g
        scale_b = mean_gray / mean_b

        calibrated = np.empty_like(img_float)
        calibrated[:, :, 0] = np.clip(img_float[:, :, 0] * scale_r, 0, 255)
        calibrated[:, :, 1] = np.clip(img_float[:, :, 1] * scale_g, 0, 255)
        calibrated[:, :, 2] = np.clip(img_float[:, :, 2] * scale_b, 0, 255)

        return calibrated.astype(np.uint8)

    # ---------------------------------------------------------
    # Step 6: Resize to Defined Image Size (Aspect Ratio Preserved)
    # ---------------------------------------------------------
    def aspect_preserving_resize_and_pad(
        self, img_rgb: np.ndarray, target_size: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        """
        Step 6: Standardizes image to provisional target size (e.g. 224x224).
        Preserves lesion aspect ratio via isotropic scaling and reflection padding.
        Uses bicubic interpolation (cv2.INTER_CUBIC) to maintain lesion edge acuity.
        """
        target_w, target_h = target_size or (self.config.target_width, self.config.target_height)
        h, w = img_rgb.shape[:2]

        scale = min(target_w / w, target_h / h)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))

        # Bicubic interpolation
        resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

        pad_top = (target_h - new_h) // 2
        pad_bottom = target_h - new_h - pad_top
        pad_left = (target_w - new_w) // 2
        pad_right = target_w - new_w - pad_left

        if self.config.padding_mode == "reflect":
            border_mode = cv2.BORDER_REFLECT_101
            padded = cv2.copyMakeBorder(
                resized, pad_top, pad_bottom, pad_left, pad_right, border_mode
            )
        else:
            padded = cv2.copyMakeBorder(
                resized, pad_top, pad_bottom, pad_left, pad_right,
                cv2.BORDER_CONSTANT, value=[0, 0, 0]
            )

        return padded

    # ---------------------------------------------------------
    # Step 7: Normalize Pixel Values
    # ---------------------------------------------------------
    def normalize_pixel_values(self, img_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Step 7: Maps 8-bit unsigned integer pixel values to floating point.
        Returns:
          1. unit_range: float32 in [0.0, 1.0], shape (H, W, 3)
          2. tensor_chw: PyTorch standardized CHW float32 tensor, shape (3, H, W)
             normalized using ImageNet constants (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]).
        """
        unit_range = img_rgb.astype(np.float32) / 255.0

        if self.config.normalization_mode == "imagenet":
            mean = np.array(self.config.normalization_mean, dtype=np.float32)
            std = np.array(self.config.normalization_std, dtype=np.float32)
            standardized = (unit_range - mean) / std
        else:
            standardized = unit_range

        # Transpose HWC -> CHW for deep learning frameworks
        tensor_chw = np.transpose(standardized, (2, 0, 1)).astype(np.float32)
        return unit_range, tensor_chw

    # ---------------------------------------------------------
    # End-to-End Execution Sequence
    # ---------------------------------------------------------
    def process_image(self, source: Union[bytes, str]) -> PreprocessingResult:
        """
        Executes complete Step 1 to Step 7 pipeline.
        """
        # Step 1 & 2: Receive, Preserve & Validate
        raw_array, detected_mime, pil_img = self.load_image(source)
        orig_w, orig_h = pil_img.size

        # Step 3: EXIF Orientation Correction
        oriented_pil = self.correct_orientation(pil_img)
        oriented_rgb = np.array(oriented_pil)

        # Step 5: Color Standardization (converts L / RGBA -> 3-channel RGB)
        standardized_rgb = self.standardize_color(oriented_pil)

        # Step 4: Quality Assessment on standardized RGB
        quality = self.assess_quality(standardized_rgb)

        # Optional Artifact Removal
        hair_removed_rgb, hair_mask = self.dull_razor_hair_removal(standardized_rgb)
        color_corrected_rgb = self.gray_world_color_constancy(hair_removed_rgb)

        # Step 6: Aspect-Ratio Preserving Resize & Pad to Defined Size (224x224)
        padded_resized_rgb = self.aspect_preserving_resize_and_pad(color_corrected_rgb)

        # Step 7: Pixel Value Normalization
        unit_range, tensor_chw = self.normalize_pixel_values(padded_resized_rgb)

        return PreprocessingResult(
            original_rgb=raw_array,
            oriented_rgb=oriented_rgb,
            quality=quality,
            hair_removed_rgb=hair_removed_rgb,
            hair_mask=hair_mask,
            color_standardized_rgb=standardized_rgb,
            color_corrected_rgb=color_corrected_rgb,
            padded_resized_rgb=padded_resized_rgb,
            normalized_tensor=tensor_chw,
            normalized_unit_range=unit_range,
            original_dimensions=(orig_w, orig_h),
            processed_dimensions=(self.config.target_width, self.config.target_height),
            detected_mime=detected_mime,
            config_applied=self.config
        )

    # ---------------------------------------------------------
    # Step 8: Save Processed Output and Metadata
    # ---------------------------------------------------------
    def save_processed_output(
        self,
        result: PreprocessingResult,
        output_dir: Union[str, Path],
        image_id: str,
        case_id: Optional[str] = None
    ) -> Dict[str, str]:
        """
        Step 8: Persists the processed image, model tensor, and reproducible audit metadata.
        Saves:
          - <image_id>_preprocessed.png: 8-bit standard RGB image (224x224)
          - <image_id>_tensor.npy: Standardized PyTorch float32 tensor (3, 224, 224)
          - <image_id>_metadata.json: Reproducible parameters and quality audit trail
        """
        dest_dir = Path(output_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)

        # 1. Save 8-bit visual image
        png_path = dest_dir / f"{image_id}_preprocessed.png"
        cv2.imwrite(
            str(png_path),
            cv2.cvtColor(result.padded_resized_rgb, cv2.COLOR_RGB2BGR)
        )

        # 2. Save numeric numpy tensor
        npy_path = dest_dir / f"{image_id}_tensor.npy"
        np.save(str(npy_path), result.normalized_tensor)

        # 3. Save JSON metadata
        meta_path = dest_dir / f"{image_id}_metadata.json"
        metadata = {
            "image_id": image_id,
            "case_id": case_id,
            "preprocessing_version": result.config_applied.pipeline_version,
            "processing_status": "COMPLETED",
            "detected_mime": result.detected_mime,
            "original_dimensions": {
                "width": result.original_dimensions[0],
                "height": result.original_dimensions[1]
            },
            "processed_dimensions": {
                "width": result.processed_dimensions[0],
                "height": result.processed_dimensions[1]
            },
            "parameters": {
                "target_width": result.config_applied.target_width,
                "target_height": result.config_applied.target_height,
                "interpolation": result.config_applied.interpolation,
                "padding_mode": result.config_applied.padding_mode,
                "color_space": result.config_applied.color_space,
                "normalization_mode": result.config_applied.normalization_mode,
                "normalization_mean": result.config_applied.normalization_mean,
                "normalization_std": result.config_applied.normalization_std
            },
            "quality_metrics": result.quality.to_dict(),
            "tensor_summary": {
                "shape": list(result.normalized_tensor.shape),
                "dtype": str(result.normalized_tensor.dtype),
                "min": float(result.normalized_tensor.min()),
                "max": float(result.normalized_tensor.max()),
                "mean": float(result.normalized_tensor.mean())
            }
        }

        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        return {
            "processed_image_path": str(png_path),
            "processed_tensor_path": str(npy_path),
            "metadata_path": str(meta_path)
        }
