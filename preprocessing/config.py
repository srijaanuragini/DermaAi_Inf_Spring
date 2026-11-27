from dataclasses import dataclass, field
from typing import Tuple, List

@dataclass(frozen=True)
class PreprocessingConfig:
    """
    Immutable Preprocessing Pipeline Configuration.
    Follows IEC 62304 / ISO 14971 Medical Device Software Preprocessing Standards.
    
    CRITICAL METHODOLOGY NOTE ON DATA LEAKAGE PREVENTION:
    - Normalization statistics (mean and std) are strictly fixed constants.
    - They are either standard pre-trained transfer learning weights (ImageNet)
      or computed strictly on the training partition within cross-validation folds.
    - Under NO circumstances are test or evaluation images included in computing
      dataset-wide mean or variance, preventing data contamination and optimistic bias.
    """
    # Pipeline Version
    pipeline_version: str = "v1.0.0"

    # Spatial Geometry (Baseline Target Size: 224x224 as specified in Step 6)
    target_width: int = 224
    target_height: int = 224
    min_input_dimension: int = 100
    max_input_dimension: int = 8192
    padding_mode: str = "reflect"  # "reflect" (cv2.BORDER_REFLECT_101) or "constant"
    interpolation: str = "bicubic"  # cv2.INTER_CUBIC

    # Orientation Correction (Step 3)
    apply_exif_orientation: bool = True

    # DullRazor Hair Removal Parameters
    enable_hair_removal: bool = True
    hair_closing_kernel_size: int = 9  # Morphological structuring element size
    hair_threshold_delta: int = 12    # Black-hat intensity difference threshold
    hair_inpaint_radius: int = 3      # Inpainting neighborhood radius

    # Photometric Color Constancy (Step 5)
    enable_color_constancy: bool = True
    color_constancy_method: str = "gray_world"  # Von Kries diagonal model
    color_space: str = "RGB"

    # Model Tensor Normalization (Step 7: ImageNet / Fixed Training Partition Parameters)
    normalization_mode: str = "imagenet"  # "imagenet" or "zero_to_one"
    normalization_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    normalization_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)

    # Quality Assessment Thresholds (Step 4)
    min_laplacian_sharpness: float = 15.0  # Images below this are flagged with blur warning
    min_brightness: float = 40.0           # Mean intensity < 40 flagged as underexposed
    max_brightness: float = 220.0          # Mean intensity > 220 flagged as overexposed
    min_contrast: float = 20.0             # RMS contrast < 20 flagged as low contrast
    glare_luminance_threshold: int = 245   # Pixels with value >= 245 flagged as specular glare
    max_glare_percentage: float = 10.0     # > 10% glare flagged as excessive reflection

    # File Validation Constraints (Step 2)
    allowed_mime_types: List[str] = field(default_factory=lambda: ["image/png", "image/jpeg"])
    max_file_size_bytes: int = 25 * 1024 * 1024  # 25 MB

DEFAULT_CONFIG = PreprocessingConfig()
