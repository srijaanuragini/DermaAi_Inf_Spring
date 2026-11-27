"""
DermAI Training-Time Augmentation Engine
Strictly separated from deterministic inference preprocessing.
Clinical Rationale:
  - Lesions are orientation-invariant (a melanoma is malignant regardless of orientation).
  - Rotations and flips expand diversity without corrupting diagnostic features.
  - Color jitter is restricted to subtle margins (±10%) to preserve vital melanin and erythema signals.
  - Inference preprocessing remains 100% deterministic.
"""

import random
from typing import Tuple, Optional
import numpy as np
import cv2

class DermAITrainingAugmentation:
    """
    Stochastic clinical image augmentation pipeline for training-time regularization.
    Applied exclusively during training; never during validation or inference.
    """
    def __init__(
        self,
        horizontal_flip_prob: float = 0.5,
        vertical_flip_prob: float = 0.5,
        rotation_90_prob: float = 0.5,
        subtle_rotation_prob: float = 0.5,
        max_subtle_angle: float = 15.0,
        color_jitter_prob: float = 0.4,
        brightness_range: Tuple[float, float] = (0.90, 1.10),
        contrast_range: Tuple[float, float] = (0.90, 1.10),
        cutout_prob: float = 0.25,
        cutout_max_size: int = 24
    ):
        self.horizontal_flip_prob = horizontal_flip_prob
        self.vertical_flip_prob = vertical_flip_prob
        self.rotation_90_prob = rotation_90_prob
        self.subtle_rotation_prob = subtle_rotation_prob
        self.max_subtle_angle = max_subtle_angle
        self.color_jitter_prob = color_jitter_prob
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
        self.cutout_prob = cutout_prob
        self.cutout_max_size = cutout_max_size

    def __call__(self, img_rgb: np.ndarray, seed: Optional[int] = None) -> np.ndarray:
        """
        Applies stochastic transformations to an RGB uint8 image matrix.
        """
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        augmented = img_rgb.copy()

        # 1. Random Horizontal Flip
        if random.random() < self.horizontal_flip_prob:
            augmented = cv2.flip(augmented, 1)

        # 2. Random Vertical Flip
        if random.random() < self.vertical_flip_prob:
            augmented = cv2.flip(augmented, 0)

        # 3. Random Orthogonal Rotation (90, 180, 270 degrees)
        if random.random() < self.rotation_90_prob:
            k = random.choice([1, 2, 3])
            augmented = np.rot90(augmented, k=k)

        # 4. Subtle Angle Rotation (±15 degrees with reflection padding)
        if random.random() < self.subtle_rotation_prob:
            angle = random.uniform(-self.max_subtle_angle, self.max_subtle_angle)
            h, w = augmented.shape[:2]
            center = (w // 2, h // 2)
            rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
            augmented = cv2.warpAffine(
                augmented,
                rot_mat,
                (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REFLECT_101
            )

        # 5. Mild Photometric Color Jitter (Melanin / Erythema preserving)
        if random.random() < self.color_jitter_prob:
            img_float = augmented.astype(np.float32)
            # Brightness factor
            b_factor = random.uniform(self.brightness_range[0], self.brightness_range[1])
            img_float = img_float * b_factor
            # Contrast factor around mean luminance
            c_factor = random.uniform(self.contrast_range[0], self.contrast_range[1])
            mean_lum = np.mean(img_float)
            img_float = (img_float - mean_lum) * c_factor + mean_lum
            augmented = np.clip(img_float, 0, 255).astype(np.uint8)

        # 6. Random Cutout (Simulates hair or ruler edge occlusion)
        if random.random() < self.cutout_prob:
            h, w = augmented.shape[:2]
            cut_h = random.randint(8, self.cutout_max_size)
            cut_w = random.randint(8, self.cutout_max_size)
            y = random.randint(0, h - cut_h)
            x = random.randint(0, w - cut_w)
            # Fill with mean color
            mean_color = np.mean(augmented, axis=(0, 1)).astype(np.uint8)
            augmented[y:y + cut_h, x:x + cut_w, :] = mean_color

        return augmented

