"""
DermAI Classification Dataset & Data Loader Module
Provides unified dataset abstraction for PAD-UFES-20 classification.
Strictly separates training-time augmentation from deterministic evaluation preprocessing.
"""

import os
from typing import List, Dict, Any, Optional, Tuple, Union
import numpy as np
import pandas as pd
from PIL import Image

from preprocessing.config import PreprocessingConfig, DEFAULT_CONFIG
from preprocessing.pipeline import DermAIPreprocessor
from preprocessing.augmentation import DermAITrainingAugmentation

# Standardized Class Alphabetical Mapping
CLASS_NAMES = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
LABEL_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}
IDX_TO_LABEL = {i: name for i, name in enumerate(CLASS_NAMES)}

CLASS_FULL_NAMES = {
    "BCC": "Basal Cell Carcinoma",
    "ACK": "Actinic Keratosis",
    "NEV": "Melanocytic Nevus",
    "SEK": "Seborrheic Keratosis",
    "SCC": "Squamous Cell Carcinoma",
    "MEL": "Melanoma"
}

class DermAIDataset:
    """
    Dermatological Classification Dataset.
    Supports Train, Validation, and Test splits with strict data leakage prevention.
    """
    def __init__(
        self,
        metadata_df: pd.DataFrame,
        images_dir: Union[str, Dict[str, str]],
        mode: str = "eval",  # "train" or "eval"
        config: PreprocessingConfig = DEFAULT_CONFIG,
        augmentation: Optional[DermAITrainingAugmentation] = None,
        use_cache: bool = True
    ):
        """
        Args:
            metadata_df: DataFrame containing at least 'img_id' and 'diagnostic' columns.
            images_dir: Base directory or dict mapping filename -> full file path.
            mode: "train" enables stochastic augmentations; "eval" is 100% deterministic.
            config: Preprocessing configuration parameters.
            augmentation: Optional custom augmentation instance for training.
            use_cache: Cache raw bytes and deterministic evaluation tensors in memory.
        """
        self.df = metadata_df.reset_index(drop=True)
        self.images_dir = images_dir
        self.mode = mode.lower()
        self.config = config
        self.preprocessor = DermAIPreprocessor(config=config)
        self.use_cache = use_cache
        self._cache = {}
        self._raw_cache = {}
        self._standardized_cache = {}

        if self.mode == "train":
            self.augmentation = augmentation or DermAITrainingAugmentation()
        else:
            self.augmentation = None

        # Build file path index if dict is not provided
        if isinstance(images_dir, dict):
            self.file_map = images_dir
        elif "file_path" in self.df.columns and not self.df["file_path"].isna().all():
            self.file_map = {
                row["img_id"]: row["file_path"]
                for _, row in self.df.iterrows()
                if pd.notna(row.get("file_path"))
            }
        else:
            self.file_map = {}
            if images_dir and os.path.exists(str(images_dir)):
                import glob
                for p in glob.glob(os.path.join(str(images_dir), "**", "*.png"), recursive=True):
                    self.file_map[os.path.basename(p)] = p
            for idx, row in self.df.iterrows():
                fname = row["img_id"]
                if fname not in self.file_map:
                    self.file_map[fname] = os.path.join(str(images_dir), fname)

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_file_path(self, filename: str) -> str:
        return self.file_map.get(filename, filename)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Loads and processes a single dataset sample.
        Returns:
            dict containing:
              - 'tensor': Normalized PyTorch float32 CHW array (3, 224, 224)
              - 'label_idx': Integer class target (0 to 5)
              - 'label_name': Diagnostic acronym (e.g. 'BCC')
              - 'image_id': Filename identifier
              - 'patient_id': De-identified patient code
              - 'metadata': Full clinical row dict
        """
        if self.use_cache and self.mode != "train" and idx in self._cache:
            return self._cache[idx]

        row = self.df.iloc[idx]
        img_filename = row["img_id"]
        label_name = row["diagnostic"]
        label_idx = LABEL_TO_IDX[label_name]
        patient_id = row.get("patient_id", "UNKNOWN")

        file_path = self._resolve_file_path(img_filename)
        if self.use_cache and idx in self._raw_cache:
            raw_bytes = self._raw_cache[idx]
        else:
            with open(file_path, "rb") as f:
                raw_bytes = f.read()
            if self.use_cache:
                self._raw_cache[idx] = raw_bytes

        if self.mode == "train" and self.augmentation:
            # Training Pipeline:
            # 1. Decode & Orient (Cached in memory if use_cache=True)
            if self.use_cache and idx in self._standardized_cache:
                standardized = self._standardized_cache[idx]
            else:
                _, _, pil_img = self.preprocessor.load_image(raw_bytes)
                oriented = self.preprocessor.correct_orientation(pil_img)
                standardized = self.preprocessor.standardize_color(oriented)
                if self.use_cache:
                    self._standardized_cache[idx] = standardized
            
            # 2. Stochastic Data Augmentation (Train-time only)
            augmented = self.augmentation(standardized)
            
            # 3. Spatial Resize & Padding to 224x224
            padded = self.preprocessor.aspect_preserving_resize_and_pad(augmented)
            
            # 4. Tensor Normalization (CHW float32)
            _, tensor_chw = self.preprocessor.normalize_pixel_values(padded)
        else:
            # Deterministic Evaluation Pipeline:
            # 1. Full 8-stage deterministic preprocessing without stochastic distortion
            res = self.preprocessor.process_image(raw_bytes)
            tensor_chw = res.normalized_tensor

        result = {
            "tensor": tensor_chw,
            "label_idx": label_idx,
            "label_name": label_name,
            "image_id": img_filename,
            "patient_id": patient_id,
            "metadata": row.to_dict()
        }
        if self.use_cache and self.mode != "train":
            self._cache[idx] = result
        return result

    def get_batch(self, batch_size: int = 16, shuffle: bool = True) -> Dict[str, Any]:
        """
        Generates a stacked mini-batch of tensors and labels.
        """
        indices = np.arange(len(self))
        if shuffle:
            np.random.shuffle(indices)
        batch_indices = indices[:min(batch_size, len(self))]

        samples = [self[i] for i in batch_indices]
        batch_tensors = np.stack([s["tensor"] for s in samples], axis=0) # (B, 3, 224, 224)
        batch_labels = np.array([s["label_idx"] for s in samples], dtype=np.int64)

        return {
            "tensors": batch_tensors,
            "labels": batch_labels,
            "label_names": [s["label_name"] for s in samples],
            "image_ids": [s["image_id"] for s in samples],
            "patient_ids": [s["patient_id"] for s in samples]
        }


class DermAITorchDataset:
    """
    PyTorch Dataset wrapper around DermAIDataset for native DataLoader compatibility.
    Yields (torch.FloatTensor, torch.LongTensor, metadata_dict).
    """
    def __init__(self, dermai_dataset: DermAIDataset):
        self.dataset = dermai_dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Tuple[Any, int, Dict[str, Any]]:
        import torch
        sample = self.dataset[idx]
        tensor = torch.from_numpy(sample["tensor"]).float()
        label = sample["label_idx"]
        meta = {
            "image_id": sample["image_id"],
            "patient_id": sample["patient_id"],
            "label_name": sample["label_name"]
        }
        return tensor, label, meta
