# DermAI Milestone Oct 19 Deliverable: Dataset Preparation & Preprocessing Finalization

## Executive Summary
This report documents the completion of the **Oct 19 Milestone** for the DermAI Clinical Diagnostic System:
1. **Finalizing Preprocessing for Model Input**: Hardening the inference preprocessing pipeline into a clean, reusable architecture, ensuring consistent input dimensions ($3 \times 224 \times 224$, PyTorch CHW order, float32, ImageNet normalized), programmatically and visually verifying outputs, and strictly isolating training-time augmentation from deterministic inference preprocessing.
2. **Preparing the Classification Dataset**: Rigorous auditing of the target **PAD-UFES-20** dataset, verification of the 6 diagnostic class labels, construction of patient-stratified $70\% / 15\% / 15\%$ Train/Val/Test splits with zero patient leakage, statistical analysis of class proportions, and formal audit documentation of lesion masks and bounding-box availability.

---

## 1. Classification Dataset Confirmation & Audit

### 1.1 Dataset Identity & Class Labels
- **Dataset**: PAD-UFES-20 (Publicly available, de-identified dermatological smartphone image dataset collected at Universidade Federal do Espírito Santo, Brazil).
- **Total Images**: 2,298 high-resolution clinical photographs.
- **Unique Patients**: 1,373 distinct patients (mean: 1.67 images/patient, range: 1 to 14 images/patient).
- **Target Diagnostic Classes**: Exactly 6 clinical categories:

| Index | Code | Full Medical Name | Malignancy Status | Full Sample Count | Full Dataset % |
|:-----:|:----:|:-------------------|:-----------------:|:-----------------:|:--------------:|
| 0 | **BCC** | Basal Cell Carcinoma | Malignant (Non-melanoma) | 845 | 36.77% |
| 1 | **ACK** | Actinic Keratosis | Pre-malignant | 730 | 31.77% |
| 2 | **NEV** | Melanocytic Nevus | Benign | 244 | 10.62% |
| 3 | **SEK** | Seborrheic Keratosis | Benign | 235 | 10.23% |
| 4 | **SCC** | Squamous Cell Carcinoma | Malignant (Non-melanoma) | 192 | 8.36% |
| 5 | **MEL** | Melanoma | Highly Malignant | 52 | 2.26% |
| **Total** | - | - | - | **2,298** | **100.0%** |

### 1.2 Annotation Audit: Lesion Masks & Bounding Boxes
A comprehensive scan and audit of the PAD-UFES-20 dataset on disk confirmed:
- **Pixel-level segmentation masks**: **DO NOT EXIST** in PAD-UFES-20. No raster masks or contour polygons are provided.
- **Bounding-box annotations**: **DO NOT EXIST** in PAD-UFES-20. No spatial coordinates (`[x, y, w, h]`) are provided.
- **Available Annotations**:
  1. *Diagnostic Label*: Image-level ground-truth diagnosis among the 6 classes above.
  2. *Biopsy Verification (`biopsed`)*: Gold-standard histological confirmation available for $58.5\%$ of samples (1,344 / 2,298), including $100\%$ of Melanoma (MEL) cases.
  3. *Lesion Dimensions*: Clinical physical diameters (`diameter_1`, `diameter_2` in mm).
  4. *Clinical Metadata*: Fitzpatrick phototype, lesion elevation, itching, bleeding, growth, patient age, gender, anatomical region, and medical history.

**Implication for Model Architecture**: The downstream deep learning architecture operates as an end-to-end classification backbone (e.g. EfficientNet / ConvNeXt / Swin Transformer) utilizing global average pooling across the entire $224 \times 224$ standardized field of view.

---

## 2. Patient-Stratified Dataset Splits (Leakage Prevention)

### 2.1 The Clinical Data Leakage Challenge
In clinical dermatology datasets, multiple lesions are frequently photographed from the same patient. If images from the same patient are allowed to appear in both the training set and the validation/test sets:
- The neural network memorizes patient-specific idiosyncrasies (skin tone, lighting, hair density, cellular background texture).
- Validation and test performance appear artificially inflated, masking complete failure to generalize to unseen patients in actual clinical practice.

### 2.2 Splitting Strategy: Group Stratification
We partitioned the dataset using a 20-fold `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)` where:
- **Group Key**: `patient_id` (enforces atomic patient assignment).
- **Target Stratification**: `diagnostic` class label (maintains class proportions).
- **Split Allocation**:
  - **Folds 0–13 (14 folds = 70.0%)**: **Train Split** (1,609 images, 961 unique patients)
  - **Folds 14–16 (3 folds = 15.0%)**: **Validation Split** (345 images, 206 unique patients)
  - **Folds 17–19 (3 folds = 15.0%)**: **Test Split** (344 images, 206 unique patients)

### 2.3 Strict Zero-Leakage Verification
We verified patient disjunction mathematically:
$$\text{Patients}(\text{Train}) \cap \text{Patients}(\text{Val}) = \emptyset \quad (\text{Overlap} = 0)$$
$$\text{Patients}(\text{Train}) \cap \text{Patients}(\text{Test}) = \emptyset \quad (\text{Overlap} = 0)$$
$$\text{Patients}(\text{Val}) \cap \text{Patients}(\text{Test}) = \emptyset \quad (\text{Overlap} = 0)$$

### 2.4 Class Distribution Across Splits
Despite the tight patient-level grouping constraints, class distributions remain balanced across all partitions:

| Class | Full Dataset | Train Split (70%) | Val Split (15%) | Test Split (15%) |
|:-----:|:------------:|:-----------------:|:---------------:|:----------------:|
| **BCC** | 845 (36.77%) | 591 (36.73%) | 127 (36.81%) | 127 (36.92%) |
| **ACK** | 730 (31.77%) | 512 (31.82%) | 110 (31.88%) | 108 (31.40%) |
| **NEV** | 244 (10.62%) | 170 (10.57%) | 37 (10.72%) | 37 (10.76%) |
| **SEK** | 235 (10.23%) | 165 (10.25%) | 35 (10.14%) | 35 (10.17%) |
| **SCC** | 192 (8.36%) | 136 (8.45%) | 28 (8.12%) | 28 (8.14%) |
| **MEL** | 52 (2.26%) | 35 (2.18%) | 8 (2.32%) | 9 (2.62%) |
| **Total** | **2,298** | **1,609** | **345** | **344** |

The distribution chart is visualized in [docs/figures/dataset_splits_distribution.png](file:///d:/onedrive/Desktop/DermaAi_Inf_SpringBoard/docs/figures/dataset_splits_distribution.png).

---

## 3. Finalized Preprocessing Pipeline

### 3.1 Input/Output Specifications
- **Input**: Raw uploaded image bytes (JPEG, PNG) or local image paths.
- **Output Image**: Dimensions $224 \times 224 \times 3$, color-channel order RGB.
- **Output Tensor**: PyTorch standard format $(C, H, W) = (3, 224, 224)$, `float32`.
- **Normalization**: Standard ImageNet channel-wise z-score normalization:
  $$\text{Normalized} = \frac{\frac{\text{Pixel}}{255.0} - \mu}{\sigma}$$
  $$\mu = [0.485, 0.456, 0.406], \quad \sigma = [0.229, 0.224, 0.225]$$

### 3.2 8-Stage Deterministic Inference Pipeline
Located in [preprocessing/pipeline.py](file:///d:/onedrive/Desktop/DermaAi_Inf_SpringBoard/preprocessing/pipeline.py) and configured via [preprocessing/config.py](file:///d:/onedrive/Desktop/DermaAi_Inf_SpringBoard/preprocessing/config.py):
1. **Image Ingestion & Integrity Validation**: Header decoding and magic byte verification (`image/jpeg`, `image/png`).
2. **EXIF Orientation Normalization**: Transposes camera orientation tags ($1 \dots 8$) ensuring consistent upright geometry.
3. **Color Space Standardization**: Guarantees true 3-channel RGB. Grayscale inputs are converted to 3-channel RGB; RGBA transparent pixels are blended over neutral clinical gray (`#F0F0F0`).
4. **Clinical Quality Assessment**: Calculates Laplacian blur variance (threshold $\ge 80.0$) and relative luminance (threshold $[25.0, 235.0]$).
5. **DullRazor Artifact & Hair Removal**: Morphological black-hat filtering ($9 \times 9$ ellipse) followed by inpainting removes occluding hair strands without distorting lesion margins.
6. **Gray-World Color Constancy**: Normalizes color cast induced by varied smartphone camera sensors and ambient clinic lighting.
7. **Aspect-Ratio Preserved Scaling with Reflection Padding**: Scales the longest dimension to $224$ pixels using high-fidelity bicubic interpolation (`cv2.INTER_CUBIC`), then applies symmetric mirror/reflection padding (`cv2.BORDER_REFLECT_101`) to reach exactly $224 \times 224$, eliminating black-border boundary artifacts.
8. **Tensor Packaging & ImageNet Normalization**: Transposes to $(3, 224, 224)$ float32 array ready for PyTorch model ingestion.

---

## 4. Training-Time Augmentation Isolation

### 4.1 Separation Rationale
To guarantee reproducibility and clinical safety:
- **Evaluation / Inference Mode**: Must be **100% deterministic**. Repeated execution on identical input yields bit-for-bit identical outputs ($\Delta = 0$).
- **Training Mode**: Employs stochastic transformations in [preprocessing/augmentation.py](file:///d:/onedrive/Desktop/DermaAi_Inf_SpringBoard/preprocessing/augmentation.py) (`DermAITrainingAugmentation`) to prevent overfitting and simulate natural photographic variances:
  - *Dihedral Symmetry*: Random horizontal flips ($p=0.5$), vertical flips ($p=0.5$), and $90^\circ$ orthogonal rotations ($p=0.5$).
  - *Affine Jitter*: Subtle rotation ($\pm 15^\circ$) with reflection border padding.
  - *Melanin/Erythema Preserving Color Jitter*: Controlled brightness ($\pm 15\%$), contrast ($\pm 15\%$), and saturation ($\pm 10\%$) adjustments that preserve diagnostic melanin (pigment) and erythema (vascular redness) contrast.
  - *Random Cutout*: Erases a small rectangular patch ($8 \dots 32$ pixels, $p=0.3$) to encourage the network to attend to multiple diagnostic lesion attributes.

### 4.2 Reusable PyTorch-Ready Dataset Class
Implemented in [preprocessing/dataset.py](file:///d:/onedrive/Desktop/DermaAi_Inf_SpringBoard/preprocessing/dataset.py) (`DermAIDataset`):
- Supports `mode="train"` (stochastic augmentation) and `mode="eval"` (pure deterministic pipeline).
- Provides `__getitem__(idx)` returning `tensor` $(3, 224, 224)$, `label_idx` ($0 \dots 5$), `label_name`, and metadata.
- Provides `get_batch(batch_size, shuffle)` returning packaged mini-batches.

---

## 5. Verification & Test Suite

### 5.1 Programmatic Verification (`verify_preprocessing.py`)
Execution of [preprocessing/verify_preprocessing.py](file:///d:/onedrive/Desktop/DermaAi_Inf_SpringBoard/preprocessing/verify_preprocessing.py) verified:
- **Evaluation Determinism**: Two consecutive pipeline runs on identical lesion images yielded identical outputs across all pixels and normalized tensors (`[PASS]`).
- **Tensor Contract**: Output shape $(3, 224, 224)$, float32, no NaNs or Infs, range $[-1.27, 0.71]$ (`[PASS]`).
- **Augmentation Variance**: Training-time augmenter generates diverse transformed variations on consecutive runs (`[PASS]`).
- **Batch Assembly**: `DermAIDataset` constructed mini-batches of shape $(8, 3, 224, 224)$ and labels $(8,)$ (`[PASS]`).
- Visual montage generated and saved to [docs/figures/augmentation_and_preprocessing_verification.png](file:///d:/onedrive/Desktop/DermaAi_Inf_SpringBoard/docs/figures/augmentation_and_preprocessing_verification.png).

### 5.2 Automated Pytest Suite
All 79 automated tests across the DermAI test suite pass cleanly:
```bash
pytest tests/ -v
# 79 passed in 12.28s
```
Covering:
- `tests/test_oct19_tasks.py`: Split balance, zero patient leakage, mask audit, and tensor contracts.
- `tests/test_preprocessing_task3.py`: All 8 stages of the preprocessing pipeline.
- `tests/test_oct16_tasks.py`: Auth, case management, and secure image upload cycles.
- `tests/test_task1_upload_to_case.py` & `test_task2_security_and_ownership.py`: Security and upload persistence.

