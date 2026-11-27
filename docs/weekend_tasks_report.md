# DermAI: Weekend Tasks Comprehensive Engineering & Experimental Report

**Date:** November 16, 2026  
**System Milestone:** Weekend Tasks (Tasks 1 through 6)  
**Target Dataset:** PAD-UFES-20 ($N=2,298$ clinical dermoscopy images across $1,373$ unique patients)  
**Models Evaluated:** MobileNetV3-Large (Model 1) vs. EfficientNet-B0 (Model 2)  

---

## 1. Task 1 — Prepare and Verify the Dataset

### 1.1 Dataset Inspection & Verification
The PAD-UFES-20 dataset was indexed and inspected across physical image archives (`imgs_part_1` through `imgs_part_3`) and metadata records (`metadata.csv`).
- **Total Valid Images Verified:** 2,298 physical PNG files.
- **Unique Patients:** 1,373 distinct patient identifiers (`patient_id`).
- **Missing or Corrupt Images:** 0 missing files; all 2,298 images decompress cleanly with valid image headers.
- **Diagnostic Classes:** Exactly 6 distinct dermatological disease categories:
  1. **BCC:** Basal Cell Carcinoma (Malignant)
  2. **ACK:** Actinic Keratosis (Pre-malignant / In situ)
  3. **NEV:** Melanocytic Nevus (Benign)
  4. **SEK:** Seborrheic Keratosis (Benign)
  5. **SCC:** Squamous Cell Carcinoma (Malignant)
  6. **MEL:** Melanoma (Highly Malignant)

### 1.2 Class Distribution Table & Imbalance Analysis

| Diagnostic Class | Total Images | Total Percentage | Train Split ($N=1,609$) | Val Split ($N=345$) | Test Split ($N=344$) | Imbalance Assessment |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **BCC** (Basal Cell Carcinoma) | 845 | 36.77% | 591 (36.73%) | 127 (36.81%) | 127 (36.92%) | Dominant Majority |
| **ACK** (Actinic Keratosis) | 730 | 31.77% | 512 (31.82%) | 110 (31.88%) | 108 (31.40%) | Dominant Majority |
| **NEV** (Melanocytic Nevus) | 244 | 10.62% | 170 (10.57%) | 36 (10.43%) | 38 (11.05%) | Moderate |
| **SEK** (Seborrheic Keratosis) | 235 | 10.23% | 166 (10.32%) | 35 (10.14%) | 34 (9.88%) | Moderate |
| **SCC** (Squamous Cell Carcinoma) | 192 | 8.36% | 134 (8.33%) | 29 (8.41%) | 29 (8.43%) | **Underrepresented** |
| **MEL** (Melanoma) | 52 | 2.26% | 36 (2.24%) | 8 (2.32%) | 8 (2.33%) | **Severe Minority ($16\times$ skew)** |

### 1.3 Patient-Level Splitting & Zero Data Leakage
To prevent data leakage caused by multiple lesions photographed from the same patient appearing across training and evaluation partitions, a patient-grouped stratified split was implemented using `StratifiedGroupKFold`:
- **Training Set:** 1,609 images (70.02%) across 961 unique patients.
- **Validation Set:** 345 images (15.01%) across 206 unique patients.
- **Held-Out Test Set:** 344 images (14.97%) across 206 unique patients.
- **Leakage Audit:**
  $$\text{Train} \cap \text{Val} = \emptyset, \quad \text{Train} \cap \text{Test} = \emptyset, \quad \text{Val} \cap \text{Test} = \emptyset$$
  Zero patient identifiers or lesion photographs overlap between any splits. The test set ($N=344$) was kept strictly untouched during all hyperparameter tuning and model selection.

### 1.4 Preprocessing & Augmentation Separation
- **Standard Preprocessing (Deterministic):** Applied identically across all partitions. Images are EXIF-oriented, photometric standardized, resized via aspect-preserving letterboxing to $224 \times 224 \times 3$, and normalized with standard ImageNet channel statistics ($\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$).
- **Stochastic Augmentations:** Confined strictly to the training partition (`mode="train"`). Random horizontal/vertical flips, subtle rotations ($\pm 15^\circ$), affine scaling, and color jitter ($\pm 10\%$). Validation and test pipelines remain strictly deterministic.

---

## 2. Task 2 — Train the First Model: MobileNetV3-Large

### 2.1 Model Architecture & Implementation
- **Backbone:** MobileNetV3-Large pretrained on ImageNet-1K (`torchvision.models.mobilenet_v3_large`).
- **Dynamic Classification Head:** The final linear projection in `model.classifier[3]` (originally 1,000 ImageNet categories) was dynamically replaced with a linear layer mapping `in_features = 1280` to `num_classes = 6`.
- **Total Parameters:** 4,209,718 (all 4.21M trainable after unfreezing).
- **Two-Phase Training Protocol:**
  - **Phase 1 (Warmup Epoch 1):** Backbone feature-extractor frozen (`requires_grad = False`). Only the new diagnostic classification head was trained at initial $\eta = 1.0 \times 10^{-3}$.
  - **Phase 2 (Epochs 2+):** Top inverted residual convolutional blocks unfrozen for fine-tuning at adapted $\eta = 5.0 \times 10^{-4}$.
- **Loss & Optimizer:** Class-Weighted Cross-Entropy Loss with AdamW ($\beta_1=0.9, \beta_2=0.999$, weight decay $\lambda = 0.01$, batch size $32$).

### 2.2 Training History & Checkpoint Selection
- **Total Training Duration:** 396.9 seconds (~6.6 minutes).
- **Convergence Trajectory:**
  - **Epoch 1 (Warmup):** Train Loss: $1.4855$, Train Acc: $41.8\%$ | Val Loss: **$1.6427$**, Val Acc: $32.8\%$, Macro F1: $25.1\%$ (**★ Best Checkpoint Preserved**).
  - **Epoch 2 (Fine-tuning):** Train Loss: $1.0536$, Train Acc: $57.1\%$ | Val Loss: $1.9031$ (Loss degraded $+0.2604$, Patience = 1/2).
  - **Epoch 3 (Fine-tuning):** Train Loss: $0.7843$, Train Acc: $65.9\%$ | Val Loss: $1.6618$ (Stagnated above best, Patience = 2/2 $\to$ **Early Stopping Triggered**).
- **Preserved Checkpoint:** `artifacts/models/mobilenet_v3_large_best.pt` (Epoch 1 restored).
- **Visual Artifact:** `docs/figures/mobilenet_v3_large_training_history.png`.

---

## 3. Task 3 — Train the Second Model: EfficientNet-B0

### 3.1 Model Architecture & Implementation
- **Backbone:** EfficientNet-B0 pretrained on ImageNet-1K (`torchvision.models.efficientnet_b0`).
- **Dynamic Classification Head:** The final linear layer in `model.classifier[1]` was dynamically replaced to map `in_features = 1280` to `num_classes = 6`.
- **Total Parameters:** 4,015,234 (194,484 fewer parameters than MobileNetV3-Large; 4.6% lighter).
- **Comparable Training Conditions:**
  - Identical data splits (Train 1,609 / Val 345 / Test 344).
  - Identical Class-Weighted Cross-Entropy loss weights.
  - Identical AdamW optimizer settings and initial learning rate ($\eta = 1.0 \times 10^{-3}$).
  - Identical batch size ($32$) and random seed ($42$).
  - Phase 1 warmup followed by top MBConv unfreezing.

### 3.2 Training History & Checkpoint Selection
- **Total Training Duration:** 622.2 seconds (~10.4 minutes).
- **Convergence Trajectory:**
  - **Epoch 1 (Warmup):** Train Loss: $1.6455$ | Val Loss: $1.5215$ (Saved Checkpoint)
  - **Epoch 2 (Fine-tuning):** Train Loss: $1.2630$ | Val Loss: $1.3907$ (Saved Checkpoint, $\Delta = -0.1308$)
  - **Epoch 3 (Fine-tuning):** Train Loss: $0.9494$ | Val Loss: $1.3834$ (Saved Checkpoint, $\Delta = -0.0073$)
  - **Epoch 4 (Fine-tuning):** Train Loss: $0.8261$ | Val Loss: $1.4587$ (Patience = 1/2)
  - **Epoch 5 (Fine-tuning):** Train Loss: $0.7259$ | Val Loss: **$1.3733$** (**★ Best Checkpoint Preserved**, $\Delta = -0.0101$)
- **Preserved Checkpoint:** `artifacts/models/efficientnet_b0_best.pt` (Epoch 5 preserved).
- **Visual Artifact:** `docs/figures/efficientnet_b0_training_history.png`.

---

## 4. Task 4 — Handle Class Imbalance and Compare Performance

### 4.1 Class Imbalance Mitigation Strategy
Because PAD-UFES-20 exhibits severe class imbalance (Melanoma represents only $2.26\%$ of the cohort while Basal Cell Carcinoma represents $36.77\%$), unweighted cross-entropy causes neural networks to default to predicting BCC or ACK for almost every lesion.

To counteract this, **Inverse Class-Frequency Weighting** was applied directly inside the loss function:
$$w_k = \frac{N_{\text{total}}}{K \cdot N_k}, \quad \text{where } K = 6, N_{\text{total}} = 1,609$$

Computed Class Penalty Weights:
- **Melanoma (MEL, $N=36$):** $w_{\text{MEL}} = 7.449$ (Heaviest penalty for false negatives)
- **Squamous Cell Carcinoma (SCC, $N=134$):** $w_{\text{SCC}} = 2.001$
- **Seborrheic Keratosis (SEK, $N=166$):** $w_{\text{SEK}} = 1.615$
- **Melanocytic Nevus (NEV, $N=170$):** $w_{\text{NEV}} = 1.577$
- **Actinic Keratosis (ACK, $N=512$):** $w_{\text{ACK}} = 0.524$
- **Basal Cell Carcinoma (BCC, $N=591$):** $w_{\text{BCC}} = 0.454$

### 4.2 Comparative Evaluation on Held-Out Test Split ($N=344$)

Both checkpoints were evaluated on the held-out test split of 344 independent patient lesions:

| Diagnostic Metric / Attribute | MobileNetV3-Large (Model 1) | EfficientNet-B0 (Model 2) | Experimental Delta ($\text{EffNet} - \text{M3}$) |
| :--- | :---: | :---: | :---: |
| **Model Family** | MobileNetV3 (Inverted Residual + Hardswish) | EfficientNet (MBConv + Compound Scaling) | Architectural Comparison |
| **Total Parameters** | 4,209,718 | **4,015,234** | **$-194,484$ (EffNet is 4.6% lighter)** |
| **Best Checkpoint Epoch** | Epoch 1 | Epoch 5 | EffNet benefited from deep fine-tuning |
| **Best Validation Loss** | 1.6427 | **1.3733** | **$-0.2694$ (EffNet lower loss)** |
| **Held-Out Test Accuracy ($N=344$)** | 37.79% | **47.38%** | **$+9.59\%$ (EfficientNet wins)** |
| **Held-Out Balanced Accuracy** | 42.06% | **49.90%** | **$+7.84\%$ (EfficientNet wins)** |
| **Held-Out Macro F1-Score** | 32.31% | **41.90%** | **$+9.60\%$ (EfficientNet wins)** |
| **Held-Out Weighted F1-Score** | 38.13% | **48.78%** | **$+10.65\%$ (EfficientNet wins)** |
| **Held-Out Macro Precision** | 35.74% | **43.83%** | **$+8.09\%$ (EfficientNet wins)** |
| **Held-Out Macro Recall / Sensitivity**| 42.06% | **49.90%** | **$+7.84\%$ (EfficientNet wins)** |
| **Melanoma (MEL) Recall** | 37.5% (3/8 detected) | **75.0% (6/8 detected)** | **$+37.5\%$ (Twice as many melanomas detected)** |

### 4.3 Detailed Per-Class Breakdown

```
========================================================================================
   PER-CLASS PERFORMANCE BREAKDOWN (HELD-OUT TEST SET, N=344 PATIENT LESIONS)
========================================================================================
Class   Support   MobileNetV3 Prec / Rec / F1       EfficientNet-B0 Prec / Rec / F1
----------------------------------------------------------------------------------------
ACK       108     61.7% / 33.3% / 43.4%             59.2% / 67.6% / 63.0%   (+19.6% F1)
BCC       127     67.2% / 30.7% / 42.2%             78.8% / 32.3% / 45.8%   (+3.6% F1)
MEL         8     16.7% / 37.5% / 23.1%             18.8% / 75.0% / 31.6%   (+37.5% Rec)
NEV        38     26.0% / 86.8% / 40.0%             51.2% / 55.3% / 53.2%   (+13.2% F1)
SCC        29     23.5% / 55.2% / 33.0%             14.1% / 31.0% / 19.4%   (-13.6% F1)
SEK        34     18.8% /  8.8% / 12.0%             40.6% / 38.2% / 39.4%   (+27.4% F1)
----------------------------------------------------------------------------------------
Macro Avg 344     35.7% / 42.1% / 32.3%             43.8% / 49.9% / 41.9%   (+9.6% Macro F1)
```

### 4.4 Technical Interpretation & Evidence-Based Model Recommendation
1. **Which model performs better?**  
   **EfficientNet-B0 is definitively superior to MobileNetV3-Large across virtually every operational and clinical benchmark.**
   - EfficientNet-B0 achieved a $+9.59\%$ gain in overall test accuracy ($47.38\%$ vs $37.79\%$) and a $+9.60\%$ gain in Macro F1 ($41.90\%$ vs $32.31\%$).
   - Critically, EfficientNet-B0 detected **$6$ out of $8$ Melanomas ($75.0\%$ sensitivity)**, whereas MobileNetV3-Large missed $5$ out of $8$ Melanomas ($37.5\%$ sensitivity). In dermatological triage, missing a malignant melanoma carries catastrophic prognostic risk.
   - EfficientNet-B0 achieved this superior accuracy while possessing **$194,484$ fewer parameters** ($4.01\text{M}$ vs $4.21\text{M}$).
2. **Architectural Rationale:**  
   EfficientNet's compound scaling (which uniformly scales network depth, width, and resolution using fixed scaling coefficients) produces better feature representations than MobileNetV3's architecture when fine-tuned on non-dermoscopic clinical smartphone photographs. MobileNetV3's aggressive Hardswish and squeeze-and-excitation downsampling suffered from optimization instability during fine-tuning (as evidenced by validation loss spiking to $1.9031$ in Epoch 2).
3. **Clinical Limitations:**  
   Neither model should be claimed as clinically autonomous. An overall accuracy of $47.4\%$ and precision limitations on minority classes (MEL precision is $18.8\%$, meaning biopsy verification is required) indicate that these models are suitable exclusively as clinical decision-support triage tools, not automated diagnostic devices.

---

## 5. Task 5 — Demonstrate Real Inference

The inference engine was engineered in [models/inference.py](file:///d:/onedrive/Desktop/DermaAi_Inf_SpringBoard/models/inference.py) and integrated into the FastAPI backend (`POST /api/v1/cases/{case_id}/analyze`).

### 5.1 Real Inference Demonstration on Valid Clinical Image
- **Input File:** `Padufes/imgs_part_1/imgs_part_1/PAT_100_393_595.png`
- **Loaded Checkpoint:** `artifacts/models/efficientnet_b0_best.pt`
- **Execution Command:**
  ```bash
  .venv\Scripts\python models/inference.py --image Padufes/imgs_part_1/imgs_part_1/PAT_100_393_595.png --checkpoint artifacts/models/efficientnet_b0_best.pt --json
  ```
- **Real Model Output JSON Response:**
  ```json
  {
    "success": true,
    "image_id": "PAT_100_393_595.png",
    "predicted_class": "NEV",
    "predicted_class_name": "Melanocytic Nevus",
    "confidence": 0.7448,
    "confidence_percentage": "74.48%",
    "class_probabilities": {
      "ACK": 0.0018,
      "BCC": 0.0018,
      "MEL": 0.2369,
      "NEV": 0.7448,
      "SCC": 0.0012,
      "SEK": 0.0136
    },
    "top_predictions": [
      {
        "rank": 1,
        "class": "NEV",
        "class_name": "Melanocytic Nevus",
        "probability": 0.7448,
        "percentage": "74.48%"
      },
      {
        "rank": 2,
        "class": "MEL",
        "class_name": "Melanoma",
        "probability": 0.2369,
        "percentage": "23.69%"
      },
      {
        "rank": 3,
        "class": "SEK",
        "class_name": "Seborrheic Keratosis",
        "probability": 0.0136,
        "percentage": "1.36%"
      }
    ],
    "model_metadata": {
      "model_name": "efficientnet_b0",
      "checkpoint_file": "efficientnet_b0_best.pt",
      "trained_epoch": 5,
      "monitored_criterion": "val_loss",
      "validation_score": 1.3733,
      "device": "cpu"
    },
    "preprocessing_details": {
      "original_dimensions": [394, 394],
      "processed_dimensions": [224, 224],
      "blur_laplacian_score": 27.09,
      "aspect_ratio": 1.0
    }
  }
  ```

### 5.2 Error Handling on Invalid and Unsupported Inputs
The inference pipeline strictly refuses to fabricate fake predictions when encountering defective inputs:
- **Unsupported File Extension:**
  ```bash
  .venv\Scripts\python models/inference.py --image backend/.env.example --checkpoint artifacts/models/efficientnet_b0_best.pt
  # Output: [INFERENCE ERROR] Unsupported file extension: .example. Allowed: .jpg, .jpeg, .png, .bmp, .webp
  ```
- **Corrupted / Empty Bytes:** `InferenceError: Input image file is completely empty (0 bytes).`
- **Missing File:** `InferenceError: Image file does not exist.`

### 5.3 Automated Verification Suite
All inference behaviors and backend API endpoints are validated by automated tests:
- `tests/test_inference.py` (4 unit tests passing)
- `tests/test_api_cases.py::test_case_analyze_real_inference_success` (Passing)
- Full project suite: **92 passed in 17.55s**.

---

## 6. Task 6 — Investigate Lesion Detection Feasibility

### 6.1 Annotation Audit of PAD-UFES-20
An exhaustive audit of the PAD-UFES-20 dataset filesystem and metadata schema was conducted to determine whether lesion localization annotations exist:
- **Pixel-Level Segmentation Masks:** **DO NOT EXIST** in PAD-UFES-20.
- **Bounding-Box Coordinates ($x, y, w, h$):** **DO NOT EXIST** in PAD-UFES-20.
- **Available Annotations:**
  - Image-level diagnostic classifications (`diagnostic`: BCC, ACK, NEV, SEK, SCC, MEL).
  - Biopsy verification status (`biopsed`: True/False).
  - Lesion physical diameter in millimeters (`diameter_1`, `diameter_2`).
  - Clinical patient attributes (age, gender, anatomical lesion location, Fitzpatrick skin type, lesion growth history).

### 6.2 Clear Technical Decision
> [!CAUTION]
> **Definitive Decision:** Direct supervised object detection (e.g., YOLOv8, Faster R-CNN) and supervised semantic segmentation (e.g., U-Net, DeepLabV3) are **BLOCKED on the PAD-UFES-20 dataset** due to the complete absence of bounding-box and polygon mask annotations. Claiming that PAD-UFES-20 supports supervised lesion detection would be factually incorrect and methodologically invalid.

### 6.3 Approved Feasible Implementation Pathways

To fulfill the project's lesion localization requirement, two technically sound pathways have been established:

```mermaid
flowchart TD
    Dataset["PAD-UFES-20 Dataset<br/><i>Image-Level Labels Only (No BBoxes/Masks)</i>"]
    
    Branch1["Pathway A: Weakly-Supervised Localization (WSOL)<br/><b>FEASIBLE NOW ON CURRENT DATASET</b>"]
    Branch2["Pathway B: External Segmentation Dataset<br/><b>REQUIRES MENTOR APPROVAL</b>"]
    
    GradCAM["Grad-CAM Saliency Maps<br/>Compute gradients ∂y_c / ∂A^k on final conv layer"]
    Otsu["Chromatic Thresholding & Contour Extraction<br/>Generates pseudo-bounding box & lesion delineation"]
    
    ISIC["ISIC 2018 / 2019 Dataset Integration<br/>2,000+ expert-annotated lesion segmentation masks"]
    UNet["Supervised U-Net / SegFormer Model<br/>Direct supervised pixel-level mask training"]

    Dataset --> Branch1
    Dataset --> Branch2
    Branch1 --> GradCAM --> Otsu
    Branch2 --> ISIC --> UNet
```

1. **Pathway A (Weakly-Supervised Object Localization — Implemented & Feasible Now):**
   - Implemented in `detection/lesion_detection.py`.
   - Uses **Grad-CAM (Gradient-weighted Class Activation Mapping)** on the trained CNN's final convolutional layer (`model.extract_feature_maps()`).
   - Saliency heatmaps identify the exact spatial pixels driving the diagnostic prediction.
   - Automated Otsu thresholding extracts pseudo-bounding boxes without requiring manual bounding box annotations.
   - Prototype artifact generated and verified: `docs/figures/lesion_detection_prototypes.png`.
2. **Pathway B (External Dataset Integration — Requires Mentor Approval):**
   - Incorporate the public **ISIC 2018 / 2019 Task 1 Dataset** (which includes 2,594 dermoscopic images with ground-truth binary lesion segmentation masks annotated by expert dermatologists) or the **PH2 Dataset** (200 dermoscopic images with manual lesion boundaries).
   - Train a supervised U-Net or SegFormer on ISIC masks, then apply the segmentation head to PAD-UFES-20 clinical images.

