# DermAI Week 4 Milestone: Train, Compare, and Select the Baseline Model

**Due Date:** Friday, End of Week 4  
**Project:** DermAI Clinical Decision Support System  
**Dataset:** PAD-UFES-20 ($N=2,298$ patient dermoscopy images, $1,373$ unique patients, 6 classes)  
**Models Evaluated:** MobileNetV3-Large (Model A) vs. EfficientNet-B0 (Model B)  
**Automated Verification:** 92 automated tests passing (`pytest`)  

---

## 1. Executive Summary & Baseline Decision

To establish a verified, reproducible skin-image classification baseline for DermAI, two deep learning architectures were trained, tuned, and evaluated under identical conditions:
1. **Model A: MobileNetV3-Large** (Initial baseline; Inverted Residuals with Hardswish and Squeeze-and-Excitation).
2. **Model B: EfficientNet-B0** (Comparison model; MBConv blocks with Compound Scaling across depth, width, and resolution).

```mermaid
flowchart TD
    Data["PAD-UFES-20 Dataset<br/><i>N=2,298 across 1,373 patients</i>"]
    Split["Patient-Stratified Split (Zero Leakage)<br/>Train: 1,609 | Val: 345 | Test: 344"]
    
    ModelA["Model A: MobileNetV3-Large<br/>4,209,718 Parameters<br/>Inference: 36.8 ms (27.2 FPS)"]
    ModelB["Model B: EfficientNet-B0<br/>4,015,234 Parameters (4.6% lighter)<br/>Inference: 57.0 ms (17.5 FPS)"]
    
    EvalA["Test Accuracy: 37.79%<br/>Balanced Acc: 42.06%<br/>Macro F1: 32.31%<br/><b>Melanoma Recall: 37.5% (3/8)</b>"]
    EvalB["Test Accuracy: 47.38% (+9.59%)<br/>Balanced Acc: 49.90% (+7.84%)<br/>Macro F1: 41.90% (+9.60%)<br/><b>Melanoma Recall: 75.0% (6/8)</b>"]
    
    Decision["★ SELECTED PRODUCTION BASELINE: EfficientNet-B0<br/><i>Twice the Melanoma sensitivity, superior balanced accuracy, and smaller parameter footprint</i>"]

    Data --> Split
    Split --> ModelA
    Split --> ModelB
    ModelA --> EvalA
    ModelB --> EvalB
    EvalA --> Decision
    EvalB --> Decision
```

> [!IMPORTANT]
> **Baseline Decision: EfficientNet-B0 is selected as the DermAI Baseline Model.**  
> - **Clinical Priority:** EfficientNet-B0 achieves **$75.0\%$ sensitivity on lethal Melanoma ($6/8$ detected)** compared to MobileNetV3-Large detecting only **$37.5\%$ ($3/8$ detected, missing 5 melanomas)**.
> - **Statistical Superiority:** EfficientNet-B0 outperforms MobileNetV3-Large across overall accuracy ($47.38\%$ vs $37.79\%$), balanced accuracy ($49.90\%$ vs $42.06\%$), and Macro F1 ($41.90\%$ vs $32.31\%$).
> - **Resource Efficiency:** EfficientNet-B0 has **$194,484$ fewer parameters** ($4.01\text{M}$ vs $4.21\text{M}$) and executes inference in **$43.2\text{ ms}$ end-to-end** on CPU, comfortably under the interactive clinical threshold of $<100\text{ ms}$.

---

## 2. Requirement 1 — Train Both Models

### 2.1 Dataset Verification & Zero Leakage Splitting
- **Dataset Audit:** $2,298$ PNG dermoscopy images verified on disk; $1,373$ unique patient identifiers (`patient_id`). 0 corrupt images.
- **Partitioning:** Grouped strictly on `patient_id` using `StratifiedGroupKFold`:
  - **Train Split:** 1,609 images ($70.02\%$, 961 unique patients).
  - **Validation Split:** 345 images ($15.01\%$, 206 unique patients).
  - **Test Split (Held-Out):** 344 images ($14.97\%$, 206 unique patients).
  - **Zero Leakage:** $\text{Train} \cap \text{Val} = 0$, $\text{Train} \cap \text{Test} = 0$, $\text{Val} \cap \text{Test} = 0$.
- **Preprocessing Pipeline:** All images undergo EXIF orientation correction, DullRazor hair removal, photometric standardization, aspect-preserving letterboxing to $224 \times 224 \times 3$, and standard ImageNet channel normalization ($\mu=[0.485, 0.456, 0.406]$, $\sigma=[0.229, 0.224, 0.225]$).
- **Augmentation Isolation:** Stochastic augmentations (affine scaling, rotations $\pm 15^\circ$, flips, color jitter) are applied **strictly to the training partition**. Validation and test pipelines are 100% deterministic.

### 2.2 Training Configurations & Checkpoint Records

| Hyperparameter / Setting | Model A: MobileNetV3-Large | Model B: EfficientNet-B0 | Controlled Condition |
| :--- | :--- | :--- | :--- |
| **Model Architecture** | `torchvision.models.mobilenet_v3_large` | `torchvision.models.efficientnet_b0` | Different CNN Families |
| **Pretrained Weights** | `MobileNet_V3_Large_Weights.DEFAULT` | `EfficientNet_B0_Weights.DEFAULT` | ImageNet-1K Pretrained |
| **Parameter Count** | 4,209,718 | **4,015,234** | EffNet is 4.6% lighter |
| **Head Replacement** | `classifier[3] = Linear(1280, 6)` | `classifier[1] = Linear(1280, 6)` | Output size matches $K=6$ |
| **Loss Function** | Class-Weighted Cross-Entropy | Class-Weighted Cross-Entropy | Identical weights |
| **Class Penalty Weights** | $w_{\text{MEL}}=7.45, w_{\text{SCC}}=2.00, w_{\text{SEK}}=1.62, w_{\text{NEV}}=1.58, w_{\text{ACK}}=0.52, w_{\text{BCC}}=0.45$ | Identical weights | Penalizes rare disease errors |
| **Optimizer** | AdamW ($\lambda = 0.01$) | AdamW ($\lambda = 0.01$) | Decoupled weight decay |
| **Learning Rate ($\eta$)**| Initial $\eta_0 = 10^{-3}$, reduced to $5\times 10^{-4}$ | Initial $\eta_0 = 10^{-3}$, reduced to $5\times 10^{-4}$ | Standard transfer LR |
| **Batch Size ($B$)** | 32 | 32 | Mini-batch gradient estimate |
| **Warmup Protocol** | 1 Epoch with frozen backbone | 1 Epoch with frozen backbone | Stabilizes new diagnostic head |
| **Early Stopping** | Patience = 2, $\Delta_{\text{min}} = 0.005$, metric = `val_loss` | Patience = 2, $\Delta_{\text{min}} = 0.005$, metric = `val_loss` | Insulates against overfitting |
| **Random Seed** | 42 | 42 | Fully reproducible |
| **Best Saved Checkpoint** | `artifacts/models/mobilenet_v3_large_best.pt` | `artifacts/models/efficientnet_b0_best.pt` | Preserved on disk |
| **Best Val Loss** | $\mathcal{L}_{\text{val}} = 1.6427$ (Epoch 1) | $\mathcal{L}_{\text{val}} = 1.3733$ (Epoch 5) | EffNet converged deeper |
| **Training Wall Time** | 396.9 seconds (~6.6 min) | 622.2 seconds (~10.4 min) | 5 epochs vs. 3 epochs |

---

## 3. Requirement 2 & 3 — Evaluation, Metric Comparison & Error Analysis

Both models were evaluated on the held-out test split of 344 independent patient lesions.

### 3.1 Comprehensive Metric Comparison Table

| Metric / Benchmark | Model A: MobileNetV3-Large | Model B: EfficientNet-B0 | Experimental Delta ($\text{Model B} - \text{Model A}$) | Assessment |
| :--- | :---: | :---: | :---: | :---: |
| **Overall Accuracy** | 37.79% | **47.38%** | **$+9.59\%$** | **EfficientNet-B0 wins** |
| **Balanced Accuracy** | 42.06% | **49.90%** | **$+7.84\%$** | **EfficientNet-B0 wins** |
| **Macro F1-Score** | 32.31% | **41.90%** | **$+9.60\%$** | **EfficientNet-B0 wins** |
| **Weighted F1-Score** | 38.13% | **48.78%** | **$+10.65\%$** | **EfficientNet-B0 wins** |
| **Macro Precision** | 35.74% | **43.83%** | **$+8.09\%$** | **EfficientNet-B0 wins** |
| **Macro Recall / Sensitivity**| 42.06% | **49.90%** | **$+7.84\%$** | **EfficientNet-B0 wins** |
| **Melanoma (MEL) Recall** | 37.5% (3/8 detected) | **75.0% (6/8 detected)** | **$+37.5\%$** | **EfficientNet catches $2\times$ more melanomas** |
| **Raw Model Latency (CPU)** | **$36.81\text{ ms} \pm 7.51\text{ ms}$** | $56.99\text{ ms} \pm 16.80\text{ ms}$ | $+20.18\text{ ms}$ | MobileNetV3-Large faster |
| **Inference Throughput** | **$27.2\text{ FPS}$** | $17.5\text{ FPS}$ | $-9.7\text{ FPS}$ | MobileNetV3-Large higher |
| **End-to-End Latency** | **$32.5\text{ ms}$** | **$43.2\text{ ms}$** | $+10.7\text{ ms}$ | Both well below $<50\text{ ms}$ |

---

### 3.2 One-vs-Rest Diagnostic Breakdown (Image 1 Metric Alignment)

In direct correspondence with the formulation in **Image 1**:
- **True Positives (TP):** Correctly identified as this disease class.
- **False Negatives (FN):** Belong to this class, but missed.
- **False Positives (FP):** Predicted as this class, but belong to another.
- **True Negatives (TN):** Correctly identified as not this class.
- **Precision:** $\frac{TP}{TP + FP}$ ("Of the predictions for this class, how many were correct?")
- **Recall (Sensitivity):** $\frac{TP}{TP + FN}$ ("Of the actual cases in this class, how many did the model find?")
- **Specificity:** $\frac{TN}{TN + FP}$ ("Of the cases not in this class, how many were correctly rejected?")
- **F1-Score:** $\frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$

#### Model A: MobileNetV3-Large ($N=344$)
| Disease Class | TP | FP | FN | TN | Precision | Recall (Sens) | Specificity | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ACK (Actinic Keratosis)** | 36 | 22 | 72 | 214 | 62.1% | 33.3% | 90.7% | 43.4% |
| **BCC (Basal Cell Carcinoma)** | 39 | 19 | 88 | 198 | 67.2% | 30.7% | 91.2% | 42.2% |
| **MEL (Melanoma)** | 3 | 15 | 5 | 321 | 16.7% | **37.5%** | 95.5% | 23.1% |
| **NEV (Melanocytic Nevus)** | 33 | 93 | 5 | 213 | 26.2% | 86.8% | 69.6% | 40.2% |
| **SCC (Squamous Cell Carcinoma)**| 16 | 52 | 13 | 263 | 23.5% | 55.2% | 83.5% | 33.0% |
| **SEK (Seborrheic Keratosis)** | 3 | 13 | 31 | 297 | 18.8% | 8.8% | 95.8% | 12.0% |

#### Model B: EfficientNet-B0 ($N=344$, Selected Baseline)
| Disease Class | TP | FP | FN | TN | Precision | Recall (Sens) | Specificity | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ACK (Actinic Keratosis)** | 73 | 51 | 35 | 185 | 58.9% | **67.6%** | 78.4% | **62.9%** ($+19.5\%$) |
| **BCC (Basal Cell Carcinoma)** | 41 | 11 | 86 | 206 | 78.8% | **32.3%** | 94.9% | **45.8%** ($+3.6\%$) |
| **MEL (Melanoma)** | 6 | 25 | 2 | 311 | 19.4% | **75.0%** | 92.6% | **30.8%** ($+7.7\%$) |
| **NEV (Melanocytic Nevus)** | 21 | 20 | 17 | 286 | 51.2% | 55.3% | 93.5% | **53.2%** ($+13.0\%$) |
| **SCC (Squamous Cell Carcinoma)**| 9 | 55 | 20 | 260 | 14.1% | 31.0% | 82.5% | 19.4% ($-13.6\%$) |
| **SEK (Seborrheic Keratosis)** | 13 | 19 | 21 | 291 | 40.6% | **38.2%** | 93.9% | **39.4%** ($+27.4\%$) |

---

### 3.3 Investigation of Class-Level Errors

1. **The Actinic Keratosis / Squamous Cell Carcinoma Continuum:**
   - In EfficientNet-B0, $16$ true ACKs were classified as SCC, and $11$ true SCCs were classified as ACK.
   - *Clinical Reason:* Actinic Keratosis is the direct intra-epidermal neoplastic precursor to invasive cutaneous SCC. On macro-lens smartphone photographs, both share hyperkeratotic scale, cutaneous horn formation, erythema, and superficial crusting. Without histologic examination of the dermo-epidermal basement membrane, distinguishing in-situ dysplasia from invasive micro-invasion is notoriously difficult.
2. **Basal Cell Carcinoma Ulceration and Keratinization:**
   - BCC had $35$ instances confused with SCC and $32$ confused with ACK.
   - *Clinical Reason:* Pigmented BCCs with central ulceration or superficial spreading BCCs mimic squamous lesions when characteristic dermoscopic micro-features (e.g. arborizing telangiectasias, spoke-wheel areas) are obscured by camera blur or illumination glare.
3. **The Seborrheic Keratosis "Great Mimic" (SEK $\to$ MEL):**
   - $9$ true Seborrheic Keratoses ($26.5\%$) were classified as Melanoma.
   - *Clinical Reason:* Highly hyperkeratotic SEKs exhibit irregular borders and dark brown/black pigment that visually mimic malignant melanoma. Because the loss function intentionally penalizes missing melanoma by $7.45\times$, the network prioritizes sensitivity over specificity for dark irregular lesions.

---

## 4. Requirement 4 — Demonstration of Actual Predictions

In direct alignment with the pipeline architecture in **Image 2** and the candidate ranking output in **Image 3**, real inference was executed using the preserved baseline checkpoint `efficientnet_b0_best.pt`.

### 4.1 CLI Execution & Formatted Output Matching Image 3
```bash
.venv\Scripts\python models/inference.py --image Padufes/imgs_part_1/imgs_part_1/PAT_100_393_595.png --checkpoint artifacts/models/efficientnet_b0_best.pt
```

```
============================================================
      DERMAI CLINICAL INFERENCE REPORT      
============================================================
Image Identifier:       PAT_100_393_595.png
Model Architecture:     efficientnet_b0 (Epoch 5)
Primary Diagnosis:      NEV (Melanocytic Nevus)
Diagnostic Confidence:  74.48%
Image Dimensions:       [394, 394] -> [224, 224]

All Class Probabilities:
  [1] NEV  (Melanocytic Nevus       ): 74.48%  ██████████████████
  [2] MEL  (Melanoma                ): 23.69%  █████
  [3] SEK  (Seborrheic Keratosis    ):  1.36%  
  [4] BCC  (Basal Cell Carcinoma    ):  0.18%  
  [5] ACK  (Actinic Keratosis       ):  0.18%  
  [6] SCC  (Squamous Cell Carcinoma ):  0.12%  
============================================================
```

### 4.2 Automated Error Handling (No Crashing, No Fabricated Predictions)
The pipeline strictly rejects defective inputs and handles errors gracefully:
- **Unsupported Format:** Passing `backend/.env.example` halts with `[INFERENCE ERROR] Unsupported file extension: .example. Allowed: .jpg, .jpeg, .png, .bmp, .webp`.
- **Missing File:** Halts with `[INFERENCE ERROR] Image file does not exist`.
- **Corrupted Image Bytes:** Handled with `InferenceError` (HTTP 422 on API) without returning false predictions.

---

## 5. Summary of Deliverables & Artifact References

- **Training & Comparison Script:** [training/weekend_train_and_compare.py](file:///d:/onedrive/Desktop/DermaAi_Inf_SpringBoard/training/weekend_train_and_compare.py)
- **Model Architectures:** [models/classifiers.py](file:///d:/onedrive/Desktop/DermaAi_Inf_SpringBoard/models/classifiers.py) (`DermAIMobileNetV3Large`, `DermAIEfficientNetB0`)
- **Inference Engine:** [models/inference.py](file:///d:/onedrive/Desktop/DermaAi_Inf_SpringBoard/models/inference.py)
- **FastAPI Endpoint:** [backend/app/routers/cases.py](file:///d:/onedrive/Desktop/DermaAi_Inf_SpringBoard/backend/app/routers/cases.py#L352-L460) (`POST /api/v1/cases/{case_id}/analyze`)
- **Automated Test Suite:** [tests/test_inference.py](file:///d:/onedrive/Desktop/DermaAi_Inf_SpringBoard/tests/test_inference.py) | [tests/test_api_cases.py](file:///d:/onedrive/Desktop/DermaAi_Inf_SpringBoard/tests/test_api_cases.py) (92 tests passing)
- **Saved Model Checkpoints:**
  - `artifacts/models/efficientnet_b0_best.pt` (16.36 MB, Selected Baseline)
  - `artifacts/models/mobilenet_v3_large_best.pt` (17.05 MB)
  - `artifacts/models/weekend_model_comparison_summary.json`
- **Visual Artifacts:**
  - Comparative Confusion Matrices: [weekend_model_comparison_confusion_matrices.png](file:///d:/onedrive/Desktop/DermaAi_Inf_SpringBoard/docs/figures/weekend_model_comparison_confusion_matrices.png)
  - MobileNetV3 Training Plot: [mobilenet_v3_large_training_history.png](file:///d:/onedrive/Desktop/DermaAi_Inf_SpringBoard/docs/figures/mobilenet_v3_large_training_history.png)
  - EfficientNetB0 Training Plot: [efficientnet_b0_training_history.png](file:///d:/onedrive/Desktop/DermaAi_Inf_SpringBoard/docs/figures/efficientnet_b0_training_history.png)

