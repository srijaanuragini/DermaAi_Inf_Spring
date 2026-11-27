# DermAI — W2.1 Dataset Audit & Exploratory Data Analysis Report

**Target Dataset:** PAD-UFES-20 (Smartphone-based Skin Lesion Dataset)  
**Auxiliary Dataset:** Fitzpatrick17k (Clinical Web-Scraped Dataset Metadata)  
**Workspace Location:** `d:\onedrive\Desktop\DermaAi_Inf_SpringBoard`  
**Primary Deliverables:**
1. Runnable Python Notebook: [W2_1_eda_and_dataset_audit.ipynb](file:///d:/onedrive/Desktop/DermaAi_Inf_SpringBoard/notebooks/W2_1_eda_and_dataset_audit.ipynb)
2. Class-Distribution Chart: [padufes_class_distribution.png](file:///d:/onedrive/Desktop/DermaAi_Inf_SpringBoard/docs/figures/padufes_class_distribution.png)
3. Sample Image Gallery: [representative_classes_montage.png](file:///d:/onedrive/Desktop/DermaAi_Inf_SpringBoard/docs/figures/representative_classes_montage.png)
4. Quality Variations Montage: [quality_variations_montage.png](file:///d:/onedrive/Desktop/DermaAi_Inf_SpringBoard/docs/figures/quality_variations_montage.png)
5. Data Leakage & Splitting Strategy: [data_leakage_and_splitting_strategy.png](file:///d:/onedrive/Desktop/DermaAi_Inf_SpringBoard/docs/figures/data_leakage_and_splitting_strategy.png)

---

## 1. Dataset Verification & File Inventory

Every image file on disk was matched against the clinical records in `metadata.csv`.

| Metric / Parameter | Verified Value | Verification Method |
| :--- | :---: | :--- |
| **Total Images on Disk** | **2,298 files** | Recursive file scan across `imgs_part_1`, `imgs_part_2`, `imgs_part_3` |
| **Metadata Records** | **2,298 rows** | Direct parse of `Padufes/metadata.csv` (26 columns) |
| **Image-to-Metadata Match Rate** | **100.0% (2,298 / 2,298)** | Exact intersection of `img_id` set and filesystem filenames |
| **Orphaned Images or Missing Files** | **0** | Zero unmapped disk files; zero missing metadata references |
| **Image File Extension & Format** | **100% `.png`** | 8-bit truecolor RGB raster matrices |
| **Corrupted / Truncated Files** | **0** | Verified via PIL byte integrity check & OpenCV matrix decode |
| **Unique Patients (`patient_id`)** | **1,373** | Grouped categorical analysis |
| **Unique Lesions (`lesion_id`)** | **1,641** | Grouped categorical analysis |

---

## 2. Diagnostic Class Distribution & Ground-Truth Confidence

PAD-UFES-20 classifies skin lesions into six clinical categories. The dataset displays a severe, clinically significant class imbalance:

| Diagnostic Code | Disease Name | Pathological Category | Total Images | Dataset % | Biopsied (Histopathology) | Clinical Exam Only | Biopsy Rate (%) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **BCC** | Basal Cell Carcinoma | Malignant (Keratinocyte) | **845** | **36.77%** | 845 | 0 | **100.0%** |
| **ACK** | Actinic Keratosis | Pre-malignant (Keratinocyte) | **730** | **31.77%** | 178 | 552 | 24.38% |
| **NEV** | Melanocytic Nevus | Benign (Melanocytic Mole) | **244** | **10.62%** | 60 | 184 | 24.59% |
| **SEK** | Seborrheic Keratosis | Benign (Keratinocyte Tumor) | **235** | **10.23%** | 15 | 220 | 6.38% |
| **SCC** | Squamous Cell Carcinoma | Malignant (Keratinocyte) | **192** | **8.36%** | 192 | 0 | **100.0%** |
| **MEL** | Melanoma | Malignant (Melanocytic) | **52** | **2.26%** | 52 | 0 | **100.0%** |
| **Total** | *All Classes* | — | **2,298** | **100.0%** | **1,342** | **956** | **58.40%** |

### Key Distribution Observations:
1. **Severe Imbalance Ratio (16.25 : 1):** The majority class (`BCC`: 845) outnumbers the minority class (`MEL`: 52) by a factor of 16.25. The top two classes alone (`BCC` + `ACK`) comprise **68.54%** of the entire dataset.
2. **Critical Melanoma Underrepresentation:** With only 52 total instances in the entire corpus, unweighted model training risks ignoring Melanoma entirely, which is unacceptable in oncology triage.
3. **Biopsy Ground-Truth Asymmetry:** Malignant classes (`BCC`, `SCC`, `MEL`) are **100% biopsy-confirmed**, whereas benign classes (`SEK`, `NEV`, `ACK`) rely primarily on non-invasive visual clinical consensus.

---

## 3. Image Quality, Resolution Variability & Clinical Artifacts

An automated quality audit was conducted across all 2,298 images:

- **Dimensions:** Widths and heights vary from **$147 \times 147$ pixels** to **$3,474 \times 3,476$ pixels** (Mean: $934 \times 934$, Median: $780 \times 780$).
- **Orientation:** 81.6% square ($1,876$ images), 9.9% portrait ($227$), and 8.5% landscape ($195$).
- **Blur Distribution:** Laplacian variance $\sigma^2_\Delta$ spans from $0.81$ (extreme out-of-focus blur) to $6,842.1$ (high-frequency sharpness), with median $240.5$. Bottom 2.5% threshold: $\sigma^2 < 9.53$.
- **Illumination & Contrast:** Mean luminance ranges from $67.2$ (dark shadowing) to $219.5$ (severe flash glare). RMS contrast spans $5.58$ to $64.37$.
- **Clinical Artifacts:** Prominent smartphone photography artifacts include LED flash specular glare, coarse occluding hair, skin ink/pen markings, and diverse skin undertones.

---

## 4. Patient-Level Splitting & Data Leakage Feasibility

### 4.1 The Threat of Patient Contamination
- In PAD-UFES-20, **544 patients (39.6%)** have multiple images (up to 10 photos per patient).
- **355 patients (25.9%)** have multiple distinct lesions.
- When evaluating a naive random 80/20 train/test split, **55.0% of test patients (222 out of 404) are already present in the training set**.
- Models trained on leaked splits memorize patient-specific identity cues (skin tone, background textures, camera sensor noise) rather than pathological morphology, inflating validation performance and leading to real-world clinical failure.

### 4.2 Exact Duplicates with Contradictory Clinical Labels
- MD5 byte analysis revealed **15 exact duplicate image pairs** (30 files total).
- Crucially, identical image matrices belonging to the same patient were indexed under different lesion IDs with conflicting labels (e.g. `BCC` vs `ACK`, `BCC` vs `SCC`, `BCC` vs `NEV`).
- These pairs represent duplicate clerical uploads during clinical intake and must be deduplicated prior to training to avoid contradictory gradient updates.

### 4.3 Proposed Splitting Strategy: 5-Fold StratifiedGroupKFold
- **Grouping on `patient_id`:** Enforces **0.0% patient leakage** across folds.
- **Stratification on `diagnostic`:** Preserves identical class proportions across all five folds (~10 Melanoma cases and ~169 BCC cases per test fold).
