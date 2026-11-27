# DermAI Image Quality Assessment Module Report

## 1. Executive Summary

This report documents the implementation and verification of the **Image Quality Assessment Module** for the DermAI Clinical Decision Support System (CDSS). The module evaluates clinical skin lesion photographs to ensure they are photometrically and optically suitable for diagnostic downstream analysis before any deep learning models are invoked.

```mermaid
flowchart TD
    A["Uploaded Skin Photograph\n(File format, dimensions, raw bytes)"] --> B["Technical Validation Layer\n- File existence & readable format\n- Non-zero byte integrity (< 15 MB)\n- Pillow/OpenCV raster decompression\n- Minimum dimension check (>= 224x224 px)"]
    B -->|Corrupt, Missing, Empty, Unsupported| Z["Status: invalid\nRecommendation: RECAPTURE\nMessage: Unreadable/unsupported file"]
    B -->|Decodable Raster Matrix| C["Quality Feature Extraction\n- Focus / Blur: Laplacian Variance σ²\n- Brightness: Mean luminance μ_Y\n- Exposure Extremes: Dark & bright pixel fractions\n- Contrast: RMS intensity standard deviation"]
    C --> D{"Rule-Based Quality Decision"}
    D -->|Serious Defects:\nBlur < 50, Low-Res < 224,\nBrightness < 40 or > 215,\nDark/Bright Fraction > 0.50| E["Status: poor_quality\nRecommendation: RECAPTURE\nPolicy: Diagnostic Inference Blocked (HTTP 422)"]
    D -->|Minor Advisories Only:\nBorderline Blur 50-100, Low Contrast < 20| F["Status: acceptable_quality\nRecommendation: PROCEED\nPolicy: Advisory Notice Provided"]
    D -->|All Checks Passed Cleanly| G["Status: good_quality\nRecommendation: PROCEED\nPolicy: Approved for AI Inference"]
```

### Strict Separation of Concerns
The module is designed in strict compliance with safety guidelines:
- **Photographic Suitability Only**: Assesses physical image properties (sharpness, exposure, resolution, contrast).
- **No Disease Prediction**: Strictly avoids predicting disease labels, malignancy risks, or probabilities.
- **Fail-Safe Gate**: Ensures that low-quality, out-of-focus, or severely underexposed/overexposed images never silently proceed to disease classification.

---

## 2. Quantitative Metric Formulations & Calibrated Thresholds

| Metric | Formula | Value Range | Default Thresholds | Clinical Problem Detected |
| :--- | :--- | :--- | :--- | :--- |
| **Dimensions** | $W \times H$ | $[1, \infty)$ | $\ge 224 \times 224\text{ px}$ | `low_resolution` (below CNN input size) |
| **Blur Score** | $\sigma_L^2 = \text{Var}(\nabla^2 I_{gray})$ | $[0, \infty)$ | $< 50.0$ (Critical)<br>$< 100.0$ (Advisory) | `possible_blur` (defocus / motion blur)<br>`borderline_sharpness` |
| **Brightness** | $\mu_Y = \frac{1}{N}\sum Y_{i,j}$ | $[0, 255]$ | $< 40.0$<br>$> 215.0$ | `possible_underexposure`<br>`possible_overexposure` |
| **Dark Fraction** | $f_{dark} = \frac{1}{N}\sum [Y_{i,j} \le 10]$ | $[0.0, 1.0]$ | $> 0.50$ ($50\%$) | `large_dark_region` (vignetting / deep shadows) |
| **Bright Fraction** | $f_{bright} = \frac{1}{N}\sum [Y_{i,j} \ge 245]$ | $[0.0, 1.0]$ | $> 0.50$ ($50\%$) | `large_bright_region` (specular flash glare) |
| **Contrast** | $\sigma_Y = \sqrt{\frac{1}{N}\sum (Y_{i,j} - \mu_Y)^2}$ | $[0, 128]$ | $< 20.0$ | `low_contrast` (flat, washed out) |

---

## 3. Four-Tier Quality Taxonomy

1. **`good_quality`**:
   - Meets all resolution, focus, exposure, and contrast standards.
   - Status: `good_quality`, Recommendation: `PROCEED`.
2. **`acceptable_quality`**:
   - Meets critical resolution and exposure checks, but exhibits minor warnings (e.g. `borderline_sharpness` with $50.0 \le \sigma_L^2 < 100.0$ or `low_contrast`).
   - Status: `acceptable_quality`, Recommendation: `PROCEED`.
3. **`poor_quality`**:
   - Fails at least one critical check (`low_resolution`, `possible_blur`, `possible_underexposure`, `possible_overexposure`, `large_dark_region`, `large_bright_region`).
   - Status: `poor_quality`, Recommendation: `RECAPTURE`.
   - Ingestion Policy: Blocked from diagnostic classification with HTTP 422.
4. **`invalid`**:
   - Corrupted file, unsupported extension, missing file, or $0\text{ bytes}$.
   - Status: `invalid`, Recommendation: `RECAPTURE`.

---

## 4. API Specification & Integration

### Data Models (`backend/app/schemas/image_quality.py`)
- `ImageQualityResponse`: Root response model returning status, boolean validity, metrics, issues list, actionable recommendation (`PROCEED` vs `RECAPTURE`), and message.
- `ImageQualityMetrics`: Detailed numerical metrics breakdown.

### Endpoints (`backend/app/routers/images.py`)
- `POST /api/v1/images/quality-check`: Direct upload endpoint for evaluating images prior to case creation.
- `GET /api/v1/cases/{case_id}/images/{image_id}/quality`: Audits quality of an existing image stored on disk.

### Clinical Safety Gate (`backend/app/routers/cases.py`)
- In `analyze_case`, `assess_image_quality(img_path)` is executed before invoking deep learning models.
- If status is `poor_quality` or `invalid`, execution halts with `HTTP 422 Unprocessable Content` and returns a descriptive error guiding clinical recapture.

---

## 5. Verification & Test Suite

The test suite in `tests/test_image_quality.py` provides 18 automated tests covering:
- File validation (missing, empty, corrupt, oversized, wrong extension).
- Metric extraction (blur, brightness, dark/bright fractions, contrast).
- Decision rules across synthetic edge cases (blurred, dark, glare, low-res, clean).
- Real clinical smartphone skin lesion images from PAD-UFES-20.
- Standalone API quality endpoints and case analysis quality gate blocking.
- Strict isolation from disease prediction keys.

Full test suite execution:
- Total tests: 110 passed across backend, preprocessing, and deep learning modules.

