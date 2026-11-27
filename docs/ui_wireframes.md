# DermAI UI Wireframes & Clinical Interface Design Specifications

**Project:** DermAI — Dermatological Clinical Decision Support System (CDSS)  
**Deliverable:** UI Wireframes & Layout Blueprints  
**Compliance Standards:** IEC 62304 / ISO 14971 Medical Usability & Human Factors Guidelines  
**Status:** Implemented & Verified in React 18 + Vite + Tailwind CSS  

---

## 1. Information Architecture & Navigation Model

The DermAI interface is engineered for clinical dermatological encounters. It minimizes clinician cognitive overhead, prioritizes patient privacy (de-identification), and ensures transparent state feedback without artificial prediction fabrication.

```mermaid
graph TD
    AppShell["Top Clinical App Shell (Header, Identity, Real-Time Backend Status)"]
    AppShell --> NavUpload["Upload Lesion (Default)"]
    AppShell --> NavCases["Case Registry"]
    AppShell --> NavDetail["Case Detail Inspector"]
    
    NavUpload --> StateDefault["State 1: Drag & Drop Ingest"]
    NavUpload --> StatePreview["State 2: Live Preview & Inspection"]
    NavUpload --> StateValidationError["State 3: Pre-Flight Error Banner"]
    NavUpload --> StateSuccess["State 4: Case Persistence Confirmation"]
    
    NavCases --> FilterScope["Clinician Ownership Filter & Pagination"]
    FilterScope --> NavDetail
    StateSuccess --> NavDetail
```

---

## 2. Low-Fidelity & Structural Wireframes

### Wireframe 1: Clinical Lesion Ingest (Default State)
- **Target Route:** `/upload`
- **Visual Artifact:** [frontend_upload_screen.png](file:///d:/onedrive/Desktop/DermaAi_Inf_SpringBoard/docs/figures/frontend_upload_screen.png)

```text
+--------------------------------------------------------------------------------------------------+
| [DermAI CDSS v1.0]      [Upload Lesion (Active)]    [Case Registry]     (● Backend: Ready) [Dr. Smith] |
+--------------------------------------------------------------------------------------------------+
|                                                                                                  |
|  Clinical Lesion Ingest & Case Creation                                                          |
|  Upload dermatological photographs for automated raster validation and DL pipeline intake.        |
|                                                                                                  |
|  1. LESION PHOTOGRAPH INGEST                                                                     |
|  +--------------------------------------------------------------------------------------------+  |
|  |                                      [ Cloud Upload Icon ]                                 |  |
|  |                    Drag and drop clinical photograph, or browse                            |  |
|  |                    Supports clinical smartphone photos or dermatoscopy PNG / JPEG          |  |
|  |                    [ PNG, JPEG ]     [ Max: 25 MB ]     [ Min: 100 x 100 px ]              |  |
|  +--------------------------------------------------------------------------------------------+  |
|                                                                                                  |
|  2. CLINICAL CONTEXT & ABCDE CHECKLIST                                                           |
|  +--------------------------------------------------------------------------------------------+  |
|  |  Anatomical Region:                Lesion Diameter (mm):                                   |  |
|  |  [ Upper Extremity (Arm)    v ]    [ 6.5             ]                                     |  |
|  |                                                                                            |  |
|  |  Patient Pseudonym Code:           Case Reference Number:                                  |  |
|  |  [ PAT-DERM-0100              ]    [ CASE-2026-0042        ]                               |  |
|  |                                                                                            |  |
|  |  Clinical ABCDE Diagnostic Findings:                                                        |  |
|  |  [ ] Palpable Elevation   [ ] Pruritus (Itch)   [ ] Active Growth                           |  |
|  |  [ ] Color/Morph Change   [ ] Spontaneous Bleed [ ] Localized Pain / Tenderness             |  |
|  |                                                                                            |  |
|  |  Clinical Examination Notes:                                                               |  |
|  |  [ Asymmetric pigmented macule on forearm. Borders irregular under dermoscopy.         ]  |  |
|  +--------------------------------------------------------------------------------------------+  |
|                                                                                                  |
|  +--------------------------------------------------------------------------------------------+  |
|  | Please select an image file above to enable case creation.        [ Ingest & Create (Disabled) ] |
|  +--------------------------------------------------------------------------------------------+  |
|                                                                                                  |
|  DermAI CDSS Research Platform • Compliant with IEC 62304 • Diagnostic predictions require review |
+--------------------------------------------------------------------------------------------------+
```

---

### Wireframe 2: Live Ingest Preview & Spatial Dimension Inspection
- **Target Route:** `/upload?state=preview`
- **Visual Artifact:** [frontend_preview_state.png](file:///d:/onedrive/Desktop/DermaAi_Inf_SpringBoard/docs/figures/frontend_preview_state.png)

```text
+--------------------------------------------------------------------------------------------------+
|  1. LESION PHOTOGRAPH INGEST                                        [✓ File Selected & Validated]|
|  +--------------------------------------------------------------------------------------------+  |
|  |  [Image Icon] PAT_100_393_595.png                                   [ Replace ]  [ Remove ] |  |
|  |  +---------------------------+  +-------------------------------------------------------+  |  |
|  |  |                           |  | INGESTION METADATA INSPECTION                         |  |  |
|  |  |                           |  | File Type: image/png         File Size: 482.4 KB      |  |  |
|  |  |    [ Real Clinical        |  | Raster Dimensions: 600 x 450 px (Aspect: 1.33:1)      |  |  |
|  |  |      Lesion Image ]       |  +-------------------------------------------------------+  |  |
|  |  |                           |  | [✓] Valid Raster Matrix                                |  |  |
|  |  |                           |  | Exceeds minimum threshold, within storage bounds.     |  |  |
|  |  | [ Live Preview ]          |  +-------------------------------------------------------+  |  |
|  |  +---------------------------+                                                             |  |
|  +--------------------------------------------------------------------------------------------+  |
|                                                                                                  |
|  +--------------------------------------------------------------------------------------------+  |
|  | Ready to submit PAT_100_393_595.png for case creation.              [ Ingest & Create Case (Active) ] |
|  +--------------------------------------------------------------------------------------------+  |
+--------------------------------------------------------------------------------------------------+
```

---

### Wireframe 3: Validation Error & Boundary Enforcement
- **Target Route:** `/upload?state=error`
- **Visual Artifact:** [frontend_validation_error.png](file:///d:/onedrive/Desktop/DermaAi_Inf_SpringBoard/docs/figures/frontend_validation_error.png)

```text
+--------------------------------------------------------------------------------------------------+
|  [!] Upload Validation Error                                                                 [x] |
|      File size (28.4 MB) exceeds maximum allowed limit (25 MB). Please choose a smaller image.    |
+--------------------------------------------------------------------------------------------------+
|                                                                                                  |
|  1. LESION PHOTOGRAPH INGEST                                                                     |
|  +--------------------------------------------------------------------------------------------+  |
|  |  [!] Client-Side Format Validation Failed                                                  |  |
|  |      Unsupported file format (application/pdf). Only genuine PNG and JPEG are accepted.   |  |
|  +--------------------------------------------------------------------------------------------+  |
|                                                                                                  |
|  +--------------------------------------------------------------------------------------------+  |
|  | Please resolve file validation issues above.                       [ Ingest & Create (Disabled) ] |
|  +--------------------------------------------------------------------------------------------+  |
+--------------------------------------------------------------------------------------------------+
```

---

### Wireframe 4: Persistence Confirmation & Regulatory Guarantee
- **Target Route:** `/upload?state=success`
- **Visual Artifact:** [frontend_success_state.png](file:///d:/onedrive/Desktop/DermaAi_Inf_SpringBoard/docs/figures/frontend_success_state.png)

```text
+--------------------------------------------------------------------------------------------------+
|  +--------------------------------------------------------------------------------------------+  |
|  |  [✓] Case Successfully Ingested & Persisted                                                |  |
|  |      Image matrix verified, storage path locked, and encounter registered in database.     |  |
|  |                                                                                            |  |
|  |  Case Identifier: CASE-2026-0042        Patient Code: PAT-DERM-0100                        |  |
|  |  UUID: 3f7b2a91-4c6e-41d8-a832...        De-identified (HIPAA/LGPD Compliant)             |  |
|  |                                                                                            |  |
|  |  Analysis Status: [ UPLOADED ]          Storage Hash: MD5: 8f14e45fceea167a5a36...         |  |
|  |  (Case Status: OPEN)                     Laplacian Blur Score: 342.8 (Sharp Matrix)        |  |
|  |                                                                                            |  |
|  |  [Shield] Regulatory Clinical Audit Policy:                                                |  |
|  |  In accordance with medical software validation standards, AI predictions are strictly      |  |
|  |  NOT fabricated at upload time. Case is queued with status UPLOADED.                      |  |
|  |                                                                                            |  |
|  |                                       [ Upload Another Lesion ]   [ View Case Record -> ]  |  |
|  +--------------------------------------------------------------------------------------------+  |
+--------------------------------------------------------------------------------------------------+
```

---

### Wireframe 5: Clinical Case Registry
- **Target Route:** `/cases`

```text
+--------------------------------------------------------------------------------------------------+
|  Clinical Case Registry                                                    [ + Ingest New Lesion ]|
|  Search Case No / Patient ID: [ PAT-DERM-0100           ]   Status: [ All Statuses         v ]   |
|                                                                                                  |
|  CASE ID         PATIENT CODE    REGION         ANALYTIC STATUS   INGEST DATE    ACTIONS         |
|  ----------------------------------------------------------------------------------------------- |
|  CASE-2026-0042  PAT-DERM-0100   Arm            [ UPLOADED    ]   Nov 16, 2026   [ View Detail ] |
|  CASE-2026-0041  PAT-DERM-0089   Back           [ COMPLETED   ]   Nov 15, 2026   [ View Detail ] |
|  CASE-2026-0040  PAT-DERM-0074   Face/Neck      [ COMPLETED   ]   Nov 14, 2026   [ View Detail ] |
|                                                                                                  |
|  Showing 1 - 3 of 3 cases                                               [ < Previous ] [ Next > ]|
+--------------------------------------------------------------------------------------------------+
```

---

### Wireframe 6: Case Inspector & Diagnostic Audit Detail
- **Target Route:** `/cases/:caseId`

```text
+--------------------------------------------------------------------------------------------------+
|  [ <- Back to Ingest ]   Case Inspector: CASE-2026-0042                    Status: [ UPLOADED ]   |
|                                                                                                  |
|  +-------------------------------------+  +---------------------------------------------------+  |
|  |                                     |  | CLINICAL METADATA & ABCDE AUDIT                   |  |
|  |                                     |  | Patient Pseudonym: PAT-DERM-0100                  |  |
|  |       [ Original Clinical           |  | Anatomical Site: Upper Extremity (Forearm)        |  |
|  |         Lesion Image ]              |  | Diameter: 7.5 mm                                  |  |
|  |                                     |  | ABCDE Checklist:                                  |  |
|  |                                     |  | • Palpable Elevation: Present                     |  |
|  |                                     |  | • Active Growth: Positive                         |  |
|  |                                     |  | • Color/Morph Change: Positive                    |  |
|  |                                     |  +---------------------------------------------------+  |
|  | Dimensions: 600 x 450 px            |  | INGESTION INTEGRITY                               |  |
|  | Format: PNG (Truecolor RGB)         |  | Storage Key: cases/c3f.../original.png            |  |
|  | MD5: 8f14e45fceea167a5a36dedd4...   |  | Ingest Timestamp: 2026-11-16T11:03:00Z            |  |
|  +-------------------------------------+  +---------------------------------------------------+  |
+--------------------------------------------------------------------------------------------------+
```

---

## 3. Design Tokens & Visual Specifications

| Token Type | Value / Class | Clinical Purpose |
| :--- | :--- | :--- |
| **Primary Brand Teal** | `#0f766e` (`teal-700`), `#14b8a6` (`teal-500`) | Professional, calming medical decision support theme |
| **Neutral Slate Canvas**| `#f8fafc` (`slate-50`), `#0f172a` (`slate-900`) | High-contrast readability, reducing ocular fatigue |
| **Alert Rose** | `#e11d48` (`rose-600`), `#fff1f2` (`rose-50`) | File validation errors, corrupted raster warnings |
| **Success Emerald** | `#059669` (`emerald-600`), `#ecfdf5` (`emerald-50`)| Integrity verification, de-identification compliance |
| **Queued Blue** | `#2563eb` (`blue-600`), `#eff6ff` (`blue-50`) | Standard `UPLOADED` lifecycle state (non-fabrication) |
| **Typography** | Inter, `-apple-system`, `system-ui` | High legibility in data-dense clinical encounters |
| **Elevation & Radius** | `rounded-xl` ($12\text{ px}$), `shadow-sm` | Modern, clean UI components matching hospital software |
| **Accessibility** | WCAG 2.1 Level AA compliant | $\ge 4.5:1$ contrast ratio for all textual elements |

