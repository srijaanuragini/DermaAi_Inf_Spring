# DermAI Initial System Architecture & Data Flow Design

## 1. System Overview & Context

DermAI is a clinical-grade AI-assisted Dermatological Decision Support System (CDSS) designed to aid general practitioners, dermatologists, and clinical researchers in the early screening, differential diagnosis, and case triage of suspicious skin lesions. 

The system receives clinical smartphone or dermoscopic photographs along with optional patient demographic and lesion metadata, validates and preprocesses the imagery, performs deep learning classification across six diagnostic classes (BCC, ACK, NEV, SEK, SCC, MEL), persists immutable inference audits, and delivers calibrated probabilistic risk predictions with visual explainability (Grad-CAM saliency maps).

---

## 2. Component Mapping & Architecture Diagram

DermAI is architected around a decoupled, microservice-ready pattern to ensure patient data isolation, asynchronous long-running model execution, and deterministic auditing.

```mermaid
graph TB
    subgraph Client_Tier ["Client Tier (Clinical Presentation)"]
        UI["Clinical Web Application<br/>(React / Next.js)<br/>- Lesion Upload & Camera Capture<br/>- Case Management Dashboard<br/>- Saliency Heatmap Overlay"]
    end

    subgraph Gateway_Tier ["API Gateway & Application Server"]
        API["FastAPI Backend Service<br/>- JWT Role-Based Access Control (RBAC)<br/>- Request Validation & Schema Enforcement<br/>- REST Endpoints (/cases, /images, /predictions)"]
        AUTH["Authentication & Audit Middleware<br/>- HIPAA/LGPD De-identification<br/>- Access & Modification Logging"]
    end

    subgraph Storage_Tier ["Persistence & Object Storage"]
        DB[(Relational Database<br/>PostgreSQL / SQLite)<br/>- Users & Roles<br/>- Patients & Lesions<br/>- Cases & Status<br/>- Predictions & Model Versions]
        OBJ_STORE[("Secure Image Storage<br/>(Local Disk / S3 Object Store)<br/>- Encrypted at Rest (AES-256)<br/>- Raw Ingest Bucket<br/>- Preprocessed Cache")]
    end

    subgraph Async_Worker_Tier ["Asynchronous Processing & AI Pipeline"]
        QUEUE[("Task Broker / Queue<br/>(Redis / Celery / BackgroundTasks)")]
        
        subgraph Pipeline ["DermAI Inference Pipeline"]
            PREPROC["Image Preprocessing Engine<br/>- Magic Byte & Corruption Verification<br/>- DullRazor Hair Removal<br/>- Gray-World Color Constancy<br/>- Aspect-Preserving Reflection Padding"]
            INFER["AI Inference Engine<br/>(PyTorch / ONNX Runtime)<br/>- EfficientNet / Swin-Transformer Ensemble<br/>- Temperature Scaling / Calibration<br/>- Grad-CAM Saliency Generator"]
        end
    end

    UI -->|"1. Multipart Upload (JWT, Image, Case Metadata)"| API
    API --> AUTH
    AUTH -->|"2. Write Metadata & Status: UPLOADED"| DB
    API -->|"3. Persist Raw Image Stream"| OBJ_STORE
    API -->|"4. Dispatch Job (image_id, case_id)"| QUEUE
    API -.->|"5. Immediate 202 Accepted (job_id, status)"| UI

    QUEUE -->|"6. Consume Task"| PREPROC
    PREPROC -->|"Read Raw File"| OBJ_STORE
    PREPROC -->|"Normalized Tensor"| INFER
    INFER -->|"7. Save Saliency Map"| OBJ_STORE
    INFER -->|"8. Persist Prediction Probabilities,<br/>Risk Category, Model Version"| DB
    INFER -->|"9. Update Case Status: COMPLETED"| DB

    UI -->|"10. Poll / SSE / WebSocket: GET /cases/{id}/results"| API
    API -->|"11. Fetch Prediction & Heatmap Link"| DB
    API -->|"12. Deliver Final Diagnostic Report"| UI
```

---

## 3. Major System Components

### 3.1 Clinical Web Frontend
- **Responsibilities:** 
  - Responsive web interface for desktop examination rooms and mobile smartphone capture at rural screening camps.
  - Client-side pre-flight checks: file size constraints ($\le 25\text{MB}$), MIME type validation (`image/png`, `image/jpeg`).
  - Interactive visualization: Side-by-side comparison of raw lesion photograph and Grad-CAM saliency overlay.
  - Case triage dashboard displaying malignancy confidence scores and biopsy flags.

### 3.2 Backend API (FastAPI)
- **Responsibilities:**
  - High-performance asynchronous RESTful API layer.
  - Enforcement of authentication, role-based authorization (Clinician, Pathologist, Administrator, Auditor).
  - Validation of HTTP multipart uploads: magic byte verification (`\x89PNG` / `\xFF\xD8\xFF`), dimension verification, patient ID validation.
  - Orchestration of case lifecycle: transitions through `UPLOADED`, `PREPROCESSING`, `INFERENCE`, `COMPLETED`, `FAILED`, and `CLINICIAN_REVIEWED`.

### 3.3 Relational Database (PostgreSQL / SQLite via SQLAlchemy)
- **Responsibilities:**
  - Relational schema tracking users, anonymized patients, clinical cases, lesions, uploaded images, prediction logs, and audit trails.
  - Strict auditability: tracks model version hash, inference latency, raw class probabilities, predicted class, and clinician override decisions.

### 3.4 Image & Object Storage (Content-Addressable Storage)
- **Responsibilities:**
  - Partitioned, encrypted storage for raw uploaded images, standardized preprocessed arrays, and generated Grad-CAM heatmap overlays.
  - Directory structure partitioned by `tenant_id/year/month/patient_hash/lesion_id/img_id.png` to avoid filesystem inode congestion.
  - Encrypted at rest using AES-256 with distinct encryption keys per healthcare tenant.

### 3.5 Image Preprocessing Engine
- **Responsibilities:**
  - Decompression and corruption screening (PIL/OpenCV verification).
  - Image quality metric computation: blur estimation via Laplacian variance $\sigma^2_\Delta$, brightness luminance $\mu$, and RMS contrast.
  - Artifact mitigation: DullRazor morphological hair removal filter, specular flash reflection attenuation.
  - Geometric and photometric normalization: Aspect-preserving padding to $256 \times 256$ or $384 \times 384$, Gray-World color constancy, channel z-score standardization.

### 3.6 AI Inference Engine
- **Responsibilities:**
  - Deep learning model execution using PyTorch / ONNX Runtime.
  - Ensembles of deep convolutional networks (e.g. EfficientNet-B4) and Vision Transformers (Swin-T).
  - Probabilistic post-processing: Platt scaling / temperature scaling to output well-calibrated posterior probabilities.
  - Explainability: computation of gradient-weighted class activation mapping (Grad-CAM) highlighting spatial discriminative regions.

---

## 4. End-to-End Image Lifecycle: From Upload to Result Retrieval

The following sequence details how an image moves through the system from clinical upload to diagnostic report delivery:

```mermaid
sequenceDiagram
    autonumber
    actor Clinician as Clinician / Mobile App
    participant API as FastAPI Backend
    participant Storage as Encrypted Image Store
    participant DB as Relational Database
    participant Queue as Redis Task Queue
    participant Worker as Preprocessing & AI Worker

    Clinician->>API: POST /api/v1/cases/{case_id}/images (Multipart: image file + anatomical region)
    API->>API: Validate file format, inspect magic bytes, check max size
    API->>Storage: Save raw image stream with unique UUID (img_xxxxxxxx)
    API->>DB: Insert image record (status="UPLOADED", storage_path, timestamps)
    API->>Queue: Enqueue analysis task (case_id, image_id, model_version="v1.0.0")
    API-->>Clinician: 202 Accepted { "image_id": "img_xxx", "status": "PENDING", "poll_url": "/api/v1/cases/{id}/status" }

    Note over Queue, Worker: Asynchronous Inference Execution
    Worker->>Queue: Dequeue analysis task
    Worker->>DB: Update image status: "PROCESSING"
    Worker->>Storage: Read raw image bytes
    Worker->>Worker: Run DullRazor hair removal, Gray-World normalization, aspect padding
    Worker->>Worker: Forward pass through Neural Network (EfficientNet/Swin)
    Worker->>Worker: Calibrate output logits via Temperature Scaling -> Probabilities
    Worker->>Worker: Compute Grad-CAM Saliency Map
    Worker->>Storage: Save preprocessed tensor & Grad-CAM heatmap PNG
    Worker->>DB: Insert prediction record (BCC: 0.88, ACK: 0.05, ..., model_version, inference_time_ms)
    Worker->>DB: Update image status: "COMPLETED", update case status: "ANALYZED"

    Note over Clinician, API: Result Retrieval
    Clinician->>API: GET /api/v1/cases/{case_id}/results
    API->>DB: Fetch case, latest prediction, class probabilities, biopsy status
    API->>Storage: Generate secure pre-signed URLs for raw image & Grad-CAM overlay
    API-->>Clinician: 200 OK { case_id, diagnosis: "BCC", confidence: 0.88, risk: "HIGH", heatmap_url, clinical_actions }
```

---

## 5. Unresolved Technical Decisions

Before full production deployment, the following five critical architectural trade-offs require alignment:

### Decision 1: Synchronous vs. Asynchronous Inference Execution
- **Context:** Running deep learning inference (DullRazor preprocessing + CNN forward pass + Grad-CAM generation) takes approximately $250\text{ms} - 800\text{ms}$ on GPU, but $2.5\text{s} - 6.0\text{s}$ on standard clinical edge CPUs.
- **Option A (Pure Asynchronous via Task Queue):** Return `202 Accepted` immediately; client polls or receives WebSocket/SSE update.
  - *Pros:* Decoupled, handles sudden traffic spikes, resilient to GPU timeouts.
  - *Cons:* Increased architectural complexity (requires Redis, Celery/Arq worker pool, state management).
- **Option B (Synchronous with Timeout Fallback):** Keep HTTP connection open for fast GPU paths ($\le 1.5\text{s}$), falling back to async background task if queue depth $> 5$.
  - *Pros:* Simpler frontend integration (single request/response cycle for point-of-care clinics).
  - *Cons:* Vulnerable to HTTP client timeouts on slower network connections.
- **Current Recommendation:** Start with **FastAPI BackgroundTasks** for single-node development, migrating to **Redis + Celery** in multi-worker production.

### Decision 2: Deployment Topology: Centralized Cloud GPU vs. Hospital Edge Appliance
- **Option A (Centralized Cloud GPU):** High-availability cloud deployment (AWS/Azure/GCP with NVIDIA L4/T4 GPUs).
  - *Pros:* Low device requirements at clinic; seamless model upgrades and centralized audit logging.
  - *Cons:* Strict data sovereignty and healthcare privacy regulations (e.g., Brazilian LGPD / US HIPAA / EU GDPR) require rigorous data transfer agreements; intermittent rural connectivity hampers inference.
- **Option B (On-Premise Edge Container):** Quantized ONNX / OpenVINO models deployed on local hospital workstations or edge gateways.
  - *Pros:* Zero external data egress; operates completely offline in rural outpatient settings.
  - *Cons:* Complex remote maintenance, edge hardware heterogeneity, lack of GPU acceleration on clinic PCs.
- **Current Recommendation:** Implement a **Cloud-first FastAPI API** with an ONNX Runtime abstraction layer, enabling identical containerized deployment to local edge servers when offline operation is mandated.

### Decision 3: Multimodal Fusion vs. Image-Only Baseline
- **Context:** PAD-UFES-20 includes rich clinical questionnaire metadata (`age`, `gender`, `smoke`, `drink`, `pesticide`, `cancer_history`), but exactly 34.99% (804 rows) have missing questionnaire values.
- **Option A (Image-Only Pipeline):** Neural network operates strictly on the dermatological photograph.
  - *Pros:* Robust against missing clinical questionnaire fields; zero data imputation required; eliminates tabular shortcut learning.
  - *Cons:* Discards valuable prior clinical risk indicators (e.g., patient age and lesion diameter are strongly correlated with malignancy).
- **Option B (Late-Fusion Multimodal Architecture):** Image convolutional features are fused with an MLP tabular branch equipped with missingness-indicator flags.
  - *Pros:* Higher clinical diagnostic specificity and real-world clinical alignment.
  - *Cons:* Risk of tabular bias dominating visual features; requires rigorous stratified imputation during cross-validation.
- **Current Recommendation:** Phase 1 implements a rock-solid **Image-Only model** as the primary diagnostic backbone. Phase 2 introduces late-fusion tabular branches as optional clinical risk modifiers.

### Decision 4: Saliency Map Generation: Pre-computed Server-Side vs. Client-Side Rendering
- **Option A:** Server computes Grad-CAM overlay, saves JPEG/PNG, and serves image URL.
  - *Pros:* Uniform rendering across all devices; low client computational demand.
  - *Cons:* Additional storage footprint ($+100\%$ image files stored); non-interactive thresholding.
- **Option B:** Server outputs a low-resolution $7 \times 7$ or $14 \times 14$ activation matrix in the JSON response; client WebGL/Canvas shader renders dynamic heatmap over original image.
  - *Pros:* Zero additional image storage; allows clinician to dynamically adjust opacity slider and attention thresholds in real-time.
  - *Cons:* Requires WebGL client implementation; potential visual discrepancies across different browser rendering engines.
- **Current Recommendation:** Option A for initial prototype release; Option B for advanced clinical UI.

### Decision 5: Ground-Truth Discrepancy & Continuous Retraining Strategy
- **Context:** In PAD-UFES-20, malignant cases are 100% biopsied, but benign cases (SEK, NEV) are 75–94% clinical consensus.
- **Unresolved Decision:** When a clinician uses DermAI in production and enters a biopsy result that contradicts the initial model prediction, how is this logged and used for fine-tuning?
- **Current Strategy:** Store all clinician overrides with pathologist credentials in `prediction_feedback` audit tables. Retraining sets only incorporate confirmed histopathology cases to prevent propagating clinical confirmation bias.
