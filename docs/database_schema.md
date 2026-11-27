# DermAI W2.2: Database Schema & Case-Management Design

## 1. Objective & Scope

This document specifies the relational database schema, entity-relationship model, and case-management architecture for the DermAI Clinical Decision Support System. The schema is designed in accordance with medical software quality standards (IEC 62304 / ISO 13485 concepts) and healthcare privacy regulations (HIPAA, GDPR, Brazilian LGPD).

It accommodates:
- Secure role-based user management.
- Anonymized patient record indexing (minimizing personally identifiable information).
- Longitudinal case and lesion tracking.
- Secure image custody and metadata verification.
- Immutable AI prediction audits and model lineage tracking.
- Clinical review workflows and biopsy feedback loop.

---

## 2. Entity-Relationship (ER) Diagram

```mermaid
erDiagram
    ROLES ||--o{ USERS : "assigned to"
    USERS ||--o{ CASES : "creates / manages"
    USERS ||--o{ CLINICAL_REVIEWS : "performs"
    USERS ||--o{ AUDIT_LOGS : "triggers"
    
    PATIENTS ||--o{ CASES : "undergoes"
    PATIENTS ||--o{ LESIONS : "exhibits"
    
    CASES ||--o{ IMAGES : "contains"
    CASES ||--o{ CLINICAL_REVIEWS : "reviewed via"
    
    LESIONS ||--o{ IMAGES : "photographed in"
    
    IMAGES ||--o{ PREDICTIONS : "analyzed by"
    
    MODEL_VERSIONS ||--o{ PREDICTIONS : "generates"
    PREDICTIONS ||--o{ CLINICAL_REVIEWS : "evaluated in"

    ROLES {
        int role_id PK
        string role_name UK "ADMIN, CLINICIAN, PATHOLOGIST, AUDITOR"
        string description
    }

    USERS {
        uuid user_id PK
        int role_id FK
        string username UK
        string email UK
        string password_hash
        string full_name
        string clinical_license_no
        boolean is_active
        timestamp created_at
        timestamp updated_at
    }

    PATIENTS {
        uuid patient_id PK
        string patient_pseudo_id UK "e.g. PAT_1516"
        int birth_year "PII minimization (no exact DOB)"
        string biological_sex "MALE, FEMALE, OTHER"
        int fitzpatrick_skin_type "1 to 6"
        boolean has_personal_cancer_history
        boolean has_skin_cancer_history
        timestamp created_at
    }

    CASES {
        uuid case_id PK
        string case_number UK "e.g. CAS-2026-0001"
        uuid patient_id FK
        uuid clinician_id FK
        string current_status "DRAFT, SUBMITTED, ANALYZED, REVIEWED, CLOSED"
        string clinical_notes
        timestamp examination_date
        timestamp created_at
        timestamp updated_at
    }

    LESIONS {
        uuid lesion_id PK
        uuid patient_id FK
        string lesion_local_id "e.g. 1765"
        string anatomical_region "FACE, NOSE, FOREARM, BACK, etc."
        float diameter_mm
        boolean elevation
        boolean itch
        boolean grew
        boolean hurt
        boolean changed
        boolean bleed
        timestamp created_at
    }

    IMAGES {
        uuid image_id PK
        uuid case_id FK
        uuid lesion_id FK
        string storage_path "Relative path or S3 key"
        string original_filename
        string file_hash_md5 UK "Collision & duplicate prevention"
        string mime_type "image/png, image/jpeg"
        int file_size_bytes
        int width_pixels
        int height_pixels
        float laplacian_blur_score
        string analysis_status "UPLOADED, PROCESSING, COMPLETED, FAILED"
        string error_message
        timestamp uploaded_at
    }

    MODEL_VERSIONS {
        uuid model_version_id PK
        string version_tag UK "e.g. v1.0.0-effnetb4"
        string model_architecture
        string weights_sha256 UK
        jsonb validation_metrics "AUC, sensitivity, specificity per class"
        boolean is_production_active
        timestamp deployed_at
    }

    PREDICTIONS {
        uuid prediction_id PK
        uuid image_id FK
        uuid model_version_id FK
        string predicted_class "BCC, ACK, NEV, SEK, SCC, MEL"
        float confidence_score "0.00 to 1.00"
        jsonb class_probabilities "{BCC: 0.88, ACK: 0.05, ...}"
        string malignancy_risk "LOW, MODERATE, CRITICAL"
        string heatmap_storage_path "Grad-CAM PNG key"
        int inference_latency_ms
        timestamp generated_at
    }

    CLINICAL_REVIEWS {
        uuid review_id PK
        uuid case_id FK
        uuid prediction_id FK
        uuid reviewer_id FK
        boolean agreed_with_ai
        string final_clinical_diagnosis
        boolean biopsy_ordered
        string biopsy_pathology_result
        string clinician_comments
        timestamp reviewed_at
    }

    AUDIT_LOGS {
        uuid log_id PK
        uuid user_id FK
        string action_type "LOGIN, VIEW_CASE, UPLOAD_IMAGE, EXPORT_REPORT"
        string resource_type "CASE, IMAGE, PREDICTION"
        uuid resource_id
        string ip_address
        string user_agent
        timestamp timestamp
    }
```

---

## 3. Table and Field Definitions

### 3.1 `roles` & `users` (Identity & Access Control)
- **`roles`**: Defines system authorization levels:
  - `ADMIN`: User provisioning, model deployment configuration, system health monitoring.
  - `CLINICIAN`: General practitioner or nurse conducting lesion intake, uploading images, and reviewing AI triage outputs.
  - `PATHOLOGIST`: Specialist entering histopathology biopsy reports and ground-truth validation.
  - `AUDITOR`: Read-only access to immutable audit logs for regulatory compliance.
- **`users`**: Stores authenticated clinician accounts with bcrypt-hashed passwords. Sensitive credentials are never exposed via API endpoints.

### 3.2 `patients` (PII Minimization & Healthcare Privacy)
- **`patient_pseudo_id`**: In alignment with HIPAA Safe Harbor and LGPD anonymization principles, patients are identified strictly via synthetic pseudonymous codes (e.g., `PAT_1516`).
- **Data Minimization:** Exact names, national IDs, and exact dates of birth are omitted. Only `birth_year`, `biological_sex`, and `fitzpatrick_skin_type` are maintained for clinical relevance.

### 3.3 `cases` & `lesions` (Clinical Episode Management)
- **`cases`**: Represents a clinical encounter or telemedicine screening consultation.
  - Lifecycle: `DRAFT` $\rightarrow$ `SUBMITTED` $\rightarrow$ `ANALYZED` $\rightarrow$ `REVIEWED` $\rightarrow$ `CLOSED`.
- **`lesions`**: Tracks a specific anatomical spot over time. Supports the real-world clinical finding in PAD-UFES-20 where a single patient possesses multiple distinct lesions across different body regions.
  - Includes clinical ABCDE checklist flags (`grew`, `changed`, `bleed`, `elevation`, `itch`, `hurt`).

### 3.4 `images` (Image Custody & Preprocessing Status)
- **`file_hash_md5`**: Unique index enforcing exact duplicate prevention. Resolves the critical finding from Task 1/Task 4 where duplicate images were erroneously cataloged under contradictory labels.
- **`analysis_status`**: Finite State Machine:
  - `UPLOADED`: Byte stream saved, metadata verified, queued for processing.
  - `PROCESSING`: Preprocessing and neural network inference actively executing.
  - `COMPLETED`: Prediction generated, Grad-CAM heatmap rendered, and persisted.
  - `FAILED`: Processing error encountered (recorded in `error_message`).

### 3.5 `model_versions` & `predictions` (Deterministic Audit Trail)
- **`model_versions`**: Maintains cryptographic tracking (`weights_sha256`) of deployed deep learning weights, ensuring complete traceability.
- **`predictions`**: Immutable record of model output. Stores the top predicted class, continuous confidence score $[0, 1]$, complete probability distribution vector (`jsonb`), calculated risk categorization (`LOW`, `MODERATE`, `CRITICAL`), and inference execution latency.

### 3.6 `clinical_reviews` (Human-in-the-Loop & Biopsy Feedback)
- Captures whether the examining physician agreed with the AI triage, records whether a biopsy was ordered, and stores subsequent histopathological confirmation. This structure closes the loop between AI suggestions and histological ground-truth.

### 3.7 `audit_logs` (Regulatory Compliance)
- Append-only audit table logging every user access, image download, and case modification to satisfy healthcare cybersecurity mandates.

---

## 4. Design Rationale

1. **Separation of Patient, Case, and Lesion:**  
   In dermatological workflows, a patient may present multiple lesions during a single visit, or return for follow-up visits to track the evolution of an existing nevus. Tying images directly to patients without a lesion entity causes clinical data confusion.
2. **Deterministic Model Version Lineage:**  
   Medical AI regulations require that for every diagnostic output shown to a clinician, the exact model architecture, training configuration, and weights hash can be proven years later in the event of an audit.
3. **Cryptographic Integrity & Duplicate Prevention:**  
   By indexing `file_hash_md5` as a unique constraint per patient/lesion, the database permanently prevents duplicate image uploads from polluting the case history.
4. **Data Minimization (HIPAA / LGPD):**  
   The database maintains clinical utility (age, sex, skin phototype, lesion site) while strictly stripping direct patient identifiers, dramatically simplifying cloud compliance and institutional review board (IRB) approvals.

---

## 5. Implementation Status vs. Design Scope

- **Implemented in Codebase:**
  - Python SQLAlchemy ORM implementation located at `backend/app/models/database.py`.
  - SQLite database initialized and operational at `backend/database.sqlite` with full DDL table generation.
  - Complete Pydantic schemas corresponding to database models in `backend/app/schemas/api_schemas.py`.
- **Designed for Future Expansion:**
  - PostgreSQL migration scripts via Alembic.
  - Multi-tenant partitioning for enterprise hospital networks.

---

## 6. Instructions to Reproduce & Verify

To generate and verify the database tables locally:
```powershell
uv run --with sqlalchemy,pydantic python -c "from app.models.database import Base, engine; Base.metadata.create_all(bind=engine); print('Database schema created successfully!')"
```
