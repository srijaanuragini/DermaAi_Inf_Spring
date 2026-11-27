from datetime import datetime, timezone
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, ConfigDict

def utc_now() -> datetime:
    return datetime.now(timezone.utc)

# -------------------------------------------------------------
# Health & Diagnostics Schemas
# -------------------------------------------------------------

class HealthResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    status: str = Field("healthy", json_schema_extra={"example": "healthy"})
    version: str = Field("1.0.0", json_schema_extra={"example": "1.0.0"})
    uptime_seconds: float = Field(..., json_schema_extra={"example": 120.5})
    database: str = Field("connected", json_schema_extra={"example": "connected"})
    timestamp: datetime = Field(default_factory=utc_now)

class ReadinessResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    ready: bool = Field(True, json_schema_extra={"example": True})
    database_accessible: bool = Field(True, json_schema_extra={"example": True})
    storage_writable: bool = Field(True, json_schema_extra={"example": True})
    details: Dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=utc_now)

# -------------------------------------------------------------
# Case Management Schemas
# -------------------------------------------------------------

class CaseCreate(BaseModel):
    case_number: str = Field(..., min_length=3, max_length=50, json_schema_extra={"example": "CAS-2026-0001"}, description="Unique clinical encounter identifier")
    patient_pseudo_id: str = Field(..., min_length=3, max_length=100, json_schema_extra={"example": "PAT_1516"}, description="Anonymized patient pseudo-code (PII-free)")
    clinician_username: Optional[str] = Field("admin", json_schema_extra={"example": "dr_smith"}, description="Attending clinician username")
    birth_year: Optional[int] = Field(None, ge=1900, le=2026, json_schema_extra={"example": 1968}, description="Patient birth year only (minimizing PII)")
    biological_sex: Optional[str] = Field(None, json_schema_extra={"example": "FEMALE"}, description="MALE, FEMALE, or OTHER")
    fitzpatrick_skin_type: Optional[int] = Field(None, ge=1, le=6, json_schema_extra={"example": 3}, description="Fitzpatrick skin phototype (1-6)")
    anatomical_region: str = Field("UNSPECIFIED", json_schema_extra={"example": "FOREARM"}, description="Lesion anatomical site (e.g. FACE, NOSE, BACK)")
    diameter_mm: Optional[float] = Field(None, ge=0.1, le=300.0, json_schema_extra={"example": 12.5}, description="Clinically measured lesion diameter in mm")
    elevation: bool = Field(False, json_schema_extra={"example": True}, description="Lesion is elevated / palpable")
    itch: bool = Field(False, json_schema_extra={"example": False}, description="Lesion is pruritic")
    grew: bool = Field(False, json_schema_extra={"example": True}, description="Lesion has exhibited recent enlargement")
    hurt: bool = Field(False, json_schema_extra={"example": False}, description="Lesion causes pain or tenderness")
    changed: bool = Field(False, json_schema_extra={"example": True}, description="Lesion has changed color or shape")
    bleed: bool = Field(False, json_schema_extra={"example": False}, description="Lesion exhibits spontaneous bleeding")
    clinical_notes: Optional[str] = Field(None, json_schema_extra={"example": "Irregular pigmented papule on left forearm."})

class ImageSummaryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    image_id: str
    original_filename: str
    storage_path: str
    mime_type: str
    file_size_bytes: int
    width_pixels: Optional[int] = None
    height_pixels: Optional[int] = None
    laplacian_blur_score: Optional[float] = None
    analysis_status: str
    uploaded_at: datetime

class CaseResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    case_id: str
    case_number: str
    patient_pseudo_id: str
    owner_id: Optional[str] = None
    clinician_id: str
    clinician_username: str
    status: Optional[str] = None
    current_status: str
    image_id: Optional[str] = None
    model_version: Optional[str] = None
    clinical_notes: Optional[str] = None
    examination_date: datetime
    created_at: datetime
    images: List[ImageSummaryResponse] = []

class CaseListResponse(BaseModel):
    total_count: int
    page: int
    page_size: int
    cases: List[CaseResponse]

# -------------------------------------------------------------
# Authentication & Identity Schemas
# -------------------------------------------------------------

class LoginRequest(BaseModel):
    username: str = Field(..., json_schema_extra={"example": "dr_smith"}, description="Clinician or administrator username")
    password: str = Field(..., json_schema_extra={"example": "ClinicianPass123!"}, description="Account password")

class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=50, json_schema_extra={"example": "dr_clarke"}, description="Unique clinician username")
    email: str = Field(..., json_schema_extra={"example": "dr_clarke@hospital.org"}, description="Clinical email address")
    password: str = Field(..., min_length=8, json_schema_extra={"example": "ClinicianPass123!"}, description="Secure password")
    full_name: str = Field(..., min_length=2, max_length=100, json_schema_extra={"example": "Dr. Arthur Clarke"})
    clinical_license_no: Optional[str] = Field(None, max_length=50, json_schema_extra={"example": "MD-98765-DERM"})
    role: Optional[str] = Field("CLINICIAN", json_schema_extra={"example": "CLINICIAN"}, description="CLINICIAN, PATHOLOGIST, or AUDITOR")

class TokenResponse(BaseModel):
    access_token: str = Field(..., description="HS256 Bearer access token")
    token_type: str = Field("bearer", description="Token authorization type")
    expires_in_seconds: int = Field(..., description="Token lifespan in seconds")
    user_id: str
    username: str
    role: str
    full_name: str

class UserProfileResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    user_id: str
    username: str
    email: str
    full_name: str
    role: str
    clinical_license_no: Optional[str] = None
    is_active: bool

# -------------------------------------------------------------
# Image Upload & Ingest Schemas
# -------------------------------------------------------------

class CaseUploadResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    case_id: str = Field(..., json_schema_extra={"example": "c731e809-586e-44c1-8418-5ec97d1b3e94"})
    case_number: str = Field(..., json_schema_extra={"example": "CAS-2026-0001"})
    patient_pseudo_id: str = Field(..., json_schema_extra={"example": "PAT_1516"})
    owner_id: Optional[str] = None
    clinician_id: str
    clinician_username: str
    image_id: str = Field(..., json_schema_extra={"example": "b17f8a92-9844-48f8-b8ce-e1a5f629c4e2"})
    storage_path: str = Field(..., json_schema_extra={"example": "storage/uploads/b17f8a92...png"})
    original_filename: str = Field(..., json_schema_extra={"example": "PAT_1516_2399_450.png"})
    mime_type: str = Field(..., json_schema_extra={"example": "image/png"})
    file_size_bytes: int = Field(..., json_schema_extra={"example": 1240392})
    width_pixels: int = Field(..., json_schema_extra={"example": 1024})
    height_pixels: int = Field(..., json_schema_extra={"example": 1024})
    laplacian_blur_score: float = Field(..., json_schema_extra={"example": 245.8})
    file_hash_md5: str = Field(..., json_schema_extra={"example": "e4d909c290d0fb1ca068ffaddf22cbd0"})
    status: str = Field("UPLOADED", description="Workflow state matching Oct 16 field spec")
    analysis_status: str = Field("UPLOADED", description="Initial status; no fabricated AI predictions")
    model_version: Optional[str] = Field(None, description="Future analysis metadata; empty until available")
    case_status: str = Field("SUBMITTED")
    message: str = Field("Case created and image successfully ingested.")
    created_at: datetime = Field(default_factory=utc_now)

# -------------------------------------------------------------
# Image Upload & Ingest Schemas
# -------------------------------------------------------------

class ImageUploadResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    image_id: str = Field(..., json_schema_extra={"example": "b17f8a92-9844-48f8-b8ce-e1a5f629c4e2"})
    case_id: str = Field(..., json_schema_extra={"example": "c731e809-586e-44c1-8418-5ec97d1b3e94"})
    original_filename: str = Field(..., json_schema_extra={"example": "PAT_1516_2399_450.png"})
    mime_type: str = Field(..., json_schema_extra={"example": "image/png"})
    file_size_bytes: int = Field(..., json_schema_extra={"example": 1240392})
    width_pixels: int = Field(..., json_schema_extra={"example": 1024})
    height_pixels: int = Field(..., json_schema_extra={"example": 1024})
    laplacian_blur_score: float = Field(..., json_schema_extra={"example": 245.8}, description="Laplacian variance sharpness metric")
    file_hash_md5: str = Field(..., json_schema_extra={"example": "e4d909c290d0fb1ca068ffaddf22cbd0"})
    analysis_status: str = Field("UPLOADED", json_schema_extra={"example": "UPLOADED"}, description="Initial status; no fake predictions fabricated")
    message: str = Field("Image successfully ingested, verified, and queued for preprocessing and inference.")
    uploaded_at: datetime = Field(default_factory=utc_now)

# -------------------------------------------------------------
# Preprocessing Schemas (Task 3)
# -------------------------------------------------------------

class QualityAssessmentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    status: str = Field(..., json_schema_extra={"example": "PASS"})
    reasons: List[str] = Field(default_factory=list)
    laplacian_blur_variance: float = Field(..., json_schema_extra={"example": 312.4})
    is_blurred: bool
    mean_luminance: float = Field(..., json_schema_extra={"example": 142.6})
    is_underexposed: bool
    is_overexposed: bool
    rms_contrast: float = Field(..., json_schema_extra={"example": 45.2})
    is_low_contrast: bool
    specular_glare_percentage: float = Field(..., json_schema_extra={"example": 1.2})
    has_heavy_glare: bool
    lesion_visibility: str
    background_interference: str

class PreprocessingResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    image_id: str
    case_id: str
    status: str = Field("COMPLETED", description="PREPROCESSED status; no fabricated AI predictions")
    original_dimensions: Dict[str, int]
    processed_dimensions: Dict[str, int]
    quality_assessment: QualityAssessmentResponse
    processed_image_path: str
    tensor_shape: List[int]
    message: str
    created_at: datetime = Field(default_factory=utc_now)

# -------------------------------------------------------------
# Clinical Inference & Prediction Schemas (Task 5)
# -------------------------------------------------------------

class TopPredictionItem(BaseModel):
    rank: int = Field(..., json_schema_extra={"example": 1})
    class_code: str = Field(..., json_schema_extra={"example": "BCC"})
    class_name: str = Field(..., json_schema_extra={"example": "Basal Cell Carcinoma"})
    probability: float = Field(..., json_schema_extra={"example": 0.8421})
    percentage: str = Field(..., json_schema_extra={"example": "84.21%"})

class CaseAnalysisResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    case_id: str = Field(..., json_schema_extra={"example": "c731e809-586e-44c1-8418-5ec97d1b3e94"})
    image_id: str = Field(..., json_schema_extra={"example": "b17f8a92-9844-48f8-b8ce-e1a5f629c4e2"})
    prediction_id: str = Field(..., json_schema_extra={"example": "p914a2b1-1234-4567-89ab-cdef01234567"})
    predicted_class: str = Field(..., json_schema_extra={"example": "BCC"})
    predicted_class_name: str = Field(..., json_schema_extra={"example": "Basal Cell Carcinoma"})
    confidence: float = Field(..., json_schema_extra={"example": 0.8421})
    confidence_percentage: str = Field(..., json_schema_extra={"example": "84.21%"})
    calibrated_confidence: Optional[float] = Field(None, json_schema_extra={"example": 0.6545})
    calibrated_confidence_percentage: Optional[str] = Field(None, json_schema_extra={"example": "65.45%"})
    temperature: Optional[float] = Field(1.0, json_schema_extra={"example": 1.5367})
    is_calibrated: Optional[bool] = Field(False, json_schema_extra={"example": True})
    all_probabilities: Dict[str, float]
    top_predictions: List[TopPredictionItem]
    top_3_predictions: Optional[List[Dict[str, Any]]] = None
    top_5_predictions: Optional[List[Dict[str, Any]]] = None
    class_index_mapping: Optional[Dict[str, str]] = None
    malignancy_risk: str = Field(..., json_schema_extra={"example": "MODERATE"})
    model_version: str = Field(..., json_schema_extra={"example": "mobilenet_v3_large"})
    analysis_status: str = Field("ANALYZED")
    clinical_disclaimer: Optional[str] = None
    localization: Optional[Dict[str, Any]] = None
    message: str = Field("Real model inference executed and verified.")
    analyzed_at: datetime = Field(default_factory=utc_now)

# -------------------------------------------------------------
# Clinical Review, History, & Admin Overview Schemas
# -------------------------------------------------------------

class ClinicalReviewRequest(BaseModel):
    agreed_with_ai: bool = Field(..., json_schema_extra={"example": True})
    final_clinical_diagnosis: str = Field(..., min_length=2, max_length=50, json_schema_extra={"example": "BCC"})
    biopsy_ordered: bool = Field(False, json_schema_extra={"example": True})
    biopsy_pathology_result: Optional[str] = Field(None, json_schema_extra={"example": "Infiltrative Basal Cell Carcinoma"})
    clinician_comments: Optional[str] = Field(None, json_schema_extra={"example": "Agreed with AI primary classification."})

class ClinicalReviewResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    review_id: str
    case_id: str
    reviewer_username: str
    agreed_with_ai: Optional[bool]
    final_clinical_diagnosis: str
    biopsy_ordered: bool
    biopsy_pathology_result: Optional[str] = None
    clinician_comments: Optional[str] = None
    reviewed_at: datetime = Field(default_factory=utc_now)

class CaseStatsSummaryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    total_cases: int
    draft_cases: int
    analyzed_cases: int
    reviewed_cases: int
    critical_risk_cases: int
    high_risk_cases: int
    moderate_risk_cases: int
    low_risk_cases: int
    recent_cases: List[Dict[str, Any]]

class CaseHistoryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    case_id: str
    case_number: str
    patient_pseudo_id: str
    current_status: str
    created_at: datetime
    images: List[Dict[str, Any]]
    predictions: List[Dict[str, Any]]
    reviews: List[Dict[str, Any]]

class AdminOverviewResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    registered_users: List[Dict[str, Any]]
    model_registry: List[Dict[str, Any]]
    system_health: Dict[str, Any]
    total_cases: int
    total_predictions: int
    audit_events: List[Dict[str, Any]]

# -------------------------------------------------------------
# Error Schemas
# -------------------------------------------------------------

class ErrorResponse(BaseModel):
    error_code: str = Field(..., json_schema_extra={"example": "VALIDATION_FAILED"})
    detail: str = Field(..., json_schema_extra={"example": "Unsupported image format. Allowed formats: PNG, JPEG."})
    timestamp: datetime = Field(default_factory=utc_now)
