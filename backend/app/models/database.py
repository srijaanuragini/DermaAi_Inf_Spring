import os
import uuid
from datetime import datetime, timezone
from typing import Generator
from sqlalchemy import (
    create_engine,
    Column,
    String,
    Integer,
    Float,
    Boolean,
    DateTime,
    ForeignKey,
    Text,
    JSON,
    Index
)
from sqlalchemy.orm import declarative_base, sessionmaker, relationship

# Database configuration
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB_PATH = os.path.join(BASE_DIR, "database.sqlite")
DATABASE_URL = os.environ.get("DERMAAI_DATABASE_URL", f"sqlite:///{DB_PATH}")

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
    echo=False
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

def generate_uuid() -> str:
    return str(uuid.uuid4())

def utc_now() -> datetime:
    return datetime.now(timezone.utc)

# ---------------------------------------------------------
# 1. Access Control & User Entities
# ---------------------------------------------------------

class Role(Base):
    __tablename__ = "roles"

    role_id = Column(Integer, primary_key=True, autoincrement=True)
    role_name = Column(String(50), unique=True, nullable=False, index=True)
    description = Column(String(255), nullable=True)

    users = relationship("User", back_populates="role")

class User(Base):
    __tablename__ = "users"

    user_id = Column(String(36), primary_key=True, default=generate_uuid)
    role_id = Column(Integer, ForeignKey("roles.role_id"), nullable=False)
    username = Column(String(100), unique=True, nullable=False, index=True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    full_name = Column(String(150), nullable=False)
    clinical_license_no = Column(String(100), nullable=True)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=utc_now, nullable=False)
    updated_at = Column(DateTime, default=utc_now, onupdate=utc_now, nullable=False)

    role = relationship("Role", back_populates="users")
    cases = relationship("Case", back_populates="clinician")
    reviews = relationship("ClinicalReview", back_populates="reviewer")
    audit_logs = relationship("AuditLog", back_populates="user")

# ---------------------------------------------------------
# 2. Patient & Lesion Entities (PII Minimized)
# ---------------------------------------------------------

class Patient(Base):
    __tablename__ = "patients"

    patient_id = Column(String(36), primary_key=True, default=generate_uuid)
    patient_pseudo_id = Column(String(100), unique=True, nullable=False, index=True) # e.g. PAT_1516
    birth_year = Column(Integer, nullable=True) # Year only, minimizing PII
    biological_sex = Column(String(20), nullable=True) # MALE, FEMALE, OTHER
    fitzpatrick_skin_type = Column(Integer, nullable=True) # 1 to 6
    has_personal_cancer_history = Column(Boolean, nullable=True)
    has_skin_cancer_history = Column(Boolean, nullable=True)
    created_at = Column(DateTime, default=utc_now, nullable=False)

    cases = relationship("Case", back_populates="patient")
    lesions = relationship("Lesion", back_populates="patient")

class Lesion(Base):
    __tablename__ = "lesions"

    lesion_id = Column(String(36), primary_key=True, default=generate_uuid)
    patient_id = Column(String(36), ForeignKey("patients.patient_id"), nullable=False, index=True)
    lesion_local_id = Column(String(50), nullable=True) # e.g. "1765" from PAD-UFES
    anatomical_region = Column(String(100), nullable=False) # e.g. NOSE, FACE, FOREARM
    diameter_mm = Column(Float, nullable=True)
    elevation = Column(Boolean, default=False, nullable=False)
    itch = Column(Boolean, default=False, nullable=False)
    grew = Column(Boolean, default=False, nullable=False)
    hurt = Column(Boolean, default=False, nullable=False)
    changed = Column(Boolean, default=False, nullable=False)
    bleed = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime, default=utc_now, nullable=False)

    patient = relationship("Patient", back_populates="lesions")
    images = relationship("ImageRecord", back_populates="lesion")

# ---------------------------------------------------------
# 3. Case & Image Entities
# ---------------------------------------------------------

class Case(Base):
    __tablename__ = "cases"

    case_id = Column(String(36), primary_key=True, default=generate_uuid)
    case_number = Column(String(50), unique=True, nullable=False, index=True) # e.g. CAS-2026-0001
    patient_id = Column(String(36), ForeignKey("patients.patient_id"), nullable=False, index=True)
    clinician_id = Column(String(36), ForeignKey("users.user_id"), nullable=False, index=True)
    current_status = Column(String(50), default="DRAFT", nullable=False) # DRAFT, SUBMITTED, ANALYZED, REVIEWED, CLOSED
    clinical_notes = Column(Text, nullable=True)
    examination_date = Column(DateTime, default=utc_now, nullable=False)
    created_at = Column(DateTime, default=utc_now, nullable=False)
    updated_at = Column(DateTime, default=utc_now, onupdate=utc_now, nullable=False)

    patient = relationship("Patient", back_populates="cases")
    clinician = relationship("User", back_populates="cases")
    images = relationship("ImageRecord", back_populates="case")
    reviews = relationship("ClinicalReview", back_populates="case")

class ImageRecord(Base):
    __tablename__ = "images"

    image_id = Column(String(36), primary_key=True, default=generate_uuid)
    case_id = Column(String(36), ForeignKey("cases.case_id"), nullable=False, index=True)
    lesion_id = Column(String(36), ForeignKey("lesions.lesion_id"), nullable=True, index=True)
    storage_path = Column(String(500), nullable=False)
    original_filename = Column(String(255), nullable=False)
    file_hash_md5 = Column(String(32), nullable=False, index=True) # Deduplication check
    mime_type = Column(String(50), nullable=False) # image/png, image/jpeg
    file_size_bytes = Column(Integer, nullable=False)
    width_pixels = Column(Integer, nullable=True)
    height_pixels = Column(Integer, nullable=True)
    laplacian_blur_score = Column(Float, nullable=True)
    analysis_status = Column(String(50), default="UPLOADED", nullable=False) # UPLOADED, PROCESSING, COMPLETED, FAILED
    error_message = Column(Text, nullable=True)
    uploaded_at = Column(DateTime, default=utc_now, nullable=False)

    case = relationship("Case", back_populates="images")
    lesion = relationship("Lesion", back_populates="images")
    predictions = relationship("Prediction", back_populates="image")

# ---------------------------------------------------------
# 4. Model Registry, Predictions & Clinical Reviews
# ---------------------------------------------------------

class ModelVersion(Base):
    __tablename__ = "model_versions"

    model_version_id = Column(String(36), primary_key=True, default=generate_uuid)
    version_tag = Column(String(50), unique=True, nullable=False, index=True) # e.g. v1.0.0-effnetb4
    model_architecture = Column(String(100), nullable=False)
    weights_sha256 = Column(String(64), unique=True, nullable=False)
    validation_metrics = Column(JSON, nullable=True) # Balanced accuracy, AUC, F1
    is_production_active = Column(Boolean, default=False, nullable=False)
    deployed_at = Column(DateTime, default=utc_now, nullable=False)

    predictions = relationship("Prediction", back_populates="model_version")

class Prediction(Base):
    __tablename__ = "predictions"

    prediction_id = Column(String(36), primary_key=True, default=generate_uuid)
    image_id = Column(String(36), ForeignKey("images.image_id"), nullable=False, index=True)
    model_version_id = Column(String(36), ForeignKey("model_versions.model_version_id"), nullable=False, index=True)
    predicted_class = Column(String(20), nullable=False) # BCC, ACK, NEV, SEK, SCC, MEL
    confidence_score = Column(Float, nullable=False)
    class_probabilities = Column(JSON, nullable=False) # {"BCC": 0.88, ...}
    malignancy_risk = Column(String(20), nullable=False) # LOW, MODERATE, CRITICAL
    heatmap_storage_path = Column(String(500), nullable=True) # Grad-CAM overlay
    inference_latency_ms = Column(Integer, nullable=True)
    generated_at = Column(DateTime, default=utc_now, nullable=False)

    image = relationship("ImageRecord", back_populates="predictions")
    model_version = relationship("ModelVersion", back_populates="predictions")
    reviews = relationship("ClinicalReview", back_populates="prediction")

class ClinicalReview(Base):
    __tablename__ = "clinical_reviews"

    review_id = Column(String(36), primary_key=True, default=generate_uuid)
    case_id = Column(String(36), ForeignKey("cases.case_id"), nullable=False, index=True)
    prediction_id = Column(String(36), ForeignKey("predictions.prediction_id"), nullable=True, index=True)
    reviewer_id = Column(String(36), ForeignKey("users.user_id"), nullable=False, index=True)
    agreed_with_ai = Column(Boolean, nullable=True)
    final_clinical_diagnosis = Column(String(50), nullable=False)
    biopsy_ordered = Column(Boolean, default=False, nullable=False)
    biopsy_pathology_result = Column(String(100), nullable=True)
    clinician_comments = Column(Text, nullable=True)
    reviewed_at = Column(DateTime, default=utc_now, nullable=False)

    case = relationship("Case", back_populates="reviews")
    prediction = relationship("Prediction", back_populates="reviews")
    reviewer = relationship("User", back_populates="reviews")

class AuditLog(Base):
    __tablename__ = "audit_logs"

    log_id = Column(String(36), primary_key=True, default=generate_uuid)
    user_id = Column(String(36), ForeignKey("users.user_id"), nullable=True, index=True)
    action_type = Column(String(50), nullable=False) # LOGIN, VIEW_CASE, UPLOAD_IMAGE, EXPORT_REPORT
    resource_type = Column(String(50), nullable=False) # CASE, IMAGE, PREDICTION
    resource_id = Column(String(36), nullable=True)
    ip_address = Column(String(45), nullable=True)
    user_agent = Column(String(255), nullable=True)
    timestamp = Column(DateTime, default=utc_now, nullable=False, index=True)

    user = relationship("User", back_populates="audit_logs")

# ---------------------------------------------------------
# Database Initialization Helpers
# ---------------------------------------------------------

def init_db():
    Base.metadata.create_all(bind=engine)
    # Seed default roles if empty
    db = SessionLocal()
    try:
        existing_role_names = {r.role_name for r in db.query(Role).all()}
        default_roles = [
            ("ADMIN", "System administrator"),
            ("CLINICIAN", "Examining physician / nurse"),
            ("PATHOLOGIST", "Dermatopathologist entering biopsy results"),
            ("AUDITOR", "Regulatory and compliance auditor"),
            ("PATIENT", "Registered patient accessing self-check cases"),
            ("USER", "General consumer platform user")
        ]
        new_roles = [
            Role(role_name=name, description=desc)
            for name, desc in default_roles
            if name not in existing_role_names
        ]
        if new_roles:
            db.add_all(new_roles)
            db.commit()
    finally:
        db.close()

def get_db() -> Generator:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
