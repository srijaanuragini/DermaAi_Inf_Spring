import os
import uuid
from typing import Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session
from sqlalchemy.exc import SQLAlchemyError

from app.models.database import get_db, Case, ImageRecord, Lesion, User
from app.schemas.api_schemas import ImageUploadResponse, PreprocessingResponse, QualityAssessmentResponse
from app.schemas.image_quality import ImageQualityResponse
from app.services.auth_service import get_current_user, require_roles
from app.services.validation_service import ImageValidationService
from app.services.storage_service import StorageService
from app.services.image_quality import assess_image_quality
from preprocessing.pipeline import DermAIPreprocessor, PreprocessingError

router = APIRouter(tags=["Image Ingest & Analysis"])

@router.post(
    "/cases/{case_id}/images/upload",
    response_model=ImageUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload & Validate Image for Existing Case"
)
def upload_case_image(
    case_id: str,
    file: UploadFile = File(..., description="Dermatological photograph (PNG or JPEG)"),
    anatomical_region: Optional[str] = Form(None, description="Optional lesion site update"),
    current_user: User = Depends(require_roles("CLINICIAN", "ADMIN")),
    db: Session = Depends(get_db)
):
    """
    Attaches and validates a lesion image for an existing clinical case:
    1. Authenticates clinician credentials.
    2. Enforces case ownership (only the case owner or ADMIN may upload).
    3. Validates file format (PNG/JPEG) and checks magic bytes.
    4. Performs raster integrity check and extracts Laplacian blur sharpness.
    5. Detects duplicate uploads via MD5 checksum matching.
    6. Persists image and creates ImageRecord with analysis_status 'UPLOADED'.
    7. Model predictions are strictly NOT fabricated.
    """
    # 1. Verify Case Exists
    case = db.query(Case).filter(Case.case_id == case_id).first()
    if not case:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Case with ID '{case_id}' was not found. Cannot attach image."
        )

    # 2. Enforce Case Ownership
    user_role = current_user.role.role_name if current_user.role else "CLINICIAN"
    is_owner = case.clinician_id == current_user.user_id
    is_admin = user_role == "ADMIN"
    if not is_owner and not is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied. You do not have permission to attach images to another practitioner's case."
        )

    # 3. Read File Bytes
    file_bytes = file.file.read()
    filename = file.filename or "unknown_image.png"

    # 4. Deep Validation & Metric Extraction
    width, height, blur_score, detected_mime = ImageValidationService.validate_and_inspect_image(
        file_bytes, filename
    )

    # 5. Duplicate Image Detection via MD5 Hash
    md5_hash = ImageValidationService.compute_md5(file_bytes)
    existing_image = db.query(ImageRecord).filter(ImageRecord.file_hash_md5 == md5_hash).first()
    if existing_image:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Duplicate image rejected. Image matrix matches existing record '{existing_image.image_id}' with identical MD5 hash ({md5_hash})."
        )

    # 6. Secure Storage Persistence
    image_id = str(uuid.uuid4())
    rel_path, abs_path = StorageService.save_raw_image(file_bytes, filename, image_id)

    # 7. Database Persistence
    try:
        # Resolve or link Lesion
        lesion = db.query(Lesion).filter(Lesion.patient_id == case.patient_id).first()
        if isinstance(anatomical_region, str) and anatomical_region.strip() and lesion:
            lesion.anatomical_region = anatomical_region.strip()
            db.flush()

        image_record = ImageRecord(
            image_id=image_id,
            case_id=case.case_id,
            lesion_id=lesion.lesion_id if lesion else None,
            storage_path=rel_path,
            original_filename=filename,
            file_hash_md5=md5_hash,
            mime_type=detected_mime,
            file_size_bytes=len(file_bytes),
            width_pixels=width,
            height_pixels=height,
            laplacian_blur_score=blur_score,
            analysis_status="UPLOADED"
        )
        db.add(image_record)

        if case.current_status == "DRAFT":
            case.current_status = "SUBMITTED"

        db.commit()
        db.refresh(image_record)
    except SQLAlchemyError as db_err:
        db.rollback()
        if os.path.exists(abs_path):
            os.remove(abs_path)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Database error during image record persistence: {str(db_err)}"
        )

    return ImageUploadResponse(
        image_id=image_record.image_id,
        case_id=case.case_id,
        original_filename=image_record.original_filename,
        mime_type=image_record.mime_type,
        file_size_bytes=image_record.file_size_bytes,
        width_pixels=image_record.width_pixels,
        height_pixels=image_record.height_pixels,
        laplacian_blur_score=image_record.laplacian_blur_score,
        file_hash_md5=image_record.file_hash_md5,
        analysis_status=image_record.analysis_status,
        message="Image successfully ingested, verified, and queued for preprocessing and inference.",
        uploaded_at=image_record.uploaded_at
    )

@router.post(
    "/cases/{case_id}/images/{image_id}/preprocess",
    response_model=PreprocessingResponse,
    status_code=status.HTTP_200_OK,
    summary="Execute 8-Stage Preprocessing Pipeline on Preserved Lesion Image (Task 3)"
)
def preprocess_case_image(
    case_id: str,
    image_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Task 3: Preprocessing Pipeline Execution:
    1. Preserves original image in storage.
    2. Validates format and decodes pixel matrix.
    3. Corrects EXIF orientation.
    4. Computes quantitative quality metrics (blur, luminance, contrast, glare).
    5. Standardizes color representation to 3-channel RGB.
    6. Resizes to defined target size (224x224) preserving aspect ratio.
    7. Normalizes pixel values to float32 tensor (CHW).
    8. Persists preprocessed visual PNG, tensor .npy, and metadata JSON.
    Strictly avoids fabricating AI predictions.
    """
    case = db.query(Case).filter(Case.case_id == case_id).first()
    if not case:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Case with ID '{case_id}' was not found."
        )

    # Authorization Check
    user_role = current_user.role.role_name if current_user.role else "CLINICIAN"
    is_privileged = user_role in ["ADMIN", "AUDITOR", "PATHOLOGIST"]
    if case.clinician_id != current_user.user_id and not is_privileged:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied. You do not have permission to preprocess images from another practitioner's case."
        )

    img_record = db.query(ImageRecord).filter(
        ImageRecord.image_id == image_id,
        ImageRecord.case_id == case_id
    ).first()
    if not img_record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Image with ID '{image_id}' associated with Case '{case_id}' was not found."
        )

    # Locate Preserved Original Image
    abs_original_path = StorageService.get_absolute_path(img_record.storage_path)
    if not abs_original_path.exists():
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Preserved original file not found on disk at: {abs_original_path}"
        )

    # Execute 8-Stage Preprocessing Pipeline
    try:
        preprocessor = DermAIPreprocessor()
        result = preprocessor.process_image(str(abs_original_path))
        
        # Persist Processed Assets (PNG, .npy tensor, metadata JSON)
        preprocessed_dir = StorageService.get_preprocessed_dir()
        paths = preprocessor.save_processed_output(
            result=result,
            output_dir=preprocessed_dir,
            image_id=image_id,
            case_id=case_id
        )

        # Update Image Record Status
        img_record.analysis_status = "PREPROCESSED"
        db.commit()
        db.refresh(img_record)

    except PreprocessingError as pe:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Preprocessing failed: {str(pe)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected error during image preprocessing: {str(e)}"
        )

    return PreprocessingResponse(
        image_id=img_record.image_id,
        case_id=case.case_id,
        status="COMPLETED",
        original_dimensions={
            "width": result.original_dimensions[0],
            "height": result.original_dimensions[1]
        },
        processed_dimensions={
            "width": result.processed_dimensions[0],
            "height": result.processed_dimensions[1]
        },
        quality_assessment=QualityAssessmentResponse(
            status=result.quality.status,
            reasons=result.quality.reasons,
            laplacian_blur_variance=result.quality.laplacian_blur_variance,
            is_blurred=result.quality.is_blurred,
            mean_luminance=result.quality.mean_luminance,
            is_underexposed=result.quality.is_underexposed,
            is_overexposed=result.quality.is_overexposed,
            rms_contrast=result.quality.rms_contrast,
            is_low_contrast=result.quality.is_low_contrast,
            specular_glare_percentage=result.quality.specular_glare_percentage,
            has_heavy_glare=result.quality.has_heavy_glare,
            lesion_visibility=result.quality.lesion_visibility,
            background_interference=result.quality.background_interference
        ),
        processed_image_path=paths["processed_image_path"],
        tensor_shape=list(result.normalized_tensor.shape),
        message="8-stage preprocessing successfully completed and assets persisted."
    )

@router.get(
    "/cases/{case_id}/images/{image_id}/preprocess",
    response_model=PreprocessingResponse,
    summary="Retrieve Existing Preprocessing Metadata (Task 3)"
)
def get_image_preprocessing(
    case_id: str,
    image_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    case = db.query(Case).filter(Case.case_id == case_id).first()
    if not case:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found.")

    user_role = current_user.role.role_name if current_user.role else "CLINICIAN"
    is_privileged = user_role in ["ADMIN", "AUDITOR", "PATHOLOGIST"]
    if case.clinician_id != current_user.user_id and not is_privileged:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")

    meta_file = StorageService.get_preprocessed_dir() / f"{image_id}_metadata.json"
    if not meta_file.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Preprocessing metadata not found for image '{image_id}'. Please run preprocessing first."
        )

    import json
    with open(meta_file, "r", encoding="utf-8") as f:
        meta = json.load(f)

    png_path = StorageService.get_preprocessed_dir() / f"{image_id}_preprocessed.png"

    q = meta["quality_metrics"]
    return PreprocessingResponse(
        image_id=image_id,
        case_id=case_id,
        status="COMPLETED",
        original_dimensions=meta["original_dimensions"],
        processed_dimensions=meta["processed_dimensions"],
        quality_assessment=QualityAssessmentResponse(
            status=q["status"],
            reasons=q["reasons"],
            laplacian_blur_variance=q["laplacian_blur_variance"],
            is_blurred=q["is_blurred"],
            mean_luminance=q["mean_luminance"],
            is_underexposed=q["is_underexposed"],
            is_overexposed=q["is_overexposed"],
            rms_contrast=q["rms_contrast"],
            is_low_contrast=q["is_low_contrast"],
            specular_glare_percentage=q["specular_glare_percentage"],
            has_heavy_glare=q["has_heavy_glare"],
            lesion_visibility=q["lesion_visibility"],
            background_interference=q["background_interference"]
        ),
        processed_image_path=str(png_path),
        tensor_shape=meta["tensor_summary"]["shape"],
        message="Retrieved persistent preprocessing audit record."
    )


@router.post(
    "/images/quality-check",
    response_model=ImageQualityResponse,
    status_code=status.HTTP_200_OK,
    summary="Check Image Quality and Photographic Suitability (Independent of Disease)"
)
def check_image_quality_endpoint(
    file: UploadFile = File(..., description="Dermatological photograph to assess"),
    current_user: User = Depends(get_current_user)
):
    """
    Assesses photographic quality and suitability before clinical ingestion:
    - Measures dimensions, Laplacian blur score, brightness, dark/bright exposure fractions, contrast.
    - Evaluates against calibrated clinical photographic thresholds.
    - Returns status: 'good_quality', 'acceptable_quality', 'poor_quality', or 'invalid'.
    - Produces actionable guidance: 'PROCEED' vs 'RECAPTURE'.
    - Strictly assesses suitability only. Does NOT predict disease or classify lesions.
    """
    try:
        file_bytes = file.file.read()
        result = assess_image_quality(file_bytes)
        return ImageQualityResponse(**result)
    except Exception as e:
        return ImageQualityResponse(
            status="invalid",
            is_valid=False,
            issues=["unreadable_image"],
            actionable_recommendation="RECAPTURE",
            message=f"Image assessment encountered error: {str(e)}"
        )


@router.get(
    "/cases/{case_id}/images/{image_id}/quality",
    response_model=ImageQualityResponse,
    summary="Inspect Image Quality for an Existing Case"
)
def get_case_image_quality(
    case_id: str,
    image_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Retrieves and inspects the photographic quality of a persisted clinical case image:
    1. Validates access permissions.
    2. Loads stored raster image from disk.
    3. Runs photographic quality assessment.
    4. Returns full metrics, defect flags, and recapture guidance.
    """
    case = db.query(Case).filter(Case.case_id == case_id).first()
    if not case:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Case '{case_id}' not found.")

    user_role = current_user.role.role_name if current_user.role else "CLINICIAN"
    is_privileged = user_role in ["ADMIN", "AUDITOR", "PATHOLOGIST"]
    if case.clinician_id != current_user.user_id and not is_privileged:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")

    image_rec = db.query(ImageRecord).filter(
        ImageRecord.image_id == image_id,
        ImageRecord.case_id == case_id
    ).first()
    if not image_rec:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Image record '{image_id}' not found in case '{case_id}'.")

    abs_path = StorageService.get_absolute_path(image_rec.storage_path)
    if not abs_path.exists():
        from pathlib import Path
        backend_cand = Path(__file__).resolve().parent.parent.parent / image_rec.storage_path
        if backend_cand.exists():
            abs_path = backend_cand
        else:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Image file missing on disk: {image_rec.storage_path}"
            )

    result = assess_image_quality(abs_path)
    return ImageQualityResponse(**result)

