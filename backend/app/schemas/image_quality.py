"""
DermAI Image Quality Assessment Schemas
Defines standardized data contracts for image validation, quality metrics, and recapture recommendations.
Important: Assesses image suitability only. Strictly avoids disease classification.
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, ConfigDict


class ImageQualityMetrics(BaseModel):
    """Raw extracted quantitative proxies for clinical image quality."""
    model_config = ConfigDict(from_attributes=True)

    width: Optional[int] = Field(None, description="Image pixel width", json_schema_extra={"example": 1024})
    height: Optional[int] = Field(None, description="Image pixel height", json_schema_extra={"example": 768})
    blur_score: Optional[float] = Field(None, description="Variance of the Laplacian focus/sharpness metric", json_schema_extra={"example": 142.5})
    brightness: Optional[float] = Field(None, description="Mean grayscale pixel intensity [0, 255]", json_schema_extra={"example": 128.4})
    dark_fraction: Optional[float] = Field(None, description="Fraction of pixels severely underexposed (<= 10)", json_schema_extra={"example": 0.042})
    bright_fraction: Optional[float] = Field(None, description="Fraction of pixels severely overexposed (>= 245)", json_schema_extra={"example": 0.015})
    contrast: Optional[float] = Field(None, description="RMS grayscale intensity standard deviation", json_schema_extra={"example": 48.6})


class ImageQualityResponse(BaseModel):
    """Standardized result returned by the image quality assessment module and API endpoint."""
    model_config = ConfigDict(from_attributes=True)

    status: str = Field(
        ...,
        description="Quality tier: 'good_quality', 'acceptable_quality', 'poor_quality', or 'invalid'",
        json_schema_extra={"example": "good_quality"}
    )
    is_valid: bool = Field(
        ...,
        description="Whether the image is syntactically valid and readable",
        json_schema_extra={"example": True}
    )
    width: Optional[int] = Field(None, json_schema_extra={"example": 1024})
    height: Optional[int] = Field(None, json_schema_extra={"example": 768})
    blur_score: Optional[float] = Field(None, json_schema_extra={"example": 142.5})
    brightness: Optional[float] = Field(None, json_schema_extra={"example": 128.4})
    dark_fraction: Optional[float] = Field(None, json_schema_extra={"example": 0.042})
    bright_fraction: Optional[float] = Field(None, json_schema_extra={"example": 0.015})
    contrast: Optional[float] = Field(None, json_schema_extra={"example": 48.6})
    issues: List[str] = Field(
        default_factory=list,
        description="List of detected defect tags (e.g. 'possible_blur', 'low_resolution')",
        json_schema_extra={"example": []}
    )
    actionable_recommendation: str = Field(
        ...,
        description="'PROCEED' to next stage or 'RECAPTURE' to request new clinical photo",
        json_schema_extra={"example": "PROCEED"}
    )
    message: str = Field(
        ...,
        description="Actionable message explaining whether the user should continue or recapture",
        json_schema_extra={"example": "Image passed all technical quality checks."}
    )
    detailed_metrics: Optional[ImageQualityMetrics] = None

