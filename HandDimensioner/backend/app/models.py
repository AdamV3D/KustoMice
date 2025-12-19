"""
Pydantic models for request/response validation
"""
from typing import Optional, List
from pydantic import BaseModel


class MeasurementResult(BaseModel):
    """Individual measurement result"""
    name: str
    value_mm: float
    description: str


class HandMeasurements(BaseModel):
    """Complete hand measurement results"""
    hand_orientation: str  # "left" or "right"
    index_finger_length_mm: float  # MCP (5) to tip (8)
    middle_finger_length_mm: float  # MCP (9) to tip (12)
    thumb_length_mm: float  # MCP (2) to tip (4)
    palm_width_mm: float  # Index MCP (5) to Pinky MCP (17)


class AnalysisResponse(BaseModel):
    """API response containing all measurements"""
    success: bool
    measurements: Optional[HandMeasurements] = None
    error: Optional[str] = None
    paper_detection_method: Optional[str] = None  # "aruco" or "edge_detection"
    scale_factor_mm_per_pixel: Optional[float] = None
    debug_info: Optional[dict] = None  # Debug information for troubleshooting
    visualization_image: Optional[str] = None  # Base64 encoded image with overlays
    debug_images: Optional[dict] = None  # Debug images showing detection stages

