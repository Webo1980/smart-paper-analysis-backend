# src/models/responses.py
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from datetime import datetime

from .base import ProcessingInfo
from .research import (
    ResearchField,
    ResearchProblem,
    ResearchProblemMetadata,
    LLMProblem
)

class ResearchFieldsResponse(BaseModel):
    """Response for research fields endpoint."""
    success: bool
    data: List[ResearchField]
    error: Optional[str] = None

class ResearchProblemsResponse(BaseModel):
    """Response for research problems endpoint."""
    orkg_problems: List[ResearchProblem] = []
    llm_problem: Optional[LLMProblem] = None
    processing_info: ProcessingInfo
    metadata: ResearchProblemMetadata

class MetadataResponse(BaseModel):
    """Response for metadata endpoint."""
    success: bool
    data: Dict[str, Any]
    error: Optional[str] = None

class ErrorResponse(BaseModel):
    """Response for errors."""
    success: bool = False
    error: str
    details: Optional[Dict[str, Any]] = None