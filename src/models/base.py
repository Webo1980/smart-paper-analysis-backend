# src/models/base.py
from enum import Enum

from pydantic import BaseModel, Field, validator
from typing import Optional, Dict, Any
from datetime import datetime

class Config(BaseModel):
    """Configuration model for the application."""
    orkg_api_url: str
    similarity_threshold: float = 0.7
    max_tokens: int = 200
    temperature: float = 0.3
    transformer_name: str = "all-MiniLM-L12-v2"  # Changed from model_name
    batch_size: int = 32
    debug_mode: bool = False

    class Config:
        """Model configuration."""
        arbitrary_types_allowed = True
        extra = "allow"

    def __init__(self, **data):
        super().__init__(**data)
        self._validate_values()

    def _validate_values(self):
        """Validate field values manually."""
        if self.similarity_threshold < 0 or self.similarity_threshold > 1:
            raise ValueError("similarity_threshold must be between 0 and 1")
        if self.temperature < 0 or self.temperature > 1:
            raise ValueError("temperature must be between 0 and 1")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be greater than 0")
        if self.batch_size < 1:
            raise ValueError("batch_size must be greater than 0")

class ProgressResponse(BaseModel):
    """Base progress tracking for processing operations"""
    status: str = Field(..., description="Current processing status")
    progress: float = Field(..., ge=0, le=100, description="Progress percentage")
    message: Optional[str] = Field(None, description="Additional status message")

class ProcessingMetadata(BaseModel):
    start_time: datetime
    end_time: Optional[datetime] = None
    parameters: Dict[str, Any] = {}
    source_document: Optional[str] = None

class ProcessingInfo(BaseModel):
    """Processing status information."""
    step: str
    status: str
    progress: float
    message: str
    timestamp: datetime = None

    def __init__(self, **data):
        if 'timestamp' not in data:
            data['timestamp'] = datetime.now()
        super().__init__(**data)


class ProcessStatus(str, Enum):
    """Enum for process status"""
    NOT_STARTED = "not_started"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    WAITING = "waiting"
    ANALYZING = "analyzing"
    VALIDATING = "validating"
    ERROR = "error"

class ProcessingStepType(str, Enum):
    """Enum for processing step types"""
    INIT = "initialization"
    METADATA_EXTRACTION = "metadata_extraction"
    RESEARCH_FIELDS = "research_fields"
    RESEARCH_PROBLEM = "research_problem"
    CONTENT_EXTRACTION = "content_extraction"
    CONTENT_ANALYSIS = "content_analysis"
    PROBLEM_IDENTIFICATION = "problem_identification"
    CONTEXT_ANALYSIS = "context_analysis"
    TEMPLATE_MATCHING = "template_matching"
    TEMPLATE_DETECTION = "template_detection"
    TRIPLE_GENERATION = "triple_generation"
    QUALITY_CHECK = "quality_check"
    FINALIZATION = "finalization"

class ProcessingStep(BaseModel):
    """Model for tracking individual processing steps"""
    step_type: ProcessingStepType
    status: ProcessStatus = ProcessStatus.NOT_STARTED
    progress: float = 0
    message: Optional[str] = None
    metadata: Dict[str, Any] = {}
    substeps: Dict[str, 'ProcessingStep'] = {}

    @validator('progress')
    def validate_progress(cls, v):
        if not (0 <= v <= 100):
            raise ValueError('Progress must be between 0 and 100')
        return v

    class Config:
        schema_extra = {
            "example": {
                "step_type": "content_extraction",
                "status": "in_progress",
                "progress": 45.5,
                "message": "Analyzing document structure"
            }
        }

ProcessingStep.update_forward_refs()

class ProgressResponse(BaseModel):
    """Model for tracking process status and progress"""
    status: str  # e.g., "processing", "completed", "failed"
    progress: float  # percentage between 0 and 100
    message: Optional[str] = None

    @validator('progress')
    def validate_progress(cls, v):
        if not (0 <= v <= 100):
            raise ValueError('Progress must be between 0 and 100')
        return v

    @validator('status')
    def validate_status(cls, v):
        valid_statuses = {'not_started', 'processing', 'completed', 'failed', 'waiting'}
        if v.lower() not in valid_statuses:
            raise ValueError(f'Status must be one of: {", ".join(valid_statuses)}')
        return v.lower()

    class Config:
        schema_extra = {
            "example": {
                "status": "processing",
                "progress": 45.5,
                "message": "Analyzing research problem structure"
            }
        }