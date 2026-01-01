from pydantic import BaseModel, validator
from typing import Optional, Dict, Any, List
from datetime import datetime

from src.models.papers import Paper


class ResearchProblemRequest(BaseModel):
    """Request model for research problem identification"""
    field_id: str
    llm_problem: Optional[str] = None

class Problem(BaseModel):
    """Model representing a research problem"""
    id: str
    description: str
    keywords: List[str] = []
    field: Optional[str] = None
    source: str = "orkg"
    confidence_score: Optional[float] = None
    metadata: Dict[str, Any] = {}
    papers_count: int = 0
    top_papers: List[Paper] = []

class ResearchProblemMetadata(BaseModel):
    """Research problem processing metadata."""
    total_scanned: int = 0
    total_identified: int = 0
    total_similar: int = 0
    similarities_found: int = 0
    threshold_used: float = 0.5
    max_similarity: float = 0.0
    field_id: Optional[str] = None

class ResearchProblemResponse(BaseModel):
    """Response model for research problem identification"""
    orkg_problems: List[Problem]
    metadata: ResearchProblemMetadata