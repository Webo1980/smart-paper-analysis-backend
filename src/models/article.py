# src/models/article.py
from typing import Dict, Optional
from pydantic import BaseModel


class ArticleParseRequest(BaseModel):
    """Request model for parsing articles"""
    paper_url: Optional[str] = None
    analysis_type: Optional[str] = None

    class Config:
        json_schema_extra = {
            "example": {
                "paper_url": "http://dx.doi.org/10.1234/example",
                "analysis_type": None
            }
        }


class ArticleResponse(BaseModel):
    """Response model for parsed articles - only contains section text"""
    text_sections: Dict[str, str]

    class Config:
        json_schema_extra = {
            "example": {
                "text_sections": {
                    "Abstract": "This is the abstract text...",
                    "Introduction": "This is the introduction text...",
                    "Methods": "This is the methods text...",
                    "Results": "This is the results text...",
                    "Discussion": "This is the discussion text..."
                }
            }
        }


# Optional: Base model for standardized error responses
class ErrorResponse(BaseModel):
    """Standardized error response model"""
    detail: str

    class Config:
        json_schema_extra = {
            "example": {
                "detail": "Unable to parse article: invalid URL provided"
            }
        }