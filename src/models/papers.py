from typing import Optional, Dict, Any

from pydantic import BaseModel, validator

class Paper(BaseModel):
    """Model representing a research paper"""
    id: str
    title: str
    template: Optional[Dict[str, Any]] = None