from pydantic import BaseModel
from typing import Dict, List, Optional

class TemplateMetadata(BaseModel):
    total_papers_found: int
    papers_with_templates: int
    total_templates: int

class TemplateProblem(BaseModel):
    id: str
    text: str
    similarity: float

class TemplatePaper(BaseModel):
    id: str
    title: str
    problem: TemplateProblem

class TemplateProperty(BaseModel):
    id: str
    label: str
    description: Optional[str]
    type: Optional[str]
    required: bool
    value: Optional[str]
    confidence: Optional[float]
    evidence: Optional[str]
    source_section: Optional[str]

class TemplateInfo(BaseModel):
    id: str
    name: str
    description: Optional[str]
    properties: List[TemplateProperty]
    metadata: Optional[Dict]

class TemplateGroup(BaseModel):
    template: TemplateInfo
    papers: List[TemplatePaper]

class TemplateResponse(BaseModel):
    metadata: Dict
    templates: Dict
    content_analysis: Optional[Dict] = None