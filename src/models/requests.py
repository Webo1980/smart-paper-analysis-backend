from typing import Optional
from pydantic import BaseModel

class LLMProblemRequest(BaseModel):
    title: str
    description: str
    research_field: str
    abstract: str

class BaseRequest(BaseModel):
    paper_url: str
    repo_url: Optional[str] = None

class PaperRequest(BaseRequest):
    pass
