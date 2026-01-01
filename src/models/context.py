from pydantic import BaseModel
from src.data_processing.orkg_integration import ORKGIntegration

class ProcessingContext:
    def __init__(self):
        self.metadata = None
        self.research_fields = None
        self.research_problems = None
        self.template = None
        self.content_analysis = None
        self.orkg_integration = ORKGIntegration()

    def reset(self):
        self.__init__()


class Metadata(BaseModel):
    total_scanned: int
    total_identified: int
    total_similar: int
    total_valid: int
    field_id: str
    similarities_found: int
    threshold_used: float
    max_similarity: float
