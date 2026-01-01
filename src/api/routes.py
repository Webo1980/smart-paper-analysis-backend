# src/api/routes.py
import logging
import re
import traceback
from datetime import datetime
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import APIRouter, HTTPException, Query

from src.config_loader import config
from src.data_extraction.text_extractor import SectionExtractor
from src.data_processing.URLResolver import URLResolver
from src.models.article import ArticleResponse, ArticleParseRequest
from src.models.papers import Paper
from src.models.research import ResearchProblemResponse, ResearchProblemMetadata, ResearchProblemRequest
from src.data_processing.orkg_integration import ORKGIntegration
from src.models.template import TemplateResponse

router = APIRouter(
    prefix="/api/v2",
    tags=["Research Problem Similarity"]
)

# Create a single instance that will be reused
orkg_integration = ORKGIntegration()
logger = logging.getLogger(__name__)

@router.post("/research-problems", response_model=ResearchProblemResponse)
async def discover_research_problems(request: ResearchProblemRequest):
    try:
        logger.info(f"Discovering research problems for field_id: {request.field_id}")
        logger.info(f"LLM Problem: {request.llm_problem}")

        result = await orkg_integration.discover_research_problems(
            field_id=request.field_id,
            llm_problem=request.llm_problem
        )

        # Fetch papers for each problem
        for problem in result.orkg_problems:
            papers = await orkg_integration.get_papers_for_problem(problem.id, limit=5)
            problem.papers_count = len(papers) if papers else 0
            problem.top_papers = [
                Paper(id=p['id'], title=p['title'], template=p.get('template'))
                for p in papers
            ]

        return result

    except Exception as e:
        error_msg = f"Error in research problems discovery: {str(e)}"
        logger.error(error_msg)
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=error_msg)


@router.post("/template/{problem_id}", response_model=TemplateResponse)
async def detect_template(problem_id: str, max_templates: int = 3):
    """Detect templates based on a given research problem ID"""
    try:
        papers = await orkg_integration.get_papers_for_problem(problem_id)

        if not papers:
            return TemplateResponse(
                metadata={
                    "total_papers_found": 0,
                    "papers_with_templates": 0,
                    "total_templates": 0
                },
                templates={},
                content_analysis=None
            )

        processed_papers = []
        template_counts = {}

        for paper in papers:
            paper_with_context = {
                "title": paper.get("title"),
                "id": paper.get("id"),
                "problem": {
                    "id": problem_id,
                    "text": paper.get("problem_text", ""),
                    "similarity": 1.0
                }
            }

            if paper.get("template"):
                template_id = paper["template"].get("id")
                template_name = paper["template"].get("label", "Unnamed Template")

                key = f"{template_id}:{template_name}"
                if key not in template_counts:
                    template_counts[key] = {
                        "count": 0,
                        "template": paper["template"],
                        "papers": []
                    }

                template_counts[key]["count"] += 1
                template_counts[key]["papers"].append(paper_with_context)

            processed_papers.append(paper_with_context)

        # Sort templates by usage count and take top N
        sorted_templates = sorted(
            template_counts.items(),
            key=lambda x: x[1]["count"],
            reverse=True
        )[:max_templates]

        # Group papers by template
        grouped_papers = {}

        for template_key, template_data in sorted_templates:
            template = template_data["template"]
            template_name = template["name"]

            grouped_papers[template_name] = {
                "template": {
                    "id": template["id"],
                    "name": template_name,
                    "description": template["description"],
                    "properties": template["properties"],
                    "metadata": {
                        "created_at": template.get("created_at"),
                        "created_by": template.get("created_by"),
                        "target_class": template.get("target_class"),
                        "usage_count": template_data["count"]
                    }
                },
                "papers": [
                    {
                        "id": paper["id"],
                        "title": paper["title"],
                        "problem": paper.get("problem", {})
                    }
                    for paper in template_data["papers"]
                ]
            }

        result = {
            "metadata": {
                "total_papers_found": len(processed_papers),
                "papers_with_templates": len([p for p in processed_papers if "template" in p]),
                "total_templates": len(grouped_papers)
            },
            "templates": grouped_papers
        }

        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/parse-article", response_model=ArticleResponse)
async def parse_article(request: ArticleParseRequest):
    """
    Parse an article and extract its text sections.
    Returns only the section names and their corresponding text content.
    """
    try:
        parser = SectionExtractor(config)
        url_resolver = URLResolver()

        if not request.paper_url:
            raise HTTPException(
                status_code=400,
                detail="paper_url is required in request body"
            )

        # Resolve URL
        try:
            resolved_url, _ = await url_resolver.resolve_source(request.paper_url)
            if not resolved_url:
                raise HTTPException(
                    status_code=404,
                    detail="Could not resolve paper URL or DOI"
                )
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=str(ve))

        # Parse article to get sections
        result = await parser.parse_article(resolved_url)

        # Extract only the text sections
        if not result.get('text_sections'):
            raise HTTPException(
                status_code=500,
                detail="No text sections found in the article"
            )

        # Return only the text sections
        return ArticleResponse(text_sections=result['text_sections'])

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in parse_article: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "components": {
            "orkg_integration": bool(orkg_integration)
        }
    }

# Cleanup function to be called on shutdown
async def cleanup_orkg_integration():
    """Close ORKG integration session on shutdown"""
    await orkg_integration.close()