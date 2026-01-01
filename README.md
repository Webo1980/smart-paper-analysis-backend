# Smart Paper Analysis Backend

Backend API for **SARAG (Section-Aware Retrieval-Augmented Generation)** system — A hybrid neuro-symbolic approach for scholarly knowledge extraction from scientific papers.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-green.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

This backend provides REST APIs for the SARAG system, which combines the Open Research Knowledge Graph (ORKG) with Large Language Models (LLMs) to extract structured knowledge from scientific papers. The system treats paper sections as atomic retrieval units, enabling effective extraction with smaller, cost-efficient models while maintaining precise evidence traceability.

### Key Features

- **Research Problem Discovery**: Find similar research problems using vector similarity between ORKG and LLM embeddings
- **Template Detection & Generation**: Detect ORKG templates or generate new ones via LLM
- **Article Parsing**: Extract text sections from scientific papers with URL/DOI resolution
- **Hybrid Neuro-Symbolic Integration**: Automatic fallback to LLM when ORKG data is unavailable
- **Benchmarking Tools**: Collect papers from ORKG for evaluation and testing

## Installation

### Prerequisites

- Python 3.10 or higher
- pip (Python package manager)
- Git

### Setup Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/Webo1980/smart-paper-analysis-backend.git
   cd smart-paper-analysis-backend
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**
   
   Create a `.env` file in the project root:
   ```env
   DEBUG=True
   ALLOWED_ORIGINS=http://localhost:3000
   CROSSREF_API_URL=https://api.crossref.org/works/
   ```

5. **Configure the application**
   
   Copy and edit the configuration file:
   ```bash
   cp config/config.yaml.example config/config.yaml
   ```
   
   Edit `config/config.yaml` with your ORKG credentials (see [Configuration](#configuration) section).

## Configuration

### config/config.yaml

The main configuration file contains settings for ORKG integration, paper processing, and benchmarking.

#### ORKG Settings

```yaml
orkg:
  user: your_orkg_username          # ORKG account username
  password: your_orkg_password      # ORKG account password
  server_url: https://sandbox.orkg.org/  # Use https://orkg.org/ for production
  nlp_api_endpoint: 'nlp/api/annotation/rfclf'
  similarity:
    general_threshold: 0.5          # Similarity threshold for matching
```

#### Server Settings

```yaml
server:
  host: "0.0.0.0"
  port: 8000
```

#### Paper Sections Configuration

```yaml
paper_sections:
  include:
    - Abstract
    - Introduction
    - Methodology
    - Results
    - Discussion
    - Conclusion
  exclude:
    - References
    - Bibliography
    - Acknowledgments
```

#### Benchmarking Configuration

```yaml
benchmarking:
  paper_collection:
    base_url: "https://sandbox.orkg.org/api"
    papers_per_domain: 50
    min_papers_total: 100
    research_fields:
      - id: "R112125"
        name: "Machine Learning"
      - id: "R145261"
        name: "Natural Language Processing"
      # ... more fields
    filters:
      min_year_offset: 15           # Papers newer than (current_year - 15)
      require_doi: true
      batch_size: 50
      max_pages: 100
      require_abstract: true
      validate_url: true
```

## Running the Server

### Development Mode

```bash
python -m src.main
```

Or using uvicorn directly:

```bash
uvicorn src.main:app --reload --host 0.0.0.0 --port 8000
```

### Production Mode

```bash
uvicorn src.main:app --host 0.0.0.0 --port 8000 --workers 4
```

The API will be available at `http://localhost:8000`.

### API Documentation

Once running, access the interactive API documentation at:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## API Endpoints

### Base URL: `/api/v2`

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/research-problems` | Discover similar research problems |
| POST | `/template/{problem_id}` | Detect templates for a research problem |
| POST | `/parse-article` | Parse article and extract sections |
| GET | `/health` | Health check endpoint |

### POST /research-problems

Discover research problems similar to an LLM-generated problem.

**Request Body:**
```json
{
  "field_id": "R112125",
  "llm_problem": "Improving neural network training efficiency"
}
```

**Response:**
```json
{
  "orkg_problems": [
    {
      "id": "R12345",
      "label": "Neural Network Optimization",
      "similarity": 0.85,
      "papers_count": 12,
      "top_papers": [...]
    }
  ]
}
```

### POST /template/{problem_id}

Detect templates based on a research problem ID.

**Parameters:**
- `problem_id` (path): ORKG research problem ID
- `max_templates` (query, optional): Maximum templates to return (default: 3)

**Response:**
```json
{
  "metadata": {
    "total_papers_found": 25,
    "papers_with_templates": 18,
    "total_templates": 3
  },
  "templates": {
    "Template Name": {
      "template": {
        "id": "R603969",
        "name": "Template Name",
        "description": "...",
        "properties": [...]
      },
      "papers": [...]
    }
  }
}
```

### POST /parse-article

Parse an article and extract text sections.

**Request Body:**
```json
{
  "paper_url": "https://doi.org/10.1000/example"
}
```

**Response:**
```json
{
  "text_sections": {
    "Abstract": "...",
    "Introduction": "...",
    "Methodology": "...",
    "Results": "...",
    "Conclusion": "..."
  }
}
```

### GET /health

Check system health status.

**Response:**
```json
{
  "status": "healthy",
  "components": {
    "orkg_integration": true
  }
}
```

## Data Collection (Benchmarking)

The benchmarking script collects papers from ORKG for evaluation purposes.

### Running the Paper Collector

```bash
python tests/benchmarking.py
```

Or from the project root:

```bash
python -m tests.benchmarking
```

### Configuration Options

Edit `config/config.yaml` under the `benchmarking` section:

| Option | Description | Default |
|--------|-------------|---------|
| `base_url` | ORKG API base URL | `https://sandbox.orkg.org/api` |
| `papers_per_domain` | Max papers per research field | 50 |
| `min_papers_total` | Minimum total papers to collect | 100 |
| `research_fields` | List of research fields with IDs | See config |
| `min_year_offset` | Papers newer than (current_year - offset) | 15 |
| `require_doi` | Only collect papers with DOI | true |
| `batch_size` | Papers per API call | 50 |
| `max_pages` | Maximum pages to fetch per field | 100 |
| `require_abstract` | Require abstract availability | true |
| `validate_url` | Validate paper URLs are accessible | true |

### Output Format

The collector saves papers to CSV files in `tests/data/`:

```
tests/data/orkg_papers_YYYYMMDD_HHMMSS.csv
```

**CSV Columns:**
- `paper_id` - ORKG paper ID
- `doi` - Digital Object Identifier
- `title` - Paper title
- `publication_year` - Year published
- `venue` - Publication venue
- `research_field_id` - ORKG research field ID
- `research_field_name` - Research field name
- `template_id` - Associated template ID
- `template_name` - Template name
- `validated_url` - Paper URL
- `research_problem_id` - Research problem ID
- `research_problem_name` - Research problem label
- `author1`, `author2`, ... - Author names

### Example Output

```
Starting ORKG Paper Collection
================================================================================
Page 1/100 for field R112125: Found 50 papers (Total available: 1234)
Collected 50 papers from field R112125
...
Total papers collected: 250
Collection completed at: 2025-01-01 12:00:00

Papers per research field:
Machine Learning (R112125): 50 papers
Natural Language Processing (R145261): 50 papers
...
```

## Project Structure

```
smart-paper-analysis-backend/
├── config/
│   ├── config.yaml              # Main configuration
│   └── config_all_fields.yaml   # Extended research fields config
├── src/
│   ├── __init__.py
│   ├── main.py                  # FastAPI application entry point
│   ├── config_loader.py         # Configuration management
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py            # API endpoint definitions
│   ├── core/
│   │   ├── __init__.py
│   │   ├── components.py
│   │   └── session_manager.py
│   ├── data_extraction/
│   │   ├── __init__.py
│   │   ├── content_analyzer.py
│   │   └── text_extractor.py    # Section extraction from papers
│   ├── data_processing/
│   │   ├── __init__.py
│   │   ├── crossref_extractor.py
│   │   ├── domain_schemas.py
│   │   ├── orkg_integration.py  # ORKG API integration
│   │   ├── property_processor.py
│   │   ├── rag_processor.py
│   │   └── URLResolver.py       # DOI/URL resolution
│   ├── models/
│   │   ├── __init__.py
│   │   ├── article.py
│   │   ├── base.py
│   │   ├── context.py
│   │   ├── papers.py
│   │   ├── requests.py
│   │   ├── research.py
│   │   ├── responses.py
│   │   └── template.py
│   └── utils/
│       ├── __init__.py
│       ├── benchmarking.py
│       ├── caching.py
│       ├── helpers.py
│       ├── monitoring.py
│       ├── openai_client.py
│       ├── optimization.py
│       ├── optimization_monitor.py
│       ├── text_processing.py
│       └── visualization.py
├── tests/
│   ├── data/                    # Collected paper datasets
│   ├── benchmarking.py          # ORKG paper collection script
│   ├── Analyzer.py
│   ├── research_field_hierarchy.py
│   ├── test_gpu.py
│   └── test_workflow.py
├── .env                         # Environment variables (not in repo)
├── requirements.txt
├── README.md
└── LICENSE
```

## Related Projects

| Project | Description |
|---------|-------------|
| [smart-paper-analysis-frontend](https://github.com/Webo1980/smart-paper-analysis-frontend) | React web application for paper analysis |
| [smart-paper-analysis-extension](https://github.com/Webo1980/smart-paper-analysis-extension) | Chrome extension (ORKGEx 2.0) |
| [smart-paper-analysis-evaluation](https://github.com/Webo1980/smart-paper-analysis-evaluation) | Evaluation dashboard |

## Troubleshooting

### Common Issues

**1. ORKG API Connection Error**
```
Error collecting papers from field R112125: 404
```
- Verify `base_url` in config.yaml
- Check if research field IDs are valid
- Try switching between sandbox and production ORKG

**2. No Papers Collected**
- Increase `max_pages` in configuration
- Reduce `min_year_offset` to include older papers
- Set `require_abstract: false` temporarily

**3. Import Errors**
```bash
# Ensure you're in the project root
cd smart-paper-analysis-backend
python -m src.main
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [Open Research Knowledge Graph (ORKG)](https://orkg.org/)
- [TIB Leibniz Information Centre for Science and Technology](https://www.tib.eu/)
- [Sentence Transformers](https://www.sbert.net/)
- [FastAPI](https://fastapi.tiangolo.com/)