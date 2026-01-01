import asyncio
import logging
import aiohttp
import yaml
import os
import csv
from datetime import datetime
from bs4 import BeautifulSoup
from typing import List, Dict, Any, Optional, Tuple

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ORKGPaperCollector:
    def __init__(self, config_path: str = None):
        if config_path is None:
            possible_paths = [
                "config/config.yaml",
                "../config/config.yaml",
                "../../config/config.yaml",
                os.path.expanduser("~/.config/orkg/config.yaml"),
            ]

            for path in possible_paths:
                if os.path.exists(path):
                    config_path = path
                    break

            if config_path is None:
                raise FileNotFoundError("Could not find config.yaml")

        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file not found at: {config_path}")

        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        bench_config = self.config['benchmarking']['paper_collection']
        self.base_url = bench_config['base_url']
        self.papers_per_domain = bench_config['papers_per_domain']
        self.research_fields = [field['id'] for field in bench_config['research_fields']]
        self.min_papers_total = bench_config['min_papers_total']
        self.batch_size = bench_config['filters']['batch_size']
        self.max_pages = bench_config['filters'].get('max_pages', 1)  # Default to 1 page if not specified

        current_year = datetime.now().year
        self.min_year = current_year - bench_config['filters']['min_year_offset']
        self.require_doi = bench_config['filters']['require_doi']

        # Optional strict validation flags
        self.require_abstract = bench_config['filters'].get('require_abstract', False)  # Less strict by default
        self.validate_url = bench_config['filters'].get('validate_url', False)  # Less strict by default

    async def fetch_papers(self) -> List[Dict[str, Any]]:
        async with aiohttp.ClientSession() as session:
            all_papers = []
            for field_id in self.research_fields:
                try:
                    papers = await self._fetch_field_papers(session, field_id)
                    all_papers.extend(papers)
                    logger.info(f"Collected {len(papers)} papers from field {field_id}")
                except Exception as e:
                    logger.error(f"Error collecting papers from field {field_id}: {e}")
            return all_papers

    async def _test_api_endpoints(self, session: aiohttp.ClientSession, field_id: str):
        """Test different possible API endpoint patterns to find the correct one."""
        test_endpoints = [
            f"{self.base_url}/research-fields/{field_id}/papers",
            f"{self.base_url}/papers?research_field={field_id}",
            f"{self.base_url}/papers?research_fields={field_id}",
            f"https://sandbox.orkg.org/api/papers?research_field={field_id}",
            f"https://www.orkg.org/api/research-fields/{field_id}/papers",
        ]

        logger.info(f"\nTesting API endpoints for research field {field_id}:")
        for endpoint in test_endpoints:
            try:
                async with session.get(endpoint, params={"page": 0, "size": 1}) as response:
                    logger.info(f"  {endpoint} -> Status: {response.status}")
                    if response.status == 200:
                        data = await response.json()
                        logger.info(f"    SUCCESS! Response keys: {list(data.keys())}")
                        if 'content' in data:
                            logger.info(f"    Found {len(data.get('content', []))} papers")
                        return endpoint, True
            except Exception as e:
                logger.info(f"  {endpoint} -> Error: {e}")

        return None, False

    async def _fetch_field_papers(self, session: aiohttp.ClientSession, field_id: str) -> List[Dict[str, Any]]:
        all_papers = []
        papers_url = f"{self.base_url}/research-fields/{field_id}/papers"

        # Try to fetch multiple pages
        for page_num in range(self.max_pages):
            params = {
                "page": page_num,
                "size": self.batch_size,
                "sort": "created_at,desc"
            }

            try:
                async with session.get(papers_url, params=params) as response:
                    if response.status == 404 and page_num == 0:
                        logger.warning(f"Default endpoint returned 404. Testing alternative endpoints...")
                        # Test alternative endpoints
                        alternative_url, success = await self._test_api_endpoints(session, field_id)
                        if success:
                            logger.info(f"Found working endpoint: {alternative_url}")
                            papers_url = alternative_url
                            async with session.get(papers_url, params=params) as retry_response:
                                if retry_response.status == 200:
                                    data = await retry_response.json()
                                    page_papers = await self._process_papers_response(session, data, field_id,
                                                                                      all_papers)
                                    all_papers.extend(page_papers)
                        else:
                            logger.error(f"No working API endpoint found for field {field_id}")
                            return []

                    elif response.status == 200:
                        data = await response.json()

                        # Check if there are more papers available
                        total_elements = data.get('total_elements', 0)
                        logger.info(
                            f"Page {page_num + 1}/{self.max_pages} for field {field_id}: Found {len(data.get('content', []))} papers (Total available: {total_elements})")

                        page_papers = await self._process_papers_response(session, data, field_id, all_papers)
                        all_papers.extend(page_papers)

                        # Stop if we have enough papers for this field
                        if len(all_papers) >= self.papers_per_domain:
                            logger.info(f"Reached target of {self.papers_per_domain} papers for field {field_id}")
                            break

                        # Stop if this page has no papers (no more pages available)
                        if not data.get('content'):
                            logger.info(f"No more papers available for field {field_id}")
                            break

                        # Stop if we've fetched all available papers
                        if len(all_papers) + (page_num + 1) * self.batch_size >= total_elements:
                            logger.info(f"Fetched all available papers for field {field_id}")
                            break

                    else:
                        logger.error(
                            f"Failed to fetch papers for field {field_id} (page {page_num}): {response.status}")
                        # Log response body for debugging
                        try:
                            error_body = await response.text()
                            logger.error(f"Response body: {error_body[:200]}")
                        except:
                            pass

                        # If first page fails, stop trying
                        if page_num == 0:
                            return []
                        else:
                            # If later page fails, return what we have
                            break

            except Exception as e:
                logger.error(f"Error in _fetch_field_papers for field {field_id} (page {page_num}): {e}")
                if page_num == 0:
                    return []
                else:
                    break

        logger.info(f"Total collected {len(all_papers)} papers from field {field_id}")
        return all_papers[:self.papers_per_domain]  # Ensure we don't exceed limit

    async def _process_papers_response(self, session: aiohttp.ClientSession,
                                       data: Dict[str, Any], field_id: str,
                                       all_papers: List[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Process the API response and extract papers."""
        if all_papers is None:
            all_papers = []

        papers = []

        for paper in data.get('content', []):
            # Stop if we've reached the limit for this field
            if len(all_papers) + len(papers) >= self.papers_per_domain:
                logger.info(f"Reached papers_per_domain limit ({self.papers_per_domain}) for field {field_id}")
                break

            paper_data = await self._process_paper(session, paper, field_id)
            if paper_data:
                # Only validate URL if required (this is a strict filter)
                if self.validate_url:
                    if await self._validate_paper_url(session, paper_data):
                        papers.append(paper_data)
                        logger.debug(f"Added paper {paper_data['paper_id']} to collection (URL validated)")
                    else:
                        logger.debug(f"Skipped paper {paper_data['paper_id']} - URL validation failed")
                else:
                    papers.append(paper_data)
                    logger.debug(f"Added paper {paper_data['paper_id']} to collection (no URL validation)")

        logger.info(f"Processed {len(papers)} papers from this batch for field {field_id}")
        return papers

    async def _validate_paper_url(self, session: aiohttp.ClientSession, paper_data: Dict[str, Any]) -> bool:
        """Validate if the paper URL is accessible and has sufficient content."""
        try:
            paper_url = paper_data.get('validated_url')
            if not paper_url:
                logger.warning(f"No validated URL found for paper {paper_data['paper_id']}")
                return False

            async with session.get(paper_url, allow_redirects=True, timeout=30) as response:
                if response.status == 200:
                    content = await response.text()
                    soup = BeautifulSoup(content, 'html.parser')

                    # Extract sections
                    sections = {}
                    for header in soup.find_all(['h1', 'h2', 'h3']):
                        section_title = header.text.strip()
                        if section_title and not any(
                                ref in section_title.lower() for ref in ['references', 'bibliography']):
                            section_content = []
                            next_elem = header.find_next_sibling()
                            while next_elem and next_elem.name not in ['h1', 'h2', 'h3']:
                                if next_elem.name == 'p':
                                    section_content.append(next_elem.text.strip())
                                next_elem = next_elem.find_next_sibling()
                            if section_content:
                                sections[section_title] = '\n'.join(section_content)

                    # Validate number of sections
                    if len(sections) >= 10:
                        logger.info(
                            f"Successfully validated paper {paper_data['paper_id']} with {len(sections)} sections")
                        return True

            logger.warning(f"Insufficient sections found for paper {paper_data['paper_id']}")
            return False

        except Exception as e:
            logger.error(f"Error validating paper {paper_data['paper_id']}: {e}")
            return False

    async def _process_paper(self, session: aiohttp.ClientSession, paper: Dict[str, Any], field_id: str) -> Optional[
        Dict[str, Any]]:
        """Process individual paper data and get additional metadata."""
        try:
            paper_id = paper.get('id')
            if not paper_id:
                return None

            paper_details = await self._get_paper_details(session, paper_id)
            if not paper_details:
                return None

            paper_data = {
                'paper_id': paper_id,
                'doi': paper_details.get('doi'),
                'url': paper_details.get('url'),
                'title': paper_details.get('title', paper.get('label', 'No title')),
            }

            # Only check for abstract if required
            if self.require_abstract:
                metadata = await self._get_paper_metadata(session, paper_data)
                if not metadata:
                    logger.info(f"Skipping paper {paper_id} - no abstract found")
                    return None

            template_id, template_name = await self._get_template_info(session, paper_id)
            research_problem_id, research_problem_name = await self._get_research_problems(session, paper_id)

            return {
                'paper_id': paper_id,
                'doi': paper_details.get('doi'),
                'title': paper_details.get('title', paper.get('label', 'No title')),
                'publication_year': paper_details.get('year'),
                'research_field_id': field_id,
                'template_id': template_id or 'No Template',
                'template_name': template_name or 'No Template',
                'validated_url': paper_details.get('url'),
                'venue': paper_details.get('venue'),
                'authors': paper_details.get('authors'),
                'research_problem_id': research_problem_id or 'No Research Problem',
                'research_problem_name': research_problem_name or 'No Research Problem',
            }
        except Exception as e:
            logger.error(f"Error processing paper {paper.get('id')}: {e}")
            return None

    async def _get_paper_metadata(self, session: aiohttp.ClientSession, paper_data: Dict[str, Any]) -> Optional[Dict]:
        """Get paper metadata including abstract from DOI."""
        if not paper_data.get('doi'):
            return None

        try:
            crossref_url = f"https://api.crossref.org/works/{paper_data['doi']}"
            async with session.get(crossref_url, headers={'Accept': 'application/json'}) as response:
                if response.status == 200:
                    data = await response.json()
                    message = data.get('message', {})

                    # Check if abstract exists
                    abstract = message.get('abstract')
                    if not abstract:
                        logger.info(f"No abstract found for DOI {paper_data['doi']}")
                        return None

                    return {'has_abstract': True}

            return None

        except Exception as e:
            logger.error(f"Error getting metadata for DOI {paper_data['doi']}: {e}")
            return None

    async def _get_paper_details(self, session: aiohttp.ClientSession, paper_id: str) -> Optional[Dict[str, Any]]:
        try:
            paper_url = f"{self.base_url}/papers/{paper_id}"
            async with session.get(paper_url) as response:
                if response.status == 200:
                    paper_data = await response.json()

                    # Extract DOI
                    doi = None
                    if 'identifiers' in paper_data and isinstance(paper_data['identifiers'], dict):
                        doi_list = paper_data['identifiers'].get('doi', [])
                        if doi_list and len(doi_list) > 0:
                            doi = doi_list[0]

                    # Extract publication info
                    year = None
                    venue = None
                    url = None
                    if 'publication_info' in paper_data:
                        pub_info = paper_data['publication_info']
                        year = pub_info.get('published_year')
                        url = pub_info.get('url')
                        published_in = pub_info.get('published_in', {})
                        if isinstance(published_in, dict):
                            venue = published_in.get('label', '')

                    # Extract authors
                    authors = []
                    if 'authors' in paper_data:
                        authors = [author.get('name', '') for author in paper_data['authors']
                                   if isinstance(author, dict) and author.get('name')]

                    return {
                        'doi': doi,
                        'year': year,
                        'url': url,
                        'title': paper_data.get('title'),
                        'venue': venue,
                        'authors': authors
                    }

                logger.warning(f"Failed to get paper details for {paper_id}: {response.status}")
                return None

        except Exception as e:
            logger.error(f"Error getting paper details for {paper_id}: {e}")
            return None

    async def _get_template_info(self, session: aiohttp.ClientSession, paper_id: str) -> Tuple[
        Optional[str], Optional[str]]:
        try:
            paper_url = f"{self.base_url}/papers/{paper_id}"
            async with session.get(paper_url) as response:
                if response.status != 200:
                    return None, None

                paper_data = await response.json()
                contributions = paper_data.get('contributions', [])

                if not contributions:
                    return None, None

                contribution_id = contributions[0].get('id')
                if not contribution_id:
                    return None, None

                resource_url = f"{self.base_url}/resources/{contribution_id}"
                async with session.get(resource_url) as resource_response:
                    if resource_response.status != 200:
                        return None, None

                    resource_data = await resource_response.json()
                    resource_classes = resource_data.get('classes', [])

                    if not resource_classes:
                        return None, None

                    template_url = f"{self.base_url}/templates"
                    for class_id in resource_classes:
                        params = {"target_class": class_id}
                        async with session.get(template_url, params=params) as template_response:
                            if template_response.status != 200:
                                continue

                            template_data = await template_response.json()
                            templates = template_data.get('content', [])

                            if templates:
                                template = templates[0]
                                return template.get('id'), template.get('label', 'Unnamed Template')

                return None, 'No Template'

        except Exception as e:
            logger.error(f"Error getting template ID for paper {paper_id}: {e}")
            return None, None

    def _meets_criteria(self, paper_data: Dict[str, Any]) -> bool:
        if self.require_doi and not paper_data.get('doi'):
            return False

        year = paper_data.get('publication_year')
        if not year or year < self.min_year:
            return False

        return True

    @staticmethod
    def get_field_name(field_id: str, config: Dict[str, Any]) -> str:
        fields = config['benchmarking']['paper_collection']['research_fields']
        for field in fields:
            if field['id'] == field_id:
                return field['name']
        return "Unknown Field"

    async def _get_research_problems(self, session: aiohttp.ClientSession, paper_id: str) -> Tuple[
        Optional[str], Optional[str]]:
        """Get the first research problem from paper contributions."""
        try:
            # Get paper details to find contributions
            paper_url = f"{self.base_url}/papers/{paper_id}"
            async with session.get(paper_url) as response:
                if response.status != 200:
                    return None, None

                paper_data = await response.json()
                contributions = paper_data.get('contributions', [])

                # Iterate over contributions to find research problem statements
                for contribution in contributions:
                    contribution_id = contribution.get('id')
                    if not contribution_id:
                        continue

                    statements_url = f"{self.base_url}/statements/{contribution_id}/bundle"
                    async with session.get(statements_url) as stmt_response:
                        if stmt_response.status != 200:
                            continue

                        statements = await stmt_response.json()

                        # Find first research problem statement (predicate.id = P32)
                        for stmt in statements.get('statements', []):
                            predicate = stmt.get('predicate', {})
                            if predicate.get('id') == 'P32':
                                obj = stmt.get('object', {})
                                return obj.get('id'), obj.get('label')

        except Exception as e:
            logger.error(f"Error fetching research problems for paper {paper_id}: {e}")

        return None, None

    def save_to_csv(self, papers: List[Dict[str, Any]], output_path: str = None) -> str:
        try:
            if not papers:
                logger.warning("No papers to save - empty papers list")
                raise ValueError("Cannot save empty papers list to CSV. No papers were collected from ORKG API.")

            if output_path is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"orkg_papers_{timestamp}.csv"
                output_path = os.path.join("data", filename)

            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            # Calculate max authors (with safety check)
            max_authors = max((len(paper.get('authors', [])) for paper in papers), default=0)
            logger.info(f"Maximum number of authors found: {max_authors}")

            # Base headers (original fields)
            base_headers = [
                'paper_id', 'doi', 'title', 'publication_year', 'venue',
                'research_field_id', 'research_field_name',
                'template_id', 'template_name', 'validated_url',
                'research_problem_id', 'research_problem_name'
            ]

            # Add dynamic author columns
            author_headers = [f'author{i + 1}' for i in range(max_authors)]
            headers = base_headers + author_headers

            with open(output_path, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=headers)
                writer.writeheader()

                for paper in papers:
                    # Create row with base fields
                    paper_row = paper.copy()
                    paper_row['research_field_name'] = self.get_field_name(
                        paper['research_field_id'],
                        self.config
                    )

                    # Add author fields
                    authors = paper.get('authors', [])
                    for i in range(max_authors):
                        paper_row[f'author{i + 1}'] = authors[i] if i < len(authors) else ''

                    # Remove the original authors list to avoid conflicts
                    if 'authors' in paper_row:
                        del paper_row['authors']

                    writer.writerow(paper_row)

            logger.info(f"Successfully saved {len(papers)} papers to {output_path}")
            logger.info(f"CSV headers: {', '.join(headers)}")
            return output_path

        except ValueError as ve:
            logger.error(f"ValueError: {ve}")
            raise
        except Exception as e:
            logger.error(f"Error saving papers to CSV: {e}")
            raise


async def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_paths = [
        os.path.join(script_dir, "config/config.yaml"),
        os.path.join(script_dir, "../config/config.yaml"),
        os.path.join(script_dir, "../../config/config.yaml"),
    ]

    config_path = next((path for path in config_paths if os.path.exists(path)), None)
    if config_path is None:
        raise FileNotFoundError("Could not find config.yaml")

    collector = ORKGPaperCollector(config_path)

    logger.info("=" * 80)
    logger.info("Starting ORKG Paper Collection")
    logger.info("=" * 80)

    papers = await collector.fetch_papers()

    if not papers:
        logger.error("\n" + "=" * 80)
        logger.error("ERROR: No papers were collected!")
        logger.error("=" * 80)
        logger.error("\nPossible reasons:")
        logger.error("1. The ORKG API endpoint structure has changed")
        logger.error("2. The research field IDs in config.yaml are incorrect")
        logger.error("3. The base_url in config.yaml is incorrect")
        logger.error("4. Network connectivity issues")
        logger.error("\nPlease check:")
        logger.error("- Visit https://sandbox.orkg.org/api in your browser")
        logger.error("- Verify research field IDs exist on ORKG")
        logger.error("- Check the API documentation at https://orkg.org/help-center/article/20/ORKG_API")
        return

    try:
        csv_path = collector.save_to_csv(papers)
        print(f"\nPapers saved to: {csv_path}")
    except ValueError as ve:
        logger.error(f"\nFailed to save papers: {ve}")
        return

    print("\nCollected Papers:")
    print("=" * 80)
    for i, paper in enumerate(papers, 1):
        field_name = ORKGPaperCollector.get_field_name(paper['research_field_id'], collector.config)
        print(f"\nPaper {i}:")
        print(f"Paper ID: {paper['paper_id']}")
        print(f"DOI: {paper.get('doi', 'N/A')}")
        print(f"Title: {paper['title']}")
        print(f"Year: {paper.get('publication_year', 'N/A')}")
        print(f"Research Field: {field_name} ({paper['research_field_id']})")
        print(f"Template ID: {paper.get('template_id', 'N/A')}")
        print(f"Research Problem ID: {paper.get('research_problem_id', 'N/A')}")
        print(f"Research Problem name: {paper.get('research_problem_name', 'N/A')}")
        print("-" * 40)

    print(f"\nTotal papers collected: {len(papers)}")
    print(f"Collection completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    field_counts = {}
    for paper in papers:
        field = paper['research_field_id']
        field_counts[field] = field_counts.get(field, 0) + 1

    print("\nPapers per research field:")
    for field_id, count in field_counts.items():
        field_name = ORKGPaperCollector.get_field_name(field_id, collector.config)
        print(f"{field_name} ({field_id}): {count} papers")


if __name__ == "__main__":
    asyncio.run(main())