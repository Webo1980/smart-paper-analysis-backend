# src/data_processing/orkg_integration.py
import logging
import asyncio
import traceback
from typing import List, Dict, Any, Tuple, Optional
import torch
from orkg import ORKG
from sentence_transformers import SentenceTransformer
import aiohttp
from aiohttp import ClientTimeout, TCPConnector

from src.config_loader import config
from src.models.research import Problem, ResearchProblemResponse, ResearchProblemMetadata


class ORKGIntegration:
    def __init__(self):
        self.config = config
        self.text_sections = {}  # Store text sections at instance level
        self.logger = logging.getLogger(self.__class__.__name__)
        self.similarity_threshold = float(config.similarity_threshold)
        self.sentence_encoder = SentenceTransformer('all-MiniLM-L12-v2')
        self.logger = logging.getLogger(__name__)
        self.chunk_size = 10  # Reduced from 20
        self.orkg = ORKG(
            host=config.orkg_server_url,
            creds=(config.orkg_user, config.orkg_password),
            logging_level='INFO'
        )

        # Shared HTTP session for connection pooling
        self._session: Optional[aiohttp.ClientSession] = None
        self._connector: Optional[TCPConnector] = None

        # Rate limiting configuration
        self.max_concurrent_requests = 5
        self.request_delay = 0.1  # 100ms delay between requests
        self.semaphore = asyncio.Semaphore(self.max_concurrent_requests)

        # Retry configuration
        self.max_retries = 3
        self.retry_delay = 1.0  # Start with 1 second
        self.retry_backoff = 2.0  # Exponential backoff multiplier

    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create a shared HTTP session with proper configuration."""
        if self._session is None or self._session.closed:
            # Configure connector with connection pooling
            self._connector = TCPConnector(
                limit=10,  # Total connection limit
                limit_per_host=5,  # Limit per host
                ttl_dns_cache=300,  # DNS cache TTL
                force_close=False,  # Reuse connections
                enable_cleanup_closed=True
            )

            # Configure timeout
            timeout = ClientTimeout(
                total=60,  # Total timeout
                connect=10,  # Connection timeout
                sock_read=30  # Socket read timeout
            )

            self._session = aiohttp.ClientSession(
                connector=self._connector,
                timeout=timeout
            )

        return self._session

    async def close(self):
        """Close the HTTP session and connector."""
        if self._session and not self._session.closed:
            await self._session.close()
        if self._connector:
            await self._connector.close()

    async def _make_request_with_retry(
            self,
            url: str,
            method: str = 'GET',
            auth: Optional[aiohttp.BasicAuth] = None,
            **kwargs
    ) -> Optional[Dict[str, Any]]:
        """Make HTTP request with retry logic and exponential backoff."""
        session = await self._get_session()

        for attempt in range(self.max_retries):
            try:
                async with self.semaphore:  # Rate limiting
                    if attempt > 0:
                        # Add delay before retry
                        delay = self.retry_delay * (self.retry_backoff ** (attempt - 1))
                        self.logger.info(f"Retry attempt {attempt + 1} after {delay}s delay")
                        await asyncio.sleep(delay)

                    async with session.request(method, url, auth=auth, **kwargs) as response:
                        if response.status == 200:
                            return await response.json()
                        elif response.status == 429:  # Too Many Requests
                            self.logger.warning(f"Rate limited on {url}, retrying...")
                            continue
                        elif response.status >= 500:  # Server errors
                            self.logger.warning(f"Server error {response.status} on {url}, retrying...")
                            continue
                        else:
                            self.logger.error(f"Request failed with status {response.status}: {url}")
                            return None

            except (aiohttp.ClientConnectionError, asyncio.TimeoutError) as e:
                self.logger.warning(f"Connection error on attempt {attempt + 1}: {e}")
                if attempt == self.max_retries - 1:
                    self.logger.error(f"Max retries reached for {url}")
                    return None
                continue
            except Exception as e:
                self.logger.error(f"Unexpected error making request to {url}: {e}")
                return None

        return None

    async def discover_research_problems(self, field_id: str, llm_problem: str) -> ResearchProblemResponse:
        """Main method to discover similar research problems based on provided LLM problem"""
        try:
            # Get problems from ORKG for the given field
            orkg_problems = await self.get_problems_in_field(field_id)

            if not orkg_problems:
                return ResearchProblemResponse(
                    orkg_problems=[],
                    metadata=ResearchProblemMetadata(field_id=field_id)
                )

            # Find similar problems
            similar_problems, _, _, _ = await self.find_similar_problems(llm_problem, orkg_problems)

            # Convert to Problem models
            problem_models = []
            for prob_id, prob_text, similarity in similar_problems:
                problem = Problem(
                    id=prob_id,
                    description=prob_text,
                    field=field_id,
                    confidence_score=similarity,
                    metadata={"similarity_score": similarity}
                )
                problem_models.append(problem)

            # Create metadata
            metadata = ResearchProblemMetadata(
                total_scanned=len(orkg_problems),
                total_identified=len(similar_problems),
                total_similar=len(similar_problems),
                similarities_found=len(similar_problems),
                threshold_used=self.similarity_threshold,
                max_similarity=max([p.confidence_score for p in problem_models], default=0.0),
                field_id=field_id
            )

            return ResearchProblemResponse(
                orkg_problems=problem_models,
                metadata=metadata
            )

        except Exception as e:
            logging.error(f"Error in discover_research_problems: {e}")
            logging.error(traceback.format_exc())
            raise

    async def get_problems_in_field(self, field_id: str) -> List[Dict[str, Any]]:
        """Fetch problems from a specific research field"""
        url = f"{self.orkg.host}/api/research-fields/{field_id}/problems/?page=0&size=1000"
        data = await self._make_request_with_retry(url)

        if not data:
            logging.error(f"Failed to fetch problems for field {field_id}")
            return []

        problems = data.get('content', [])
        logging.info(f"Retrieved {len(problems)} problems for field {field_id}")
        return await self.process_problems_in_chunks(problems)

    async def process_problems_in_chunks(self, problems: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Process problems in chunks with rate limiting to avoid overwhelming the server"""
        chunks = [problems[i:i + self.chunk_size] for i in range(0, len(problems), self.chunk_size)]
        all_results = []

        # Process chunks SEQUENTIALLY with delays to avoid overwhelming server
        for i, chunk in enumerate(chunks):
            self.logger.info(f"Processing chunk {i + 1}/{len(chunks)}")
            results = await self.process_problem_chunk(chunk)
            all_results.extend([r for r in results if r is not None])

            # Add delay between chunks
            if i < len(chunks) - 1:
                await asyncio.sleep(0.5)

        # Log statistics about the fetched data
        self._log_processing_statistics(all_results)

        return all_results

    def _log_processing_statistics(self, results: List[Dict[str, Any]]):
        """Log statistics about processed problems"""
        total = len(results)
        with_description = sum(1 for r in results if r.get('description'))
        with_same_as = sum(1 for r in results if r.get('same_as'))
        with_both = sum(1 for r in results if r.get('description') and r.get('same_as'))

        self.logger.info(f"=" * 60)
        self.logger.info(f"PROBLEM PROCESSING STATISTICS")
        self.logger.info(f"=" * 60)
        self.logger.info(f"Total problems processed: {total}")
        # self.logger.info(f"Problems with description: {with_description} ({with_description / total * 100:.1f}%)")
        # self.logger.info(f"Problems with SAME_AS: {with_same_as} ({with_same_as / total * 100:.1f}%)")
        # self.logger.info(f"Problems with both: {with_both} ({with_both / total * 100:.1f}%)")
        # self.logger.info(f"Problems with neither: {total - with_description - with_same_as + with_both}")

        # Log a few sample problems for debugging
        if total > 0:
            self.logger.info(f"\nSample of first 3 problems:")
            for i, problem in enumerate(results[:3]):
                self.logger.info(f"  Problem {i + 1}: {problem.get('id')}")
                self.logger.info(f"    Label: {problem.get('label', 'N/A')[:80]}")
                self.logger.info(f"    Description: {problem.get('description', 'N/A')[:80]}")
                self.logger.info(f"    SAME_AS: {problem.get('same_as', 'N/A')[:80]}")
        self.logger.info(f"=" * 60)

    async def process_problem_chunk(self, problems: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Process a chunk of problems with controlled concurrency"""
        tasks = [self.process_single_problem(problem) for problem in problems]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Filter out exceptions and None results
        valid_results = []
        for result in results:
            if isinstance(result, Exception):
                self.logger.error(f"Error in problem processing: {result}")
            elif result is not None:
                valid_results.append(result)

        return valid_results

    async def process_single_problem(self, problem_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process a single research problem"""
        try:
            problem = problem_data.get('problem', {})
            if not problem:
                logging.warning(f"Problem data missing 'problem' key: {problem_data}")
                return None

            problem_id = problem.get('id')
            if not problem_id:
                logging.warning(f"Problem missing 'id': {problem}")
                return None

            logging.info(f"Processing problem {problem_id}")

            label = problem.get('label')
            if not label:
                logging.warning(f"Problem {problem_id} missing 'label'")
                return None

            # Fetch description and same_as data with delays
            description = await self.fetch_problem_description(problem_id)
            await asyncio.sleep(self.request_delay)  # Small delay between requests
            same_as_data = await self.fetch_same_as_data(problem_id)

            # Log first 3 problems with their API call results for debugging
            if hasattr(self, '_logged_sample_count'):
                self._logged_sample_count += 1
            else:
                self._logged_sample_count = 1

            if self._logged_sample_count <= 3:
                self.logger.info(f"📊 SAMPLE PROBLEM #{self._logged_sample_count}:")
                self.logger.info(f"  ID: {problem_id}")
                self.logger.info(f"  Label: {label[:100]}")
                self.logger.info(
                    f"  Description URL: {self.orkg.host}/api/statements/?subject_id={problem_id}&predicate_id=description")
                self.logger.info(
                    f"  Description Result: {'✓ Found' if description else '✗ Empty'} ({len(description)} chars)")
                self.logger.info(
                    f"  SAME_AS URL: {self.orkg.host}/api/statements/?subject_id={problem_id}&predicate_id=SAME_AS")
                self.logger.info(
                    f"  SAME_AS Result: {'✓ Found' if same_as_data else '✗ Empty'} ({len(same_as_data)} chars)")

            return {
                'id': problem_id,
                'label': label,
                'description': description,
                'same_as': same_as_data,
                'papers_count': problem_data.get('papers', 0)
            }
        except Exception as e:
            logging.error(f"Error processing problem: {e}")
            logging.debug(f"Problem data: {problem_data}")
            return None

    async def fetch_problem_description(self, problem_id: str) -> str:
        """Fetch the description of a problem"""
        url = f"{self.orkg.host}/api/statements/?subject_id={problem_id}&predicate_id=description"
        self.logger.debug(f"Fetching description for problem {problem_id}")
        data = await self._make_request_with_retry(url)

        if data is None:
            self.logger.warning(f"No data returned from API for problem {problem_id} description")
            return ""

        if not isinstance(data, dict):
            self.logger.warning(f"Unexpected response type for problem {problem_id}: {type(data)}")
            return ""

        content = data.get('content', [])
        page_info = data.get('page', {})
        total_elements = page_info.get('total_elements', 0)

        self.logger.debug(f"Problem {problem_id} description: {total_elements} elements in content")

        if len(content) > 0:
            description = content[0].get('object', {}).get('label', '')
            if description:
                self.logger.debug(f"Problem {problem_id} has description: {description[:100]}...")
            return description
        else:
            self.logger.debug(f"Problem {problem_id} has no description (empty content)")
        return ""

    async def fetch_same_as_data(self, problem_id: str) -> str:
        """Fetch 'same as' data for a problem"""
        url = f"{self.orkg.host}/api/statements/?subject_id={problem_id}&predicate_id=SAME_AS"
        self.logger.debug(f"Fetching SAME_AS for problem {problem_id}")
        data = await self._make_request_with_retry(url)

        if data is None:
            self.logger.warning(f"No data returned from API for problem {problem_id} SAME_AS")
            return ""

        if not isinstance(data, dict):
            self.logger.warning(f"Unexpected response type for problem {problem_id} SAME_AS: {type(data)}")
            return ""

        content = data.get('content', [])
        page_info = data.get('page', {})
        total_elements = page_info.get('total_elements', 0)

        self.logger.debug(f"Problem {problem_id} SAME_AS: {total_elements} elements in content")

        if len(content) > 0:
            same_as = content[0].get('object', {}).get('label', '')
            if same_as:
                self.logger.debug(f"Problem {problem_id} has SAME_AS: {same_as[:100]}...")
            return same_as
        else:
            self.logger.debug(f"Problem {problem_id} has no SAME_AS (empty content)")
        return ""

    async def find_similar_problems(self, llm_problem: str,
                                    orkg_problems: List[Dict[str, Any]]) -> Tuple[
        List[Tuple[str, str, float]], torch.Tensor, List[str], List[str]]:
        """Find similar problems using semantic similarity"""
        logging.warning(llm_problem)
        logging.warning(orkg_problems)
        if not llm_problem or not orkg_problems:
            logging.warning("No LLM problem or ORKG problems available for comparison")
            return [], torch.Tensor([]), [], []

        try:
            logging.info(f"=" * 60)
            logging.info(f"SIMILARITY CALCULATION STARTING")
            logging.info(f"=" * 60)
            logging.info(f"Current similarity threshold: {self.similarity_threshold}")
            logging.info(f"LLM problem: {llm_problem[:200]}...")

            # Process ORKG problems
            orkg_problem_texts = []
            orkg_problem_ids = []

            # Track statistics
            problems_with_only_label = 0
            problems_with_description = 0
            problems_with_same_as = 0

            for p in orkg_problems:
                label = p.get('label', '').strip()
                description = p.get('description', '').strip()
                same_as = p.get('same_as', '').strip()

                problem_parts = [part for part in [label, description, same_as] if part]
                problem_text = ' '.join(problem_parts)

                # Track what we have
                if description:
                    problems_with_description += 1
                if same_as:
                    problems_with_same_as += 1
                if not description and not same_as:
                    problems_with_only_label += 1

                if problem_text:
                    orkg_problem_texts.append(problem_text)
                    orkg_problem_ids.append(p['id'])

            logging.info(f"Total ORKG problems received: {len(orkg_problems)}")
            logging.info(
                f"Problems with ONLY label: {problems_with_only_label} ({problems_with_only_label / len(orkg_problems) * 100:.1f}%)")
            logging.info(
                f"Problems with description: {problems_with_description} ({problems_with_description / len(orkg_problems) * 100:.1f}%)")
            logging.info(
                f"Problems with SAME_AS: {problems_with_same_as} ({problems_with_same_as / len(orkg_problems) * 100:.1f}%)")
            logging.info(f"Number of ORKG problems to compare: {len(orkg_problem_texts)}")

            # Log first 3 problem texts for debugging
            logging.info(f"\nSample of first 3 ORKG problem texts being compared:")
            for i, (text, pid) in enumerate(zip(orkg_problem_texts[:3], orkg_problem_ids[:3])):
                logging.info(f"  {i + 1}. [{pid}] {text[:150]}...")

            # Compute embeddings for all problems
            all_problems = [llm_problem] + orkg_problem_texts
            problem_embeddings = self.sentence_encoder.encode(all_problems, convert_to_tensor=True)

            # Calculate similarities
            similarities = torch.nn.functional.cosine_similarity(
                problem_embeddings[0].unsqueeze(0).unsqueeze(0),  # Single LLM problem
                problem_embeddings[1:].unsqueeze(0),  # All ORKG problems
                dim=2
            )

            similar_problems = []
            highest_similarity = 0.0

            # Compare LLM problem with each ORKG problem
            for j, sim in enumerate(similarities[0]):
                sim_value = sim.item()
                highest_similarity = max(highest_similarity, sim_value)

                if sim_value > 0.4:
                    logging.debug(f"Similarity {sim_value:.4f} between:")
                    logging.debug(f"  LLM Problem: {llm_problem}...")
                    logging.debug(f"  ORKG Problem: {orkg_problem_texts[j][:100]}...")

                if sim_value >= self.similarity_threshold:
                    similar_problems.append((
                        orkg_problem_ids[j],
                        orkg_problem_texts[j],
                        sim_value
                    ))

            similar_problems.sort(key=lambda x: x[2], reverse=True)
            similar_problems = similar_problems[:15]

            # Collect all similarities for analysis
            all_similarities = []
            for j, sim in enumerate(similarities[0]):
                all_similarities.append((
                    orkg_problem_ids[j],
                    orkg_problem_texts[j][:100],
                    sim.item()
                ))
            all_similarities.sort(key=lambda x: x[2], reverse=True)

            # Log results
            total_problems = len(orkg_problems)
            logging.info(f"=" * 60)
            logging.info(f"SIMILARITY RESULTS")
            logging.info(f"=" * 60)

            # Show top 10 similarities regardless of threshold
            logging.info(f"Top 10 similarity scores:")
            for i, (pid, text, score) in enumerate(all_similarities[:10], 1):
                status = "✓ MATCH" if score >= self.similarity_threshold else "✗ Below threshold"
                logging.info(f"  {i}. [{pid}] Score: {score:.4f} {status}")
                logging.info(f"     Text: {text}")

            if similar_problems:
                top_problem = similar_problems[0]
                logging.info(f"\n✓ Found {len(similar_problems)} similar problems out of {total_problems} total.")
                logging.info(f"✓ Top similarity: {top_problem[2]:.4f} for problem ID: {top_problem[0]}")
            else:
                logging.info(
                    f"\n✗ Found {total_problems} problems, but NONE above threshold ({self.similarity_threshold})")
                logging.info(f"✗ Highest similarity score seen: {highest_similarity:.4f}")
                logging.info(f"✗ This means comparing label-only text may not be sufficient")
                logging.info(f"✗ Consider: descriptions and SAME_AS fields are missing!")

            logging.info(f"=" * 60)

            return similar_problems, similarities, all_problems, orkg_problem_ids

        except Exception as e:
            logging.error(f"Error in find_similar_problems: {e}")
            logging.exception("Exception details:")
            return [], torch.Tensor([]), [], []

    async def get_papers_for_problem(self, problem_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Get papers for a given research problem by fetching statements and filtering for Paper objects."""
        try:
            # Fetch statements for the problem
            url = f"{self.orkg.host}/api/statements?object={problem_id}"
            data = await self._make_request_with_retry(url)

            if not data:
                logging.error(f"Error fetching statements for problem {problem_id}")
                return []

            statements = data.get('content', [])

            # Extract unique paper IDs from subjects that have Paper class
            paper_ids = []
            seen_ids = set()

            for statement in statements:
                subject = statement.get('subject', {})
                subject_id = subject.get('id')
                subject_classes = subject.get('classes', [])

                # Check if this subject is a Paper and we haven't seen it yet
                if subject_id and 'Paper' in subject_classes and subject_id not in seen_ids:
                    paper_ids.append({
                        'id': subject_id,
                        'label': subject.get('label', ''),
                        'created_at': subject.get('created_at', '')
                    })
                    seen_ids.add(subject_id)

            # Also check objects that might be Papers
            for statement in statements:
                obj = statement.get('object', {})
                if isinstance(obj, dict) and obj.get('_class') == 'resource':
                    obj_id = obj.get('id')
                    obj_classes = obj.get('classes', [])

                    if obj_id and 'Paper' in obj_classes and obj_id not in seen_ids:
                        paper_ids.append({
                            'id': obj_id,
                            'label': obj.get('label', ''),
                            'created_at': obj.get('created_at', '')
                        })
                        seen_ids.add(obj_id)

            # Sort by created_at and limit
            sorted_papers = sorted(paper_ids, key=lambda x: x.get('created_at', ''), reverse=True)[:limit]

            # Process papers SEQUENTIALLY to avoid overwhelming the server
            formatted_papers = []
            for paper in sorted_papers:
                if paper_id := paper.get('id'):
                    result = await self.process_paper(paper_id, paper.get('label'))
                    if result:
                        formatted_papers.append(result)
                    # Small delay between paper processing
                    await asyncio.sleep(0.1)

            return formatted_papers

        except Exception as e:
            logging.error(f"Error in get_papers_for_problem: {e}")
            return []

    async def process_paper(self, paper_id: str, title: str) -> Optional[Dict[str, Any]]:
        """Process a single paper with error handling."""
        try:
            template = await self.get_template_from_paper(paper_id)
            return {
                'id': paper_id,
                'title': title,
                'template': template
            } if template else None
        except Exception:
            return None

    async def get_template_from_paper(self, paper_id: str) -> Optional[Dict[str, Any]]:
        """Get template from a paper with optimized connection handling."""
        try:
            paper_url = f"{self.orkg.host}/api/papers/{paper_id}"
            auth = aiohttp.BasicAuth(self.config.orkg_user, self.config.orkg_password)

            paper_data = await self._make_request_with_retry(paper_url, auth=auth)
            if not paper_data:
                return None

            if not (contributions := paper_data.get('contributions', [])):
                return None

            # Process contributions sequentially to avoid overwhelming the server
            for contribution in contributions:
                if template := await self._process_contribution(contribution['id']):
                    return template
                # Small delay between contributions
                await asyncio.sleep(0.05)

            return None

        except Exception as e:
            logging.error(f"Error fetching template for paper {paper_id}: {e}")
            return None

    async def _process_contribution(self, contribution_id: str) -> Optional[Dict[str, Any]]:
        try:
            resource_url = f"{self.orkg.host}/api/resources/{contribution_id}"
            auth = aiohttp.BasicAuth(self.config.orkg_user, self.config.orkg_password)

            resource_data = await self._make_request_with_retry(resource_url, auth=auth)
            if not resource_data:
                return None

            resource_classes = resource_data.get('classes', [])

            for class_id in resource_classes:
                if template := await self._get_class_template(class_id):
                    return template
                # Small delay between class lookups
                await asyncio.sleep(0.05)

            return None

        except Exception as e:
            logging.error(f"Error in _process_contribution for {contribution_id}: {e}")
            return None

    async def _get_class_template(self, class_id: str) -> Optional[Dict[str, Any]]:
        try:
            template_url = f"{self.orkg.host}/api/templates?target_class={class_id}&size=1"
            auth = aiohttp.BasicAuth(self.config.orkg_user, self.config.orkg_password)

            data = await self._make_request_with_retry(template_url, auth=auth)
            if not data:
                return None

            templates = data.get('content', [])

            if not templates:
                return None

            template = templates[0]
            properties = await self._fetch_template_properties(template['id'])

            return {
                'id': template['id'],
                'name': template.get('label', 'Unnamed Template'),
                'description': template.get('description', ''),
                'properties': properties
            }

        except Exception as e:
            logging.error(f"Error in _get_class_template for {class_id}: {e}")
            return None

    async def _fetch_template_properties(self, template_id: str) -> List[Dict[str, Any]]:
        try:
            url = f"{self.orkg.host}/api/templates/{template_id}"
            auth = aiohttp.BasicAuth(self.config.orkg_user, self.config.orkg_password)

            data = await self._make_request_with_retry(url, auth=auth)
            if not data:
                return []

            return [
                {
                    'id': prop['path'].get('id'),
                    'label': prop['path'].get('label'),
                    'description': prop.get('description', ''),
                    'type': prop.get('type', ''),
                    'required': prop.get('required', False)
                }
                for prop in data.get('properties', [])
                if prop.get('path', {}).get('id') and prop.get('path', {}).get('label')
            ]

        except Exception as e:
            logging.error(f"Error in _fetch_template_properties for {template_id}: {e}")
            return []

    def __del__(self):
        """Cleanup when object is destroyed."""
        if self._session and not self._session.closed:
            try:
                asyncio.create_task(self.close())
            except Exception:
                pass