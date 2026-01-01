import time
import asyncio
import hashlib
import json
import logging
import re
from datetime import datetime
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import spacy
from cachetools import TTLCache, LRUCache
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from src.config_loader import config
from src.models.research import ResearchProblemResponse
from src.utils.monitoring import PropertyProcessingMetrics
from src.data_processing.llm_processor import LLMProcessor
from src.utils.optimization import OptimizationManager

logger = logging.getLogger(__name__)

class RAGProcessor:
    """
    Retrieval Augmented Generation (RAG) processor for document analysis.
    """

    def __init__(self):
        self.config = config
        self.llm_processor = LLMProcessor()
        self.optimization_manager = OptimizationManager(config)

        # Initialize NLP tools
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.vectorizer = TfidfVectorizer(stop_words='english')

        # Get settings from config dictionary
        processing_config = config.get('statement_processor', {}).get('property_processing', {})

        # Set processing parameters
        self.chunk_size = processing_config.get('chunk_size', 1000)
        self.parallel_threshold = processing_config.get('max_workers', 4)
        self.max_workers = processing_config.get('max_workers', 4)
        self.cache_ttl = processing_config.get('cache_ttl', 3600)
        self.backpressure_limit = processing_config.get('backpressure_limit', 10)

        # Get update settings
        update_config = processing_config.get('update', {})
        self.batch_size = update_config.get('batch_size', 50)
        self.concurrent_updates = update_config.get('concurrent_updates', 5)

        # Get validation settings
        validation_config = processing_config.get('validation', {})
        self.min_confidence = validation_config.get('min_confidence', 0.7)
        self.require_rag_validation = validation_config.get('require_rag_validation', True)



    async def _process_template_property(
            self,
            property_name: str,
            property_description: str,
            paper_content: str,
            semaphore: asyncio.Semaphore,
            metrics: Optional[PropertyProcessingMetrics] = None
    ) -> Tuple[str, str]:
        """Process a single template property"""
        async with semaphore:
            property_start = time.time()
            try:
                # Split content into chunks for processing
                chunks = self._split_text(paper_content)
                chunk_results = await self._process_chunks(
                    chunks,
                    property_name,
                    property_description,
                    metrics
                )

                # Combine chunk results
                combined_result = self._combine_chunk_results(chunk_results)

                if metrics:
                    duration = time.time() - property_start
                    metrics.log_property_processed(
                        property_id=property_name,
                        section_name='text_processing',
                        confidence=0.8,  # Default confidence
                        value=combined_result,
                        extraction_method='chunk_processing',
                        duration=duration
                    )

                return property_name, combined_result

            except Exception as e:
                logger.error(f"Error processing property {property_name}: {e}")
                if metrics:
                    metrics.log_error('property_processing', e)
                return property_name, ""

    async def _process_chunks(
            self,
            chunks: List[str],
            property_name: str,
            property_description: str,
            metrics: Optional[PropertyProcessingMetrics] = None
    ) -> List[str]:
        """Process text chunks for property extraction"""
        try:
            # Vectorize chunks
            chunk_vectors = self._vectorize_chunks(chunks)

            # Process chunks in parallel
            tasks = []
            for i, chunk in enumerate(chunks):
                task = asyncio.create_task(
                    self._process_chunk(
                        chunk,
                        chunk_vectors[i],
                        chunks,
                        chunk_vectors,
                        property_name,
                        property_description
                    )
                )
                tasks.append(task)

            results = await asyncio.gather(*tasks)
            return [r for r in results if r]

        except Exception as e:
            logger.error(f"Error processing chunks: {e}")
            if metrics:
                metrics.log_error('chunk_processing', e)
            return []

    async def _process_chunk(
            self,
            chunk: str,
            chunk_vector: np.ndarray,
            all_chunks: List[str],
            all_chunk_vectors: np.ndarray,
            property_name: str,
            property_description: str
    ) -> Optional[str]:
        """Process a single chunk"""
        try:
            # Get relevant chunks
            relevant_chunks = self._get_relevant_chunks(
                all_chunks,
                all_chunk_vectors,
                chunk_vector
            )

            # Extract information using LLM
            prompt = f"""
            Property: {property_name}
            Description: {property_description}

            Context:
            {chunk}

            Related Context:
            {' '.join(relevant_chunks)}

            Extract the relevant information for this property.
            """

            response = await self.llm_processor.process(
                prompt,
                max_new_tokens=200
            )

            return response.strip()

        except Exception as e:
            logger.error(f"Error processing chunk: {e}")
            return None

    def _split_text(self, text: str) -> List[str]:
        """Split text into manageable chunks"""
        sentences = text.split('.')
        chunks = []
        current_chunk = []
        current_length = 0

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            sentence_length = len(sentence)

            if current_length + sentence_length > self.chunk_size:
                if current_chunk:
                    chunks.append(' '.join(current_chunk))
                current_chunk = [sentence]
                current_length = sentence_length
            else:
                current_chunk.append(sentence)
                current_length += sentence_length

        if current_chunk:
            chunks.append(' '.join(current_chunk))

        return chunks

    def _vectorize_chunks(self, chunks: List[str]) -> np.ndarray:
        """Vectorize text chunks"""
        if not chunks:
            raise ValueError("Empty chunk list")

        try:
            return self.vectorizer.fit_transform(chunks)
        except Exception as e:
            logger.error(f"Error vectorizing chunks: {e}")
            raise

    def _get_relevant_chunks(
            self,
            chunks: List[str],
            chunk_vectors: np.ndarray,
            query_vector: np.ndarray,
            k: int = 3
    ) -> List[str]:
        """Get most relevant chunks based on similarity"""
        similarities = cosine_similarity(query_vector, chunk_vectors)
        top_indices = similarities.argsort()[0][-k:][::-1]
        return [chunks[i] for i in top_indices]

    def _combine_chunk_results(self, results: List[str]) -> str:
        """Combine results from multiple chunks"""
        # Remove duplicates and empty results
        unique_results = set(r for r in results if r.strip())

        if not unique_results:
            return ""

        return " ".join(unique_results)


class ChunkProcessor:
    """Advanced chunk processing strategies"""

    def __init__(self, config: Dict):
        self.config = config
        try:
            # Load spaCy model
            self.nlp = spacy.load('en_core_web_sm')
        except OSError:
            # Download if not available
            spacy.cli.download('en_core_web_sm')
            self.nlp = spacy.load('en_core_web_sm')

        # Get chunk processing settings from config
        processing_config = config.get('statement_processor', {}).get('property_processing', {})

        # Set chunk parameters with defaults
        self.max_chunk_size = processing_config.get('chunk_size', 1000)
        self.min_chunk_size = processing_config.get('min_chunk_size', 100)
        self.overlap_size = processing_config.get('chunk_overlap', 50)

        # Additional settings
        self.semantic_threshold = (
            config.get('statement_processor', {})
            .get('similarity', {})
            .get('statement_comparison', 0.85)
        )

    def get_config_value(self, path: str, default: Any = None) -> Any:
        """Safely get nested config value"""
        current = self.config
        for key in path.split('.'):
            if isinstance(current, dict):
                current = current.get(key, {})
            else:
                return default
        return current if current != {} else default

    def chunk_by_sentence(self, text: str) -> List[str]:
        """Chunk text by sentences with semantic boundaries"""
        doc = self.nlp(text)
        chunks = []
        current_chunk = []
        current_size = 0

        for sent in doc.sents:
            sent_text = sent.text.strip()
            sent_size = len(sent_text)

            if current_size + sent_size > self.max_chunk_size and current_chunk:
                chunks.append(' '.join(current_chunk))
                # Keep last sentence for overlap
                current_chunk = [current_chunk[-1]] if current_chunk else []
                current_size = len(current_chunk[0]) if current_chunk else 0

            current_chunk.append(sent_text)
            current_size += sent_size

        if current_chunk:
            chunks.append(' '.join(current_chunk))

        return chunks

    def chunk_by_semantic_units(self, text: str) -> List[str]:
        """Chunk text by semantic units (paragraphs, sections)"""
        # Consider using paragraph-level chunking instead of sentence-level
        paragraphs = text.split('\n\n')  # Split by double newline
        chunks = []
        current_chunk = []
        current_size = 0

        for para in paragraphs:
            para_tokens = len(para.split())

            # More flexible chunk size management
            if current_size + para_tokens > self.max_chunk_size and current_chunk:
                chunks.append(' '.join(current_chunk))
                current_chunk = []
                current_size = 0

            current_chunk.append(para.strip())
            current_size += para_tokens

        if current_chunk:
            chunks.append(' '.join(current_chunk))

        return chunks

    def _is_new_semantic_unit(self, text: str) -> bool:
        """Check if text starts a new semantic unit"""
        # Headers or section markers
        if any(marker in text.lower() for marker in ['introduction:', 'conclusion:', 'method:', 'results:']):
            return True

        # Check for enumeration patterns
        if re.match(r'^(\d+\.|[A-Z]\.|[ivx]+\.|•)', text.strip()):
            return True

        return False


class RAGCache:
    """Caching system for RAG processing"""

    def __init__(self, config: Dict):
        cache_config = config.get('statement_processor', {}).get('cache', {})

        # Multi-level cache configuration
        self.memory_cache = TTLCache(
            maxsize=cache_config.get('max_size', 1000),
            ttl=cache_config.get('statement_ttl', 3600)
        )

        # Separate caches for different types of results
        self.section_cache = TTLCache(
            maxsize=cache_config.get('max_size', 1000),
            ttl=cache_config.get('section_ttl', 7200)
        )

        self.triple_cache = TTLCache(
            maxsize=cache_config.get('max_size', 1000),
            ttl=cache_config.get('triple_ttl', 3600)
        )

        # LRU cache for frequently accessed results
        self.frequent_cache = LRUCache(
            maxsize=cache_config.get('max_size', 1000)
        )

        self.stats = {
            'hits': 0,
            'misses': 0,
            'section_hits': 0,
            'triple_hits': 0
        }

    def get(self, key: str, cache_type: str = 'memory') -> Optional[Any]:
        """Get value from specific cache type"""
        try:
            # Check frequent cache first
            if key in self.frequent_cache:
                self.stats['hits'] += 1
                return self.frequent_cache[key]

            # Get appropriate cache
            cache = self._get_cache_by_type(cache_type)

            if key in cache:
                self._update_stats('hit', cache_type)
                value = cache[key]
                # Add to frequent cache
                self.frequent_cache[key] = value
                return value

            self.stats['misses'] += 1
            return None

        except Exception as e:
            logger.error(f"Error getting from cache: {e}")
            return None

    def set(self, key: str, value: Any, cache_type: str = 'memory') -> None:
        """Set value in specific cache type"""
        try:
            # Get appropriate cache
            cache = self._get_cache_by_type(cache_type)

            # Store in both specific and frequent cache
            cache[key] = value
            self.frequent_cache[key] = value

        except Exception as e:
            logger.error(f"Error setting cache: {e}")

    def get_cache_key(self, content: str, context: Optional[Dict] = None) -> str:
        """Generate cache key for content"""
        content_hash = hashlib.md5(content.encode()).hexdigest()
        if context:
            context_str = json.dumps(context, sort_keys=True)
            return f"{content_hash}_{hashlib.md5(context_str.encode()).hexdigest()}"
        return content_hash

    def _generate_cache_key(self, content: str, metadata: Optional[Dict] = None) -> str:
        """Generate a unique cache key"""
        try:
            key_content = content
            if metadata:
                sorted_metadata = json.dumps(metadata, sort_keys=True)
                key_content += sorted_metadata

            return hashlib.md5(key_content.encode()).hexdigest()

        except Exception as e:
            logger.error(f"Error generating cache key: {e}")
            return hashlib.md5(content.encode()).hexdigest()

    async def get_or_compute(
            self,
            key: str,
            compute_func: callable,
            metadata: Optional[Dict] = None,
            cache_type: str = 'memory'
    ) -> Any:
        """Get from cache or compute value"""
        try:
            # Generate full cache key with metadata
            full_key = self._generate_cache_key(key, metadata)

            # Try to get from cache
            cached_result = self.get(full_key, cache_type)
            if cached_result is not None:
                return cached_result

            # Compute if not found
            result = await compute_func()

            # Cache result if computation successful
            if result is not None:
                self.set(full_key, result, cache_type)

            return result

        except Exception as e:
            logger.error(f"Cache error for key {key}: {e}")
            return await compute_func()

    def _get_cache_by_type(self, cache_type: str) -> TTLCache:
        """Get appropriate cache based on type"""
        if cache_type == 'section':
            return self.section_cache
        elif cache_type == 'triple':
            return self.triple_cache
        return self.memory_cache

    def _update_stats(self, event: str, cache_type: str):
        """Update cache statistics"""
        self.stats[event + 's'] += 1
        if cache_type == 'section':
            self.stats['section_hits'] += 1
        elif cache_type == 'triple':
            self.stats['triple_hits'] += 1

    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        total_requests = self.stats['hits'] + self.stats['misses']
        return {
            **self.stats,
            'hit_ratio': self.stats['hits'] / total_requests if total_requests > 0 else 0,
            'memory_cache_size': len(self.memory_cache),
            'section_cache_size': len(self.section_cache),
            'triple_cache_size': len(self.triple_cache),
            'frequent_cache_size': len(self.frequent_cache)
        }

class OptimizedRAGProcessor(RAGProcessor):
    """Enhanced RAG processor with advanced optimizations"""

    def __init__(self, config: Dict):
        super().__init__()
        self.config = config
        self.chunk_processor = ChunkProcessor(config)
        self.metrics = PropertyProcessingMetrics()  # Initialize metrics here
        self.cache = RAGCache(config)  # Initialize cache
        self.optimization_stats = {
            'chunks_processed': 0,
            'cache_hits': 0,
            'cache_misses': 0,
            'optimized_chunks': 0
        }
        self._setup_optimizations()

    def _setup_optimizations(self):
        """Setup optimization features"""
        # Get config settings
        processing_config = self.config.get('statement_processor', {}).get('property_processing', {})

        # Set batch processing parameters
        self.batch_size = processing_config.get('update', {}).get('batch_size', 50)
        self.max_workers = processing_config.get('max_workers', 4)

        # Initialize semantic cache
        cache_config = self.config.get('statement_processor', {}).get('cache', {})
        self.semantic_cache = TTLCache(
            maxsize=cache_config.get('max_size', 1000),
            ttl=cache_config.get('statement_ttl', 3600)
        )

        # Add embedding cache
        self.embedding_cache = TTLCache(
            maxsize=cache_config.get('max_size', 1000),
            ttl=cache_config.get('statement_ttl', 3600)
        )

    async def process_section(
            self,
            section_name: str,
            section_text: str,
            properties: List[Dict[str, Any]],  # Change metrics to properties
            metrics: Optional[PropertyProcessingMetrics] = None
    ):
        """Process a section for properties"""
        try:
            logging.info(f"Processing section: {section_name}")

            # Process with chunking
            chunks = self.chunk_processor.chunk_by_semantic_units(section_text)

            # Process chunks
            results = await self._process_chunks_in_batches(
                chunks,
                properties,
                section_name,
                metrics
            )

            if metrics:
                metrics.add_stat(f"section_{section_name}_chunks", len(chunks))
                metrics.add_stat(f"section_{section_name}_results", len(results))

            return results

        except Exception as e:
            logging.error(f"Error processing section {section_name}: {e}")
            if metrics:
                metrics.log_error('section_processing', e)
            return []

    async def process_research_problem(self, abstract: str, temperature: float = 0.3) -> ResearchProblemResponse:
        """Generate a research problem title and description using RAG-enhanced approach."""
        logger.info("Starting RAG-enhanced research problem generation")

        try:
            if not abstract or len(abstract.strip()) < 50:
                raise ValueError("Abstract too short for processing")
            # First, chunk the abstract for processing
            chunks = self.chunk_processor.chunk_by_semantic_units(abstract)

            # Process chunks in batches
            results = await self._process_chunks_in_batches(
                chunks=chunks,
                properties=[
                    {
                        'id': 'title',
                        'label': 'Research Problem Title',
                        'description': 'A concise title describing the main research problem'
                    },
                    {
                        'id': 'description',
                        'label': 'Problem Description',
                        'description': '2-3 sentences describing the research problem and its significance'
                    },
                    {
                        'id': 'evidence',
                        'label': 'Supporting Evidence',
                        'description': 'Direct quotes from the text that support this being the main problem'
                    }
                ],
                section_name='abstract',
                metrics=self.metrics  # Pass the initialized metrics
            )

            if results:
                # Extract results
                title = next((
                    result['value']
                    for result in results.get('Research Problem Title', [])
                    if result.get('confidence', 0) >= 0.7
                ), None)

                description = next((
                    result['value']
                    for result in results.get('Problem Description', [])
                    if result.get('confidence', 0) >= 0.7
                ), None)

                evidence = next((
                    result['evidence']
                    for result in results.get('Supporting Evidence', [])
                    if result.get('confidence', 0) >= 0.7
                ), None)

                if title and description:
                    confidence = 0.8
                    generation_method = "rag_structured"
                    original_error = None
                else:
                    raise ValueError("Failed to extract required fields")

            else:
                raise ValueError("No results from chunk processing")

        except Exception as e:
            logger.warning(f"RAG processing failed: {str(e)}, falling back to basic extraction")
            # Fallback to basic extraction
            title = self._extract_best_title(abstract)
            description = ' '.join(self._get_first_sentences(abstract, 2))
            evidence = "Extracted through fallback method"
            confidence = 0.5
            generation_method = "fallback"
            original_error = str(e)

        # Get current timestamp
        current_time = datetime.now()

        # Create response structure
        llm_problem = {
            "title": title,
            "description": description,
            "confidence": confidence,
            "processing_metadata": {
                "start_time": current_time,
                "end_time": current_time,
                "parameters": {
                    "field_id": "R112120",
                    "confidence": confidence,
                    "confidence_explanation": evidence,
                    "generation_method": generation_method,
                    "original_error": original_error
                },
                "source_document": abstract[:100] + "..."
            }
        }

        return ResearchProblemResponse(
            orkg_problems=[],
            llm_problem=llm_problem,
            processing_info={
                "step": "discovery",
                "status": "completed",
                "progress": 100.0,
                "message": "Generated problem using RAG-enhanced processing",
                "timestamp": current_time
            },
            metadata={
                "total_scanned": 1,
                "total_identified": 1 if generation_method == "rag_structured" else 0,
                "total_similar": 0,
                "total_valid": 1 if generation_method == "rag_structured" else 0,
                "similarities_found": 0,
                "threshold_used": 0.5,
                "max_similarity": 0.0
            }
        )

    def _extract_best_title(self, text: str) -> str:
        """Extract best title from text."""
        text = re.sub(r'^(abstract|introduction|background)[\s:]*', '', text.lower())
        text = text.strip()
        first_sentence = text.split('.')[0]
        return first_sentence[:97] + "..." if len(first_sentence) > 100 else first_sentence

    def _get_first_sentences(self, text: str, num_sentences: int = 2) -> List[str]:
        """Get first N sentences from text."""
        sentences = [s.strip() for s in text.split('.') if s.strip()]
        return sentences[:num_sentences]

    async def _process_chunks_in_batches(
            self,
            chunks: List[str],
            properties: List[Dict[str, Any]],
            section_name: str,
            metrics: Optional[PropertyProcessingMetrics]
    ) -> Dict[str, List[Dict[str, Any]]]:
        try:
            # Optional: Use asyncio to process chunks in parallel
            tasks = [
                self._process_chunk_research_problem(
                    chunk, properties, section_name, metrics
                ) for chunk in chunks
            ]

            # Add timeout protection
            batch_results = await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=10.0  # Adjust timeout as needed
            )

            combined_results = {}
            for prop in properties:
                prop_results = []
                for result in batch_results:
                    if isinstance(result, dict) and prop['label'] in result:
                        prop_results.extend(result[prop['label']])
                    elif isinstance(result, Exception):
                        logger.warning(f"Chunk processing exception: {result}")

                if prop_results:
                    combined_results[prop['label']] = prop_results

            return combined_results

        except asyncio.TimeoutError:
            logger.error("Chunk processing timed out")
            return {}
        except Exception as e:
            logger.error(f"Error processing chunks: {e}")
            return {}

    async def _process_chunk_research_problem(
            self,
            chunk: str,
            properties: List[Dict[str, Any]],
            section_name: str,
            metrics: Optional[PropertyProcessingMetrics]
    ) -> Optional[Dict[str, List[Dict[str, Any]]]]:
        """Process a single chunk for research problem extraction."""
        try:
            # Try cache first
            cache_key = self.cache.get_cache_key(chunk, {"section": section_name})
            cached_result = self.cache.get(cache_key)
            if cached_result:
                self.optimization_stats['cache_hits'] += 1
                return cached_result

            # Use a simpler, more focused prompt
            prompt = f"""Extract the research problem from this text. Return ONLY a JSON response in this format:
    {{
        "Research Problem Title": {{
            "value": "clear, concise title (max 15 words)",
            "confidence": 0.9,
            "evidence": "supporting text"
        }},
        "Problem Description": {{
            "value": "2-3 sentence description",
            "confidence": 0.9,
            "evidence": "supporting text"
        }}
    }}

    Text:
    {chunk}"""

            # Process with shorter token limit
            response = await self.llm_processor.process(
                prompt=prompt,
                max_new_tokens=200,  # Reduced from 500
                temperature=0.1
            )

            try:
                # Find JSON in response
                json_match = re.search(r'\{.*\}', response.text, re.DOTALL)
                if not json_match:
                    return None

                json_str = json_match.group(0)
                json_response = json.loads(json_str)

                results = {}
                for prop in properties:
                    if prop['label'] in json_response:
                        extraction = json_response[prop['label']]
                        if self._validate_extraction(extraction):
                            if prop['label'] not in results:
                                results[prop['label']] = []
                            results[prop['label']].append(extraction)

                # Cache only if we got valid results
                if results:
                    self.cache.set(cache_key, results)
                    self.optimization_stats['cache_misses'] += 1

                return results

            except json.JSONDecodeError:
                logger.warning(f"Failed to parse JSON response for chunk")
                return None

        except Exception as e:
            logger.error(f"Error processing chunk: {e}")
            return None

    def _validate_extraction(self, extraction: Dict[str, Any]) -> bool:
        """Validate extracted content."""
        if not isinstance(extraction, dict):
            return False

        required_fields = {'value', 'confidence'}  # Made evidence optional
        if not all(field in extraction for field in required_fields):
            return False

        try:
            confidence = float(extraction['confidence'])
            if not 0 <= confidence <= 1:
                return False
        except (ValueError, TypeError):
            return False

        return (
                isinstance(extraction['value'], str) and
                len(extraction['value'].strip()) > 0
        )

    async def process_paper_with_template(
            self,
            paper_content: str,
            template: Dict[str, Any],
            research_problem: str,
            research_field: str,
            metrics: Optional[PropertyProcessingMetrics] = None
    ) -> List[Tuple[str, str, str]]:
        """Enhanced paper processing with optimizations"""
        cache_key = self.cache.get_cache_key(
            paper_content,
            {
                'template_id': template.get('id'),
                'research_problem': research_problem,
                'research_field': research_field
            }
        )

        return await self.cache.get_or_compute(
            cache_key,
            lambda: self._process_paper_optimized(
                paper_content,
                template,
                research_problem,
                research_field,
                metrics
            )
        )

    async def _process_paper_optimized(
            self,
            paper_content: str,
            template: Dict[str, Any],
            research_problem: str,
            research_field: str,
            metrics: Optional[PropertyProcessingMetrics]
    ) -> List[Tuple[str, str, str]]:
        """Optimized paper processing implementation"""
        try:
            # Use semantic chunking
            chunks = self.chunk_processor.chunk_by_semantic_units(paper_content)
            self.optimization_stats['chunks_processed'] += len(chunks)

            # Process in optimized batches
            results = await self._process_chunks_in_batches(
                chunks,
                template.get('properties', []),  # Extract properties from template
                research_field,  # Add section name as research field
                metrics
            )

            # Merge similar results
            merged_results = self._merge_similar_results(results)

            return merged_results

        except Exception as e:
            logger.error(f"Error in optimized paper processing: {e}")
            if metrics:
                metrics.log_error('optimized_processing', e)
            return []

    async def _process_chunks_in_batches(
            self,
            chunks: List[str],
            properties: List[Dict[str, Any]],
            section_name: str,
            metrics: Optional[PropertyProcessingMetrics]
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Process chunks in batches for research problem extraction."""
        try:
            batch_size = 3  # Process fewer chunks at a time
            batch_results = []

            for i in range(0, len(chunks), batch_size):
                batch = chunks[i:i + batch_size]

                # Process batch with timeout
                try:
                    tasks = [
                        self._process_chunk_research_problem(
                            chunk,
                            properties,
                            section_name,
                            metrics
                        )
                        for chunk in batch
                    ]

                    # Use a longer timeout and gather with return_exceptions
                    batch_timeout = 60  # 60 seconds per batch
                    results = await asyncio.wait_for(
                        asyncio.gather(*tasks, return_exceptions=True),
                        timeout=batch_timeout
                    )

                    # Filter out exceptions and None results
                    valid_results = [
                        r for r in results
                        if r is not None and not isinstance(r, Exception)
                    ]

                    if valid_results:
                        batch_results.extend(valid_results)
                        logger.info(f"Successfully processed batch of {len(valid_results)} chunks")

                except asyncio.TimeoutError:
                    logger.warning(f"Batch processing timeout in section {section_name}")
                    continue
                except Exception as e:
                    logger.error(f"Error processing batch: {e}")
                    continue

            # Combine results from all successful batches
            if not batch_results:
                logger.warning("No successful results from any batch")
                return {}

            combined_results = {}
            for prop in properties:
                prop_results = []
                for batch in batch_results:
                    if prop['label'] in batch:
                        prop_results.extend(batch[prop['label']])
                if prop_results:
                    combined_results[prop['label']] = prop_results

            return combined_results

        except Exception as e:
            logger.error(f"Error processing chunks in batches: {e}")
            return {}

    async def _process_chunk_optimized(
            self,
            chunk: str,
            properties: List[Dict[str, Any]],
            section_name: str,
            metrics: Optional[PropertyProcessingMetrics]
    ) -> Optional[Dict[str, Any]]:
        try:
            metadata = {
                'section': section_name,
                'property_count': len(properties)  # Changed from metrics to properties
            }
            cache_key = self.cache.get_cache_key(chunk, metadata)

            extract_func = lambda: self._extract_chunk_information(
                chunk,
                properties,
                section_name,
                metrics
            )

            cached_result = await self.cache.get_or_compute(
                cache_key,
                extract_func,
                cache_type='chunk'
            )

            if metrics and cached_result:
                metrics.cache_hits += 1 if cached_result else 0
                metrics.cache_misses += 1 if not cached_result else 0

                if isinstance(cached_result, dict):
                    metrics.add_stat(f"chunk_processed_{section_name}", {
                        'size': len(chunk),
                        'properties_found': len(cached_result)
                    })

            return cached_result

        except Exception as e:
            logger.error(f"Error processing chunk in section {section_name}: {e}")
            if metrics:
                metrics.log_error('chunk_processing', e, {
                    'section': section_name,
                    'chunk_length': len(chunk)
                })
            return None

    async def _extract_chunk_information(
            self,
            chunk: str,
            properties: List[Dict[str, Any]],
            section_name: str,
            metrics: Optional[PropertyProcessingMetrics]
    ) -> Dict[str, Any]:
        try:
            start_time = time.time()
            if metrics:
                metrics.start_phase('chunk_processing', section_name)

            extracted_info = {}
            for prop in properties:
                try:
                    property_start = time.time()
                    value = await self._extract_property_value(chunk, prop, section_name)

                    if value and metrics:
                        property_duration = time.time() - property_start
                        # Using the new log_property_processed method
                        metrics.log_property_processed(
                            property_id=prop['id'],
                            section_name=section_name,
                            confidence=value.get('confidence', 0.0),
                            value=value.get('value', ''),
                            extraction_method='llm',
                            duration=property_duration
                        )
                        extracted_info[prop['label']] = value

                except Exception as prop_error:
                    logger.error(f"Error extracting property {prop.get('label', 'unknown')}: {prop_error}")
                    if metrics:
                        metrics.log_error('property_extraction', prop_error, {
                            'property': prop.get('label', 'unknown'),
                            'section': section_name
                        })

            total_duration = time.time() - start_time
            if metrics:
                metrics.end_phase('chunk_processing', section_name)
                metrics.add_stat(f"chunk_processing_time_{section_name}", total_duration)
                metrics.log_section_processed(section_name)

            return extracted_info

        except Exception as e:
            logger.error(f"Error extracting chunk information: {e}")
            if metrics:
                metrics.log_error('chunk_extraction', e, {
                    'section': section_name,
                    'chunk_size': len(chunk)
                })
            return {}

    async def _extract_property_value(
            self,
            chunk: str,
            property_info: Dict[str, Any],
            section_name: str
    ) -> Optional[Dict[str, Any]]:
        """Extract value for a specific property from text chunk"""
        try:
            # Construct prompt for LLM
            prompt = f"""Extract information about '{property_info['label']}' from this text:

            Text:
            {chunk}

            Property Description:
            {property_info.get('description', '')}

            Extract the relevant information and provide:
            1. The extracted value
            2. Confidence score (0-1)
            3. Evidence from the text

            Format response as:
            Value: <extracted_value>
            Confidence: <score>
            Evidence: <supporting_text>
            """

            response = await self.llm_processor.process(prompt, max_new_tokens=200)

            # Parse response
            value = None
            confidence = 0.0
            evidence = ""

            for line in response.strip().split('\n'):
                line = line.strip()
                if line.startswith('Value:'):
                    value = line[6:].strip()
                elif line.startswith('Confidence:'):
                    try:
                        confidence = float(line[11:].strip())
                    except ValueError:
                        confidence = 0.0
                elif line.startswith('Evidence:'):
                    evidence = line[9:].strip()

            # Return structured result if confidence meets threshold
            if value and confidence >= self.min_confidence:
                return {
                    'value': value,
                    'confidence': confidence,
                    'evidence': evidence,
                    'method': 'llm',
                    'section': section_name,
                    'property_id': property_info['id'],
                    'timestamp': datetime.now().isoformat()
                }

            return None

        except Exception as e:
            logger.error(f"Error extracting property value: {e}")
            return None

    def _get_relevant_properties(
            self,
            chunk_embedding: np.ndarray,
            properties: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Get properties relevant to the chunk based on semantic similarity"""
        try:
            if not properties:
                return []

            # Get property embeddings using TF-IDF vectorizer
            property_texts = [
                f"{prop['label']}: {prop.get('description', '')}"
                for prop in properties
            ]
            property_embeddings = self.vectorizer.transform(property_texts).toarray()

            # Calculate similarities
            similarities = cosine_similarity(
                chunk_embedding.reshape(1, -1),
                property_embeddings
            )[0]

            # Get similarity threshold from config
            similarity_threshold = self.config.get('statement_processor', {}).get('similarity', {}).get(
                'property_match', 0.7)

            # Filter relevant properties
            relevant_indices = np.where(similarities >= similarity_threshold)[0]
            relevant_properties = [
                properties[i] for i in relevant_indices
            ]

            return relevant_properties

        except Exception as e:
            logger.error(f"Error getting relevant properties: {e}")
            return []

    def _group_similar_values(self, values: List[str], similarities: np.ndarray, threshold: float) -> List[List[str]]:
        """Group similar values based on similarity threshold"""
        groups = []
        used = set()

        for i in range(len(values)):
            if i in used:
                continue

            group = [values[i]]
            used.add(i)

            for j in range(i + 1, len(values)):
                if j not in used and similarities[i, j] >= threshold:
                    group.append(values[j])
                    used.add(j)

            groups.append(group)

        return groups

    def _parse_llm_response(self, response: str) -> Optional[Dict[str, Any]]:
        """Parse LLM response into structured format"""
        try:
            # Basic parsing - can be enhanced based on actual response format
            lines = response.strip().split('\n')
            value = None
            confidence = 0.0
            evidence = ""

            for line in lines:
                line = line.strip()
                if line.startswith('Value:'):
                    value = line[6:].strip()
                elif line.startswith('Confidence:'):
                    try:
                        confidence = float(line[11:].strip())
                    except:
                        confidence = 0.0
                elif line.startswith('Evidence:'):
                    evidence = line[9:].strip()

            if value:
                return {
                    'value': value,
                    'confidence': confidence,
                    'evidence': evidence
                }

            return None

        except Exception as e:
            logger.error(f"Error parsing LLM response: {e}")
            return None
    def _merge_similar_results(
            self,
            results: List[Dict[str, Any]]
    ) -> List[Tuple[str, str, str]]:
        """Merge similar results with semantic deduplication"""
        merged = {}

        for result in results:
            for prop_label, value in result.items():
                if prop_label not in merged:
                    merged[prop_label] = []
                merged[prop_label].append(value)

        # Deduplicate and combine
        final_results = []
        for prop_label, values in merged.items():
            combined_value = self._combine_similar_values(values)
            final_results.append(('', prop_label, combined_value))

        return final_results

    def _combine_similar_values(self, values: List[str]) -> str:
        """Combine similar values with semantic understanding"""
        if not values:
            return ""

        # Get embeddings for values
        embeddings = [
            self._get_cached_embedding(value)
            for value in values
        ]

        # Calculate similarities
        similarities = cosine_similarity(embeddings)

        # Group similar values
        groups = self._group_similar_values(
            values,
            similarities,
            threshold = self.config.get('statement_processor', {}).get('similarity', {}).get('property_match', 0.7)
        )

        # Select best value from each group
        best_values = []
        for group in groups:
            best_value = max(group, key=len)  # Use length as simple heuristic
            best_values.append(best_value)

        return " ".join(best_values) # Unexpected type(s):(list[Sized])Possible type(s):(Iterable[str])(Iterable[str])

    async def _get_cached_embedding(self, text: str) -> np.ndarray:
        """Get cached embedding or compute new one"""
        cache_key = self.cache.get_cache_key(text)

        if cache_key in self.embedding_cache:
            self.optimization_stats['cache_hits'] += 1
            return self.embedding_cache[cache_key]

        self.optimization_stats['cache_misses'] += 1
        embedding = self.vectorizer.transform([text]).toarray()
        self.embedding_cache[cache_key] = embedding
        return embedding

    def get_optimization_stats(self) -> Dict[str, Any]:
        """Get optimization statistics"""
        return {
            **self.optimization_stats,
            'cache_hit_ratio': (
                self.optimization_stats['cache_hits'] /
                (self.optimization_stats['cache_hits'] + self.optimization_stats['cache_misses'])
                if (self.optimization_stats['cache_hits'] + self.optimization_stats['cache_misses']) > 0
                else 0
            )
        }

    async def create_template(
        self,
        research_field: str,
        title: str,
        abstract: str
    ) -> Dict[str, Any]:
        """Create template and extract properties based on paper content."""
        try:
            prompt = f"""Based on the following paper in {research_field}:
            Title: {title}
            Abstract: {abstract}

            Generate a template with:
            1. Template name (short, descriptive)
            2. Description (2-3 sentences)
            3. Properties to extract:
               - property id (unique identifier)
               - label (property name)
               - description (what to extract)
               - type (text/number/boolean)
               - required (true/false)

            Focus on key research aspects like methodology, results, evaluation, etc.
            Format: JSON"""

            response = await self.llm_processor.process(
                prompt=prompt,
                max_new_tokens=1000,
                temperature=0.3
            )

            try:
                json_str = self._extract_json(response.text)
                template_data = json.loads(json_str)

                template_id = hashlib.md5(
                    f"{research_field}_{title}_{datetime.now().isoformat()}".encode()
                ).hexdigest()

                # Extract properties
                properties = await self._extract_properties(
                    template_data.get("properties", []),
                    abstract
                )

                template = {
                    "id": template_id,
                    "name": template_data.get("name", f"{research_field} Research Template"),
                    "description": template_data.get("description", ""),
                    "properties": properties,
                    "metadata": {
                        "research_field": research_field,
                        "created_at": datetime.now().isoformat(),
                        "paper_title": title
                    }
                }

                return template

            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse template: {e}")
                raise ValueError("Invalid template format")

        except Exception as e:
            logger.error(f"Error creating template: {e}")
            raise

    async def _extract_properties(
            self,
            properties: List[Dict[str, Any]],
            abstract: str
    ) -> List[Dict[str, Any]]:
        """Extract property values from abstract."""
        processed_props = []

        for prop in properties:
            # Extract value for each property
            prompt = f"""Extract the {prop['label']} from this abstract:
            Abstract: {abstract}

            Property Description: {prop['description']}

            Return a JSON object with:
            1. value (extracted text)
            2. confidence (0-1)
            3. evidence (supporting text)"""

            response = await self.llm_processor.process(
                prompt=prompt,
                max_new_tokens=500,
                temperature=0.3
            )

            try:
                json_str = self._extract_json(response.text)
                extracted = json.loads(json_str)

                processed_props.append({
                    **prop,
                    "rag_value": extracted.get("value", ""),
                    "rag_confidence": extracted.get("confidence", 0.5),
                    "rag_evidence": extracted.get("evidence", ""),
                    "source_section": "abstract"
                })

            except json.JSONDecodeError:
                logger.error(f"Failed to parse property extraction: {prop['label']}")
                processed_props.append(prop)

        return processed_props

    def _extract_json(self, text: str) -> str:
        """Extract JSON object from text."""
        try:
            # Find the first { and last }
            start = text.find('{')
            end = text.rfind('}')

            if start == -1 or end == -1:
                raise ValueError("No JSON object found")

            json_str = text[start:end + 1]
            return json_str

        except Exception as e:
            logger.error(f"Error extracting JSON: {e}")
            raise

    def _validate_template_structure(self, template: Dict[str, Any]) -> bool:
        """Validate template structure."""
        required_fields = {"name", "description", "properties"}
        if not all(field in template for field in required_fields):
            return False

        if not isinstance(template["properties"], list):
            return False

        for prop in template["properties"]:
            if not all(field in prop for field in ["id", "label", "description"]):
                return False

            # Ensure proper types
            if not isinstance(prop["id"], str) or not isinstance(prop["label"], str):
                return False

        return True




    async def process_section_with_properties(
            self,
            section_text: str,
            section_name: str,
            properties: List[Dict[str, str]],
            metrics: Optional[PropertyProcessingMetrics] = None
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Process section text with template properties."""
        try:
            # Format properties for LLM
            properties_prompt = "\n".join([f"- {prop['label']}" for prop in properties])

            prompt = f"""Analyze this text section and extract values for the following properties:
            {properties_prompt}

            Text section ({section_name}):
            {section_text}

            Return a JSON object with property labels as keys and extracted values as values.
            For each value, include:
            - value: The extracted text
            - confidence: A score between 0-1
            - evidence: The supporting text from the section

            Format: JSON object"""

            # Get LLM response
            response = await self.llm_processor.process(prompt, max_new_tokens=500)

            try:
                extracted_data = json.loads(response)

                # Validate and structure results
                structured_results = {}
                for prop in properties:
                    if prop['label'] in extracted_data:
                        value = extracted_data[prop['label']]
                        if isinstance(value, dict) and all(k in value for k in ['value', 'confidence', 'evidence']):
                            if value['confidence'] >= self.min_confidence:
                                if prop['label'] not in structured_results:
                                    structured_results[prop['label']] = []
                                structured_results[prop['label']].append({
                                    'value': value['value'],
                                    'confidence': value['confidence'],
                                    'evidence': value['evidence'],
                                    'section': section_name
                                })

                return structured_results

            except json.JSONDecodeError:
                logger.error(f"Failed to parse LLM response for section {section_name}")
                return {}

        except Exception as e:
            logger.error(f"Error processing section {section_name}: {e}")
            return {}

    async def merge_section_results(
            self,
            all_results: List[Dict[str, List[Dict[str, Any]]]]
    ) -> Dict[str, Dict[str, Any]]:
        """Merge and deduplicate results across sections."""
        merged = {}

        for section_result in all_results:
            for prop_label, extractions in section_result.items():
                if prop_label not in merged:
                    merged[prop_label] = {
                        'value': None,
                        'confidence': 0.0,
                        'sections': set(),
                        'evidence': []
                    }

                for extraction in extractions:
                    if extraction['confidence'] > merged[prop_label]['confidence']:
                        merged[prop_label]['value'] = extraction['value']
                        merged[prop_label]['confidence'] = extraction['confidence']
                    merged[prop_label]['sections'].add(extraction['section'])
                    merged[prop_label]['evidence'].append({
                        'text': extraction['evidence'],
                        'section': extraction['section']
                    })

        # Convert sets to lists for JSON serialization
        for prop_data in merged.values():
            prop_data['sections'] = list(prop_data['sections'])

        return merged



    async def process_paper(
        text_sections: Dict[str, str],
        research_problem: str,
        research_field: str,
        config: Optional[Dict] = None
    ) -> List[Tuple[str, str, str]]:
        """Process paper sections using RAG with caching and error handling"""
        from src.config_loader import config as default_config

        try:
            async with asyncio.timeout(300):  # 5-minute overall timeout
                processor_config = config or default_config
                processor = OptimizedRAGProcessor(processor_config)
                metrics = PropertyProcessingMetrics()
                cache = RAGCache(processor_config)

                metadata = {
                    'research_problem': research_problem,
                    'research_field': research_field,
                    'timestamp': datetime.now().isoformat()
                }

                # Get template with timeout
                try:
                    template = await asyncio.wait_for(
                        cache.get_or_compute(
                            f"template_{research_field}",
                            lambda: processor.create_template(research_field),
                            metadata=metadata
                        ),
                        timeout=60.0
                    )
                except asyncio.TimeoutError:
                    logger.error("Template creation timeout")
                    return []

                # Process sections with caching and timeout
                processed_sections = {}
                for section_name, content in text_sections.items():
                    if not content:
                        continue

                    try:
                        section_result = await asyncio.wait_for(
                            cache.get_or_compute(
                                content,
                                lambda: processor.process_section(
                                    section_name,
                                    content,
                                    template.get('properties', []),
                                    metrics
                                ),
                                metadata=metadata,
                                cache_type='section'
                            ),
                            timeout=120.0  # 2-minute timeout per section
                        )
                        if section_result:
                            processed_sections[section_name] = section_result
                    except asyncio.TimeoutError:
                        logger.warning(f"Section processing timeout: {section_name}")
                        continue
                    except Exception as section_error:
                        logger.error(f"Error processing section {section_name}: {section_error}")
                        if metrics:
                            metrics.log_error('section_processing', section_error)
                        continue

                if not processed_sections:
                    logger.warning("No sections were successfully processed")
                    return []

                # Combine sections and process
                full_text = "\n\n".join(
                    f"{section}:\n{content}"
                    for section, content in processed_sections.items()
                )

                try:
                    triples = await asyncio.wait_for(
                        cache.get_or_compute(
                            full_text,
                            lambda: processor.process_paper_with_template(
                                full_text,
                                template,
                                research_problem,
                                research_field,
                                metrics
                            ),
                            metadata=metadata,
                            cache_type='triple'
                        ),
                        timeout=180.0  # 3-minute timeout for final processing
                    )
                except asyncio.TimeoutError:
                    logger.error("Final paper processing timeout")
                    return []

                logger.info(f"Cache statistics: {cache.get_stats()}")
                if metrics:
                    metrics.add_stat('sections_processed', len(processed_sections))
                    metrics.add_stat('triples_extracted', len(triples))

                return triples

        except asyncio.TimeoutError:
            logger.error("Overall paper processing timeout")
            return []
        except Exception as e:
            logger.error(f"Error in RAG processing: {e}")
            if metrics:
                metrics.log_error('paper_processing', e)
            return []


async def process_paper(
        text_sections: Dict[str, str],
        research_problem: str,
        research_field: str,
        config: Optional[Dict] = None
) -> List[Tuple[str, str, str]]:
    """Process paper sections using RAG with caching"""

    processor = OptimizedRAGProcessor(config)
    metrics = PropertyProcessingMetrics()

    # Initialize cache
    cache = RAGCache(config)

    try:
        # Cache key metadata
        metadata = {
            'research_problem': research_problem,
            'research_field': research_field,
            'timestamp': datetime.now().isoformat()
        }

        # Get template first
        template = await cache.get_or_compute(
            f"template_{research_field}",
            lambda: processor.create_template(research_field),
            metadata=metadata
        )

        # Process sections with caching
        processed_sections = {}
        for section_name, content in text_sections.items():
            if content:  # Skip empty sections
                section_key = f"section_{section_name}"
                processed_sections[section_name] = await cache.get_or_compute(
                    content,
                    lambda: processor.process_section(
                        section_name,
                        content,
                        template['properties'],  # Pass properties instead of metrics
                        metrics
                    ),
                    metadata=metadata,
                    cache_type='section'
                )

        # Combine sections
        full_text = "\n\n".join(
            f"{section}:\n{content}"
            for section, content in text_sections.items()
        )

        # Process full text with template
        triples = await cache.get_or_compute(
            full_text,
            lambda: processor.process_paper_with_template(
                full_text,
                template,
                research_problem,
                research_field,
                metrics
            ),
            metadata=metadata,
            cache_type='triple'
        )

        # Log cache stats
        logger.info(f"Cache statistics: {cache.get_stats()}")

        return triples

    except Exception as e:
        logger.error(f"Error in RAG processing: {e}")
        return []


def run_rag_process(
        paper_content: str,
        template: Dict[str, Any],
        research_problem: str,
        research_field: str,
        config: Optional[Dict] = None,
        metrics: Optional[PropertyProcessingMetrics] = None
) -> List[Tuple[str, str, str]]:
    """
    Run the RAG process on paper content.
    Args:
        paper_content: Paper content to process
        template: Template for extraction
        research_problem: Research problem description
        research_field: Research field
        metrics: Optional metrics tracking object

    Returns:
        List of extracted triples
    """
    processor_config = config
    processor = OptimizedRAGProcessor(processor_config)  # Use OptimizedRAGProcessor instead

    return asyncio.run(
        processor.process_paper_with_template(
            paper_content,
            template,
            research_problem,
            research_field,
            metrics
        )
    )