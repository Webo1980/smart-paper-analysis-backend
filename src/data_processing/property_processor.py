import asyncio
from dataclasses import field,dataclass
from collections import defaultdict
from typing import Optional, Dict, Any, List, Counter, Tuple
import aiohttp
import logging
from datetime import datetime, time

from nltk.translate import metrics
from requests import session
from sklearn.metrics.pairwise import cosine_similarity

from .llm_processor import LLMProcessor
from .rag_processor import run_rag_process
from .statement_processor import StatementProcessor
from .orkg_integration import ORKGIntegration
from src.config_loader import config
from src.utils.monitoring import PropertyProcessingMetrics
from src.utils.caching import PropertyCache
from ..utils.optimization import OptimizationManager, async_cache

logger = logging.getLogger(__name__)


@dataclass
class ProcessingContext:
    """Context for property processing operations"""
    property_id: str
    section_name: Optional[str] = None
    extraction_method: str = 'default'
    confidence: float = 0.0
    start_time: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
@dataclass
class PropertyValue:
    """Represents a property value with its metadata"""
    property_id: str
    value: str
    confidence: float
    sections: List[str]
    evidence: List[Dict[str, str]]
    extraction_method: str
    validation_info: Optional[Dict[str, Any]] = None
    timestamp: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'property_id': self.property_id,
            'value': self.value,
            'confidence': self.confidence,
            'sections': self.sections,
            'evidence': self.evidence,
            'extraction_method': self.extraction_method,
            'validation_info': self.validation_info,
            'timestamp': self.timestamp.isoformat()
        }

class PropertyProcessor:
    """
        Handles property extraction and processing from text content.

        This class coordinates the extraction of property values from text sections,
        manages caching, and integrates with LLM and statement processing systems.

        Attributes:
            config: Configuration settings
            llm_processor: LLM processing interface
            statement_processor: Statement analysis system
            orkg_integration: ORKG API interface
            cache: Multi-level caching system
        """
    def __init__(self):
        self.config = config
        self._token = None

        # Initialize other processors
        self.rag_processor = run_rag_process()
        self.orkg_integration = ORKGIntegration()
        self.llm_processor = LLMProcessor()
        self.statement_processor = StatementProcessor()
        self.orkg_integration = ORKGIntegration(config)
        self.property_stats = defaultdict(lambda: {
            'values': [],
            'confidences': [],
            'sections': set(),
            'extraction_methods': set()
        })
        self.cache = PropertyCache(config)
        self.chunk_size = config.statement_processor.processing.initial_chunk_size
        self._setup_logging()

    def _setup_logging(self):
        """Configure logging for the property processor"""
        self.logger = logging.getLogger(__name__)
        if self.config.debug:
            self.logger.setLevel(logging.DEBUG)

    async def process_properties(
            self,
            section_content: Dict[str, str],
            properties: List[Dict[str, str]],
            metrics: Optional[PropertyProcessingMetrics] = None
    ) -> List[PropertyValue]:
        """
        Process multiple properties across all sections.

        Args:
            section_content: Dictionary of section names to text content
            properties: List of property information dictionaries
            metrics: Optional metrics tracking object

        Returns:
            List of PropertyValue objects containing extraction results
        """
        if metrics is None:
            metrics = PropertyProcessingMetrics()

        try:
            metrics.start_phase('property_processing')

            # Process properties in parallel
            tasks = []
            for prop in properties:
                task = asyncio.create_task(
                    self.process_property(
                        prop['id'],
                        section_content,
                        metrics
                    )
                )
                tasks.append(task)

            results = await asyncio.gather(*tasks)

            # Filter out None results and flatten
            processed_values = [
                value for result in results
                if result is not None
                for value in (result if isinstance(result, list) else [result])
            ]

            metrics.end_phase('property_processing')
            return processed_values

        except Exception as e:
            self.logger.error(f"Error in property processing: {e}")
            metrics.log_error('property_processing', e)
            return []
    def add_property_stat(
        self,
        property_id: str,
        value: PropertyValue
    ):
        """Record statistics for a processed property"""
        stats = self.property_stats[property_id]
        stats['values'].append(value.value)
        stats['confidences'].append(value.confidence)
        stats['sections'].update(value.sections)
        stats['extraction_methods'].add(value.extraction_method)

    def get_property_summary(self, property_id: str) -> Optional[Dict[str, Any]]:
        """Get summary statistics for a specific property"""
        stats = self.property_stats.get(property_id)
        if not stats:
            return None

        confidences = stats['confidences']
        return {
            'unique_values': len(set(stats['values'])),
            'average_confidence': sum(confidences) / len(confidences) if confidences else 0,
            'section_coverage': len(stats['sections']),
            'extraction_methods': list(stats['extraction_methods']),
            'value_frequency': self._get_value_frequency(stats['values']),
            'evidence_quality': self._assess_evidence_quality(property_id)
        }

    def _get_value_frequency(self, values: List[str]) -> Dict[str, int]:
        """Calculate frequency of each unique value"""
        return dict(Counter[values])

    def _assess_evidence_quality(self, property_id: str) -> float:
        """Assess the quality of evidence for a property"""
        # Implementation of evidence quality assessment
        pass
    async def _ensure_token(self) -> bool:
        """Ensures valid OAuth token exists"""
        if not self._token:
            self._token = await self._get_oauth_token()
        return bool(self._token)

    async def _get_oauth_token(self) -> Optional[str]:
        """Gets OAuth token for ORKG API access"""
        try:
            async with aiohttp.ClientSession() as session:
                data = {
                    'grant_type': 'password',
                    'username': config.orkg.user,
                    'password': config.orkg.password
                }
                auth = aiohttp.BasicAuth(
                    self.auth_config.client_id,
                    self.auth_config.client_secret
                )

                async with session.post(
                        self.auth_config.auth_url,
                        data=data,
                        auth=auth
                ) as response:
                    if response.status == 200:
                        token_data = await response.json()
                        logger.info("Successfully obtained ORKG access token")
                        return token_data.get("access_token")
                    else:
                        logger.error(f"Failed to obtain token: {response.status}")
                        return None

        except Exception as e:
            logger.error(f"Error obtaining OAuth token: {e}")
            return None

    async def _create_literal(self, session: aiohttp.ClientSession,
                              description: str) -> Optional[str]:
        """Creates a literal in ORKG"""
        try:
            url = f"{self.server_url}{config.orkg.api.literals_endpoint}"
            data = {
                "label": description,
                "datatype": "xsd:string"
            }

            async with session.post(url, json=data) as response:
                if response.status == 201:
                    literal_data = await response.json()
                    logger.info(f"Created literal with ID: {literal_data.get('id')}")
                    return literal_data.get('id')
                else:
                    logger.error(f"Failed to create literal: {response.status}")
                    return None

        except Exception as e:
            logger.error(f"Error creating literal: {e}")
            return None

    async def _create_description_statement(
            self,
            session: aiohttp.ClientSession,
            prop_id: str,
            literal_id: str
    ) -> bool:
        """Creates a statement linking property to description"""
        try:
            url = f"{self.server_url}{config.orkg.api.statements_endpoint}"
            data = {
                "subject_id": prop_id,
                "predicate_id": "description",
                "object_id": literal_id
            }

            async with session.post(url, json=data) as response:
                success = response.status == 201
                if success:
                    logger.info(f"Created description statement for property {prop_id}")
                else:
                    logger.error(f"Failed to create statement: {response.status}")
                return success

        except Exception as e:
            logger.error(f"Error creating statement: {e}")
            return False

    async def update_property_description(
            self,
            prop_id: str,
            description: str
    ) -> bool:
        """Updates property description using OAuth authentication"""
        if not await self._ensure_token():
            return False

        headers = {
            'Authorization': f'Bearer {self._token}',
            'Content-Type': 'application/json'
        }

        async with aiohttp.ClientSession(headers=headers) as session:
            # Create literal
            literal_id = await self._create_literal(session, description)
            if not literal_id:
                return False

            # Create statement
            return await self._create_description_statement(
                session, prop_id, literal_id
            )

    async def process_and_update_property(self, prop_id: str) -> Dict[str, Any]:
        """
        Complete property processing pipeline:
        1. Analyze existing statements
        2. Generate description using LLM
        3. Validate with RAG
        4. Update in ORKG
        """
        try:
            # Get existing statements
            statements = await self.statement_processor.process_statement_bundle(prop_id)

            # Analyze meaning using LLM
            meaning = await self.llm_processor.analyze_property_meaning(statements)

            # Validate with RAG
            validated_description = await self.rag_processor.validate_property_description(
                prop_id, meaning
            )

            # Update in ORKG if validation successful
            if validated_description:
                success = await self.update_property_description(
                    prop_id, validated_description
                )
                if success:
                    logger.info(f"Successfully updated property {prop_id}")
                    return {
                        "success": True,
                        "property_id": prop_id,
                        "description": validated_description,
                        "analysis": meaning
                    }

            logger.error(f"Failed to update property {prop_id}")
            return {"success": False, "property_id": prop_id}

        except Exception as e:
            logger.error(f"Error processing property {prop_id}: {e}")
            return {
                "success": False,
                "property_id": prop_id,
                "error": str(e)
            }

    async def process_property(
            self,
            property_id: str,
            sections: Dict[str, str],
            metrics: PropertyProcessingMetrics
    ) -> Optional[PropertyValue]:
        """
        Process a single property across all sections.

        Args:
            property_id: The ID of the property to process
            sections: Dictionary of section names to text content
            metrics: Metrics tracking object

        Returns:
            PropertyValue object or None if processing fails
        """
        context = ProcessingContext(property_id=property_id)
        metrics.start_phase('single_property', property_id)

        try:
            # Check cache first
            cache_key = f"property_{property_id}_sections_{hash(frozenset(sections.items()))}"
            cached_result = await self.cache.get(cache_key)

            if cached_result:
                metrics.log_cache_event(hit=True)
                return cached_result

            metrics.log_cache_event(hit=False)

            # Process each section
            section_results = await asyncio.gather(*[
                self.process_section(
                    section_name,
                    content,
                    [{'id': property_id}],
                    metrics
                )
                for section_name, content in sections.items()
            ])

            # Combine results
            combined_value = await self._combine_section_results(
                property_id,
                section_results,
                metrics
            )

            # Cache result
            if combined_value:
                await self.cache.set(cache_key, combined_value)

            metrics.end_phase('single_property', property_id)
            return combined_value

        except Exception as e:
            self.logger.error(f"Error processing property {property_id}: {e}")
            metrics.log_error('single_property', e, {'property_id': property_id})
            return None

    async def _process_property_internal(
            self,
            property_id: str,
            sections: Dict[str, str],
            metrics: PropertyProcessingMetrics
    ) -> PropertyValue:
        """Internal processing with optimizations"""

        # Process sections in parallel with semaphore for rate limiting
        semaphore = asyncio.Semaphore(
            self.config.statement_processor.processing.concurrent_updates
        )

    async def process_section(
            self,
            section_name: str,
            section_text: str,
            properties: List[Dict[str, str]],
            metrics: PropertyProcessingMetrics
    ) -> List[PropertyValue]:
        """
        Process a section for property extraction.

        Args:
            section_name: Name/identifier of the section
            section_text: Text content to process
            properties: List of properties to extract
            metrics: Metrics tracking object

        Returns:
            List of PropertyValue objects extracted from the section
        """
        metrics.start_phase(f'section_{section_name}')

        try:
            # Split section into optimal chunks
            chunks = self._split_into_optimal_chunks(section_text)

            # Process chunks with controlled concurrency
            async with asyncio.Semaphore(self.config.processing.max_workers) as sem:
                chunk_results = await asyncio.gather(*[
                    self._process_chunk(chunk, properties, sem, metrics)
                    for chunk in chunks
                ])

            # Combine chunk results
            combined_results = await self._combine_chunk_results(
                chunk_results,
                section_name,
                metrics
            )

            metrics.end_phase(f'section_{section_name}')
            return combined_results

        except Exception as e:
            self.logger.error(f"Error processing section {section_name}: {e}")
            metrics.log_error('section_processing', e, {
                'section': section_name,
                'text_length': len(section_text)
            })
            return []


    async def _process_section_property(
            self,
            property_id: str,
            section_name: str,
            section_text: str,
            metrics: PropertyProcessingMetrics
    ) -> Optional[PropertyValue]:
        """Process a property in a single section"""
        # Implementation of section processing
        pass

    async def _combine_section_values(
            self,
            property_id: str,
            values: List[PropertyValue],
            metrics: PropertyProcessingMetrics
    ) -> PropertyValue:
        """Combine property values from different sections"""
        # Implementation of value combination
        pass

    async def _process_statements_recursive(
            self,
            statements: List[Dict[str, Any]],
            depth: int,
            metrics: PropertyProcessingMetrics
    ) -> Optional[str]:
        """Process statements recursively to find stable meaning"""

        if depth >= self.config.processing.recursive_split_depth:
            return None

        try:
            chunk_size = self.config.processing.initial_chunk_size
            chunks = [statements[i:i + chunk_size] for i in range(0, len(statements), chunk_size)]

            # Process chunks in parallel
            meanings = []
            async with asyncio.Semaphore(self.config.processing.concurrent_updates) as sem:
                tasks = []
                for chunk in chunks:
                    task = asyncio.create_task(
                        self._process_chunk(chunk, sem)
                    )
                    tasks.append(task)

                chunk_results = await asyncio.gather(*tasks)
                meanings.extend(chunk_results)

            # Check meaning stability
            if self._check_meanings_similar(meanings):
                return self._combine_meanings(meanings)

            # If meanings aren't stable, recurse with smaller chunks
            return await self._process_statements_recursive(
                statements,
                depth + 1,
                metrics
            )

        except Exception as e:
            logger.error(f"Error in recursive statement processing: {e}")
            return None

    async def _check_meaning_stability(
            self,
            statements: List[Dict[str, Any]]
    ) -> bool:
        """Check if the meaning has stabilized across statements"""

        try:
            # Extract text from statements
            texts = [
                f"{s.get('subject', {}).get('label', '')} "
                f"{s.get('predicate', {}).get('label', '')} "
                f"{s.get('object', {}).get('label', '')}"
                for s in statements
            ]

            # Use sentence embeddings to check similarity
            embeddings = self.statement_processor.model.encode(texts)
            similarities = cosine_similarity(embeddings)

            # Check if similarities are above threshold
            threshold = self.config.processing.meaning_threshold
            stable = (similarities > threshold).mean() > 0.8

            return stable

        except Exception as e:
            logger.error(f"Error checking meaning stability: {e}")
            return False

    async def _update_property_info(
            self,
            prop_id: str,
            meaning: str,
            metrics: PropertyProcessingMetrics
    ) -> bool:
        """Update property info in ORKG with new meaning"""

        try:
            if not await self._ensure_token():
                return False

            # Create literal
            literal_id = await self._create_literal(
                session,
                meaning
            )
            if not literal_id:
                return False

            # Create statement
            success = await self._create_description_statement(
                session,
                prop_id,
                literal_id
            )

            metrics.add_stat('property_updated', success)
            return success

        except Exception as e:
            logger.error(f"Error updating property info: {e}")
            return False

    async def process_section(
            self,
            section_name: str,
            section_text: str,
            properties: List[Dict[str, str]],
            metrics: PropertyProcessingMetrics
    ) -> List[PropertyValue]:
        """
                Process a section for multiple properties.

                Args:
                    section_name: Name of the section being processed
                    section_text: Content of the section
                    properties: List of properties to extract
                    metrics: Metrics tracking object
        """

        start_time = datetime.now()
        metrics.start_phase('section_processing', section_name)

        try:
            # Split into optimal chunks
            chunks = self._split_into_optimal_chunks(section_text)

            # Process chunks with backpressure
            chunk_results = await self._process_chunks_with_backpressure(
                chunks,
                properties,
                metrics
            )

            # Combine results
            combined_results = await self._combine_chunk_results(
                chunk_results,
                section_name,
                metrics
            )

            # Log metrics
            duration = (datetime.now() - start_time).total_seconds()
            for result in combined_results:
                metrics.log_property_processed(
                    result.property_id,
                    section_name,
                    result.confidence,
                    result.value,
                    result.extraction_method,
                    duration
                )

            metrics.end_phase('section_processing', section_name)
            return combined_results

        except Exception as e:
            metrics.log_error('section_processing', e, {
                'section': section_name,
                'text_length': len(section_text)
            })
            return []

    async def _process_chunk(
            self,
            chunk: str,
            properties: List[Dict[str, str]],
            semaphore: asyncio.Semaphore,
            metrics: PropertyProcessingMetrics
    ) -> List[Tuple[str, PropertyValue]]:
        """
        Process a single chunk of text for property extraction.

        Args:
            chunk: Text chunk to process
            properties: Properties to extract
            semaphore: Concurrency control
            metrics: Metrics tracking object

        Returns:
            List of tuples containing chunk and extracted PropertyValue
        """
        async with semaphore:
            try:
                # Extract using LLM
                extracted_values = await self.llm_processor.analyze_section_for_properties(
                    chunk,
                    properties
                )

                results = []
                for extraction in extracted_values:
                    # Validate extraction
                    validation = await self.validate_extraction(
                        extraction['value'],
                        chunk,
                        extraction['property_id'],
                        metrics
                    )

                    if validation['confidence'] >= self.config.validation.min_confidence:
                        property_value = PropertyValue(
                            property_id=extraction['property_id'],
                            value=extraction['value'],
                            confidence=validation['confidence'],
                            sections=[],  # Will be filled during combination
                            evidence=[{
                                'text': chunk,
                                'validation': validation['explanation']
                            }],
                            extraction_method='llm',
                            validation_info=validation
                        )
                        results.append((chunk, property_value))

                return results

            except Exception as e:
                self.logger.error(f"Error processing chunk: {e}")
                metrics.log_error('chunk_processing', e)
                return []

    async def validate_extraction(
            self,
            extracted_value: str,
            context: str,
            property_id: str,
            metrics: PropertyProcessingMetrics
    ) -> Dict[str, Any]:
        """
        Validate an extracted property value.

        Args:
            extracted_value: The extracted value to validate
            context: Original context of extraction
            property_id: ID of the property
            metrics: Metrics tracking object

        Returns:
            Dictionary containing validation results
        """
        try:
            # Get property info from ORKG
            property_info = await self.orkg_integration.get_property_info(property_id)

            # Use statement processor to validate
            validation_result = await self.statement_processor.validate_statement(
                subject=context,
                predicate=property_info['label'],
                object=extracted_value
            )

            # Enhance with LLM validation
            llm_validation = await self.llm_processor.validate_extraction(
                property_info['label'],
                extracted_value,
                context
            )

            # Combine validations
            combined_confidence = (
                    validation_result['confidence'] * self.config.validation.weights.semantic +
                    llm_validation['confidence'] * self.config.validation.weights.llm
            )

            return {
                'confidence': combined_confidence,
                'semantic_score': validation_result['confidence'],
                'llm_score': llm_validation['confidence'],
                'explanation': llm_validation['explanation'],
                'validation_method': 'combined'
            }

        except Exception as e:
            self.logger.error(f"Error validating extraction: {e}")
            metrics.log_error('validation', e)
            return {
                'confidence': 0.0,
                'explanation': f"Validation failed: {str(e)}",
                'validation_method': 'failed'
            }
    async def _process_chunks_with_backpressure(
            self,
            chunks: List[str],
            properties: List[Dict[str, str]],
            metrics: PropertyProcessingMetrics
    ) -> List[List[Tuple[str, PropertyValue]]]:
        """Process chunks with backpressure control"""

        # Use semaphore to limit concurrent processing
        semaphore = asyncio.Semaphore(
            self.config.statement_processor.processing.max_workers
        )

        async def process_chunk_with_backpressure(chunk: str):
            async with semaphore:
                return await self._process_chunk(chunk, properties, metrics)

        return await asyncio.gather(*[
            process_chunk_with_backpressure(chunk)
            for chunk in chunks
        ])

    def _split_into_optimal_chunks(self, text: str) -> List[str]:
        """
        Split text into optimally sized chunks for processing.

        Args:
            text: Text to split into chunks

        Returns:
            List of text chunks
        """
        words = text.split()
        chunks = []
        current_chunk = []
        current_length = 0
        optimal_size = self.config.processing.chunk_size

        for word in words:
            word_len = len(word)

            # Check if adding word exceeds optimal size
            if current_length + word_len > optimal_size:
                if current_chunk:  # Only add if we have words
                    chunks.append(" ".join(current_chunk))
                current_chunk = [word]
                current_length = word_len
            else:
                current_chunk.append(word)
                current_length += word_len

        # Add the last chunk if it exists
        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks

    def _split_into_chunks(self, text: str) -> List[str]:
        """Split text into manageable chunks"""
        words = text.split()
        chunks = []
        current_chunk = []
        current_length = 0

        for word in words:
            word_len = len(word)
            if current_length + word_len > self.chunk_size:
                if current_chunk:  # Only add if we have words
                    chunks.append(" ".join(current_chunk))
                current_chunk = [word]
                current_length = word_len
            else:
                current_chunk.append(word)
                current_length += word_len

        if current_chunk:  # Add the last chunk
            chunks.append(" ".join(current_chunk))

        return chunks

    async def _process_chunk(
        self,
        chunk: str,
        properties: List[Dict[str, str]],
        semaphore: asyncio.Semaphore
    ) -> List[Tuple[str, PropertyValue]]:
        """Process a single chunk of text for property extraction"""
        async with semaphore:
            try:
                # Extract properties using LLM
                extractions = await self.llm_processor.analyze_section_for_properties(
                    chunk,
                    properties
                )

                results = []
                for extraction in extractions:
                    # Validate extraction
                    validation = await self.llm_processor.validate_extraction(
                        extraction['property_label'],
                        extraction['value'],
                        chunk
                    )

                    # Create PropertyValue object
                    property_value = PropertyValue(
                        property_id=extraction['property_id'],
                        value=extraction['value'],
                        confidence=validation['confidence'],
                        sections=[],  # Will be filled during combination
                        evidence=[{
                            'text': chunk,
                            'validation': validation['explanation']
                        }],
                        extraction_method='llm',
                        validation_info=validation
                    )

                    results.append((chunk, property_value))

                return results

            except Exception as e:
                logger.error(f"Error processing chunk: {e}")
                return []

    async def _combine_chunk_results(
            self,
            chunk_results: List[List[Tuple[str, PropertyValue]]],
            section_name: str,
            metrics: PropertyProcessingMetrics
    ) -> List[PropertyValue]:
        """
        Combine results from multiple chunks into unified property values.

        Args:
            chunk_results: Results from chunk processing
            section_name: Name of the section
            metrics: Metrics tracking object

        Returns:
            List of combined PropertyValue objects
        """
        try:
            # Group by property ID
            property_groups = {}

            for chunk_result in chunk_results:
                for chunk, value in chunk_result:
                    if value.property_id not in property_groups:
                        property_groups[value.property_id] = []
                    property_groups[value.property_id].append(value)

            # Combine values for each property
            combined_values = []
            for prop_id, values in property_groups.items():
                if values:
                    combined = await self._combine_property_values(
                        values,
                        section_name,
                        metrics
                    )
                    if combined:
                        combined_values.append(combined)

            return combined_values

        except Exception as e:
            self.logger.error(f"Error combining chunk results: {e}")
            metrics.log_error('chunk_combination', e)
            return []

    async def _combine_property_values(
            self,
            values: List[PropertyValue],
            section_name: str,
            metrics: PropertyProcessingMetrics
    ) -> Optional[PropertyValue]:
        """
        Combine multiple values for the same property.

        Args:
            values: List of PropertyValue objects to combine
            section_name: Name of the section
            metrics: Metrics tracking object

        Returns:
            Combined PropertyValue or None if combination fails
        """
        try:
            if not values:
                return None

            # Calculate similarities between values
            value_texts = [v.value for v in values]
            similarities = await self.statement_processor.calculate_similarities(value_texts)

            # Group similar values
            similar_groups = self._group_similar_values(
                values,
                similarities,
                self.config.similarity.property_match
            )

            # Select best group
            best_group = max(
                similar_groups,
                key=lambda g: self._calculate_group_score(g, metrics)
            )

            # Create combined value
            combined = PropertyValue(
                property_id=values[0].property_id,
                value=self._select_best_value(best_group),
                confidence=self._calculate_group_confidence(best_group),
                sections=[section_name],
                evidence=self._combine_evidence(best_group),
                extraction_method='combined',
                validation_info={
                    'group_size': len(best_group),
                    'total_values': len(values),
                    'similarity_score': self._calculate_group_similarity(best_group)
                }
            )

            metrics.semantic_matches += len(best_group) - 1
            return combined

        except Exception as e:
            self.logger.error(f"Error combining property values: {e}")
            metrics.log_error('value_combination', e)
            return values[0] if values else None

    def _group_similar_values(
                self,
                values: List[PropertyValue],
                similarities: List[List[float]],
                threshold: float
        ) -> List[List[PropertyValue]]:
            """Group similar values based on similarity matrix"""
            groups = []
            used = set()

            for i, value in enumerate(values):
                if i in used:
                    continue

                group = [value]
                used.add(i)

                for j, other in enumerate(values):
                    if j in used:
                        continue
                    if similarities[i][j] >= threshold:
                        group.append(other)
                        used.add(j)

                groups.append(group)

            return groups

    def _calculate_group_score(self, group: List[PropertyValue]) -> float:
            """Calculate overall score for a group of values"""
            return (
                    sum(v.confidence for v in group) / len(group) * 0.6 +  # Average confidence
                    len(group) / 10 * 0.4  # Size factor (normalized)
            )

    def _select_best_value(self, group: List[PropertyValue]) -> str:
            """Select the best value from a group"""
            return max(group, key=lambda v: v.confidence).value

    def _calculate_group_confidence(self, group: List[PropertyValue]) -> float:
            """Calculate combined confidence for a group"""
            confidences = [v.confidence for v in group]
            return sum(confidences) / len(confidences)

    def _combine_evidence(self, group: List[PropertyValue]) -> List[Dict[str, str]]:
            """Combine evidence from multiple values"""
            all_evidence = []
            for value in group:
                all_evidence.extend(value.evidence)
            return all_evidence

    def _calculate_group_similarity(self, group: List[PropertyValue]) -> float:
            """Calculate average similarity within a group"""
            if len(group) < 2:
                return 1.0

            values = [v.value for v in group]
            similarities = []
            for i in range(len(values)):
                for j in range(i + 1, len(values)):
                    similarity = self.statement_processor.calculate_text_similarity(
                        values[i], values[j]
                    )
                    similarities.append(similarity)

            return sum(similarities) / len(similarities)


class OptimizedPropertyProcessor(PropertyProcessor):
    def __init__(self, config):
        super().__init__(config)
        self.optimization_manager = OptimizationManager(config)
        self.parallel_threshold = 5  # Minimum items for parallel processing

    async def process_properties(self, *args, **kwargs):
        """Optimized property processing"""
        async with self.optimization_manager.rate_limit(
            'process_properties',
            max_calls=100,
            time_window=60
        ):
            return await super().process_properties(*args, **kwargs)

    async def _process_chunk(self, chunk: List[Dict], *args, **kwargs):
        """Optimized chunk processing"""
        if len(chunk) < self.parallel_threshold:
            return await self._process_sequential(chunk, *args, **kwargs)
        return await self._process_parallel(chunk, *args, **kwargs)

    @async_cache(ttl=3600)
    async def _process_single_property(self, *args, **kwargs):
        """Cached single property processing"""
        return await super()._process_single_property(*args, **kwargs)