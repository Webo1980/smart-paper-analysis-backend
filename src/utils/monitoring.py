import json
import time
import logging
from collections import defaultdict
from typing import Dict, Any, List, Set, Optional
from dataclasses import dataclass, field
from datetime import datetime

logger = logging.getLogger(__name__)
@dataclass
class ProcessingMetrics:
    start_time: float = field(default_factory=time.time)
    end_time: float = None
    section_timings: Dict[str, float] = field(default_factory=dict)
    processing_stats: Dict[str, Any] = field(default_factory=dict)

    def add_timing(self, section: str, duration: float):
        self.section_timings[section] = duration

    def complete(self):
        self.end_time = time.time()

    @property
    def total_duration(self) -> float:
        return self.end_time - self.start_time if self.end_time else time.time() - self.start_time


@dataclass
class PropertyProcessingMetrics:
    """
    Comprehensive metrics for property processing with detailed tracking
    and performance monitoring capabilities.
    """
    # Basic metrics
    start_time: float = field(default_factory=time.time)
    end_time: float = None
    sections_processed: int = 0
    properties_found: int = 0
    semantic_matches: int = 0

    # Add sections tracking
    sections: Set[str] = field(default_factory=set)
    processing_timestamps: Dict[str, datetime] = field(default_factory=dict)
    stats: Dict[str, Any] = field(default_factory=dict)

    # Detailed tracking
    section_timings: Dict[str, float] = field(default_factory=dict)
    property_timings: Dict[str, Dict[str, float]] = field(default_factory=lambda: defaultdict(dict))
    extraction_stats: Dict[str, Dict[str, Any]] = field(default_factory=lambda: defaultdict(dict))

    # Property-specific metrics
    property_coverage: Dict[str, Set[str]] = field(default_factory=lambda: defaultdict(set))
    confidence_scores: Dict[str, List[float]] = field(default_factory=lambda: defaultdict(list))
    value_frequencies: Dict[str, Dict[str, int]] = field(default_factory=lambda: defaultdict(lambda: defaultdict(int)))

    # Error tracking
    errors: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[Dict[str, Any]] = field(default_factory=list)

    # Cache performance
    cache_hits: int = 0
    cache_misses: int = 0

    # Processing details
    processing_phases: Dict[str, Dict[str, float]] = field(default_factory=lambda: defaultdict(dict))
    memory_usage: List[Dict[str, Any]] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)

    def add_stat(self, key: str, value: Any):
        """Add a statistic"""
        self.stats[key] = value
        logger.debug(f"Added stat {key}: {value}")
    def log_section_processed(self, section_name: str):
        """Log when a section is processed"""
        self.sections_processed += 1
        self.sections.add(section_name)
        self.processing_timestamps[section_name] = datetime.now()

        if 'section_stats' not in self.stats:
            self.stats['section_stats'] = {}

        self.stats['section_stats'][section_name] = {
            'processed_at': self.processing_timestamps[section_name].isoformat(),
            'order': len(self.sections)
        }

    def add_property_metrics(
            self,
            property_id: str,
            section: str,
            extraction_info: Dict[str, Any]
    ):
        """Add comprehensive property metrics"""
        try:
            # Update basic counts
            self.properties_found += 1

            # Update property coverage
            if property_id not in self.property_coverage:
                self.property_coverage[property_id] = set()
            self.property_coverage[property_id].add(section)

            # Update confidence scores
            confidence = extraction_info.get('confidence', 0.0)
            if property_id not in self.confidence_scores:
                self.confidence_scores[property_id] = []
            self.confidence_scores[property_id].append(confidence)

            # Update value frequencies
            value = extraction_info.get('value', '')
            self.value_frequencies[property_id][value] += 1

            # Add to extraction stats
            if property_id not in self.extraction_stats:
                self.extraction_stats[property_id] = {}
            self.extraction_stats[property_id][section] = {
                'timestamp': datetime.now().isoformat(),
                'confidence': confidence,
                'has_evidence': bool(extraction_info.get('evidence')),
                'extraction_method': extraction_info.get('method', 'unknown')
            }

        except Exception as e:
            logger.error(f"Error adding property metrics: {e}")
            self.log_error('property_metrics', e, {
                'property_id': property_id,
                'section': section
            })
    def start_phase(self, phase_name: str, property_id: Optional[str] = None):
        """Start timing a processing phase"""
        key = f"{phase_name}_{property_id}" if property_id else phase_name
        self.processing_phases[key]['start'] = time.time()

    def end_phase(self, phase_name: str, property_id: Optional[str] = None):
        """End timing a processing phase"""
        key = f"{phase_name}_{property_id}" if property_id else phase_name
        if 'start' in self.processing_phases[key]:
            duration = time.time() - self.processing_phases[key]['start']
            self.processing_phases[key]['duration'] = duration
            logger.debug(f"Phase {key} completed in {duration:.2f}s")

    def log_property_processed(
            self,
            property_id: str,
            section_name: str,
            confidence: float,
            value: str,
            extraction_method: str,
            duration: float
    ):
        """Log comprehensive metrics for a processed property"""
        # Update basic counts
        self.properties_found += 1
        self.property_coverage[property_id].add(section_name)
        self.confidence_scores[property_id].append(confidence)

        # Track value frequencies
        self.value_frequencies[property_id][value] += 1

        # Record timing
        self.property_timings[property_id][section_name] = duration

        # Update extraction stats
        self.extraction_stats[property_id][section_name] = {
            'method': extraction_method,
            'confidence': confidence,
            'timestamp': datetime.now().isoformat(),
            'duration': duration
        }

        logger.debug(
            f"Property {property_id} processed in section {section_name} "
            f"with confidence {confidence:.2f}"
        )

    def log_error(self, component: str, error: Exception, context: Dict[str, Any] = None):
        """Log an error with context"""
        error_info = {
            'component': component,
            'error': str(error),
            'timestamp': datetime.now().isoformat(),
            'context': context or {}
        }
        self.errors.append(error_info)

    def log_warning(self, component: str, message: str, context: Dict[str, Any] = None):
        """Log a warning with context"""
        warning_info = {
            'component': component,
            'message': message,
            'timestamp': datetime.now().isoformat(),
            'context': context or {}
        }
        self.warnings.append(warning_info)
        logger.warning(f"Warning in {component}: {message}")

    def log_cache_event(self, hit: bool):
        """Log cache hit/miss"""
        if hit:
            self.cache_hits += 1
        else:
            self.cache_misses += 1

    def get_property_summary(self, property_id: str) -> Dict[str, Any]:
        """Get detailed summary for a specific property"""
        confidences = self.confidence_scores.get(property_id, [])
        sections = self.property_coverage.get(property_id, set())
        timings = self.property_timings.get(property_id, {})

        return {
            'sections_covered': len(sections),
            'total_extractions': len(confidences),
            'average_confidence': sum(confidences) / len(confidences) if confidences else 0,
            'average_processing_time': sum(timings.values()) / len(timings) if timings else 0,
            'unique_values': len(self.value_frequencies.get(property_id, {})),
            'most_common_value': max(
                self.value_frequencies.get(property_id, {}).items(),
                key=lambda x: x[1],
                default=(None, 0)
            )[0]
        }

    def get_summary(self) -> Dict[str, Any]:
        """Get comprehensive processing summary"""
        return {
            'duration': self.total_duration,
            'sections_processed': self.sections_processed,
            'sections': list(self.sections),  # Convert set to list for JSON serialization
            'properties_found': self.properties_found,
            'semantic_matches': self.semantic_matches,
            'error_count': len(self.errors),
            'warning_count': len(self.warnings),
            'cache_performance': {
                'hits': self.cache_hits,
                'misses': self.cache_misses,
                'hit_ratio': self.cache_hits / (self.cache_hits + self.cache_misses) if (
                                                                                                    self.cache_hits + self.cache_misses) > 0 else 0
            },
            'property_summaries': {
                prop_id: self.get_property_summary(prop_id)
                for prop_id in self.property_coverage.keys()
            },
            'phase_timings': dict(self.processing_phases),
            'section_stats': self.stats.get('section_stats', {}),
            'average_confidence': sum(
                score for scores in self.confidence_scores.values() for score in scores
            ) / sum(len(scores) for scores in self.confidence_scores.values()) if self.confidence_scores else 0
        }

    @property
    def total_duration(self) -> float:
        """Get total processing duration"""
        return self.end_time - self.start_time if self.end_time else time.time() - self.start_time

    def save_to_file(self, filename: str):
        """Save metrics to JSON file"""
        try:
            # Convert sets to lists for JSON serialization
            data = self.get_summary()
            for prop_id in data['property_summaries']:
                if 'sections_covered' in data['property_summaries'][prop_id]:
                    data['property_summaries'][prop_id]['sections_covered'] = list(
                        data['property_summaries'][prop_id]['sections_covered']
                    )

            with open(filename, 'w') as f:
                json.dump(data, f, indent=2)
            logger.info(f"Metrics saved to {filename}")
        except Exception as e:
            logger.error(f"Failed to save metrics: {e}")