# src/utils/caching.py

from typing import Any, Optional, Callable
import asyncio
from datetime import datetime, timedelta
import pickle
import logging
from functools import wraps
from cachetools import TTLCache, LRUCache

logger = logging.getLogger(__name__)


class PropertyCache:
    """
    Multi-level caching system for property processing
    """

    def __init__(self, config):
        self.memory_cache = TTLCache(
            maxsize=config.statement_processor.cache.max_size,
            ttl=config.statement_processor.cache.statement_ttl
        )
        self.results_cache = LRUCache(
            maxsize=config.statement_processor.cache.max_size
        )
        self.config = config

    async def get_or_compute(
            self,
            key: str,
            compute_func: Callable,
            metrics: 'PropertyProcessingMetrics',
            ttl: int = None
    ) -> Any:
        """Get from cache or compute and cache result"""
        try:
            # Check memory cache first
            if key in self.memory_cache:
                metrics.log_cache_event(hit=True)
                return self.memory_cache[key]

            metrics.log_cache_event(hit=False)

            # Compute value
            value = await compute_func()

            # Cache the result
            self.memory_cache[key] = value

            return value

        except Exception as e:
            logger.error(f"Cache error for key {key}: {e}")
            return await compute_func()