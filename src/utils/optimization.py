import functools
import time
import asyncio
from typing import Any, Callable, Dict, Optional
from cachetools import TTLCache, LRUCache
import logging

logger = logging.getLogger(__name__)


class OptimizationManager:
    """Manages optimization features like caching and rate limiting"""

    def __init__(self, config: Dict):
        self.config = config

        # Get cache settings from config dictionary
        cache_config = self.config.get('statement_processor', {}).get('cache', {})
        self.memory_cache = TTLCache(
            maxsize=cache_config.get('max_size', 1000),
            ttl=cache_config.get('statement_ttl', 3600)
        )
        self.result_cache = LRUCache(
            maxsize=cache_config.get('max_size', 1000)
        )
        self._rate_limiters = {}

        # Get processing settings from config dictionary
        processing_config = self.config.get('statement_processor', {}).get('property_processing', {})
        self.max_workers = processing_config.get('max_workers', 4)
        self.batch_size = processing_config.get('update', {}).get('batch_size', 50)
        self.backpressure_limit = processing_config.get('backpressure_limit', 10)

    def _get_config_value(self, key_path: str, default: Any = None) -> Any:
        """Safely get nested dictionary value using dot notation"""
        current = self.config
        for key in key_path.split('.'):
            if isinstance(current, dict):
                current = current.get(key, {})
            else:
                return default
        return current if current != {} else default

    async def rate_limit(
            self,
            key: str,
            max_calls: Optional[int] = None,
            time_window: Optional[float] = None
    ):
        """Rate limiting for API calls"""
        if max_calls is None:
            max_calls = self._get_config_value(
                'optimization.rate_limiting.max_calls',
                default=10
            )
        if time_window is None:
            time_window = self._get_config_value(
                'optimization.rate_limiting.time_window',
                default=60
            )

        if key not in self._rate_limiters:
            self._rate_limiters[key] = {
                'calls': [],
                'max_calls': max_calls,
                'time_window': time_window
            }

        limiter = self._rate_limiters[key]
        current_time = time.time()

        # Remove old calls
        limiter['calls'] = [
            t for t in limiter['calls']
            if current_time - t < time_window
        ]

        if len(limiter['calls']) >= max_calls:
            wait_time = limiter['calls'][0] + time_window - current_time
            if wait_time > 0:
                await asyncio.sleep(wait_time)

        limiter['calls'].append(current_time)

    def get_cache_settings(self) -> Dict[str, Any]:
        """Get current cache settings"""
        return {
            'memory_cache_size': len(self.memory_cache),
            'result_cache_size': len(self.result_cache),
            'max_size': self.memory_cache.maxsize,
            'ttl': self.memory_cache.ttl,
        }

    def get_processing_settings(self) -> Dict[str, Any]:
        """Get current processing settings"""
        return {
            'max_workers': self.max_workers,
            'batch_size': self.batch_size,
            'backpressure_limit': self.backpressure_limit
        }


def async_cache(ttl: int = 3600, max_size: int = 1000):
    """Caching decorator for async functions"""
    cache = TTLCache(maxsize=max_size, ttl=ttl)

    def decorator(func):
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            # Create cache key from arguments
            key = str(args) + str(sorted(kwargs.items()))

            # Check cache
            if key in cache:
                return cache[key]

            # Execute function
            result = await func(*args, **kwargs)
            cache[key] = result
            return result

        return wrapper

    return decorator


def batch_processor(batch_size: int = 10):
    """Decorator for processing items in batches"""

    def decorator(func):
        @functools.wraps(func)
        async def wrapper(self, items, *args, **kwargs):
            results = []
            for i in range(0, len(items), batch_size):
                batch = items[i:i + batch_size]
                batch_result = await func(self, batch, *args, **kwargs)
                results.extend(batch_result)
            return results

        return wrapper

    return decorator