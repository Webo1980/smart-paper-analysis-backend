import time
import logging
import aiohttp
import asyncio
from typing import Optional, Dict


class SessionManager:
    """
    Manages HTTP session lifecycle and health checks for maintaining stable connections.

    This class handles session creation, health monitoring, and automatic recovery
    for long-running HTTP connections. It includes features like connection pooling,
    health checks, and automatic session recovery.
    """

    def __init__(self, host: str, timeout: int = 30, max_retries: int = 3):
        """
        Initialize the session manager.

        Args:
            host: Base URL for the API
            timeout: Request timeout in seconds
            max_retries: Maximum number of retry attempts
        """
        self.host = host
        self.timeout = aiohttp.ClientTimeout(total=timeout)
        self.max_retries = max_retries
        self.session = None
        self.connector = None
        self.last_health_check = 0
        self.health_check_interval = 60  # Check connection every 60 seconds

    async def get_session(self) -> aiohttp.ClientSession:
        """Get or create a healthy session with automatic health checks."""
        if not self.session or self.session.closed:
            await self._create_session()
        elif time.time() - self.last_health_check > self.health_check_interval:
            if not await self._check_session_health():
                await self._create_session()
        return self.session

    async def _create_session(self):
        """Create a new session with optimized settings."""
        if self.connector and not self.connector.closed:
            await self.connector.close()

        self.connector = aiohttp.TCPConnector(
            limit=10,  # Connection pool size
            force_close=False,
            enable_cleanup_closed=True,
            keepalive_timeout=60,
            ssl=False  # Disable SSL verification if needed
        )

        self.session = aiohttp.ClientSession(
            connector=self.connector,
            timeout=self.timeout,
            headers={
                'Connection': 'keep-alive',
                'Keep-Alive': 'timeout=60, max=1000'
            }
        )
        self.last_health_check = time.time()

    async def _check_session_health(self) -> bool:
        """
        Check if the current session is healthy.

        Returns:
            bool: True if session is healthy, False otherwise
        """
        try:
            async with self.session.get(f"{self.host}/api/health", timeout=5) as response:
                return response.status == 200
        except Exception:
            return False

    async def make_request(self, url: str, retries: int = None) -> Optional[Dict]:
        """
        Make an HTTP request with automatic retry and session recovery.

        Args:
            url: The URL to make the request to
            retries: Number of retry attempts (defaults to self.max_retries)

        Returns:
            Optional[Dict]: JSON response if successful, None otherwise

        Raises:
            ConnectionError: If all retry attempts fail
        """
        retries = retries or self.max_retries

        for attempt in range(retries):
            try:
                session = await self.get_session()
                async with session.get(url) as response:
                    if response.status == 429:  # Rate limit
                        retry_after = int(response.headers.get('Retry-After', '5'))
                        await asyncio.sleep(retry_after)
                        continue

                    response.raise_for_status()
                    return await response.json()

            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                logging.error(f"Connection error on attempt {attempt + 1}: {str(e)}")
                await asyncio.sleep(1 * (2 ** attempt))  # Exponential backoff
                await self._create_session()  # Force session refresh

            except Exception as e:
                logging.error(f"Unexpected error: {str(e)}")
                raise

        raise ConnectionError(f"Failed to connect after {retries} attempts")

    async def close(self):
        """Clean up resources by closing session and connector."""
        if self.session and not self.session.closed:
            await self.session.close()
        if self.connector and not self.connector.closed:
            await self.connector.close()