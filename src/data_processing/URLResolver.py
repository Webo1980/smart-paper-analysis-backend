# src/data_processing/URLResolver.py
from typing import Optional, Dict, Tuple
import re
import logging
import aiohttp
from urllib.parse import urlparse
from src.config_loader import config

logger = logging.getLogger(__name__)


class URLResolver:
    DOI_PATTERN = re.compile(r'10.\d{4,9}/[-._;()/:\w]+')

    def __init__(self):
        self.crossref_api_url = config.crossref_api_url
        self.logger = logging.getLogger(__name__)

    async def resolve_source(self, source: str) -> Tuple[Optional[str], Optional[Dict]]:
        """
        Resolves a source (URL or DOI) to an accessible URL and metadata.
        Returns a tuple of (resolved_url, metadata).
        """
        try:
            # Clean and validate the source
            source = source.strip()

            # Check if it's a DOI
            if self._is_doi(source):
                return await self._handle_doi(source)

            # Check if it's a URL
            if self._is_url(source):
                is_accessible = await self._check_url_accessibility(source)
                if is_accessible:
                    return source, None

            # Try to extract DOI from URL
            doi = self._extract_doi_from_url(source)
            if doi:
                return await self._handle_doi(doi)

            # If all else fails, try CrossRef search
            return await self._search_crossref(source)

        except Exception as e:
            self.logger.error(f"Error resolving source {source}: {str(e)}")
            raise ValueError(f"Unable to resolve source: {str(e)}")

    def _is_doi(self, source: str) -> bool:
        """Check if the source is a DOI."""
        return bool(self.DOI_PATTERN.match(source))

    def _is_url(self, source: str) -> bool:
        """Check if the source is a URL."""
        try:
            result = urlparse(source)
            return all([result.scheme, result.netloc])
        except Exception:
            return False

    def _extract_doi_from_url(self, url: str) -> Optional[str]:
        """Extract DOI from a URL if present."""
        match = self.DOI_PATTERN.search(url)
        return match.group(0) if match else None

    async def _check_url_accessibility(self, url: str) -> bool:
        """Check if a URL is accessible."""
        try:
            async with aiohttp.ClientSession() as session:
                async with session.head(url, allow_redirects=True) as response:
                    return response.status == 200
        except Exception as e:
            self.logger.warning(f"URL accessibility check failed for {url}: {str(e)}")
            return False

    async def _handle_doi(self, doi: str) -> Tuple[Optional[str], Optional[Dict]]:
        """Handle DOI resolution and metadata retrieval."""
        try:
            metadata = await self._get_crossref_metadata(doi)
            if metadata and metadata.get('url'):
                return metadata['url'], metadata

            # Fallback to DOI.org URL if CrossRef URL is not available
            doi_url = f"https://doi.org/{doi}"
            is_accessible = await self._check_url_accessibility(doi_url)
            if is_accessible:
                return doi_url, metadata

            raise ValueError(f"Unable to resolve DOI: {doi}")

        except Exception as e:
            self.logger.error(f"Error handling DOI {doi}: {str(e)}")
            raise

    async def _get_crossref_metadata(self, doi: str) -> Optional[Dict]:
        """Retrieve metadata from CrossRef API."""
        url = f"{self.crossref_api_url}/{doi}"
        headers = {'Accept': 'application/json'}

        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, headers=headers) as response:
                    if response.status == 200:
                        data = await response.json()
                        return self._parse_metadata(data)
                    else:
                        self.logger.error(f"CrossRef API error for DOI {doi}. Status: {response.status}")
                        return None
        except Exception as e:
            self.logger.error(f"Error fetching CrossRef metadata: {str(e)}")
            return None

    def _parse_metadata(self, data: Dict) -> Dict:
        """Parse CrossRef API response."""
        message = data.get('message', {})
        return {
            'doi': message.get('DOI'),
            'url': message.get('URL'),
        }

    async def _search_crossref(self, query: str) -> Tuple[Optional[str], Optional[Dict]]:
        """Search CrossRef for a paper and return its URL and metadata."""
        search_url = f"{self.crossref_api_url}/works"
        params = {
            'query': query,
            'rows': 1
        }

        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(search_url, params=params) as response:
                    if response.status == 200:
                        data = await response.json()
                        items = data.get('message', {}).get('items', [])
                        if items:
                            metadata = self._parse_metadata({'message': items[0]})
                            if metadata and metadata.get('url'):
                                return metadata['url'], metadata

            raise ValueError(f"No matching paper found for: {query}")

        except Exception as e:
            self.logger.error(f"Error searching CrossRef: {str(e)}")
            raise