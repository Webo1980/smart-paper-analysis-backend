import aiohttp
import logging
from src.config_loader import config


class CrossrefMetadataExtractor:
    def __init__(self):
        self.api_url = config.crossref_api_url
        self.logger = logging.getLogger(__name__)

    async def get_metadata(self, doi):
        """
        Retrieve metadata for a given DOI using the Crossref API.
        """
        url = f"{self.api_url}/{doi}"
        headers = {'Accept': 'application/json'}

        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, headers=headers) as response:
                    if response.status == 200:
                        data = await response.json()
                        return self._parse_metadata(data)
                    else:
                        self.logger.error(f"Failed to retrieve metadata for DOI {doi}. Status: {response.status}")
                        return None
        except Exception as e:
            self.logger.error(f"Error fetching metadata for DOI {doi}: {str(e)}")
            return None

    def _parse_metadata(self, data):
        """
        Parse the JSON response from Crossref and extract relevant metadata.
        """
        message = data.get('message', {})
        return {
            'title': message.get('title', [None])[0],
            'authors': [author.get('family', '') + ', ' + author.get('given', '')
                        for author in message.get('author', [])],
            'published_date': message.get('published-print', {}).get('date-parts', [[None]])[0][0],
            'doi': message.get('DOI'),
            'journal': message.get('container-title', [None])[0],
            'abstract': message.get('abstract'),
            'keywords': message.get('subject', []),
            'url': message.get('URL'),
        }