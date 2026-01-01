# text_extractor.py
import re
import logging
import requests
from typing import Dict, Any
from bs4 import BeautifulSoup


class SectionExtractor:
    def __init__(self, config):
        """
        Section extraction with configurable include/exclude sections
        """
        self.logger = logging.getLogger(__name__)
        paper_sections = config.get('paper_sections', {})
        self.include_sections = set(paper_sections.get('include', []))
        self.exclude_sections = set(paper_sections.get('exclude', []))

        # Reference keywords to skip
        self.reference_keywords = ['references', 'bibliography', 'works cited']

    def _is_reference_section(self, section_name: str) -> bool:
        """
        Check if the section name is a reference section
        """
        return any(keyword in section_name.lower() for keyword in self.reference_keywords)

    def extract_sections(self, soup: BeautifulSoup) -> Dict[str, str]:
        """
        Extract text sections from BeautifulSoup object
        """
        self.logger.info("Extracting text from HTML")
        sections = {}
        current_section = "Abstract"
        current_paragraphs = []

        # Find and process all headings and paragraphs
        for element in soup.find_all(['h1', 'h2', 'h3', 'p']):
            if element.name in ['h1', 'h2', 'h3']:
                # Save previous section if exists
                if current_paragraphs:
                    sections[current_section] = "\n".join(current_paragraphs).strip()
                    current_paragraphs = []

                # Get section name and clean it
                section_name = element.text.strip()

                # Skip reference sections
                if self._is_reference_section(section_name):
                    self.logger.info(f"Skipping reference section: {section_name}")
                    current_section = None
                    continue

                # Check against include sections if configured
                if not self.include_sections or section_name in self.include_sections:
                    current_section = section_name
                else:
                    current_section = None

            # Add paragraph text to current section
            elif element.name == 'p' and current_section is not None:
                # Clean paragraph text
                para_text = element.text.strip()
                if para_text:
                    current_paragraphs.append(para_text)

        # Save last section
        if current_paragraphs and current_section:
            sections[current_section] = "\n".join(current_paragraphs).strip()

        # Clean up sections, removing empty ones
        sections = {k: v for k, v in sections.items() if v.strip()}

        self.logger.info(f"Extracted {len(sections)} sections")
        return sections

    async def parse_article(self, url: str) -> Dict[str, Any]:
        """
        Fetch and parse article sections
        """
        # Fetch HTML content
        response = requests.get(url, timeout=10)
        response.raise_for_status()

        # Parse HTML
        soup = BeautifulSoup(response.text, 'html.parser')

        # Remove script, style, and other non-content elements
        for script in soup(["script", "style"]):
            script.decompose()

        # Extract sections
        text_sections = self.extract_sections(soup)

        # Return in the expected format
        return {
            "metadata": self._extract_metadata(soup),
            "text_sections": text_sections
        }

    def _extract_metadata(self, soup: BeautifulSoup) -> Dict[str, Any]:
        """
        Extract basic metadata from the HTML
        """
        metadata = {}
        try:
            # Try to extract common metadata
            metadata['title'] = self._get_meta_content(soup, 'citation_title')
            metadata['authors'] = self._get_meta_content(soup, 'citation_author', multiple=True)
            metadata['abstract'] = self._get_meta_content(soup, 'description') or self._get_meta_content(soup,
                                                                                                         'citation_abstract')
            metadata['doi'] = self._get_meta_content(soup, 'citation_doi')
            metadata['journal'] = self._get_meta_content(soup, 'citation_journal_title')
            metadata['pub_date'] = self._get_meta_content(soup, 'citation_publication_date')
        except Exception as e:
            self.logger.error(f"Error extracting metadata: {e}")

        return metadata

    def _get_meta_content(self, soup, name, multiple=False):
        """
        Helper method to extract metadata content
        """
        if multiple:
            elements = soup.find_all('meta', attrs={'name': name})
            return [element['content'] for element in elements if element.get('content')]
        else:
            element = soup.find('meta', attrs={'name': name})
            return element['content'] if element and element.get('content') else None