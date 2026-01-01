import os
import glob
import re
from typing import Dict, List, Optional, Union
import logging
from dataclasses import dataclass


@dataclass
class ContentAnalysisResult:
    sections: List[Dict]
    images: List[Dict]
    tables: List[Dict]


class ContentAnalyzer:
    def __init__(self, tables_dir: str = "tables", images_dir: str = "images"):
        self.tables_dir = tables_dir
        self.images_dir = images_dir

    def analyze_content(self, text_sections: Dict[str, str]) -> ContentAnalysisResult:
        """
        Analyze content using provided text sections and return structured results

        Args:
            text_sections: Dictionary of section name to section content
        """
        try:
            # Process sections
            processed_sections = self._analyze_sections(text_sections)

            # Get images from disk
            processed_images = self._get_processed_images()

            # Get tables from disk
            processed_tables = self._get_processed_tables()

            return ContentAnalysisResult(
                sections=processed_sections,
                images=processed_images,
                tables=processed_tables
            )

        except Exception as e:
            logging.error(f"Error in content analysis: {str(e)}")
            return ContentAnalysisResult(sections=[], images=[], tables=[])

    def _analyze_sections(self, sections: Dict[str, str]) -> List[Dict]:
        """Analyze text sections and their content"""
        processed_sections = []

        for section_name, content in sections.items():
            # Skip reference sections
            if section_name.lower() in ['references', 'bibliography']:
                continue

            # Count paragraphs (non-empty lines)
            paragraphs = [p for p in content.split('\n') if p.strip()]

            processed_sections.append({
                "name": section_name,
                "count": len(paragraphs),
                "processed": True,  # Can be updated based on actual processing status
                "size": len(content)  # Add content size in characters
            })

        return processed_sections

    def _get_processed_images(self) -> List[Dict]:
        """Get list of processed images from images directory"""
        try:
            if not os.path.exists(self.images_dir):
                logging.warning(f"Images directory {self.images_dir} does not exist")
                return []

            image_files = glob.glob(os.path.join(self.images_dir, "*.*"))
            processed_images = []

            for idx, image_path in enumerate(sorted(image_files), 1):
                base_name = os.path.basename(image_path)
                # Extract caption from filename (assuming format like "Image_1.png")
                caption_match = re.match(r'Image[_\s](\d+)', base_name, re.IGNORECASE)
                caption = f"Figure {caption_match.group(1)}" if caption_match else f"Figure {idx}"

                # Get file size
                try:
                    file_size = os.path.getsize(image_path)
                except OSError:
                    file_size = 0

                processed_images.append({
                    "id": idx,
                    "caption": caption,
                    "path": image_path,
                    "size": file_size,
                    "processed": os.path.exists(image_path)
                })

            return processed_images

        except Exception as e:
            logging.error(f"Error processing images: {str(e)}")
            return []

    def _get_processed_tables(self) -> List[Dict]:
        """Get list of processed tables from tables directory"""
        try:
            if not os.path.exists(self.tables_dir):
                logging.warning(f"Tables directory {self.tables_dir} does not exist")
                return []

            table_files = glob.glob(os.path.join(self.tables_dir, "*.csv"))
            processed_tables = []

            for idx, table_path in enumerate(sorted(table_files), 1):
                base_name = os.path.basename(table_path)
                # Extract caption from filename (assuming format like "Table_1.csv")
                caption_match = re.match(r'Table[_\s](\d+)', base_name, re.IGNORECASE)
                caption = f"Table {caption_match.group(1)}" if caption_match else f"Table {idx}"

                # Get file size
                try:
                    file_size = os.path.getsize(table_path)
                except OSError:
                    file_size = 0

                processed_tables.append({
                    "id": idx,
                    "caption": caption,
                    "path": table_path,
                    "size": file_size,
                    "processed": os.path.exists(table_path)
                })

            return processed_tables

        except Exception as e:
            logging.error(f"Error processing tables: {str(e)}")
            return []