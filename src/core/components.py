from src.data_extraction.text_extractor import TextParser
from src.data_extraction.crossref_extractor import CrossrefMetadataExtractor
from src.config_loader import config
text_parser = TextParser(config)
crossref_extractor = CrossrefMetadataExtractor()