import re


def clean_abstract(abstract: str) -> str:
    """Clean and normalize abstract text."""
    if not abstract:
        return ""

    # Remove XML/JATS tags
    cleaned = re.sub(r'<[^>]+>', ' ', abstract)

    # Remove section titles
    cleaned = re.sub(r'Background|Results|Conclusion|Abstract', '', cleaned)

    # Normalize whitespace
    cleaned = ' '.join(cleaned.split())

    return cleaned.strip()