import logging

# Define the schemas for different research domains
SCHEMAS = {
    "Physics": {
        "Equations": ["Mathematical Formulas", "Physical Constants"],
        "Experimental Setups": ["Apparatus Descriptions", "Experimental Conditions"],
        "Particle Data": ["Particle Properties", "Collision Data"],
        "Theoretical Models": ["Quantum Mechanics", "Relativity"]
    },
    "Chemistry": {
        "Chemical Formulas": ["Molecular Structures", "Compound Properties"],
        "Reaction Mechanisms": ["Reaction Steps", "Catalysts"],
        "Spectra": ["NMR Data", "Mass Spectrometry"],
        "Thermodynamic Data": ["Enthalpy Values", "Entropy Changes"]
    },
    "Biology": {
        "Genetic Sequences": ["DNA Sequences", "Protein Structures"],
        "Taxonomies": ["Species Classifications", "Phylogenetic Trees"],
        "Cellular Images": ["Microscopy Data", "Cell Component Labeling"],
        "Ecological Data": ["Population Statistics", "Habitat Descriptions"]
    },
    "Earth Sciences": {
        "Geological Maps": ["Stratigraphic Columns", "Fault Lines"],
        "Core Samples": ["Sediment Analysis", "Fossil Records"],
        "Climate Data": ["Temperature Records", "Precipitation Patterns"],
        "Geophysical Measurements": ["Seismic Data", "Magnetic Field Readings"]
    },
    "Psychology": {
        "Psychometric Scales": ["Personality Inventories", "Intelligence Tests"],
        "Behavioral Data": ["Reaction Times", "Task Performance"],
        "Cognitive Test Results": ["Memory Assessments", "Attention Measures"],
        "Neuroimaging Data": ["fMRI Scans", "EEG Recordings"]
    },
    # Add more domains and their schemas as needed
}

# Define a default schema
default_schema = {
    "title": "Generic Research Paper",
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "authors": {"type": "array", "items": {"type": "string"}},
        "abstract": {"type": "string"},
        "keywords": {"type": "array", "items": {"type": "string"}},
        "introduction": {"type": "string"},
        "methodology": {"type": "string"},
        "results": {"type": "string"},
        "discussion": {"type": "string"},
        "conclusion": {"type": "string"},
        "references": {"type": "array", "items": {"type": "string"}}
    },
    "required": ["title", "authors", "abstract"]
}

def get_schema_for_field(field):
    """
    Retrieve the schema for a given research field.
    If the exact field is not found, it returns the schema for the closest matching field.
    If no match is found or the input is not a string, it returns the default schema.
    """
    if not isinstance(field, str):
        logging.warning(f"Received non-string field: {field}. Using default schema.")
        return default_schema

    field = field.lower()
    for domain, schema in SCHEMAS.items():
        if field in domain.lower():
            return schema

    # If no exact match, return the first schema as a default
    logging.info(f"No specific schema found for field: {field}. Using default schema.")
    return default_schema
