# src/config_loader.py
import yaml
import os
from orkg import ORKG, Hosts

class ConfigLoader:
    def __init__(self):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(script_dir, '..', 'config', 'config.yaml')

        with open(config_path, 'r') as config_file:
            self.config_data = yaml.safe_load(config_file)

        self.orkg = self.config_data.get('orkg', {})
        self._similarity_threshold = self.orkg.get('similarity_threshold', 0.5)  # Use a private attribute
        self.huggingface = self.config_data.get('huggingface', {})
        self.crossref = self.config_data.get('crossref', {})
        self.sparql = self.config_data.get('sparql', {})
        self.github = self.config_data.get('github', {})
        self.local = self.config_data.get('local', {})
        self.server = self.config_data.get('server', {})

        # Add statement processor configuration
        self.statement_processor = self.config_data.get('statement_processor', {})

        # Ensure the image and table directories exist
        self.image_dir = os.path.join(script_dir, self.local.get('image_dir', 'images'))
        self.tables_dir = os.path.join(script_dir, self.local.get('tables_dir', 'tables'))
        os.makedirs(self.image_dir, exist_ok=True)
        os.makedirs(self.tables_dir, exist_ok=True)

    def get(self, key, default=None):
        return getattr(self, key, default)

    def __getitem__(self, key):
        return getattr(self, key)

    @property
    def huggingface_api_key(self):
        return self.huggingface.get('api_key')

    @property
    def ollama_base_url(self):
        return self.config_data.get('ollama', {}).get('base_url', 'http://localhost:11434')

    @property
    def ollama_model(self):
        return self.config_data.get('ollama', {}).get('model', 'mistral')

    @property
    def ollama_timeout(self):
        return self.config_data.get('ollama', {}).get('timeout', 120)

    @property
    def ollama_max_retries(self):
        return self.config_data.get('ollama', {}).get('max_retries', 3)

    @property
    def ollama_retry_delay(self):
        return self.config_data.get('ollama', {}).get('retry_delay', 2)

    @property
    def orkg_user(self):
        return self.orkg.get('user')

    @property
    def orkg_password(self):
        return self.orkg.get('password')

    @property
    def orkg_server_url(self):
        return self.orkg.get('server_url')

    @property
    def orkg_nlp_api_endpoint(self):
        return self.orkg.get('nlp_api_endpoint')

    @property
    def orkg_research_field(self):
        return self.orkg.get('attributes', {}).get('research_field')

    @property
    def orkg_has_triples(self):
        return self.orkg.get('attributes', {}).get('has_triples')

    @property
    def crossref_api_url(self):
        return self.crossref.get('crossref_api_url')

    @property
    def similarity_threshold(self):
        return self.similarity_threshold

    @property
    def sparql_endpoint(self):
        return self.sparql.get('endpoint')

    @property
    def github_access_token(self):
        return self.github.get('access_token')

    @property
    def server_host(self):
        return self.server.get('host', '0.0.0.0')

    @property
    def server_port(self):
        return self.server.get('port', 8000)

    @property
    def similarity_threshold(self):
        return self._similarity_threshold

    @similarity_threshold.setter
    def similarity_threshold(self, value):
        self._similarity_threshold = value

    # Add new properties for statement processor configuration
    @property
    def statement_processor_config(self):
        return self.statement_processor

config = ConfigLoader()
