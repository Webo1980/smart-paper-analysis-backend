import os
import json
import yaml
import logging
import requests

# Setup logging
logging.basicConfig(
    level=logging.DEBUG,  # Changed to DEBUG for more detailed logs
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class ORKGResearchFieldHierarchy:
    def __init__(self, config_path: str = None):
        """Initialize API credentials from YAML config."""
        if config_path is None:
            possible_paths = [
                "config/config.yaml",
                "../config/config.yaml",
                "../../config/config.yaml",
                os.path.expanduser("~/.config/orkg/config.yaml"),
            ]
            config_path = next((path for path in possible_paths if os.path.exists(path)), None)
            if not config_path:
                logger.error("❌ Config file not found. Ensure config.yaml is in the expected path.")
                raise FileNotFoundError("Config file not found.")

        # Load configuration
        with open(config_path, "r", encoding="utf-8") as file:
            self.config = yaml.safe_load(file)
        logger.info(f"✅ Loaded configuration from {config_path}")

        self.api_url = self.config["orkg"]["server_url"].rstrip("/") + "/api/research-fields"
        self.auth = (self.config["orkg"]["user"], self.config["orkg"]["password"])

    def get_paginated_json(self, url: str):
        """Fetch JSON data from ORKG API, handling pagination."""
        results = []
        page = 0
        while True:
            paged_url = f"{url}?page={page}&size=100"
            logger.debug(f"🔍 Fetching data from: {paged_url}")
            try:
                response = requests.get(paged_url, auth=self.auth, verify=False)  # 🔥 Bypass SSL
                response.raise_for_status()
                data = response.json()
                if not data or "content" not in data or not data["content"]:
                    break  # Stop if no more data
                results.extend(data["content"])
                page += 1
            except requests.exceptions.SSLError:
                logger.error("❌ SSL error! Try disabling VPN or checking API URL.")
                break
            except requests.exceptions.RequestException as e:
                logger.error(f"❌ API request failed: {e}")
                break
        logger.debug(f"✅ Retrieved {len(results)} entries from {url}")
        return results

    def get_root_research_fields(self):
        """Fetch all root research fields with pagination."""
        logger.info("🔍 Fetching root research fields...")
        data = self.get_paginated_json(f"{self.api_url}/roots")

        root_fields = []
        for field in data:
            field_id = field.get("id")
            field_label = field.get("label")

            if field_id and field_label:
                root_fields.append({
                    "id": field_id,
                    "name": field_label,
                    "category": True  # ✅ Mark top-level fields as categories
                })
        logger.info(f"✅ Found {len(root_fields)} root research fields.")
        return root_fields

    def get_subfields(self, field_id):
        """Fetch subfields of a given research field with pagination."""
        logger.info(f"🔍 Fetching subfields for field ID: {field_id}...")

        data = self.get_paginated_json(f"{self.api_url}/{field_id}/children")

        if not data:
            logger.warning(f"⚠️ No subfields found for ID: {field_id}")
            return []

        # Extracting subfields from "resource" key
        subfields = [
            {
                "id": field["resource"]["id"],
                "name": field["resource"]["label"],
                "category": False
            }
            for field in data if "resource" in field and "id" in field["resource"]
        ]

        logger.debug(f"✅ Found {len(subfields)} subfields for field ID {field_id}: {subfields}")
        return subfields

    def build_hierarchy(self, field):
        """Recursively build a research field hierarchy tree."""
        logger.info(f"🔍 Fetching subfields for: {field['name']} (ID: {field['id']})")

        subfields = self.get_subfields(field["id"])  # Fetch children

        if subfields:
            logger.info(f"✅ {field['name']} has {len(subfields)} subfields. Recursing...")
            field["subfields"] = [self.build_hierarchy(sub) for sub in subfields]  # Recursion 🔄
        else:
            logger.info(f"🛑 {field['name']} has no subfields.")

        return field

    def build_research_field_hierarchy(self):
        """Build the complete research field hierarchy."""
        logger.info("📚 Building research field hierarchy...")
        root_fields = self.get_root_research_fields()
        hierarchy = [self.build_hierarchy(field) for field in root_fields]  # ✅ Recursively build full tree
        return hierarchy

    def save_to_json(self, filename="research_field_hierarchy.json"):
        """Save the research field hierarchy to a JSON file."""
        logger.info("💾 Saving research field hierarchy to JSON file...")
        hierarchy = self.build_research_field_hierarchy()

        with open(filename, "w", encoding="utf-8") as file:
            json.dump(hierarchy, file, indent=4, ensure_ascii=False)

        logger.info(f"✅ Research field hierarchy saved successfully to {filename}")


if __name__ == "__main__":
    fetcher = ORKGResearchFieldHierarchy()
    fetcher.save_to_json()
