import requests
import json
import base64
from typing import Optional

class OpenAIClient:
    def __init__(self, config):
        self.api_key = config['openai']['api_key']
        self.api_endpoint = config['openai']['api_endpoint']

    def send_to_llm(self, prompt: str, model: str = "gpt-3.5-turbo", max_tokens: int = 300, image_path: Optional[str] = None) -> Optional[str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]

        if image_path:
            base64_image = self._encode_image(image_path)
            messages[0]["content"].append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{base64_image}"
                }
            })

        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens
        }

        try:
            response = requests.post(self.api_endpoint, headers=headers, json=payload)
            response.raise_for_status()
            return response.json()['choices'][0]['message']['content'].strip()
        except requests.exceptions.RequestException as e:
            print(f"Error in API request: {e}")
            return None

    def _encode_image(self, image_path: str) -> str:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')

    def clean_json_string(self, json_string: str) -> str:
        json_string = json_string.strip()
        start = json_string.find('{')
        end = json_string.rfind('}')
        if start != -1 and end != -1:
            json_string = json_string[start:end + 1]
        json_string = json_string.replace("'", '"')
        return json_string

    def parse_llm_response(self, response: str) -> Optional[dict]:
        try:
            cleaned_response = self.clean_json_string(response)
            return json.loads(cleaned_response)
        except json.JSONDecodeError as e:
            print(f"Error parsing JSON response: {e}")
            print(f"Raw response: {response}")
            return None

    def _parse_text(self, text, current_section):
        prompt = (
            f"Act as an ORKG researcher. Given the selected text: '{text}', "
            "annotate the text into a triple (subject, predicate, object). Ensure that:\n"
            "1. Each object is a complete and self-contained phrase.\n"
            "2. Each predicate is concise and suitable as a property name.\n"
            "Examples:"
            "Text: 'The researcher is conducting a study on AI.\n"
            "Triple: {'subject': 'researcher', 'predicate': 'conducts study on', 'object': 'AI'}.\n"
            "Text: 'AI is revolutionary.'\n"
            "Triple: {'subject': 'AI', 'predicate': 'is', 'object': 'revolutionary'}\n"
            "Provide a JSON array of concise triples."
        )

        annotated_text = self.openai_client.send_to_llm(prompt, max_tokens=600)
        if annotated_text:
            try:
                cleaned_text = self._clean_json_string(annotated_text)
                parsed_triples = json.loads(cleaned_text)
                if isinstance(parsed_triples, list):
                    return self._clean_triples(parsed_triples)
                else:
                    print(f"Unexpected response format for text: {parsed_triples}")
            except json.JSONDecodeError as e:
                print(f"Error parsing JSON for text: {e}")
                print(f"Raw response: {annotated_text}")
        return []

    def _clean_json_string(self, json_string):
        json_string = json_string.strip()
        start = json_string.find('[')
        end = json_string.rfind(']')
        if start != -1 and end != -1:
            json_string = json_string[start:end + 1]
        json_string = json_string.replace("'", '"')
        json_string = re.sub(r',(\s*[}\]])', r'\1', json_string)
        return json_string

    def _clean_triples(self, triples):
        cleaned_triples = []
        for triple in triples:
            subject = triple.get('subject', '').strip()
            predicate = re.sub(r'\s+', '_', triple.get('predicate', '').strip())
            object = triple.get('object', '')
            if isinstance(object, list):
                object = ' '.join(map(str, object))
            if object is None:
                object = ''
            object = object.strip()
            if len(object.split()) < 3:
                object += ' (incomplete)'
            cleaned_triples.append({'subject': subject, 'predicate': predicate, 'object': object})
        return cleaned_triples