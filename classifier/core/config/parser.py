import json
import os

from classifier.core.validation import Settings
from classifier.utils import get_project_root


def parse_settings(
    settings_path: str = os.path.join(get_project_root(), "settings.json")
):
    # Read the JSON file
    with open(settings_path, "r") as file:
        json_data = json.load(file)

    # Parse and validate the JSON using Pydantic
    try:
        settings = Settings(**json_data)
        print("JSON data is valid.")
        print(settings)
    except Exception as e:
        print(f"JSON data is invalid: {e}")
