import json
import logging
import os

from classifier.core.validation.settings import Settings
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
    except Exception as e:
        logging.critical(f"JSON data is invalid: {e}")
        ...
    else:
        logging.info("JSON data is valid.")
        return settings


if __name__ == "__main__":
    from classifier.core.logger import setup_logger

    setup_logger("logging.log")
    settings = parse_settings()
