"""
This module serves as the central brain for all system constants.
It reads the config.yaml file from the root directory and converts it
into native Python dictionaries so our data and modeling blocks can access them safely.
"""
from pathlib import Path
import yaml


def load_application_config():
    """
    Locates and reads config.yaml from the project environment.
    Uses path navigation logic to find the file regardless of where the script runs.
    """
    # Grab the folder path where this script lives, then navigate two levels up to find the root folder.
    current_file_path = Path(__file__).resolve()
    project_root = current_file_path.parent.parent.parent
    config_file_path = project_root / "config.yaml"

    # Provide a helpful error message if someone accidentally deletes or renames the config file.
    if not config_file_path.exists():
        raise FileNotFoundError(
            f"❌ Critical Error: Could not find 'config.yaml' at the expected location: {config_file_path}. "
            f"Please verify the file exists and is located at the project root folder."
        )

    # Open and securely read the contents of the file
    with open(config_file_path, "r", encoding="utf-8") as file:
        # safe_load blocks execution if malicious commands try to inject themselves into the YAML data.
        config_data = yaml.safe_load(file)

    return config_data
