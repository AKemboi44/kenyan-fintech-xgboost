"""
Central configuration ingestion layer.
"""
from pathlib import Path
import yaml


def load_application_config():
    """
    Locates and reads config.yaml from the project environment.

    ======================================================================
    🔗 CALL PATH BLUEPRINT:
       [Called By] -> main.py | src/fintech_credit/model.py | app.py
       [Calls Out] -> Root level 'config.yaml' (Disk read operation)
    ======================================================================
    """
    current_file_path = Path(__file__).resolve()
    project_root = current_file_path.parent.parent.parent
    config_file_path = project_root / "config.yaml"

    if not config_file_path.exists():
        raise FileNotFoundError(f"❌ Missing 'config.yaml' at: {config_file_path}")

    with open(config_file_path, "r", encoding="utf-8") as file:
        config_data = yaml.safe_load(file)

    return config_data
