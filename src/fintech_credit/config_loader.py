"""
Central configuration Ingestion and Defensive Validation Layer.
Safeguards the pipeline from execution errors caused by corrupt yaml configuration inputs.
"""
from pathlib import Path
import yaml


def validate_config_boundaries(config):
    """
    Defensive validation guardrail. Checks every parsed configuration metric
    against realistic business and technical limits before allowing execution.

    ======================================================================
    🔗 CALL PATH BLUEPRINT:
       [Called By] -> load_application_config()
       [Calls Out] -> Raises ValueError if parameters break boundaries
    ======================================================================
    """
    # 1. Isolate subsections for targeted boundary checks
    pipeline = config.get('data_pipeline', {})
    hyperparams = config.get('model_hyperparameters', {})

    # --- PIPELINE METRIC SAFEGUARDS ---
    batch_size = pipeline.get('batch_size')
    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError(
            f"❌ Configuration Error [data_pipeline -> batch_size]: Received '{batch_size}'. "
            f"Batch size must be a positive whole integer greater than 0 to chunk memory safely."
        )

    total_records = pipeline.get('total_records')
    if not isinstance(total_records, int) or total_records <= 0:
        raise ValueError(
            f"❌ Configuration Error [data_pipeline -> total_records]: Received '{total_records}'. "
            f"Total records must be a positive whole integer greater than 0."
        )

    if batch_size > total_records:
        raise ValueError(
            f"❌ Configuration Error: 'batch_size' ({batch_size}) cannot be larger than "
            f"'total_records' ({total_records}). You cannot stream chunks larger than the total data pool."
        )

    test_size = pipeline.get('test_size')
    if not isinstance(test_size, (int, float)) or not (0.05 <= test_size <= 0.50):
        raise ValueError(
            f"❌ Configuration Error [data_pipeline -> test_size]: Received '{test_size}'. "
            f"The evaluation test split fraction must sit safely between 0.05 (5%) and 0.50 (50%)."
        )

    # --- XGBOOST HYPERPARAMETER SAFEGUARDS ---
    learning_rate = hyperparams.get('learning_rate')
    if not isinstance(learning_rate, (int, float)) or not (0.001 <= learning_rate <= 1.0):
        raise ValueError(
            f"❌ Configuration Error [model_hyperparameters -> learning_rate]: Received '{learning_rate}'. "
            f"The learning_rate step size must be a decimal value between 0.001 and 1.0."
        )

    max_depth = hyperparams.get('max_depth')
    if not isinstance(max_depth, int) or not (1 <= max_depth <= 15):
        raise ValueError(
            f"❌ Configuration Error [model_hyperparameters -> max_depth]: Received '{max_depth}'. "
            f"Tree max_depth limits must be an integer between 1 and 15 to prevent memory saturation."
        )

    n_estimators = hyperparams.get('n_estimators')
    if not isinstance(n_estimators, int) or n_estimators < 5:
        raise ValueError(
            f"❌ Configuration Error [model_hyperparameters -> n_estimators]: Received '{n_estimators}'. "
            f"You must configure at least 5 decision tree estimators for the boosting engine to operate effectively."
        )


def load_application_config():
    """
    Locates, opens, parses, and validates config.yaml from the project environment.

    ======================================================================
    🔗 CALL PATH BLUEPRINT:
       [Called By] -> main.py | src/fintech_credit/model.py | app.py | test_model.py
       [Calls Out] -> Root level 'config.yaml' (Disk read operation)
                   -> validate_config_boundaries() (Internal asset checks)
    ======================================================================
    """
    current_file_path = Path(__file__).resolve()
    project_root = current_file_path.parent.parent.parent
    config_file_path = project_root / "config.yaml"

    if not config_file_path.exists():
        raise FileNotFoundError(
            f"❌ Critical Error: Could not find 'config.yaml' at: {config_file_path}. "
            f"Please verify the file exists and sits directly at your project's root folder."
        )

    with open(config_file_path, "r", encoding="utf-8") as file:
        config_data = yaml.safe_load(file)

    # Run the raw properties through our defensive validation gate before shipping it out
    validate_config_boundaries(config_data)

    return config_data
