"""
Automated unit testing pipeline.
This ensures our system aligns perfectly with the current configurations stored in config.yaml.
"""
from fintech_credit.model import create_fintech_model
from fintech_credit.config_loader import load_application_config


def test_model_initialization_matches_config():
    """
    Verifies that the modeling pipeline instantiates matching the variables specified in config.yaml.
    This guarantees that changing settings in the YAML file gracefully pulls through to the active model.
    """
    # Arrange: Grab values from the central configuration layout and build the classifier
    config = load_application_config()
    expected_hyperparams = config['model_hyperparameters']
    model = create_fintech_model()

    # Act & Assert: Validate that our live instance accurately mirrors the target system state
    assert model.n_estimators == expected_hyperparams['n_estimators'], (
        "XGBoost configuration mismatch! The model instance did not pick up the n_estimators setting from config.yaml."
    )
    assert model.learning_rate == expected_hyperparams['learning_rate'], (
        "XGBoost configuration mismatch! The model instance did not pick up the learning_rate setting from config.yaml."
    )
