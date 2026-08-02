"""
Automated unit testing pipeline.
This ensures our system aligns perfectly with the current configurations stored in config.yaml.
"""
import pytest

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


def test_invalid_config_boundaries_trigger_errors():
    """
    Verifies that the defensive validation mechanism catches invalid values
    and raises a clean ValueError before the app can run.
    """
    from fintech_credit.config_loader import validate_config_boundaries

    # Mocking a corrupted configuration structure with an invalid negative batch size
    corrupted_config = {
        'data_pipeline': {
            'batch_size': -500,  # ❌ Invalid: Negative value
            'total_records': 1000,
            'test_size': 0.2
        },
        'model_hyperparameters': {
            'n_estimators': 50,
            'learning_rate': 0.05,
            'max_depth': 5,
            'random_state': 42
        }
    }

    # Assert: Confirm that feeding this corrupt configuration correctly raises a ValueError
    with pytest.raises(ValueError) as exception_context:
        validate_config_boundaries(corrupted_config)

    # Verify our custom helpful error message text is present
    assert "batch_size" in str(exception_context.value)
    assert "must be a positive whole integer" in str(exception_context.value)
