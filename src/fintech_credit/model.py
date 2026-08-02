"""
This module isolates our machine learning estimator configurations.
It queries config_loader.py to match parameters dynamically.
"""
import xgboost as xgb
from fintech_credit.config_loader import load_application_config


def create_fintech_model():
    """
    Configures and initializes our XGBoost classifier framework using values loaded from config.yaml.
    """
    # Fetch global properties from our centralized loader structure
    config = load_application_config()
    hyperparams = config['model_hyperparameters']

    # Pass the hyperparameter properties dynamically down into the model engine
    return xgb.XGBClassifier(
        n_estimators=hyperparams['n_estimators'],
        learning_rate=hyperparams['learning_rate'],
        max_depth=hyperparams['max_depth'],
        random_state=hyperparams['random_state'],
        eval_metric='logloss'
    )
