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
    config = load_application_config()
    hyperparams = config['model_hyperparameters']

    return xgb.XGBClassifier(
        n_estimators=hyperparams['n_estimators'],
        learning_rate=hyperparams['learning_rate'],
        max_depth=hyperparams['max_depth'],
        random_state=hyperparams['random_state'],
        eval_metric='logloss'
    )


def prepare_single_borrower_features(applicant_dict, training_column_schema):
    """
    Transforms a single consumer's raw applicant profile dictionary into a
    clean DataFrame structure matching the structural layout of the trained model columns.
    """
    import pandas as pd

    # 1. Cast raw input into an operational single-row dataframe structure
    raw_df = pd.DataFrame([applicant_dict])

    # 2. Re-apply the One-Hot encoding layout pattern for geographic tags
    processed_df = pd.get_dummies(raw_df, columns=['location'], drop_first=False)

    # 3. Create missing dummy structure columns to align with training expectations
    # If an applicant lives in Nairobi, structural indicators for Mombasa, Kisumu, etc., must explicitly fall back to 0.
    for column_name in training_column_schema:
        if column_name not in processed_df.columns:
            processed_df[column_name] = 0

    # 4. Enforce strict sequential order matching the core model framework requirements
    final_features_df = processed_df[training_column_schema]

    return final_features_df
