"""
Model construction and mapping helper layer.
"""
import xgboost as xgb
from fintech_credit.config_loader import load_application_config


def create_fintech_model():
    """
    Configures and initializes our XGBoost classifier framework.

    ======================================================================
    🔗 CALL PATH BLUEPRINT:
       [Called By] -> main.py | analyze_features.py | app.py
       [Calls Out] -> src.fintech_credit.config_loader.load_application_config()
    ======================================================================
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
    Transforms raw dictionaries into structured, model-ready matrices.

    ======================================================================
    🔗 CALL PATH BLUEPRINT:
       [Called By] -> score_applicant.py | app.py (FastAPI Endpoint)
       [Calls Out] -> Returns a formatted single-row pandas DataFrame
    ======================================================================
    """
    import pandas as pd
    raw_df = pd.DataFrame([applicant_dict])
    processed_df = pd.get_dummies(raw_df, columns=['location'], drop_first=False)

    for column_name in training_column_schema:
        if column_name not in processed_df.columns:
            processed_df[column_name] = 0

    final_features_df = processed_df[training_column_schema]
    return final_features_df
