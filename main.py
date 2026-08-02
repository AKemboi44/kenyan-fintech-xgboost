"""
Main entry point for execution. This script orchestrates the pipeline:
ingesting streamed logs, transforming features, training, and measuring performance.
All execution constraints are fetched seamlessly from config.yaml.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from fintech_credit.pipeline import stream_kenyan_fintech_logs
from fintech_credit.model import create_fintech_model
from fintech_credit.config_loader import load_application_config

if __name__ == '__main__':
    print("🚀 Initializing Operational Production Run (Kenya FinTech Scale)...")

    # 1. RETRIEVE PIPELINE BOUNDARIES FROM CONFIG SYSTEM
    config = load_application_config()
    pipeline_settings = config['data_pipeline']
    hyperparams = config['model_hyperparameters']

    # 2. CONSUME STREAMED DATA DYNAMICALLY
    stream = stream_kenyan_fintech_logs(
        batch_size=pipeline_settings['batch_size'],
        total_records=pipeline_settings['total_records']
    )
    full_raw_data = pd.concat([batch for batch in stream], ignore_index=True)

    # 3. FEATURE ENGINEERING
    processed_df = pd.get_dummies(full_raw_data, columns=['location'], drop_first=True)

    # 4. SPLITTING FEATURES FROM LABELS
    X = processed_df.drop(columns=['customer_id', 'defaulted'])
    y = processed_df['defaulted']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=pipeline_settings['test_size'],
        random_state=hyperparams['random_state']
    )

    # 5. TRAINING VIA XGBOOST
    model = create_fintech_model()
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    # 6. BUSINESS PERFORMANCE DELIVERY
    final_score = model.score(X_test, y_test)
    print("\n" + "=" * 50)
    print(f"✅ Pipeline Processed Successfully using settings from config.yaml!")
    print(f"🎯 Model Performance Accuracy: {final_score:.2%}")
    print("=" * 50)
