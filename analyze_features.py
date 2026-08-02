"""
This module isolates our post-training interpretability layer.
It trains a fresh copy of the model using config boundaries, extracts the built-in
XGBoost feature importance coefficients, and prints a clear ranked score summary.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

# Clean modular imports from our existing pipeline
from fintech_credit.pipeline import stream_kenyan_fintech_logs
from fintech_credit.model import create_fintech_model
from fintech_credit.config_loader import load_application_config


def run_feature_importance_analysis():
    """
    Executes the training sequence, parses out weight values assigned to each column,
    and displays a highly legible breakdown of credit risk drivers.
    """
    print("🧠 Fetching environment constraints from config.yaml...")
    config = load_application_config()
    pipeline_settings = config['data_pipeline']
    hyperparams = config['model_hyperparameters']

    print("📡 Ingesting fresh data pool stream...")
    # Fetch historical transaction records for our feature analysis run
    stream = stream_kenyan_fintech_logs(
        batch_size=pipeline_settings['batch_size'],
        total_records=pipeline_settings['total_records']
    )
    full_raw_data = pd.concat([batch for batch in stream], ignore_index=True)

    # Process location categories exactly how the model expects them
    processed_df = pd.get_dummies(full_raw_data, columns=['location'], drop_first=True)

    # Isolate targets from data points
    X = processed_df.drop(columns=['customer_id', 'defaulted'])
    y = processed_df['defaulted']

    # Split records to build a realistic validation cycle
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=pipeline_settings['test_size'],
        random_state=hyperparams['random_state']
    )

    print("🏋️ Training the XGBoost engine to capture underlying habits...")
    model = create_fintech_model()
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    # --- FEATURE IMPORTANCE EXTRACTION ---
    # `.feature_importances_` extracts Gini/Gain coefficients indicating how
    # aggressively a feature was chosen to split decision tree branches.
    raw_importances = model.feature_importances_

    # Pair feature names cleanly with their corresponding numeric importance values
    importance_mapping = pd.DataFrame({
        'Financial Habit / Indicator': X.columns,
        'Relative Importance Weight': raw_importances
    })

    # Sort from highest impact metric down to the lowest impact metric
    importance_mapping = importance_mapping.sort_values(
        by='Relative Importance Weight',
        ascending=False
    ).reset_index(drop=True)

    # Add a percentage representation column to make parsing intuitive for team stakeholders
    importance_mapping['Impact Percentage'] = importance_mapping['Relative Importance Weight'].apply(
        lambda weight: f"{weight * 100:.2f}%"
    )

    # --- OUTPUT REPORT GENERATION ---
    print("\n" + "📊" + "=" * 60 + "📊")
    print("      UNDERWRITING ENGINE: HABIT IMPORTANCE ANALYSIS REPORT")
    print("=" * 64)
    print(" Below is the ranked importance of indicators used by the system")
    print(" to determine whether an M-Pesa user will default on a credit loan.")
    print("-" * 64)

    # Iterate through our dataframe to build an easily human-readable terminal table
    for index, row in importance_mapping.iterrows():
        rank = index + 1
        habit = row['Financial Habit / Indicator']
        percentage = row['Impact Percentage']

        # Add descriptive contextual translations next to technical column keys
        context_notes = ""
        if habit == 'fuliza_overdrafts':
            context_notes = "-> (Frequency of short-term overdraft utilization)"
        elif habit == 'daily_mpesa_vol':
            context_notes = "-> (Daily wallet transaction velocity and balance history)"
        elif habit == 'loan_amount':
            context_notes = "-> (The volume scale of funds requested this session)"
        elif habit == 'airtime_to_wallet_ratio':
            context_notes = "-> (Ratio of wallet deposits instantly spent on call credit)"
        elif 'location_' in habit:
            context_notes = f"-> (Geographic risk profile relative to baseline)"

        print(f" [{rank}] {habit:<25} : {percentage:<10} {context_notes}")

    print("=" * 64)
    print("💡 Operational Takeaway: Top-ranked indicators represent variables where")
    print("   even minor behavioral changes radically swing underwriting decisions.")
    print("📊" + "=" * 60 + "📊\n")


if __name__ == '__main__':
    run_feature_importance_analysis()
