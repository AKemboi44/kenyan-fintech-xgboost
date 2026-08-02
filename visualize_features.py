"""
This script generates a presentation-ready horizontal bar chart to
identify the key features driving credit underwriting, utilizing matplotlib
for custom, clean visualization of XGBoost results.
"""
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Import project-specific modules
from fintech_credit.pipeline import stream_kenyan_fintech_logs
from fintech_credit.model import create_fintech_model
from fintech_credit.config_loader import load_application_config


def generate_feature_importance_chart():
    # 1. Setup and Data Loading
    config = load_application_config()
    pipeline_settings = config['data_pipeline']

    stream = stream_kenyan_fintech_logs(
        batch_size=pipeline_settings['batch_size'],
        total_records=pipeline_settings['total_records']
    )
    full_raw_data = pd.concat([batch for batch in stream], ignore_index=True)

    # 2. Preprocessing
    processed_df = pd.get_dummies(full_raw_data, columns=['location'], drop_first=True)
    X = processed_df.drop(columns=['customer_id', 'defaulted'])
    y = processed_df['defaulted']

    # 3. Model Training
    model = create_fintech_model()
    model.fit(X, y)

    # 4. Extract and Sort Importance Scores
    importance_scores = model.feature_importances_
    chart_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance': importance_scores
    }).sort_values(by='Importance', ascending=True)

    # 5. Clean Labels for Visualization
    human_labels_map = {
        'fuliza_overdrafts': 'Fuliza Overdraft Counts (30 Days)',
        'daily_mpesa_vol': 'Daily M-Pesa Volume',
        'loan_amount': 'Requested Credit (KES)',
        'location_Nairobi': 'Location: Nairobi'
    }
    chart_df['Clean Label'] = chart_df['Feature'].map(lambda feat: human_labels_map.get(feat, feat))

    # 6. Plotting with Matplotlib
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(chart_df['Clean Label'], chart_df['Importance'], color='#2C3E50')

    # Styling
    ax.set_title('Kenyan Digital Credit: Key Risk Drivers', fontsize=14, fontweight='bold')
    ax.set_xlabel('Relative Predictor Influence')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    generate_feature_importance_chart()
