"""
Data streaming and synthetic logging layer.
"""
import numpy as np
import pandas as pd


def stream_kenyan_fintech_logs(batch_size=1000, total_records=5000):
    """
    A Python Generator mimicking a real-time Kafka or API data stream.

    ======================================================================
    🔗 CALL PATH BLUEPRINT:
       [Called By] -> main.py | analyze_features.py | app.py
       [Calls Out] -> Yields data rows downstream directly into RAM
    ======================================================================
    """
    locations = ['Nairobi', 'Mombasa', 'Kisumu', 'Nakuru', 'Eldoret', 'Rural']
    records_yielded = 0

    while records_yielded < total_records:
        np.random.seed(42 + records_yielded)
        data = {
            'customer_id': [f"KE-{np.random.randint(100000, 999999)}" for _ in range(batch_size)],
            'daily_mpesa_vol': np.random.exponential(scale=1500, size=batch_size) + 200,
            'fuliza_overdrafts': np.random.poisson(lam=1.2, size=batch_size),
            'airtime_to_wallet_ratio': np.random.uniform(0.05, 0.60, size=batch_size),
            'loan_amount': np.random.choice([1000, 2000, 3000, 5000, 10000], size=batch_size),
            'location': np.random.choice(locations, size=batch_size, p=[0.4, 0.15, 0.1, 0.1, 0.1, 0.15])
        }
        df = pd.DataFrame(data)
        risk_score = ((df['fuliza_overdrafts'] * 1.5) + (df['loan_amount'] / 5000) - (df['daily_mpesa_vol'] / 1200))
        probability = 1 / (1 + np.exp(-risk_score + 2))
        df['defaulted'] = (np.random.rand(batch_size) < probability).astype(int)

        records_yielded += batch_size
        yield df
