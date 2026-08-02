"""
This module simulates a live, streamed data workflow representing Kenyan
fintech interactions. It serves as the primary data extraction layer.
"""
import numpy as np
import pandas as pd


def stream_kenyan_fintech_logs(batch_size=1000, total_records=5000):
    """
    A Python Generator mimicking a real-time Kafka or API data stream.

    Instead of loading massive files into RAM all at once, this yields data
    in bite-sized blocks (chunks) to keep the app memory-lean and scalable.
    """
    # Key regions driving mobile loan volumes. We use these to capture localized risk.
    locations = ['Nairobi', 'Mombasa', 'Kisumu', 'Nakuru', 'Eldoret', 'Rural']
    records_yielded = 0

    while records_yielded < total_records:
        # Incrementing the seed on every loop guarantees each batch receives unique,
        # distinct customer habits while remaining reproducible if we rerun the code.
        np.random.seed(42 + records_yielded)

        # Engineering a dataset mimicking actual Kenyan digital wallet behavior
        data = {
            # Unique identification format matching regional KYC indexing
            'customer_id': [f"KE-{np.random.randint(100000, 999999)}" for _ in range(batch_size)],

            # M-Pesa throughput follows an exponential curve: many low transactions, a few massive ones
            'daily_mpesa_vol': np.random.exponential(scale=1500, size=batch_size) + 200,

            # Discrete counts of mini overdraft applications (e.g., Fuliza) in a 30-day window
            'fuliza_overdrafts': np.random.poisson(lam=1.2, size=batch_size),

            # What percentage of incoming cash is instantly converted to airtime? (High ratio indicates low liquidity)
            'airtime_to_wallet_ratio': np.random.uniform(0.05, 0.60, size=batch_size),

            # Common digital micro-loan disbursement tiers in Kenya (in KES)
            'loan_amount': np.random.choice([1000, 2500, 5000, 10000, 15000], size=batch_size),

            # Geographic distribution heavily weighted toward primary commerce hubs (Nairobi)
            'location': np.random.choice(locations, size=batch_size, p=[0.4, 0.15, 0.1, 0.1, 0.1, 0.15])
        }

        df = pd.DataFrame(data)

        # --- THE UNDERWRITING RISK ENGINE ---
        # We manually construct a realistic mathematical relationship here.
        # High overdraft histories and huge loan requests elevate default risks,
        # whereas heavy daily wallet throughput acts as an insulating cushion against default.
        risk_score = (
                (df['fuliza_overdrafts'] * 1.5) +
                (df['loan_amount'] / 5000) -
                (df['daily_mpesa_vol'] / 1200)
        )

        # Turn the linear score into a clean probability curve between 0.0 and 1.0 using a Sigmoid function
        probability = 1 / (1 + np.exp(-risk_score + 2))

        # Finalize the target label: 1 = defaulted, 0 = paid back successfully
        df['defaulted'] = (np.random.rand(batch_size) < probability).astype(int)

        records_yielded += batch_size

        # Yielding pauses execution and ships the batch out, keeping memory use flat.
        yield df
