"""
Interactive Real-Time Single Borrower Credit Assessment Engine.
Simulates a localized endpoint decision processing action for a loan request.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from fintech_credit.pipeline import stream_kenyan_fintech_logs
from fintech_credit.model import create_fintech_model, prepare_single_borrower_features


def run_realtime_scoring_simulation():
    print("⏳ System Initializing: Training core backend brain using historical patterns...")

    # Extract baseline history data pools to set up proper dummy data schemas
    stream = stream_kenyan_fintech_logs(batch_size=5000, total_records=10000)
    historical_raw_data = pd.concat([batch for batch in stream], ignore_index=True)
    processed_history = pd.get_dummies(historical_raw_data, columns=['location'], drop_first=True)

    # Capture the exact final column structure training schemas required by the model
    training_schema = processed_history.drop(columns=['customer_id', 'defaulted']).columns.tolist()

    X = processed_history[training_schema]
    y = processed_history['defaulted']

    # Quick fit cycle to instantiate our decision weights
    trained_model = create_fintech_model()
    trained_model.fit(X, y)
    print("✅ Model weights loaded and optimized for real-time risk assessment.")

    # ==========================================================================
    # SIMULATING INDIVIDUAL CUSTOMER INCOMING API/USSD REQUEST PROFILES
    # ==========================================================================
    print("\n📩 Intercepting a raw transaction underwriting request evaluation...")

    # Sample Application A: A low-risk subscriber profile with strong transactional velocity
    healthy_applicant = {
        'daily_mpesa_vol': 4500.0,  # High throughput volume in KES cushion
        'fuliza_overdrafts': 0,  # Zero outstanding micro-debts
        'airtime_to_wallet_ratio': 0.12,  # Low direct liquidity conversion to call credits
        'loan_amount': 2500,  # Reasonable loan window request tier
        'location': 'Nairobi'  # Main commerce center
    }

    # Sample Application B: A high-risk profile showing strained transaction markers
    strained_applicant = {
        'daily_mpesa_vol': 250.0,  # Very minimal wallet tracking flow activity
        'fuliza_overdrafts': 4,  # Highly dependent on short term rollover cycle loans
        'airtime_to_wallet_ratio': 0.55,  # Burning over half their deposits directly into call airtime
        'loan_amount': 8000,  # Requesting a loan size outside their verified cash velocity limits
        'location': 'Rural'  # Rural baseline risk adjustment zone
    }

    # Process and evaluate each target application independently
    for candidate_name, profile_dict in [("Applicant Alpha (Healthy Ledger)", healthy_applicant),
                                         ("Applicant Beta (Strained Ledger)", strained_applicant)]:

        print("\n" + "-" * 65)
        print(f"📊 EVALUATING RISK LEVEL FOR: {candidate_name}")
        print("-" * 65)

        # Format the isolated dictionary cleanly into matching matrices using our feature module
        formatted_features = prepare_single_borrower_features(profile_dict, training_schema)

        # Calculate raw operational probability distributions
        # [:, 1] captures the positive outcome probability value (Likelihood of Defaulting)
        default_probability = trained_model.predict_proba(formatted_features)[0, 1]

        # Generate absolute classification decision flag output (1 = Reject/Default, 0 = Approve)
        binary_decision = trained_model.predict(formatted_features)[0]

        # Transform structural scores into readable business risk determinations
        print(f" ▪️ Inbound Indicators Verified: {profile_dict}")
        print(f" ▪️ Calculated Underwriting Default Risk Score: {default_probability * 100:.2f}%")

        if binary_decision == 0 and default_probability < 0.35:
            print(" 🎉 UNDERWRITING DECISION: APPROVED")
            print(f"    Action: Disburse KES {profile_dict['loan_amount']} to client wallet immediately.")
        else:
            print(" ❌ UNDERWRITING DECISION: REJECTED")
            print("    Action: Deny disbursement. High default likelihood risk patterns detected.")

    print("=" * 65 + "\n")


if __name__ == '__main__':
    run_realtime_scoring_simulation()
