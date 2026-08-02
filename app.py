"""
Operational Production FastAPI Endpoint for Real-Time Underwriting.
Exposes a secure POST route to grade inbound customer portfolios instantly.
"""
from contextlib import asynccontextmanager
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Pull in your existing project components
from fintech_credit.pipeline import stream_kenyan_fintech_logs
from fintech_credit.model import create_fintech_model, prepare_single_borrower_features

# Global placeholders to store our trained assets in-memory for zero-latency retrieval
app_artifacts = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Handles startup events cleanly. We pre-train our model weights right here
    when the server boots up, so individual API requests don't suffer from training delays.
    """
    print("⏳ Server Booting: Extracting baseline history patterns to calibrate model weights...")

    # Ingest baseline transaction historical logs to align categorical data shapes
    stream = stream_kenyan_fintech_logs(batch_size=5000, total_records=10000)
    historical_raw_data = pd.concat([batch for batch in stream], ignore_index=True)
    processed_history = pd.get_dummies(historical_raw_data, columns=['location'], drop_first=True)

    # Isolate training structures
    training_schema = processed_history.drop(columns=['customer_id', 'defaulted']).columns.tolist()
    X = processed_history[training_schema]
    y = processed_history['defaulted']

    # Instatiate and fit our predictive classifier engine
    trained_model = create_fintech_model()
    trained_model.fit(X, y)

    # Store items securely in our global lifetime state cache dictionary
    app_artifacts["model"] = trained_model
    app_artifacts["schema"] = training_schema

    print("✅ Initialization Complete: Underwriting weights live in RAM cache memory.")
    yield
    # Cleanup steps could go here if dealing with active database connection pools
    app_artifacts.clear()


# Instantiate the primary core application gateway framework
app = FastAPI(
    title="Kenyan FinTech Micro-Credit Underwriting Gateway",
    description="Automated risk assessment API parsing mobile transaction histories.",
    version="1.0.0",
    lifespan=lifespan
)


# ==============================================================================
# PYDANTIC INBOUND SCHEMA TYPE DATA GUARDRAILS
# ==============================================================================
class BorrowerProfileInput(BaseModel):
    """
    Defines the strict structural contract that incoming API JSON payloads must fulfill.
    Protects your database from invalid inputs or unmapped categorical data types.
    """
    daily_mpesa_vol: float = Field(..., description="Average daily wallet volume in KES", ge=0.0)
    fuliza_overdrafts: int = Field(..., description="Active mini-overdraft cycles within last 30 days", ge=0)
    airtime_to_wallet_ratio: float = Field(...,
                                           description="Percentage of deposits converted directly to phone airtime",
                                           ge=0.0, le=1.0)
    loan_amount: int = Field(..., description="Disbursement size requested in KES", gt=0)
    location: str = Field(..., description="Applicant's primary center of economic transaction activity")

    class Config:
        # Mock payload schema layout helper visible directly inside interactive documentation
        json_schema_extra = {
            "example": {
                "daily_mpesa_vol": 3200.50,
                "fuliza_overdrafts": 1,
                "airtime_to_wallet_ratio": 0.15,
                "loan_amount": 3000,
                "location": "Nairobi"
            }
        }


# ==============================================================================
# API OPERATION ROUTES
# ==============================================================================
@app.get("/")
def read_root_healthcheck():
    """Simple connection validation route verifying the application is live."""
    return {"status": "healthy", "service": "Kenyan Credit Risk Gateway"}


@app.post("/api/v1/underwrite")
def assess_credit_application(profile: BorrowerProfileInput):
    """
    Evaluates an inbound customer payload profile and issues an instant credit score decision.
    """
    # Defensive checks to ensure core assets are properly cached in memory
    if "model" not in app_artifacts or "schema" not in app_artifacts:
        raise HTTPException(status_code=503, detail="Model engine not completely initialized yet.")

    try:
        # 1. Cast the validated Pydantic entry data into a standard Python dict
        raw_input_data = profile.model_dump()

        # 2. Extract our live cached ML training frameworks
        model = app_artifacts["model"]
        schema = app_artifacts["schema"]

        # 3. Shape categorical features to avoid schema matrix errors
        formatted_features = prepare_single_borrower_features(raw_input_data, schema)

        # 4. Extract explicit probability matrices (Default Risk Percentage)
        # item() converts native numpy data structures to clean standard float items
        default_prob_percentage = float(model.predict_proba(formatted_features)[0][1])
        binary_decision_flag = int(model.predict(formatted_features)[0])

        # 5. Evaluate score barriers to form your business approval determination
        is_approved = (binary_decision_flag == 0) and (default_prob_percentage < 0.35)
        decision_label = "APPROVED" if is_approved else "REJECTED"
        disbursement_action = f"Disburse KES {profile.loan_amount} immediately." if is_approved else "Deny disbursement request."

        # Return a production-ready JSON dictionary back to the requesting client
        return {
            "underwriting_decision": decision_label,
            "calculated_default_risk": f"{default_prob_percentage * 100:.2f}%",
            "suggested_action": disbursement_action,
            "metadata": {
                "requested_tier_kes": profile.loan_amount,
                "applied_risk_cap_limit": "35.00%"
            }
        }

    except Exception as error_msg:
        # Intercept unforeseen edge case execution errors cleanly without crashing the background script loop
        raise HTTPException(status_code=500, detail=f"Internal Processing Error: {str(error_msg)}")


if __name__ == "__main__":
    # Fire up the live web server locally on port 8000
    uvicorn.run(app, host="127.0.0.1", port=8000)
