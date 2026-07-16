"""
Credit Risk Scoring API
-----------------------
Takes applicant data, returns a risk score plus the top 3 plain-English
reasons behind it (SHAP-based adverse-action-style reason codes).

Run locally with:
    uvicorn app:app --reload

Then test with:
    curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @example_request.json

Or open http://127.0.0.1:8000/docs for interactive Swagger UI.
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from typing import Optional, List
import joblib
import pandas as pd
import shap
import os

app = FastAPI(
    title="Credit Risk Scoring API",
    description="Returns a default-risk score with plain-English reason codes for every prediction.",
    version="1.0.0",
)

# Load model artifacts once at startup
ARTIFACT_PATH = os.path.join(os.path.dirname(__file__), "credit_model.joblib")

if not os.path.exists(ARTIFACT_PATH):
    raise FileNotFoundError(
        f"Could not find {ARTIFACT_PATH}. "
        "Make sure credit_model.joblib is in the same folder as app.py."
    )

artifacts = joblib.load(ARTIFACT_PATH)
model = artifacts["model"]
FEATURE_COLS = artifacts["feature_cols"]
INCOME_MEDIAN = artifacts["income_median"]
DEPENDENTS_MEDIAN = artifacts["dependents_median"]
explainer = shap.TreeExplainer(model)

#Human readable labels for reason codes
FEATURE_LABELS = {
    "RevolvingUtilizationOfUnsecuredLines": "high credit card / credit line utilization",
    "age": "applicant age",
    "NumberOfTime30-59DaysPastDueNotWorse": "history of 30-59 day late payments",
    "DebtRatio": "high debt-to-income ratio",
    "MonthlyIncome": "monthly income level",
    "NumberOfOpenCreditLinesAndLoans": "number of open credit lines/loans",
    "NumberOfTimes90DaysLate": "history of serious (90+ day) delinquency",
    "NumberRealEstateLoansOrLines": "number of real estate loans/lines",
    "NumberOfTime60-89DaysPastDueNotWorse": "history of 60-89 day late payments",
    "NumberOfDependents": "number of dependents",
    "MonthlyIncome_was_missing": "income information not provided",
    "NumberOfDependents_was_missing": "dependents information not provided",
}

# cost sensitive decision threshold derived in the notebook (KS-validated model,
# threshold chosen to minimize a stated 10:1 cost of missed default vs false decline)
DECISION_THRESHOLD = 0.56

# Request/response 
class ApplicantData(BaseModel):
    RevolvingUtilizationOfUnsecuredLines: float = Field(..., ge=0, description="Total balance on credit lines / sum of credit limits")
    age: int = Field(..., ge=18, le=110)
    NumberOfTime30_59DaysPastDueNotWorse: int = Field(..., ge=0, alias="NumberOfTime30-59DaysPastDueNotWorse")
    DebtRatio: float = Field(..., ge=0)
    MonthlyIncome: Optional[float] = Field(None, ge=0)
    NumberOfOpenCreditLinesAndLoans: int = Field(..., ge=0)
    NumberOfTimes90DaysLate: int = Field(..., ge=0)
    NumberRealEstateLoansOrLines: int = Field(..., ge=0)
    NumberOfTime60_89DaysPastDueNotWorse: int = Field(..., ge=0, alias="NumberOfTime60-89DaysPastDueNotWorse")
    NumberOfDependents: Optional[float] = Field(None, ge=0)

    class Config:
        populate_by_name = True


class ReasonCode(BaseModel):
    reason: str
    impact: float


class PredictionResponse(BaseModel):
    risk_score: float
    decision: str
    threshold_used: float
    top_reasons: List[ReasonCode]

#core scoring logic
def build_feature_row(applicant: ApplicantData) -> pd.DataFrame:
    income_was_missing = int(applicant.MonthlyIncome is None)
    dependents_was_missing = int(applicant.NumberOfDependents is None)

    row = {
        "RevolvingUtilizationOfUnsecuredLines": applicant.RevolvingUtilizationOfUnsecuredLines,
        "age": applicant.age,
        "NumberOfTime30-59DaysPastDueNotWorse": applicant.NumberOfTime30_59DaysPastDueNotWorse,
        "DebtRatio": applicant.DebtRatio,
        "MonthlyIncome": applicant.MonthlyIncome if applicant.MonthlyIncome is not None else INCOME_MEDIAN,
        "NumberOfOpenCreditLinesAndLoans": applicant.NumberOfOpenCreditLinesAndLoans,
        "NumberOfTimes90DaysLate": applicant.NumberOfTimes90DaysLate,
        "NumberRealEstateLoansOrLines": applicant.NumberRealEstateLoansOrLines,
        "NumberOfTime60-89DaysPastDueNotWorse": applicant.NumberOfTime60_89DaysPastDueNotWorse,
        "NumberOfDependents": applicant.NumberOfDependents if applicant.NumberOfDependents is not None else DEPENDENTS_MEDIAN,
        "MonthlyIncome_was_missing": income_was_missing,
        "NumberOfDependents_was_missing": dependents_was_missing,
    }
    return pd.DataFrame([row])[FEATURE_COLS]


def get_reason_codes(shap_row, feature_names, top_n=3):
    contribs = list(zip(feature_names, shap_row))
    risk_increasing = [c for c in contribs if c[1] > 0]
    risk_increasing.sort(key=lambda c: c[1], reverse=True)
    top = risk_increasing[:top_n]
    return [
        ReasonCode(reason=FEATURE_LABELS.get(f, f), impact=round(float(v), 4))
        for f, v in top
    ]

#routes
@app.get("/")
def root():
    return {"status": "ok", "message": "Credit Risk Scoring API is running. See /docs for usage, or /demo for a live UI"}


@app.get("/demo", response_class=HTMLResponse)
def demo():
    demo_path = os.path.join(os.path.dirname(__file__), "demo.html")
    with open(demo_path, "r", encoding="utf-8") as f:
        return f.read()


@app.post("/predict", response_model=PredictionResponse)
def predict(applicant: ApplicantData):
    try:
        X_row = build_feature_row(applicant)
        score = float(model.predict_proba(X_row[FEATURE_COLS])[0, 1])
        shap_row = explainer.shap_values(X_row[FEATURE_COLS])[0]
        reasons = get_reason_codes(shap_row, FEATURE_COLS)

        decision = "DECLINE" if score >= DECISION_THRESHOLD else "APPROVE"

        return PredictionResponse(
            risk_score=round(score, 4),
            decision=decision,
            threshold_used=DECISION_THRESHOLD,
            top_reasons=reasons,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
