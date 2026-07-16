# Credit Risk Scoring API

This is the API I built for my Week 2 internship task. It takes an applicant's
financial details and returns two things: a risk score, and the actual
reasons behind that score in plain English, not just a number.

## Where the actual analysis lives

This folder only has the final, deployed piece, the API itself. All the
actual data work, exploring the dataset, cleaning it, building the WoE
encoding, comparing logistic regression against XGBoost and LightGBM,
cross validation, hyperparameter search, the ROC curve and confusion
matrix, the SHAP explainability charts, and the second dataset comparison
(Credit Card Fraud, to test the more extreme under 2% imbalance case),
all of that is in a separate Colab notebook: `Credit Risk & Fraud Classification.ipynb`
(shared alongside this folder).
The model saved in this folder (`credit_model.joblib`) is the exact same
model trained in that notebook, just saved to a file so the API doesn't
need to retrain it on every request.

## How to set it up

First, install everything the app needs:

```bash
pip install -r requirements.txt
```

This installs FastAPI (the framework the API runs on), XGBoost (the model),
SHAP (for the explanations), and a few smaller helper packages.

## How to run it

```bash
uvicorn app:app --reload
```

Once that's running, the server is live at http://127.0.0.1:8000. The
`--reload` part just means if I edit the code while it's running, it
automatically restarts, handy while testing.

You have three ways to actually use it, once it's running:

- **The custom demo page**, my favorite one to show people:
  http://127.0.0.1:8000/demo
  This has an actual form. You type in an applicant's details, hit "Check
  Risk," and it shows you an APPROVE or DECLINE badge, the risk percentage,
  and the top reasons behind the decision.

- **Swagger docs**, the auto generated technical version:
  http://127.0.0.1:8000/docs
  This is more for testing raw requests directly, useful for checking the
  API works correctly, less nice to look at.

- **Health check**: http://127.0.0.1:8000/
  Just confirms the server is alive.

## Trying it with an example request

If you want to test it from the command line instead of the browser, here's
a real example. This applicant is a genuinely risky one (high credit
utilization, late payments), so it should get declined:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "RevolvingUtilizationOfUnsecuredLines": 0.85,
    "age": 29,
    "NumberOfTime30-59DaysPastDueNotWorse": 3,
    "DebtRatio": 1.2,
    "MonthlyIncome": 2200,
    "NumberOfOpenCreditLinesAndLoans": 4,
    "NumberOfTimes90DaysLate": 1,
    "NumberRealEstateLoansOrLines": 0,
    "NumberOfTime60-89DaysPastDueNotWorse": 0,
    "NumberOfDependents": 2
  }'
```

Here's what comes back:

```json
{
  "risk_score": 0.9373,
  "decision": "DECLINE",
  "threshold_used": 0.56,
  "top_reasons": [
    {"reason": "history of serious (90+ day) delinquency", "impact": 1.0111},
    {"reason": "history of 30-59 day late payments", "impact": 0.8578},
    {"reason": "high credit card / credit line utilization", "impact": 0.5707}
  ]
}
```

A quick note on two of the fields:`MonthlyIncome` and `NumberOfDependents`
are optional, you can leave them out entirely if you want to simulate an
applicant who didn't report that information. The model doesn't just guess
blindly when that happens, it actually has its own learned signal for "this
person didn't report their income," since that alone can say something
about risk.

## What's in this folder

- `app.py`, the actual FastAPI app. This is where the model gets loaded once
  when the server starts, and where the `/predict` and `/demo` routes live.
- `demo.html`, the visual page you see at `/demo`. It's just a form that
  calls the API in the background using JavaScript and displays the result
  nicely.
- `credit_model.joblib`, my trained XGBoost model, already saved to disk so
  the API doesn't need to retrain it every time someone sends a request.
  Scored 0.869 ROC AUC on data it had never seen before, trained on the
  real "Give Me Some Credit" dataset.
- `demo_examples.csv`, one real low risk and one real high risk applicant
  pulled from my test set, handy for quick testing.
- `requirements.txt`, the list of packages needed to run this.

## How the model actually works, and the decisions behind it

**Why XGBoost:** I compared it against a logistic regression baseline and
also against LightGBM. XGBoost won, but only by a small amount, which itself was a useful finding, it told me this dataset has a natural ceiling around 0.87 AUC no matter which gradient boosting library I used.

**Why the explanations only show risk increasing reasons:** I used SHAP to
figure out, for each applicant, exactly which of their details pushed their
risk score up. I deliberately only show reasons that made someone look
riskier, never reasons that helped them. That mirrors how real credit
denial letters work in real life, you'd never tell someone "you were
denied partly because of something good about you," that wouldn't make
sense.
## Results Summary

| Model | ROC AUC | PR AUC |
|---|---|---|
| Logistic Regression (baseline) | 0.8597 | 0.3826 |
| XGBoost (tuned) | **0.8691** | **0.4096** |
| XGBoost (after 30 combination hyperparameter search) | 0.8699 | 0.4089 |
| LightGBM (same settings as XGBoost) | 0.8690 | 0.4081 |

5 fold cross validation confirms this is stable, not a lucky split:
XGBoost 0.8662 plus or minus 0.0036, Logistic Regression 0.8532 plus or minus 0.0052.

**KS statistic:** 0.58 (above 0.5 is considered a strong scorecard in credit risk)

**Decision threshold:** 0.56, derived from assuming a missed default costs 10 times
more than a wrongly declined good applicant, not the arbitrary default of 0.5.

**Second dataset check:** the task description mentions imbalance is often under 2%.
Give Me Some Credit is 6.68% imbalanced, so I additionally ran the full pipeline on
the Credit Card Fraud dataset (0.17% imbalance, genuinely under 2%) to confirm the
approach holds up under more extreme imbalance too. That comparison is in the notebook.
**Why the decision threshold is 0.56, not the usual 0.5:** A model just
gives you a probability, it doesn't automatically know where to draw the
line between approve and decline. I calculated this threshold myself by
assuming that missing a real default costs about 10 times more than
wrongly declining a good applicant, then found the cutoff that minimizes
that cost. That's why it's 0.56 instead of a plain 0.5, it's based on an
actual stated assumption, not just a default value nobody thought about.
