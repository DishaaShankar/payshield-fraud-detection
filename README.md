# PayShield: Mobile Financial Fraud Detection

An interactive Streamlit web application for detecting fraudulent mobile financial transactions using pre-transaction features, stratified cross-validation, and a tuned `0.20` decision threshold for Random Forest.

## Project Structure

- `app.py` — 4-page Streamlit application (`Dashboard`, `Predict Transaction`, `Model Performance`, `Data Explorer`)
- `model_utils.py` — Modular data loading, pre-transaction feature engineering, 80/20 holdout split with training-only cross-validation, and prediction utilities
- `notebooks/fraud_detection.ipynb` — Exploratory analysis, model comparison, threshold optimization, permutation importance, and chronological diagnostic
- `dataset/Fraud_Analysis_Dataset.csv` — Source transaction dataset (`11,142` rows)
- `requirements.txt` — Python package dependencies

## Setup & Run Locally

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Launch the Streamlit app from the repository root:

```bash
streamlit run app.py
```

## Key Methodology Notes

- **Prediction Objective**: The application estimates fraud risk using information available before transaction completion.
- **Feature Engineering**: Includes transaction amount relative to sender balance, full-balance requests, zero-balance indicators, and merchant recipient information.
- **Excluded Features**: Post-transaction balances and raw account identifiers are excluded. The `step` column is also excluded because of the unusual time distribution observed in this dataset.
- **Model Evaluation**: Logistic Regression, Random Forest, and Gradient Boosting are compared using five-fold stratified cross-validation on the training split, with an untouched 20% holdout set evaluated once.
- **Model Selection & Retraining**: Random Forest was selected based on its Average Precision performance, and a `0.20` decision threshold was tuned for it using out-of-fold predictions and assumed financial costs (`0.50` is used as an unoptimised default for other models). Note that this application retrains models when its model cache is empty rather than loading the saved notebook artifact directly.
- **Dataset Limitation**: Legitimate transactions appear only in steps 1–7, while fraudulent transactions extend to step 95. Chronological validation is therefore limited, and broader time-based data is required before real-world deployment.
- **Financial Impact**: Estimated potentially preventable fraud value is based on the assumption that correctly identified fraudulent transactions can be blocked. It is not verified financial savings.
