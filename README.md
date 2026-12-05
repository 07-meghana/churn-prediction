# Customer Churn Prediction and Retention Insights System

**Live demo: [meghana-churn-prediction.streamlit.app](https://meghana-churn-prediction.streamlit.app/)**

An end-to-end machine learning project that predicts which telecom customers are likely to leave, explains why, and turns the prediction into a business decision using a cost-based threshold. It includes a Streamlit app with a prediction form, per-customer explanations, and a dashboard.

## Problem

Winning a new customer usually costs more than keeping an existing one. If we can find the customers most likely to churn, the company can target them with a retention offer. The goal is not just accuracy: it is to decide **whom to contact** so that total cost is lowest.

## Dataset

- IBM Telco Customer Churn dataset (Kaggle): 7,043 customers, 19 input features after dropping the customer ID.
- Target: `Churn` (Yes/No). 26.5% of customers churned, so always predicting "stays" would be 73.5% accurate and useless.
- `TotalCharges` has 11 blank values for customers with tenure 0. These are set to 0 (no bills yet).

## Approach

1. **EDA:** churn by contract, tenure, internet service, payment method and charges.
2. **Preprocessing:** a scikit-learn `ColumnTransformer` (scaling for numeric columns, one-hot encoding for categorical columns) inside a `Pipeline`, so training and the app use identical steps and there is no data leakage.
3. **Models compared:** Dummy baseline, Logistic Regression, Decision Tree, Random Forest, with cross-validation.
4. **Imbalance and threshold:** class weights, then a **cost-based threshold** chosen on training cross-validation only.
5. **Explainability:** logistic regression coefficients, permutation importance, and SHAP for single-customer explanations.
6. **App:** Streamlit prediction form, SHAP-based "Why this prediction?" chart, and a dashboard.

## Results

Model comparison on the held-out test set:

| Model | ROC-AUC |
|---|---|
| Logistic Regression | 0.842 |
| Decision Tree | 0.828 |
| Random Forest | 0.843 |

At the default 0.5 threshold, the three models were statistically tied (the cross-validation F1 spread was larger than the gaps between models). **Logistic Regression was chosen because it is simple and explainable.**

Final model: Logistic Regression with a **0.25 decision threshold**, chosen from a cost model on training data only.

| Metric (test set) | Value |
|---|---|
| Recall | 0.81 (303 of 374 churners caught) |
| Precision | 0.50 |
| Missed churners (FN) | 71 |
| False alarms (FP) | 305 |

| Strategy | Expected cost per customer |
|---|---|
| Flag nobody | Rs 1,592 |
| Flag everyone | Rs 1,456 |
| **Model at threshold 0.25** | **Rs 1,292** |

Compared with flagging everyone, the model saves about Rs 164 per customer (about 11%). The cost curve is flat between thresholds 0.15 and 0.30, so the exact threshold is not sensitive.

**Cost assumptions (not measured facts):** a retention offer costs Rs 500 per flagged customer, a churner who leaves costs Rs 6,000 in lost revenue, and an offer saves 40% of churners. In a real project these would be verified with an A/B test.

## What drives churn

- **Raises risk:** short tenure, month-to-month contract, fiber optic internet.
- **Lowers risk:** long tenure, two-year contract, DSL internet.
- `tenure`, `MonthlyCharges` and `TotalCharges` carry overlapping information, so their SHAP values should be read together as a group.

## The app

- **Predict page:** enter a customer's details to get the churn probability, a risk level, and a chart of the factors pushing the risk up or down.
- **Dashboard page:** churn rate by contract, internet service, payment method, tenure group and more, plus the monthly revenue lost to churn.

## Notebooks

| Notebook | Contents |
|---|---|
| [01_data_and_eda.ipynb](notebooks/01_data_and_eda.ipynb) | Problem definition, data checks, exploratory analysis |
| [02_preprocessing_modeling_shap.ipynb](notebooks/02_preprocessing_modeling_shap.ipynb) | Preprocessing pipeline, model comparison, cost-based threshold, SHAP explanations |
## Project structure

```text
churn-prediction/
  app/
    app.py              # prediction form and SHAP explanation
    explain.py          # SHAP helper functions
    pages/
      1_Dashboard.py    # churn dashboard
  data/                 # Telco CSV
  models/               # saved pipeline and threshold
  notebooks/            # analysis notebooks
  src/                  # helper scripts
  requirements.txt
  README.md
```
## Run locally

```powershell
git clone https://github.com/07-meghana/churn-prediction.git
cd churn-prediction
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app/app.py
```

On macOS or Linux, activate with `source venv/bin/activate`. The saved model needs scikit-learn 1.6.1, which `requirements.txt` pins.

## Limitations

- The saved app model was refitted on all 7,043 customers, so all reported scores come from the earlier train-only model.
- The cost figures are assumptions. Real savings depend on real offer costs and success rates.
- The dataset is a single snapshot from one telecom company, so the model may not transfer to other companies or time periods.
- In the app, `TotalCharges` is estimated as tenure times monthly charges.
- The dashboard shows patterns, not causes.

## Tech stack

Python, pandas, NumPy, scikit-learn, SHAP, Matplotlib, Seaborn, Streamlit, Git and GitHub.


