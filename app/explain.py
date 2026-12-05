from pathlib import Path

import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parent.parent


def load_background():
    """Raw customers, cleaned the same way as in Stage 4."""
    df = pd.read_csv(ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df = df.drop(columns=["customerID", "Churn"])
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    return df


def to_dense(a):
    return a.toarray() if hasattr(a, "toarray") else np.asarray(a)


def build_explainer(model):
    prep = model.named_steps["prep"]
    clf = model.named_steps["model"]
    background = to_dense(prep.transform(load_background()))
    masker = shap.maskers.Independent(background, max_samples=len(background))
    return shap.LinearExplainer(clf, masker)


def explain_customer(model, explainer, customer):
    """Return per-feature contributions (log-odds) and the base value."""
    prep = model.named_steps["prep"]
    x = to_dense(prep.transform(customer))
    values = np.asarray(explainer.shap_values(x))[0]
    names = prep.get_feature_names_out()

    # "cat__Contract_Two year" -> "Contract", "num__tenure" -> "tenure"
    original = [n.split("__", 1)[1].split("_", 1)[0] for n in names]
    grouped = pd.Series(values, index=original).groupby(level=0).sum()

    factors = pd.DataFrame(
        {"feature": grouped.index, "contribution": grouped.values}
    )
    factors["label"] = [f"{f} = {customer[f].iloc[0]}" for f in factors["feature"]]
    factors = factors.sort_values(
        "contribution", key=abs, ascending=False
    ).reset_index(drop=True)

    base_value = float(np.ravel(explainer.expected_value)[0])
    return factors, base_value
