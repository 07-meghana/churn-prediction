import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from explain import build_explainer, explain_customer

ROOT = Path(__file__).resolve().parent.parent

st.set_page_config(page_title="Churn Predictor", page_icon="📉", layout="wide")


@st.cache_resource
def load_artifacts():
    model = joblib.load(ROOT / "models" / "churn_model.joblib")
    with open(ROOT / "models" / "threshold.json") as f:
        threshold = json.load(f)["threshold"]
    return model, threshold


model, threshold = load_artifacts()


@st.cache_resource
def get_explainer():
    return build_explainer(model)


explainer = get_explainer()

st.title("📉 Customer Churn Prediction")
st.write("Enter the customer's details and click **Predict** to see the churn risk.")

with st.form("customer_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Customer")
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior citizen", ["No", "Yes"])
        partner = st.selectbox("Has partner", ["No", "Yes"])
        dependents = st.selectbox("Has dependents", ["No", "Yes"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)

    with col2:
        st.subheader("Services")
        phone = st.selectbox("Phone service", ["Yes", "No"])
        multiple = st.selectbox("Multiple lines", ["No", "Yes"])
        internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        security = st.selectbox("Online security", ["No", "Yes"])
        backup = st.selectbox("Online backup", ["No", "Yes"])
        protection = st.selectbox("Device protection", ["No", "Yes"])
        support = st.selectbox("Tech support", ["No", "Yes"])
        tv = st.selectbox("Streaming TV", ["No", "Yes"])
        movies = st.selectbox("Streaming movies", ["No", "Yes"])

    with col3:
        st.subheader("Account")
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
        payment = st.selectbox(
            "Payment method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly = st.number_input(
            "Monthly charges", min_value=0.0, max_value=200.0, value=70.0, step=0.5
        )

    submitted = st.form_submit_button("Predict")

if submitted:
    # Rules from the training data
    if phone == "No":
        multiple = "No phone service"
    if internet == "No":
        security = backup = protection = support = tv = movies = "No internet service"

    customer = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": protection,
        "TechSupport": support,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": tenure * monthly,
    }])

    proba = float(model.predict_proba(customer)[0, 1])

    st.divider()
    st.subheader("Prediction")
    m1, m2, m3 = st.columns(3)
    m1.metric("Churn probability", f"{proba:.1%}")
    m2.metric("Decision threshold", f"{threshold:.0%}")
    m3.metric("Stay probability", f"{1 - proba:.1%}")
    st.progress(min(max(proba, 0.0), 1.0))

    if proba >= 0.5:
        st.error("🔴 HIGH risk of churn. Prioritise a retention offer.")
    elif proba >= threshold:
        st.warning("🟠 MEDIUM risk of churn. Flagged for a retention offer.")
    else:
        st.success("🟢 LOW risk. This customer is likely to stay.")

    st.caption(
        f"Customers with probability of {threshold:.0%} or more are flagged, "
        "using the cost-based threshold chosen in Stage 6."
    )

    # ---- Part C: contributing factors ----
    st.divider()
    st.subheader("Why this prediction?")

    factors, base_value = explain_customer(model, explainer, customer)

    top = factors.head(8).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ["#d62728" if v > 0 else "#2ca02c" for v in top["contribution"]]
    ax.barh(top["label"], top["contribution"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Effect on churn risk (log-odds): green lowers, red raises")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    up = factors[factors["contribution"] > 0].head(3)
    down = factors[factors["contribution"] < 0].head(3)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**🔴 Pushing risk UP**")
        for _, r in up.iterrows():
            st.markdown(f"- {r['label']} ({r['contribution']:+.2f})")
    with c2:
        st.markdown("**🟢 Pushing risk DOWN**")
        for _, r in down.iterrows():
            st.markdown(f"- {r['label']} ({r['contribution']:+.2f})")

    st.caption(
        "Tenure, MonthlyCharges and TotalCharges overlap, so read them together, "
        "not one by one."
    )

    with st.expander("How the numbers add up"):
        total = base_value + factors["contribution"].sum()
        st.write(f"Average-customer starting value: {base_value:.3f} (log-odds)")
        st.write(f"Sum of all contributions: {factors['contribution'].sum():+.3f}")
        st.write(f"Total: {total:.3f}, which is a probability of {1 / (1 + np.exp(-total)):.1%}")
