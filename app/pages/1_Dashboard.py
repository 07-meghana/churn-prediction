from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent.parent

st.set_page_config(page_title="Churn Dashboard", page_icon="📊", layout="wide")


@st.cache_data
def load_data():
    df = pd.read_csv(ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["Churned"] = (df["Churn"] == "Yes").astype(int)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df["Tenure group"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12 months", "13-24 months", "25-48 months", "49-72 months"],
    )
    return df


df = load_data()

st.title("📊 Churn Dashboard")
st.write("Where is churn happening across all 7,043 customers?")

overall = df["Churned"].mean() * 100
lost_revenue = df.loc[df["Churned"] == 1, "MonthlyCharges"].sum()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Customers", f"{len(df):,}")
k2.metric("Overall churn rate", f"{overall:.1f}%")
k3.metric("Customers who churned", f"{df['Churned'].sum():,}")
k4.metric("Monthly revenue lost", f"${lost_revenue:,.0f}")

st.divider()
st.subheader("Churn rate by group")

options = [
    "Contract",
    "InternetService",
    "PaymentMethod",
    "Tenure group",
    "SeniorCitizen",
    "PaperlessBilling",
]
choice = st.selectbox("Group customers by", options)

summary = (
    df.groupby(choice, observed=True)
    .agg(Customers=("Churned", "size"), churn=("Churned", "mean"))
    .reset_index()
)
summary["Churn rate (%)"] = (summary["churn"] * 100).round(1)

left, right = st.columns([2, 1])
with left:
    st.bar_chart(summary.set_index(choice)["Churn rate (%)"])
with right:
    st.dataframe(
        summary[[choice, "Customers", "Churn rate (%)"]], hide_index=True
    )

st.caption(
    f"Overall churn rate is {overall:.1f}%. Groups above this line lose more "
    "customers than average."
)

st.divider()
st.subheader("Monthly charges: churned vs stayed")
avg_charges = df.groupby("Churn")["MonthlyCharges"].mean().round(2)
c1, c2 = st.columns(2)
c1.metric("Average monthly charge (stayed)", f"${avg_charges['No']:.2f}")
c2.metric("Average monthly charge (churned)", f"${avg_charges['Yes']:.2f}")

st.caption(
    "This dashboard shows patterns, not causes. A group with high churn is a "
    "place to investigate, not proof of why customers leave."
)
