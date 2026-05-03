import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import time
import os

st.set_page_config(page_title="Sales Dashboard", page_icon="🚀", layout="wide")
st.title("🚀 Sales Analysis Dashboard")
st.markdown("Interactive dashboard — AI/ML + Data Analysis Project")
st.divider()

@st.cache_data
def load_data():
    if not os.path.exists("data/sales_data.csv"):
        st.warning("Dataset not found! Run generate_data.py first.")
        st.stop()
    return pd.read_csv("data/sales_data.csv", parse_dates=["date"])

df = load_data()

# Sidebar filters
st.sidebar.header("🔧 Filters")
regions  = st.sidebar.multiselect("Region",  df["region"].unique(),  default=df["region"].unique().tolist())
products = st.sidebar.multiselect("Product", df["product"].unique(), default=df["product"].unique().tolist())
channels = st.sidebar.multiselect("Channel", df["channel"].unique(), default=df["channel"].unique().tolist())

df_f = df[df["region"].isin(regions) & df["product"].isin(products) & df["channel"].isin(channels)]

# KPIs
k1, k2, k3, k4 = st.columns(4)
k1.metric("💰 Total Revenue",   f"₹{df_f['revenue'].sum()/1e7:.2f} Cr")
k2.metric("🧾 Total Orders",    f"{len(df_f):,}")
k3.metric("📦 Avg Order Value", f"₹{df_f['revenue'].mean():,.0f}")
k4.metric("⭐ Avg Rating",      f"{df_f['customer_rating'].mean():.2f} / 5")
st.divider()

# Charts
c1, c2 = st.columns(2)
with c1:
    fig = px.bar(df_f.groupby("region")["revenue"].sum().reset_index(),
                 x="region", y="revenue", title="Revenue by Region",
                 color="revenue", color_continuous_scale="viridis")
    st.plotly_chart(fig, use_container_width=True)

with c2:
    fig = px.bar(df_f.groupby("product")["revenue"].sum().reset_index().sort_values("revenue"),
                 x="revenue", y="product", orientation="h",
                 title="Revenue by Product", color="revenue",
                 color_continuous_scale="magma")
    st.plotly_chart(fig, use_container_width=True)

c3, c4 = st.columns(2)
with c3:
    fig = px.pie(df_f.groupby("channel")["revenue"].sum().reset_index(),
                 names="channel", values="revenue", title="Revenue by Channel")
    st.plotly_chart(fig, use_container_width=True)

with c4:
    df_f["month"] = df_f["date"].dt.month
    fig = px.line(df_f.groupby("month")["revenue"].sum().reset_index(),
                  x="month", y="revenue", title="Monthly Trend", markers=True)
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# ML Model
st.subheader("🤖 Revenue Prediction Model")
if st.button("Train ML Model", type="primary"):
    with st.spinner("Training..."):
        sample = df_f.sample(min(50000, len(df_f)))
        le = LabelEncoder()
        for col in ["region", "product", "category", "channel"]:
            sample[col] = le.fit_transform(sample[col])
        features = ["region","product","category","channel","quantity","unit_price","discount","customer_age"]
        X, y = sample[features], sample["revenue"]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        start = time.time()
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
    m1, m2, m3 = st.columns(3)
    m1.metric("Training Time", f"{time.time()-start:.1f}s")
    m2.metric("R² Score",      f"{r2_score(y_test, y_pred):.4f}")
    m3.metric("MAE",           f"₹{mean_absolute_error(y_test, y_pred):,.0f}")

st.divider()
st.subheader("🗃️ Raw Data")
st.dataframe(df_f.head(500), use_container_width=True)