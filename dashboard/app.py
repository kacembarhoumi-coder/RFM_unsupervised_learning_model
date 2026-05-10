import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as st_sns
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from pipeline import config

st.set_page_config(page_title="RFM Dashboard", layout="wide")

st.title("RFM Customer Segmentation Dashboard")

try:
    df = pd.read_csv(config.OUTPUT_CSV_FILE)
    st.success("Successfully loaded model outputs!")
except FileNotFoundError:
    st.error("Output file not found. Please run the training pipeline first.")
    st.stop()

# Summary Metrics
st.header("Segment Overview")
summary = df.groupby('segment_merged').agg(
    customers=('CustomerID', 'count'),
    avg_recency=('recency', 'mean'),
    avg_freq=('frequency', 'mean'),
    avg_monetary=('monetary', 'mean'),
    total_rev=('monetary', 'sum')
).reset_index()

summary['pct_revenue'] = (summary['total_rev'] / df['monetary'].sum() * 100).round(1)

st.dataframe(summary.style.format({
    "avg_recency": "{:.1f}",
    "avg_freq": "{:.1f}",
    "avg_monetary": "${:.2f}",
    "total_rev": "${:.2f}",
    "pct_revenue": "{:.1f}%"
}))

# Visualizations
col1, col2 = st.columns(2)

with col1:
    st.subheader("Customers per Segment")
    fig, ax = plt.subplots()
    bars = ax.barh(summary['segment_merged'], summary['customers'], color='#7F77DD')
    ax.set_xlabel('Number of Customers')
    st.pyplot(fig)

with col2:
    st.subheader("Revenue Share (%)")
    fig, ax = plt.subplots()
    ax.barh(summary['segment_merged'], summary['pct_revenue'], color='#1D9E75')
    ax.set_xlabel('% of Total Revenue')
    st.pyplot(fig)

st.subheader("Detailed Data")
st.dataframe(df.head(100))
