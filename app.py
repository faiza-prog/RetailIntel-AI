
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="RetailIntel AI",
    page_icon="📊",
    layout="wide"
)

DATA = Path(__file__).parent / "data"

@st.cache_data
def load_data(filename):
    return pd.read_csv(DATA / filename)

overview = load_data("overview.csv")
monthly = load_data("monthly_sales.csv")
products = load_data("top_products.csv")
countries = load_data("country_sales.csv")
customers = load_data("customer_segments.csv")
segments = load_data("segment_summary.csv")
forecast = load_data("sales_forecast.csv")
results = load_data("model_results.csv")
weekly = load_data("weekly_sales.csv")
comparison = load_data("model_comparison.csv")

customers["Cluster"] = customers["Cluster"].astype(str)

st.sidebar.title("📊 RetailIntel AI")

st.sidebar.caption(
    "Customer Intelligence & Sales Forecasting"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Business Overview",
        "Sales Analysis",
        "Customer Segmentation",
        "Sales Forecasting",
        "Model Evaluation",
        "About Project"
    ]
)

st.sidebar.divider()
st.sidebar.info("Historical Retail Data: 2009–2011")

# PAGE 1: BUSINESS OVERVIEW

if page == "Business Overview":

    st.title("Business Intelligence Dashboard")

    st.caption(
        "Data-driven retail performance and customer insights"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Gross Sales",
        f"£{overview.TotalSales.iloc[0]:,.0f}"
    )

    c2.metric(
        "Known Customers",
        f"{overview.TotalCustomers.iloc[0]:,.0f}"
    )

    c3.metric(
        "Total Orders",
        f"{overview.TotalOrders.iloc[0]:,.0f}"
    )

    c4.metric(
        "Average Order Value",
        f"£{overview.AverageOrderValue.iloc[0]:,.2f}"
    )

    st.divider()

    fig = px.area(
        monthly,
        x="YearMonth",
        y="TotalSales",
        title="Monthly Sales Performance",
        template="plotly_white",
        labels={"TotalSales": "Gross Sales (£)"}
    )

    st.plotly_chart(fig)

# PAGE 2: SALES ANALYSIS

elif page == "Sales Analysis":

    st.title("Sales Performance Analysis")

    fig = px.bar(
        products,
        x="TotalSales",
        y="Description",
        orientation="h",
        color="TotalSales",
        title="Top 10 Products by Gross Sales",
        color_continuous_scale="Blues"
    )

    fig.update_yaxes(
        categoryorder="total ascending"
    )

    st.plotly_chart(fig)

    fig = px.bar(
        countries,
        x="Country",
        y="TotalSales",
        color="TotalSales",
        title="Country-wise Sales Performance",
        color_continuous_scale="Teal"
    )

    st.plotly_chart(fig)

# PAGE 3: CUSTOMER SEGMENTATION

elif page == "Customer Segmentation":

    st.title("AI Customer Segmentation")

    st.caption(
        "RFM Analysis and K-Means Clustering"
    )

    c1, c2 = st.columns(2)

    c1.metric("Total Customers", len(customers))

    c2.metric(
        "Customer Segments",
        customers["Cluster"].nunique()
    )

    selected = st.selectbox(
        "Select Customer Cluster",
        ["All"] + sorted(
            customers["Cluster"].unique().tolist()
        )
    )

    if selected == "All":
        filtered = customers.copy()
    else:
        filtered = customers[
            customers["Cluster"] == selected
        ].copy()

    fig = px.scatter(
        filtered,
        x="Frequency",
        y="Monetary",
        color="Cluster",
        log_x=True,
        log_y=True,
        hover_data=["Recency"],
        title="Customer Purchasing Behaviour",
        template="plotly_white"
    )

    st.plotly_chart(fig)

    st.subheader("Customer Segment Summary")

    st.dataframe(segments)

    st.subheader("Customer Profiles")

    st.dataframe(filtered)

# PAGE 4: SALES FORECASTING

elif page == "Sales Forecasting":

    st.title("Predictive Sales Analytics")

    st.metric(
        "Selected Forecasting Model",
        results.iloc[0]["Model"]
    )

    weekly["InvoiceDate"] = pd.to_datetime(
        weekly["InvoiceDate"]
    )

    forecast["Week"] = pd.to_datetime(
        forecast["Week"]
    )

    history_chart = weekly.set_index(
        "InvoiceDate"
    )[["ActualSales"]]

    future_chart = forecast.set_index(
        "Week"
    )[["PredictedSales"]]

    chart = pd.concat(
        [history_chart, future_chart],
        axis=1
    ).sort_index()

    st.line_chart(chart)

    st.subheader("Eight-Week Sales Forecast")

    st.dataframe(forecast)

    st.info(
        "Forecasts begin after the last complete historical "
        "week and do not represent current market predictions."
    )

# PAGE 5: MODEL EVALUATION

elif page == "Model Evaluation":

    st.title("Forecasting Model Evaluation")

    st.metric(
        "Best Performing Model by MAE",
        results.iloc[0]["Model"]
    )

    st.dataframe(results.round(2))

    fig = px.bar(
        results,
        x="Model",
        y=["MAE", "RMSE"],
        barmode="group",
        title="Forecasting Model Error Comparison"
    )

    st.plotly_chart(fig)

    st.subheader("Actual vs Predicted Sales")

    st.line_chart(
        comparison.set_index("Week")
    )

    st.caption(
        "Lower MAE and RMSE indicate lower prediction error."
    )

# PAGE 6: ABOUT PROJECT

else:

    st.title("About RetailIntel AI")

    st.markdown("""
    ### Project Overview

    RetailIntel AI is a data science project
    developed to analyze historical retail
    transactions, identify customer segments
    and forecast weekly sales.

    ### Technologies

    - Python
    - Pandas and NumPy
    - SQL and SQLite
    - Scikit-learn
    - Statsmodels
    - Streamlit and Plotly

    ### Methodology

    - Data Cleaning and Feature Engineering
    - Exploratory Data Analysis
    - RFM Customer Analysis
    - K-Means Clustering
    - Elbow Method and Silhouette Score
    - Time-Series Forecasting
    - Comparative Model Evaluation

    ### Dataset

    Online Retail II — UCI Machine Learning
    Repository.

    DOI: https://doi.org/10.24432/C5CG6D

    ### Project Limitations

    - Historical retail data from 2009–2011.
    - Returns and cancellations are excluded.
    - Sales represent positive gross transactions.
    - Model selection uses an eight-week holdout.
    - Forecasts are experimental estimates.
    """)

st.sidebar.divider()

st.sidebar.caption(
    "RetailIntel AI | Data Science Portfolio Project"
)
