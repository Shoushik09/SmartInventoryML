
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Smart Inventory Management",
    page_icon="📦",
    layout="wide"
)

st.title("📦 Smart Inventory Management System")
st.caption("Machine Learning Based Inventory and KPA Analysis")

# LOAD DATASET
@st.cache_data
def load_data():
    data = pd.read_csv("inventory_data.csv")

    required = [
        "Date", "Product", "Category",
        "Sales", "Current Stock", "Unit Price"
    ]

    missing = [col for col in required if col not in data.columns]

    if missing:
        raise ValueError("Missing CSV columns: " + ", ".join(missing))

    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")

    for col in ["Sales", "Current Stock", "Unit Price"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna(subset=required).copy()
    data = data.sort_values(["Product", "Date"])

    return data


try:
    df = load_data()
except Exception as e:
    st.error(f"Unable to load inventory_data.csv: {e}")
    st.stop()

if df.empty:
    st.error("Your CSV file has no valid inventory records.")
    st.stop()

# SIDEBAR
st.sidebar.header("Inventory Controls")

products = sorted(df["Product"].unique())

selected_product = st.sidebar.selectbox(
    "Select Product",
    products
)

forecast_days = st.sidebar.slider(
    "Forecast Days",
    min_value=7,
    max_value=30,
    value=14
)

safety_days = st.sidebar.slider(
    "Safety Stock Buffer (Days)",
    min_value=1,
    max_value=14,
    value=7
)

# FEATURE ENGINEERING
def prepare_features(data):

    data = data.sort_values("Date").copy()

    data["Day"] = data["Date"].dt.day
    data["Month"] = data["Date"].dt.month
    data["Weekday"] = data["Date"].dt.weekday

    data["Lag_1"] = data["Sales"].shift(1)
    data["Lag_7"] = data["Sales"].shift(7)

    data["Rolling_7"] = (
        data["Sales"]
        .shift(1)
        .rolling(7)
        .mean()
    )

    return data.dropna().copy()


feature_columns = [
    "Day", "Month", "Weekday",
    "Lag_1", "Lag_7", "Rolling_7"
]

# PRODUCT-WISE INVENTORY SUMMARY
inventory_summary = df.groupby(
    ["Product", "Category"], as_index=False
).agg(
    Current_Stock=("Current Stock", "last"),
    Average_Daily_Sales=("Sales", "mean"),
    Total_Sales=("Sales", "sum"),
    Unit_Price=("Unit Price", "last")
)

inventory_summary["Stock_Coverage"] = np.where(
    inventory_summary["Average_Daily_Sales"] > 0,
    inventory_summary["Current_Stock"] /
    inventory_summary["Average_Daily_Sales"],
    0
)

inventory_summary["Inventory_Value"] = (
    inventory_summary["Current_Stock"] *
    inventory_summary["Unit_Price"]
)

inventory_summary["Safety_Stock"] = np.ceil(
    inventory_summary["Average_Daily_Sales"] * safety_days
)

inventory_summary["Reorder_Level"] = np.ceil(
    inventory_summary["Average_Daily_Sales"] *
    (safety_days + forecast_days)
)

inventory_summary["Reorder_Quantity"] = np.maximum(
    0,
    inventory_summary["Reorder_Level"] -
    inventory_summary["Current_Stock"]
)

inventory_summary["Stock_Status"] = np.where(
    inventory_summary["Current_Stock"] <=
    inventory_summary["Safety_Stock"],
    "Low Stock",
    np.where(
        inventory_summary["Current_Stock"] <=
        inventory_summary["Reorder_Level"],
        "Reorder Soon",
        "Healthy"
    )
)

# SELECTED PRODUCT DATA
product_data = df[
    df["Product"] == selected_product
].copy().sort_values("Date")

current_stock = int(product_data["Current Stock"].iloc[-1])
total_sales = int(product_data["Sales"].sum())
average_sales = float(product_data["Sales"].mean())
last_date = product_data["Date"].max()

# MODEL TRAINING
model_data = prepare_features(product_data)

model = None
mae = None
evaluation_df = pd.DataFrame()

if len(model_data) >= 30:

    unique_dates = sorted(model_data["Date"].unique())
    split_index = int(len(unique_dates) * 0.8)
    cutoff = unique_dates[split_index]

    train = model_data[model_data["Date"] < cutoff]
    test = model_data[model_data["Date"] >= cutoff]

    if len(train) >= 10 and len(test) > 0:

        evaluation_model = RandomForestRegressor(
            n_estimators=150,
            random_state=42
        )

        evaluation_model.fit(
            train[feature_columns],
            train["Sales"]
        )

        predictions = evaluation_model.predict(
            test[feature_columns]
        )

        mae = mean_absolute_error(
            test["Sales"],
            predictions
        )

        evaluation_df = pd.DataFrame({
            "Date": test["Date"].values,
            "Actual Sales": test["Sales"].values,
            "Predicted Sales": np.round(predictions, 2)
        })

    model = RandomForestRegressor(
        n_estimators=150,
        random_state=42
    )

    model.fit(
        model_data[feature_columns],
        model_data["Sales"]
    )

# DEMAND FORECASTING
history = product_data["Sales"].astype(float).tolist()

forecast = []

for i in range(1, forecast_days + 1):

    future_date = last_date + pd.Timedelta(days=i)

    if model is not None and len(history) >= 7:

        features = pd.DataFrame([{
            "Day": future_date.day,
            "Month": future_date.month,
            "Weekday": future_date.weekday(),
            "Lag_1": history[-1],
            "Lag_7": history[-7],
            "Rolling_7": np.mean(history[-7:])
        }])

        predicted_demand = model.predict(
            features[feature_columns]
        )[0]

        predicted_demand = max(0, predicted_demand)

    else:

        predicted_demand = max(0, average_sales)

    forecast.append({
        "Date": future_date,
        "Predicted Demand": round(predicted_demand, 2)
    })

    history.append(predicted_demand)

forecast_df = pd.DataFrame(forecast)

total_forecast = float(
    forecast_df["Predicted Demand"].sum()
)

# SELECTED PRODUCT KPAs
stock_coverage = (
    current_stock / average_sales
    if average_sales > 0 else 0
)

inventory_turnover = (
    total_sales / current_stock
    if current_stock > 0 else 0
)

recommended_stock = max(
    0,
    int(np.ceil(
        total_forecast +
        average_sales * safety_days -
        current_stock
    ))
)

if current_stock < total_forecast:
    stockout_risk = "High"
elif current_stock < total_forecast + average_sales * safety_days:
    stockout_risk = "Medium"
else:
    stockout_risk = "Low"

# MAIN DASHBOARD
st.divider()
st.subheader("📊 Inventory Performance Dashboard")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Current Stock", f"{current_stock} units")
c2.metric("Average Daily Sales", f"{average_sales:.1f} units")
c3.metric("Forecast Demand", f"{total_forecast:.0f} units")
c4.metric("Model MAE", f"{mae:.2f}" if mae is not None else "N/A")

if model is not None:
    st.success("Random Forest model trained successfully.")
else:
    st.warning("Insufficient data for ML training. Average sales estimate is being used.")

# KPA SECTION
st.divider()
st.subheader("🎯 Key Performance Areas (KPAs)")

k1, k2, k3 = st.columns(3)

k1.metric("Stock Availability", f"{stock_coverage:.1f} days")
k2.metric("Inventory Turnover", f"{inventory_turnover:.2f}")
k3.metric("Stockout Risk", stockout_risk)

# HISTORICAL SALES
st.divider()
st.subheader("📈 Historical Sales Analysis")

fig = px.line(
    product_data,
    x="Date",
    y="Sales",
    title=f"{selected_product} - Daily Sales",
    markers=True
)

st.plotly_chart(fig, use_container_width=True)

# ACTUAL VS PREDICTED
st.divider()
st.subheader("📊 Actual Sales vs Predicted Sales")

if not evaluation_df.empty:

    comparison_df = evaluation_df.melt(
        id_vars=["Date"],
        value_vars=["Actual Sales", "Predicted Sales"],
        var_name="Sales Type",
        value_name="Sales"
    )

    comparison_fig = px.line(
        comparison_df,
        x="Date",
        y="Sales",
        color="Sales Type",
        markers=True,
        title=f"{selected_product} - Model Evaluation"
    )

    st.plotly_chart(
        comparison_fig,
        use_container_width=True
    )

    st.metric("Mean Absolute Error", f"{mae:.2f} units")

else:
    st.warning("Not enough data for model comparison.")

# FUTURE DEMAND FORECAST
st.divider()
st.subheader("🔮 Machine Learning Demand Forecast")

fig2 = px.line(
    forecast_df,
    x="Date",
    y="Predicted Demand",
    markers=True,
    title=f"{selected_product} - Future Demand"
)

st.plotly_chart(fig2, use_container_width=True)

# SELECTED PRODUCT RECOMMENDATION
st.divider()
st.subheader("💡 Inventory Recommendations")

if stockout_risk == "High":
    st.error("High stockout risk! Current stock may not cover predicted demand.")
elif stockout_risk == "Medium":
    st.warning("Moderate stock risk. Consider replenishing inventory.")
else:
    st.success("Current stock appears sufficient for the forecast period.")

st.write(
    f"**Estimated additional stock required: {recommended_stock} units**"
)

# PRODUCT-WISE INVENTORY
st.divider()
st.subheader("📦 Product-wise Inventory Management")

st.write("Inventory status of all available products.")

display_df = inventory_summary[
    [
        "Product",
        "Category",
        "Current_Stock",
        "Average_Daily_Sales",
        "Stock_Coverage",
        "Reorder_Quantity",
        "Stock_Status"
    ]
].copy()

display_df.columns = [
    "Product",
    "Category",
    "Current Stock",
    "Average Daily Sales",
    "Stock Coverage (Days)",
    "Recommended Reorder",
    "Stock Status"
]

st.dataframe(
    display_df.round(2),
    use_container_width=True,
    hide_index=True
)

# LOW STOCK ALERTS
st.subheader("🚨 Low Stock Alerts")

low_stock = inventory_summary[
    inventory_summary["Stock_Status"] == "Low Stock"
]

reorder_soon = inventory_summary[
    inventory_summary["Stock_Status"] == "Reorder Soon"
]

if not low_stock.empty:
    st.error("The following products have low stock:")
    st.dataframe(
        low_stock[["Product", "Current_Stock", "Reorder_Quantity"]],
        use_container_width=True,
        hide_index=True
    )
else:
    st.success("No products are currently below the safety-stock level.")

if not reorder_soon.empty:
    st.warning("These products may need replenishment soon:")
    st.dataframe(
        reorder_soon[["Product", "Current_Stock", "Reorder_Quantity"]],
        use_container_width=True,
        hide_index=True
    )

# CATEGORY ANALYSIS
st.divider()
st.subheader("📊 Category-wise Inventory Analysis")

category_df = inventory_summary.groupby(
    "Category", as_index=False
).agg(
    Total_Stock=("Current_Stock", "sum"),
    Inventory_Value=("Inventory_Value", "sum")
)

category_fig = px.bar(
    category_df,
    x="Category",
    y="Total_Stock",
    color="Category",
    title="Total Stock by Category",
    text="Total_Stock"
)

st.plotly_chart(
    category_fig,
    use_container_width=True
)

# INVENTORY VALUE
total_inventory_value = float(
    inventory_summary["Inventory_Value"].sum()
)

st.metric(
    "💰 Total Inventory Value",
    f"₹{total_inventory_value:,.2f}"
)

value_fig = px.pie(
    category_df,
    names="Category",
    values="Inventory_Value",
    title="Inventory Value Distribution"
)

st.plotly_chart(
    value_fig,
    use_container_width=True
)

# FORECAST REPORT
st.divider()
st.subheader("📋 Forecast Report")

st.dataframe(
    forecast_df,
    use_container_width=True,
    hide_index=True
)

csv = forecast_df.to_csv(index=False)

st.download_button(
    label="📥 Download Forecast Report",
    data=csv,
    file_name="inventory_forecast.csv",
    mime="text/csv"
)

# DOWNLOAD INVENTORY REPORT
inventory_csv = inventory_summary.to_csv(index=False)

st.download_button(
    label="📥 Download Inventory Report",
    data=inventory_csv,
    file_name="inventory_report.csv",
    mime="text/csv"
)

# FOOTER
st.divider()

st.caption(
    "Smart Inventory Management System | "
    "Random Forest ML | Inventory Analytics | KPA Analysis"
)
