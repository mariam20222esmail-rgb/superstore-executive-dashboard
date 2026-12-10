"""
Executive BI Dashboard — Superstore Sales
BIDM · Section 5 · Assignment 3

Run locally:
    streamlit run app.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# ─────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Superstore Executive Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Relative path (no hardcoded local paths) — works locally and on Streamlit Cloud
DATA_PATH = Path(__file__).parent / "data" / "superstore.csv"

COLOR_SEQ = ["#2563EB", "#F59E0B", "#10B981", "#EF4444", "#8B5CF6", "#06B6D4"]


# ─────────────────────────────────────────────────────────────
# Data loading & cleaning
# ─────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading data…")
def load_data(path: Path) -> pd.DataFrame:
    """Load the Superstore CSV, clean it, and add helper columns."""
    df = pd.read_csv(path, encoding="latin-1")

    # Standardise column names: "Sub-Category" -> "Sub_Category", "Order Date" -> "Order_Date"
    df.columns = df.columns.str.strip().str.replace("-", "_").str.replace(" ", "_")

    # Types
    df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")
    df["Ship_Date"] = pd.to_datetime(df["Ship_Date"], errors="coerce")
    for col in ["Sales", "Profit", "Discount", "Quantity"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Cleaning: drop exact duplicates & rows missing key fields
    df = df.drop_duplicates()
    df = df.dropna(subset=["Order_Date", "Sales", "Profit"])

    # Helper columns
    df["Year"] = df["Order_Date"].dt.year
    df["Month"] = df["Order_Date"].dt.to_period("M").dt.to_timestamp()
    df["Ship_Days"] = (df["Ship_Date"] - df["Order_Date"]).dt.days
    df["Discount_Band"] = pd.cut(
        df["Discount"],
        bins=[-0.01, 0, 0.2, 0.4, 1],
        labels=["No discount", "1–20%", "21–40%", "40%+"],
    )
    return df


def fmt_money(x: float) -> str:
    if abs(x) >= 1_000_000:
        return f"${x / 1_000_000:,.2f}M"
    if abs(x) >= 1_000:
        return f"${x / 1_000:,.1f}K"
    return f"${x:,.0f}"


def pct_change(curr: float, prev: float):
    if prev == 0 or pd.isna(prev):
        return None
    return (curr - prev) / abs(prev) * 100


def kpis(d: pd.DataFrame) -> dict:
    sales = d["Sales"].sum()
    profit = d["Profit"].sum()
    orders = d["Order_ID"].nunique()
    return {
        "sales": sales,
        "profit": profit,
        "margin": (profit / sales * 100) if sales else 0.0,
        "orders": orders,
        "aov": (sales / orders) if orders else 0.0,
    }


# ─────────────────────────────────────────────────────────────
# Load
# ─────────────────────────────────────────────────────────────
if not DATA_PATH.exists():
    st.error(
        "Data file not found. Put the Superstore CSV at `data/superstore.csv` "
        "(see README for the download link)."
    )
    st.stop()

df = load_data(DATA_PATH)

# ─────────────────────────────────────────────────────────────
# Sidebar filters
# ─────────────────────────────────────────────────────────────
st.sidebar.title("🎛️ Filters")

years = sorted(df["Year"].unique().tolist())
sel_years = st.sidebar.multiselect("Year", years, default=years)

regions = sorted(df["Region"].unique().tolist())
sel_regions = st.sidebar.multiselect("Region", regions, default=regions)

categories = sorted(df["Category"].unique().tolist())
sel_categories = st.sidebar.multiselect("Category", categories, default=categories)

segments = sorted(df["Segment"].unique().tolist())
sel_segments = st.sidebar.multiselect("Customer Segment", segments, default=segments)

st.sidebar.markdown("---")
margin_target = st.sidebar.slider("🎯 Profit-margin target (%)", 0, 30, 12)
st.sidebar.caption("Data: Superstore Sales (Kaggle) · 2014–2017")

# Apply non-year filters first (reused for the YoY comparison)
base = df[
    df["Region"].isin(sel_regions)
    & df["Category"].isin(sel_categories)
    & df["Segment"].isin(sel_segments)
]
fdf = base[base["Year"].isin(sel_years)]

# ─────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────
st.title("📊 Superstore Executive Dashboard")
st.caption("Sales, profitability and discount performance across regions, categories and segments.")

# Empty-state handling
if fdf.empty:
    st.warning(
        "⚠️ No data matches the current filters. "
        "Select at least one value in every filter on the sidebar."
    )
    st.stop()

# ─────────────────────────────────────────────────────────────
# KPI cards (deltas = latest selected year vs the year before it)
# ─────────────────────────────────────────────────────────────
k = kpis(fdf)

latest_year = max(sel_years)
curr_k = kpis(base[base["Year"] == latest_year])
prev_df = base[base["Year"] == latest_year - 1]
prev_k = kpis(prev_df) if not prev_df.empty else None


def yoy(key):
    if prev_k is None:
        return None
    ch = pct_change(curr_k[key], prev_k[key])
    return None if ch is None else f"{ch:+.1f}% YoY ({latest_year})"


c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("💰 Total Sales", fmt_money(k["sales"]), yoy("sales"))
c2.metric("📈 Total Profit", fmt_money(k["profit"]), yoy("profit"))
c3.metric(
    "🎯 Profit Margin",
    f"{k['margin']:.1f}%",
    f"{k['margin'] - margin_target:+.1f} pts vs {margin_target}% target",
)
c4.metric("🧾 Orders", f"{k['orders']:,}", yoy("orders"))
c5.metric("🛒 Avg Order Value", fmt_money(k["aov"]), yoy("aov"))

# ─────────────────────────────────────────────────────────────
# Automated insight callout
# ─────────────────────────────────────────────────────────────
by_region = fdf.groupby("Region")[["Sales", "Profit"]].sum()
top_region = by_region["Sales"].idxmax()
top_region_share = by_region["Sales"].max() / by_region["Sales"].sum() * 100

by_sub = fdf.groupby("Sub_Category")["Profit"].sum().sort_values()
worst_sub, worst_profit = by_sub.index[0], by_sub.iloc[0]
best_sub, best_profit = by_sub.index[-1], by_sub.iloc[-1]

hi_disc = fdf[fdf["Discount"] > 0.2]
hi_disc_margin = (hi_disc["Profit"].sum() / hi_disc["Sales"].sum() * 100) if not hi_disc.empty else np.nan

insights = [
    f"**{top_region}** is the top region with **{top_region_share:.0f}%** of sales.",
    f"**{best_sub}** is the most profitable sub-category ({fmt_money(best_profit)}).",
]
if worst_profit < 0:
    insights.append(f"**{worst_sub}** is losing money ({fmt_money(worst_profit)}) — review pricing/discounts.")
else:
    insights.append(f"**{worst_sub}** has the lowest profit ({fmt_money(worst_profit)}).")
if not np.isnan(hi_disc_margin):
    insights.append(f"Orders with discounts above 20% run at a **{hi_disc_margin:.1f}%** margin.")

box = st.success if k["margin"] >= margin_target else st.warning
box("💡 **Automated insights:** " + " · ".join(insights))

st.markdown("---")

# ─────────────────────────────────────────────────────────────
# Visuals
# ─────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📈 Trend & Comparison", "🔍 Relationship & Drill-down", "📋 Data"])

with tab1:
    # 1) TREND — monthly sales & profit
    monthly = fdf.groupby("Month")[["Sales", "Profit"]].sum().reset_index()
    fig_trend = px.line(
        monthly.melt(id_vars="Month", var_name="Metric", value_name="Amount"),
        x="Month", y="Amount", color="Metric", markers=True,
        title="Monthly Sales & Profit Trend",
        color_discrete_sequence=COLOR_SEQ,
    )
    fig_trend.update_layout(hovermode="x unified", yaxis_tickprefix="$", legend_title=None)
    st.plotly_chart(fig_trend, use_container_width=True)

    col_a, col_b = st.columns(2)

    # 2) COMPARISON — sub-category sales coloured by profit
    sub = (
        fdf.groupby("Sub_Category")[["Sales", "Profit"]].sum()
        .sort_values("Sales").reset_index()
    )
    fig_sub = px.bar(
        sub, x="Sales", y="Sub_Category", orientation="h", color="Profit",
        color_continuous_scale="RdYlGn", color_continuous_midpoint=0,
        title="Sales by Sub-Category (colour = profit)",
        labels={"Sub_Category": ""},
    )
    fig_sub.update_layout(xaxis_tickprefix="$", height=520)
    col_a.plotly_chart(fig_sub, use_container_width=True)

    # 2b) COMPARISON — region by year
    reg_year = fdf.groupby(["Region", "Year"])["Sales"].sum().reset_index()
    reg_year["Year"] = reg_year["Year"].astype(str)
    fig_reg = px.bar(
        reg_year, x="Region", y="Sales", color="Year", barmode="group",
        title="Sales by Region and Year", color_discrete_sequence=COLOR_SEQ,
    )
    fig_reg.update_layout(yaxis_tickprefix="$", height=520)
    col_b.plotly_chart(fig_reg, use_container_width=True)

with tab2:
    col_c, col_d = st.columns(2)

    # 3) RELATIONSHIP — discount vs profit (OLS trendline uses statsmodels)
    fig_scatter = px.scatter(
        fdf, x="Discount", y="Profit", color="Category",
        trendline="ols", trendline_scope="overall", trendline_color_override="#111827",
        opacity=0.55, hover_data=["Product_Name", "Sales"],
        title="Discount vs Profit (with OLS trendline)",
        color_discrete_sequence=COLOR_SEQ,
    )
    fig_scatter.update_layout(xaxis_tickformat=".0%", yaxis_tickprefix="$", height=520)
    col_c.plotly_chart(fig_scatter, use_container_width=True)

    # 4) DRILL-DOWN — click a slice to zoom in: Category → Sub-Category
    drill = fdf.groupby(["Category", "Sub_Category"])[["Sales", "Profit"]].sum().reset_index()
    fig_sun = px.sunburst(
        drill, path=["Category", "Sub_Category"], values="Sales", color="Profit",
        color_continuous_scale="RdYlGn", color_continuous_midpoint=0,
        title="Drill-down: Category → Sub-Category (click to zoom)",
    )
    fig_sun.update_layout(height=520)
    col_d.plotly_chart(fig_sun, use_container_width=True)

    # Discount band summary
    band = (
        fdf.groupby("Discount_Band", observed=True)
        .agg(Sales=("Sales", "sum"), Profit=("Profit", "sum"))
        .reset_index()
    )
    band["Margin %"] = band["Profit"] / band["Sales"] * 100
    fig_band = px.bar(
        band, x="Discount_Band", y="Margin %", color="Margin %",
        color_continuous_scale="RdYlGn", color_continuous_midpoint=0,
        title="Profit Margin by Discount Level", text_auto=".1f",
        labels={"Discount_Band": "Discount level"},
    )
    fig_band.add_hline(y=margin_target, line_dash="dash", annotation_text=f"Target {margin_target}%")
    st.plotly_chart(fig_band, use_container_width=True)

with tab3:
    st.subheader("Filtered data")
    show_cols = [
        "Order_ID", "Order_Date", "Region", "State", "Segment", "Category",
        "Sub_Category", "Product_Name", "Sales", "Quantity", "Discount", "Profit",
    ]
    st.dataframe(fdf[show_cols].sort_values("Order_Date", ascending=False), use_container_width=True, height=420)
    st.caption(f"{len(fdf):,} rows match the current filters.")

# ─────────────────────────────────────────────────────────────
# Filtered CSV download
# ─────────────────────────────────────────────────────────────
st.download_button(
    label="⬇️ Download filtered data (CSV)",
    data=fdf.drop(columns=["Month"]).to_csv(index=False).encode("utf-8"),
    file_name="superstore_filtered.csv",
    mime="text/csv",
)
