from datetime import datetime, timezone
import sqlite3

import streamlit as st

from src.analytics.returns import analyze
from src.data.market_data import PERIODS, MarketDataError, get_prices

st.set_page_config(page_title="Quantfolio", layout="wide")
st.title("Quantfolio")
st.caption("Market data  /  US stocks & ETFs  /  USD")
with st.sidebar:
    assets = st.multiselect("Assets", ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
                            "META", "TSLA", "JPM", "KO", "SPY"],
                            default=["AAPL", "MSFT", "NVDA", "SPY"])
    extra = st.text_input("Additional tickers, comma-separated", placeholder="V, BRK-B")
    period = st.selectbox("Historical period", PERIODS, index=3)
    refresh = st.button("Refresh prices")
assets += [item for item in extra.split(",") if item.strip()]
if not assets:
    st.info("Select at least one asset.")
    st.stop()
try:
    with st.spinner("Loading adjusted prices…"):
        result = get_prices(assets, period, refresh=refresh)
except MarketDataError as error:
    st.warning(str(error))
    st.stop()
except (sqlite3.Error, OSError):
    st.error("Cannot access the local cache. Check permissions on the data directory.")
    st.stop()

prices = result.prices
source = "SQLite cache" if result.cached else "Yahoo Finance"
stamp = datetime.fromtimestamp(result.fetched_at, timezone.utc)
st.caption(f"{source} · Retrieved {stamp:%Y-%m-%d %H:%M UTC} · Cache lifetime 1 hour")
a, b, c = st.columns(3)
a.metric("Assets", prices.shape[1])
b.metric("Common trading dates", len(prices))
c.metric("Last observation", str(prices.index[-1].date()))
if result.dropped_dates:
    st.warning(f"Excluded {result.dropped_dates} incomplete, invalid or duplicate rows. "
               "The chart uses shared dates only.")
st.subheader("Growth of $100 per asset")
st.caption(f"Each series starts at $100 on {prices.index[0]:%Y-%m-%d}. "
           "Each line represents a separate investment.")
st.line_chart(prices.div(prices.iloc[0]).mul(100))
with st.expander("Adjusted closing prices (USD)"):
    st.dataframe(prices.iloc[::-1].round(2))

st.divider()
st.subheader("Risk & return")
try:
    stats = analyze(result.aligned)
except ValueError as exc:
    st.info(str(exc))
    st.stop()

n = len(stats.simple)
excluded = len(result.aligned) - 1 - n
st.caption(f"{n} shared returns · {excluded} excluded intervals · 252 periods per year")
if excluded:
    st.info("The price chart spans all shared prices. Statistics compound only complete "
            "intervals, so cumulative returns may differ from the chart.")
st.dataframe(stats.summary.style.format("{:.2%}"))
st.caption("Annualized growth compounds historical returns. The arithmetic mean scales "
           "the daily average by 252. Neither is a forecast.")
view = st.radio("Matrix based on simple returns", ["Correlation", "Annualized covariance"],
                horizontal=True)
if view == "Correlation":
    st.dataframe(stats.correlation.style.format("{:.3f}", na_rep="Undefined"))
else:
    st.dataframe(stats.covariance.style.format("{:.6f}"))
with st.expander("Daily returns"):
    kind = st.radio("Return type", ["Simple", "Log"], horizontal=True)
    daily = stats.simple if kind == "Simple" else stats.log
    st.dataframe(daily.iloc[::-1].style.format("{:.4%}"))
    st.download_button("Download daily returns", daily.to_csv().encode(),
                       file_name=f"{kind.lower()}_returns.csv", mime="text/csv")
