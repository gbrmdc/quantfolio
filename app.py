from datetime import datetime, timezone
import sqlite3

import streamlit as st

import pandas as pd

from src.analytics.portfolio import build_portfolio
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

st.divider()
st.header("Portfolio builder")
st.caption("Long-only · Daily rebalancing · Fractional holdings · No fees or taxes")
capital = st.number_input("Initial capital (USD)", min_value=0.01, value=10000.0, step=100.0)
mode = st.radio("Allocation", ["Equal weight", "Custom"], horizontal=True)
symbols = list(stats.simple.columns)
equal = build_portfolio(stats.simple, capital)
selected = equal
if mode == "Custom":
    base, remainder = divmod(10000, len(symbols))
    fields = st.columns(min(4, len(symbols)))
    weights = {}
    for i, ticker in enumerate(symbols):
        percent = fields[i % len(fields)].number_input(
            f"{ticker} (%)", min_value=0.0, max_value=100.0,
            value=(base + int(i < remainder)) / 100, step=0.01,
            key=f"weight_{','.join(symbols)}_{ticker}",
        )
        weights[ticker] = round(percent, 2) / 100
    st.caption(f"Allocated {sum(weights.values()):.2%}")
    try:
        selected = build_portfolio(stats.simple, capital, weights)
    except ValueError as exc:
        st.warning(str(exc))
        st.stop()

a, b, c = st.columns(3)
a.metric("Ending value", f"${selected.wealth.iloc[-1]:,.2f}",
         f"{selected.wealth.iloc[-1] / capital - 1:.2%}")
b.metric("Annualized arithmetic mean", f"{selected.annual_mean:.2%}")
c.metric("Annualized volatility", f"{selected.annual_volatility:.2%}")
st.dataframe(selected.allocation.style.format({"Weight": "{:.2%}", "Target USD": "${:,.2f}"}))
st.download_button("Download target allocation", selected.allocation.to_csv().encode(),
                   file_name="allocation.csv", mime="text/csv")
st.subheader("Portfolio value (USD)")
paths = pd.DataFrame({"Equal weight": equal.wealth})
if mode == "Custom":
    paths["Custom"] = selected.wealth
first = result.aligned.index.get_loc(paths.index[0]) - 1
paths.loc[result.aligned.index[first]] = capital
st.line_chart(paths.sort_index())
st.caption("Historical simulation on the same complete intervals for every portfolio. "
           "All selected tickers, including SPY if selected, are investable assets.")
if excluded:
    st.warning("Missing intervals are skipped. The ending value reflects only retained returns.")
