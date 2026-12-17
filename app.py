import streamlit as st
import yfinance as yf


st.set_page_config(
    page_title="Quantfolio",
    page_icon="📈",
    layout="wide",
)

st.title("Quantfolio")
st.caption("Portfolio Optimization & Risk Analytics Platform")

st.divider()

tickers = st.multiselect(
    "Select your assets",
    options=[
        "AAPL",
        "MSFT",
        "GOOGL",
        "AMZN",
        "NVDA",
        "META",
        "TSLA",
        "JPM",
        "KO",
        "SPY",
    ],
    default=["AAPL", "MSFT", "NVDA", "SPY"],
)

period = st.selectbox(
    "Historical period",
    options=["1mo", "3mo", "6mo", "1y", "2y", "5y", "10y"],
    index=3,
)


@st.cache_data(ttl=3600)
def download_prices(tickers, period):
    data = yf.download(
        tickers=tickers,
        period=period,
        auto_adjust=True,
        multi_level_index=True,
        progress=False,
    )

    if data.empty:
        return None

    return data["Close"].reindex(columns=tickers)


if tickers:
    with st.spinner("Downloading market data..."):
        prices = download_prices(tickers, period)

    if prices is None:
        st.error("Unable to retrieve market data.")
        st.stop()

    missing = prices.columns[prices.isna().all()].tolist()

    if missing:
        st.warning(f"Unavailable assets: {', '.join(missing)}")

    prices = prices.dropna(axis=1, how="all").dropna()

    if len(prices) < 2:
        st.error("Insufficient historical data.")
        st.stop()

    normalized_prices = prices / prices.iloc[0] * 100

    st.subheader("Historical Performance")

    st.caption("Growth of $100 invested in each asset")

    st.line_chart(normalized_prices)

    st.subheader("Adjusted Closing Prices")

    st.dataframe(
        prices.sort_index(ascending=False).round(2),
    )

else:
    st.info("Please select at least one asset.")