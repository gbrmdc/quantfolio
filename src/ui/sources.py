"""Source selection and explicit user-driven retrieval."""

import os

import streamlit as st

from src.data.market_data import MarketDataError, normalize
from src.data.twelve import Budget, PrivateHistory


def disconnect():
    st.session_state.pop("td_start", None)
    st.session_state.pop("td_history", None)
    st.session_state.pop("td_input", None)


def choose_source(public):
    options = ["Demo"]
    if not public or os.getenv("QUANTFOLIO_PUBLIC_BYOK", "1") == "1":
        options.append("Twelve Data")
    if not public:
        options.append("Yahoo Finance")
    if len(options) == 1:
        disconnect()
        return "Demo"
    chosen = st.sidebar.selectbox("Data source", options, key="provider", on_change=disconnect)
    return chosen if chosen in options else "Demo"


def private_loader(assets, proxy, period):
    state = st.session_state
    if "td_history" in state:
        st.button("Disconnect and clear", on_click=disconnect)
    symbols = list(dict.fromkeys(normalize(assets) + normalize([proxy])))
    if "td_history" not in state:
        with st.form("connect", clear_on_submit=True):
            key = st.text_input("API key", type="password", key="td_input")
            st.caption(
                "Your key is sent to this Streamlit server and kept in memory for this session only."
            )
            submit = st.form_submit_button("Connect and load")
        if submit:
            if not key.strip() or not key.strip().isascii() or not key.strip().isprintable():
                raise MarketDataError("Enter a valid API key.")
            state.td_history = PrivateHistory(key.strip())
            state.td_start = True
            st.rerun()
        st.info(f"Up to {len(symbols)} requests including the benchmark. Limit of 8 per minute.")
        st.stop()
    client = state.td_history
    budget = state.setdefault("td_budget", Budget())
    missing = [s for s in symbols if period != client.period or s not in client.series]
    load = state.pop("td_start", False)
    if missing:
        load = st.button(f"Load remaining symbols ({len(missing)})") or load
    elif st.button("Refresh private prices"):
        client.series.clear()
        load = True
    st.caption(f"Session requests today · {budget.used}/800. Provider limits may differ.")
    if load:
        client.load(symbols, period, budget)
        st.rerun()
    elif missing:
        st.info("Load missing symbols or choose Demo.")
        st.stop()
    return client.snapshot
