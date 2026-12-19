"""Bound the cache for deterministic, expensive portfolio operations."""

import streamlit as st

from src.analytics.backtest import backtest
from src.optimization.frontier import risk_map


@st.cache_data(show_spinner=False, ttl=900, max_entries=12)
def cached_frontier(mean, covariance, *, samples, seed):
    return risk_map(mean, covariance, samples=samples, seed=seed)


def cached_backtest(prices, benchmark, **options):
    # The series name also appears in output labels, even for identical prices.
    return _run(prices, benchmark, benchmark.name, **options)


@st.cache_data(show_spinner=False, ttl=900, max_entries=12)
def _run(prices, benchmark, ticker, **options):
    return backtest(prices, benchmark.rename(ticker), **options)
