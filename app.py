import sqlite3
from datetime import datetime, timezone

import altair as alt
import pandas as pd
import streamlit as st

from src.analytics.backtest import backtest
from src.analytics.benchmark import capm, matched_returns
from src.analytics.portfolio import build_portfolio
from src.analytics.returns import YEAR, analyze
from src.analytics.risk import risk_report
from src.data.demo import demo_prices
from src.data.market_data import PERIODS, MarketDataError, get_prices, normalize
from src.optimization.frontier import risk_map
from src.optimization.guided import HORIZONS, PROFILES, SECTORS, GuidedError, Mandate
from src.optimization.markowitz import optimize
from src.reporting.pdf import build_pdf
from src.ui.calculations import cached_backtest, cached_frontier
from src.ui.dashboard import SECTIONS, masthead, overview, report_status
from src.ui.sources import choose_source, private_loader

st.set_page_config(page_title="Quantfolio", layout="wide")
masthead()
provider = choose_source(globals().get("PUBLIC_APP", False))
demo_mode = provider == "Demo"
private = provider == "Twelve Data"
yahoo = provider == "Yahoo Finance"
load_prices = get_prices if yahoo else demo_prices
prefix = "synthetic_" if demo_mode else "twelve_" if private else ""
run_frontier = risk_map if private else cached_frontier
run_backtest = backtest if private else cached_backtest
if private:
    connection_panel = st.sidebar.container()
    st.info(
        "Private session · Adjusted daily prices from [Twelve Data](https://twelvedata.com/). Periods use approximate trading-day counts. Exports contain portfolio results only."
    )
if demo_mode:
    st.info(
        "Interactive demo · All prices are simulated. Symbols are labels only. "
        "No historical or live quotes are used."
    )
with st.sidebar:
    st.subheader("Portfolio settings")
    guided = st.radio("Portfolio mode", ["Manual", "Guided"]) == "Guided"
    mandate = None
    if guided:
        st.caption("US equity sectors only. Profiles are relative to this universe.")
        profile = st.selectbox("Risk profile", list(PROFILES), index=1)
        horizon = st.selectbox("Investment horizon", list(HORIZONS), index=1)
        _, vol_default, cap_default = PROFILES[profile]
        ceiling = st.slider(
            "Annual volatility ceiling (%)", 1, 100, vol_default, key="vol_" + profile
        )
        cap = st.slider("Maximum per ETF (%)", 5, 100, cap_default, key="cap_" + profile)
        blocked = st.multiselect("Exclude sectors", list(SECTORS))
        universe = [k for k in SECTORS if k not in blocked]
        favorites = st.multiselect("Preferred sectors", universe)
        floor = st.slider("Minimum per preferred ETF (%)", 1, cap, min(10, cap)) if favorites else 0
        assets = [SECTORS[k] for k in universe]
        mandate = Mandate(
            profile,
            horizon,
            ceiling / 100,
            cap / 100,
            tuple(SECTORS[k] for k in favorites),
            floor / 100,
        )
        extra = ""
    else:
        assets = st.multiselect(
            "Assets",
            ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "JPM", "KO", "SPY"],
            default=["AAPL", "MSFT", "NVDA", "SPY"],
        )
        extra = st.text_input("Additional tickers, comma-separated", placeholder="V, BRK-B")
    period = st.selectbox("Historical period", PERIODS, index=3)
    proxy = st.text_input(
        "Benchmark ticker",
        value="SPY",
        help="Used for comparison only unless also selected in Assets.",
    )
    capital = st.number_input("Initial capital (USD)", min_value=0.01, value=10000.0, step=100.0)
    rf = (
        st.number_input(
            "Annual risk-free rate (%)",
            value=0.0,
            step=0.25,
            help="Manual assumption in annual arithmetic units. Enter 4 for 4%.",
        )
        / 100
    )
    refresh = False if not yahoo else st.button("Refresh prices", width="stretch")
    st.caption(
        "Fixed sample ending 31 Oct 2025 · Seed 42"
        if demo_mode
        else "No shared price cache."
        if private
        else "Prices are cached for one hour."
    )
    st.markdown("[Gabriel Milani ↗](https://www.linkedin.com/in/gbrmdc/)")
options_data = {} if not yahoo else {"refresh": refresh}
assets += [item for item in extra.split(",") if item.strip()]
if not assets and not private:
    st.info("Select at least one asset.")
    st.stop()
try:
    with st.spinner("Loading adjusted prices…"):
        if private:
            with connection_panel:
                load_prices = private_loader(assets, proxy, period)
        result = load_prices(assets, period, **options_data)
except MarketDataError as error:
    st.warning(str(error))
    st.stop()
except (sqlite3.Error, OSError):
    st.error("Cannot access the local cache. Check permissions on the data directory.")
    st.stop()

prices = result.prices
source = (
    "Synthetic demo"
    if demo_mode
    else "Twelve Data"
    if private
    else "SQLite cache"
    if result.cached
    else "Yahoo Finance"
)
stamp = datetime.fromtimestamp(result.fetched_at, timezone.utc)

notice = st.empty()
home, builder, market_tab, optimization, risk_tab, testing, reports = st.tabs(SECTIONS)

with market_tab:
    st.caption(
        "Simulated weekday prices · No exchange holiday calendar."
        if demo_mode
        else f"Twelve Data · Last request {stamp:%Y-%m-%d %H:%M UTC}"
        if private
        else f"{source} · Retrieved {stamp:%Y-%m-%d %H:%M UTC} · Cache lifetime 1 hour"
    )
    a, b, c = st.columns(3)
    a.metric("Assets", prices.shape[1])
    b.metric("Common trading dates", len(prices))
    c.metric("Last observation", str(prices.index[-1].date()))
    if result.dropped_dates:
        st.warning(
            f"Excluded {result.dropped_dates} incomplete, invalid or duplicate rows. "
            "The chart uses shared dates only."
        )
    st.subheader("Growth of $100 per asset")
    st.caption(
        f"Each series starts at $100 on {prices.index[0]:%Y-%m-%d}. "
        "Each line represents a separate investment."
    )
    st.line_chart(prices.div(prices.iloc[0]).mul(100))
    if yahoo:
        with st.expander("Adjusted closing prices (USD)"):
            st.dataframe(prices.iloc[::-1].round(2))

    st.divider()
    st.subheader("Risk & return")
    try:
        stats = analyze(result.aligned)
    except ValueError as exc:
        notice.info(f"{exc} See Market analytics for available prices.")
        st.stop()

    n = len(stats.simple)
    excluded = len(result.aligned) - 1 - n
    st.caption(f"{n} shared returns · {excluded} excluded intervals · 252 periods per year")
    if excluded:
        st.info(
            "The price chart spans all shared prices. Statistics compound only complete "
            "intervals, so cumulative returns may differ from the chart."
        )
    st.dataframe(stats.summary.style.format("{:.2%}"))
    st.caption(
        "Annualized growth compounds historical returns. The arithmetic mean scales "
        "the daily average by 252. Neither is a forecast."
    )
    view = st.radio(
        "Matrix based on simple returns", ["Correlation", "Annualized covariance"], horizontal=True
    )
    if view == "Correlation":
        st.dataframe(stats.correlation.style.format("{:.3f}", na_rep="Undefined"))
    else:
        st.dataframe(stats.covariance.style.format("{:.6f}"))
    if yahoo:
        with st.expander("Daily returns"):
            kind = st.radio("Return type", ["Simple", "Log"], horizontal=True)
            daily = stats.simple if kind == "Simple" else stats.log
            st.dataframe(daily.iloc[::-1].style.format("{:.4%}"))
            st.download_button(
                "Download daily returns",
                daily.to_csv().encode(),
                file_name=prefix + f"{kind.lower()}_returns.csv",
                mime="text/csv",
            )


with builder:
    st.header("Portfolio builder")
    st.caption("Long-only · Daily rebalancing · Fractional holdings · No fees or taxes")
    mode = (
        "Guided" if guided else st.radio("Allocation", ["Equal weight", "Custom"], horizontal=True)
    )
    symbols = list(stats.simple.columns)
    equal = build_portfolio(stats.simple, capital)
    selected = equal
    if guided:
        st.subheader(f"{profile} · {horizon}")
        st.caption(
            "Illustrative equity-only model. Limits apply to Guided targets only. "
            "Estimated volatility can differ from realized risk."
        )
        with st.expander("How the allocation works"):
            st.write(
                "Maximize historical annual mean minus half the annual variance times "
                f"a risk penalty of {mandate.penalty:g}. Profile penalties are 12, 6 and 3 "
                "from conservative to aggressive. Horizon multipliers are 1.5, 1 and 0.75 "
                "from shortest to longest. These are illustrative assumptions."
            )
            st.write(
                "Exclusions remove sector funds from the universe. A preference sets a "
                "minimum for each selected ETF. The benchmark remains independent."
            )
        try:
            allocation = mandate.solve(stats.simple.mean() * YEAR, stats.covariance)
            selected = build_portfolio(stats.simple, capital, allocation)
        except GuidedError as exc:
            notice.warning(f"Portfolio builder · {exc}")
            st.stop()
        a, b, c = st.columns(3)
        a.metric("Estimated volatility / limit", f"{selected.annual_volatility:.2%} / {ceiling}%")
        b.metric("Largest weight / cap", f"{allocation.max():.2%} / {cap}%")
        c.metric("Funds above 0.01%", int((allocation > 0.0001).sum()))
        details = selected.allocation.copy()
        labels = {v: k for k, v in SECTORS.items()}
        details.insert(0, "Sector", [labels[t] for t in details.index])
        details["Minimum"] = [floor / 100 if t in mandate.preferred else 0 for t in details.index]
        details["Cap"] = mandate.cap
        details["Mean contribution"] = allocation * stats.simple.mean() * YEAR
        var = selected.annual_volatility**2
        details["Risk share"] = (
            allocation * (stats.covariance @ allocation) / var if var > 1e-14 else float("nan")
        )
        st.caption(
            "Risk share is each ETF's contribution to portfolio variance. A negative "
            "share indicates diversification. Mean contributions sum to the annual mean."
        )
        st.dataframe(
            details.sort_values("Weight", ascending=False).style.format(
                {
                    k: "${:,.2f}" if k == "Target USD" else "{:.2%}"
                    for k in details
                    if k != "Sector"
                },
                na_rep="Undefined",
            )
        )
        st.download_button(
            "Download guided allocation",
            details.assign(
                profile=profile,
                horizon=horizon,
                volatility_limit=mandate.volatility,
                penalty=mandate.penalty,
                exclusions=", ".join(blocked),
                period=period,
            )
            .to_csv()
            .encode(),
            file_name=prefix + "guided.csv",
            mime="text/csv",
        )
    if mode == "Custom":
        base, remainder = divmod(10000, len(symbols))
        fields = st.columns(min(4, len(symbols)))
        weights = {}
        for i, ticker in enumerate(symbols):
            percent = fields[i % len(fields)].number_input(
                f"{ticker} (%)",
                min_value=0.0,
                max_value=100.0,
                value=(base + int(i < remainder)) / 100,
                step=0.01,
                key=f"weight_{','.join(symbols)}_{ticker}",
            )
            weights[ticker] = round(percent, 2) / 100
        st.caption(f"Allocated {sum(weights.values()):.2%}")
        try:
            selected = build_portfolio(stats.simple, capital, weights)
        except ValueError as exc:
            notice.warning(f"Portfolio builder · {exc}")
            st.stop()

    a, b, c = st.columns(3)
    a.metric(
        "Ending value",
        f"${selected.wealth.iloc[-1]:,.2f}",
        f"{selected.wealth.iloc[-1] / capital - 1:.2%}",
    )
    b.metric("Annualized arithmetic mean", f"{selected.annual_mean:.2%}")
    c.metric("Annualized volatility", f"{selected.annual_volatility:.2%}")
    if not guided:
        st.dataframe(
            selected.allocation.style.format({"Weight": "{:.2%}", "Target USD": "${:,.2f}"})
        )
    st.download_button(
        "Download target allocation",
        selected.allocation.to_csv().encode(),
        file_name=prefix + "allocation.csv",
        mime="text/csv",
    )
    st.subheader("Portfolio value (USD)")
    paths = pd.DataFrame({"Equal weight": equal.wealth})
    if mode != "Equal weight":
        paths[mode] = selected.wealth
    first = result.aligned.index.get_loc(paths.index[0]) - 1
    paths.loc[result.aligned.index[first]] = capital
    st.line_chart(paths.sort_index())
    st.caption(
        "Historical simulation on the same complete intervals for every portfolio. "
        "All selected tickers, including SPY if selected, are investable assets."
    )
    if excluded:
        st.warning(
            "Missing intervals are skipped. The ending value reflects only retained returns."
        )


with optimization:
    st.header("Markowitz optimization")
    st.caption("In-sample comparison · Long-only · Fully invested · Daily rebalancing")
    st.info(
        "Weights are fitted and evaluated on the same history. This is not an "
        "out-of-sample backtest. The optimizer may allocate up to 100% to one asset."
    )
    strategies = {"Equal weight": equal}
    if mode != "Equal weight":
        strategies[mode] = selected
    for label, rate in [("Minimum variance", None), ("Maximum Sharpe", rf)]:
        try:
            optimum = optimize(stats.simple.mean() * YEAR, stats.covariance, risk_free=rate)
            strategies[label] = build_portfolio(stats.simple, capital, optimum)
        except ValueError as exc:
            st.warning(f"{label} · {exc}")

    comparison = pd.DataFrame(
        {
            name: {
                "Annual mean": p.annual_mean,
                "Annual volatility": p.annual_volatility,
                "Sharpe": (
                    (p.annual_mean - rf) / p.annual_volatility
                    if p.annual_volatility > 1e-10
                    else float("nan")
                ),
                "Ending value": p.wealth.iloc[-1],
            }
            for name, p in strategies.items()
        }
    ).T
    st.dataframe(
        comparison.style.format(
            {
                "Annual mean": "{:.2%}",
                "Annual volatility": "{:.2%}",
                "Sharpe": "{:.3f}",
                "Ending value": "${:,.2f}",
            },
            na_rep="Undefined",
        )
    )
    st.subheader("Target weights")
    targets = pd.DataFrame({name: p.allocation["Weight"] for name, p in strategies.items()})
    st.dataframe(targets.style.format("{:.2%}"))
    st.download_button(
        "Download strategy weights",
        targets.to_csv().encode(),
        file_name=prefix + "strategy_weights.csv",
        mime="text/csv",
    )
    curves = pd.DataFrame({name: p.wealth for name, p in strategies.items()})
    curves.loc[result.aligned.index[first]] = capital
    st.line_chart(curves.sort_index())

    st.divider()
    frontier = cloud = metrics = growth = summary = None
    st.header("Efficient frontier & Monte Carlo")
    st.caption(
        "Each dot represents a different allocation using the same historical "
        "estimates. Random weights are sampled uniformly over long-only portfolios. "
        "These are not simulated future price paths."
    )
    if len(symbols) < 2:
        st.info("Select at least two assets to compare allocations.")
    else:
        left, right = st.columns(2)
        count = left.selectbox("Random portfolios", [500, 1000, 2000, 4000], index=2)
        seed = right.number_input("Random seed", min_value=0, max_value=2147483647, value=42)
        try:
            frontier, cloud = run_frontier(
                stats.simple.mean() * YEAR, stats.covariance, samples=count, seed=seed
            )
        except ValueError as exc:
            st.warning(str(exc))
        else:
            x, y = "Annual volatility", "Annual mean"
            tips = [alt.Tooltip(col + ":Q", format=".2%") for col in (x, y)]
            axes = dict(
                x=alt.X(x + ":Q", axis=alt.Axis(format=".1%"), scale=alt.Scale(zero=False)),
                y=alt.Y(y + ":Q", axis=alt.Axis(format=".1%"), scale=alt.Scale(zero=False)),
            )
            dots = (
                alt.Chart(cloud[[x, y]])
                .mark_circle(size=18, opacity=0.24, color="#7294bf")
                .encode(**axes, tooltip=tips)
            )
            edge = (
                alt.Chart(frontier[[x, y]])
                .mark_line(point=True, color="#00a58b", strokeWidth=3)
                .encode(**axes, order=alt.Order(y + ":Q"), tooltip=tips)
            )
            markers = (
                alt.Chart(comparison[[x, y]].rename_axis("Strategy").reset_index())
                .mark_point(filled=True, size=145, stroke="white")
                .encode(
                    **axes,
                    color=alt.Color(
                        "Strategy:N",
                        scale=alt.Scale(range=["#ed8c24", "#ad65db", "#d54257", "#2665d7"]),
                    ),
                    tooltip=["Strategy:N", *tips],
                )
            )
            st.altair_chart(
                (dots + edge + markers).properties(height=420).interactive(), width="stretch"
            )
            st.caption(
                "The frontier and random portfolios use only long-only and full-investment constraints. "
                "Green shows the lowest volatility for each target mean from "
                "minimum variance to the highest attainable mean. Overlapping "
                "strategies share a marker location. Change the seed to redraw only the dots."
            )
            if len(frontier) == 1:
                st.info("Only one distinct efficient point was found.")
            with st.expander("Frontier allocations"):
                st.dataframe(frontier.style.format("{:.2%}"))
            for label, frame in [("Frontier", frontier), ("Monte Carlo", cloud)]:
                st.download_button(
                    f"Download {label} portfolios",
                    frame.to_csv(index=False).encode(),
                    file_name=prefix + label.lower().replace(" ", "_") + ".csv",
                    mime="text/csv",
                )


with market_tab:
    st.divider()
    st.header("CAPM & benchmark")
    benchmark = None
    try:
        ticker = normalize([proxy])[0]
        if ticker in symbols:
            benchmark = result.aligned[ticker]
            st.caption(f"{ticker} is both the benchmark and an investable asset in this basket.")
        else:
            benchmark = load_prices([ticker], period, **options_data).aligned[ticker]
            st.caption(f"{ticker} is used only for comparison. Portfolio weights are unchanged.")
        portfolio_daily = pd.DataFrame({name: p.daily for name, p in strategies.items()})
        matched, market, start = matched_returns(result.aligned, benchmark, portfolio_daily)
        metrics = capm(matched, market, rf)
    except (MarketDataError, ValueError) as exc:
        st.warning(f"Benchmark unavailable · {exc}")
    except (sqlite3.Error, OSError):
        st.warning("Cannot access the benchmark cache. Check the data directory.")
    else:
        st.caption(
            f"{ticker} · {start:%Y-%m-%d} to {market.index[-1]:%Y-%m-%d} · "
            f"{len(market)} shared returns · Annual risk-free rate {rf:.2%}"
        )
        if len(market) < n:
            st.info(
                f"Excluded {n - len(market)} portfolio intervals without matching "
                "benchmark data. Results below may differ from the full sample above."
            )
        a, b, c = st.columns(3)
        a.metric(f"{ticker} annual mean", f"{market.mean() * YEAR:.2%}")
        b.metric(f"{ticker} annual volatility", f"{market.std() * YEAR**0.5:.2%}")
        c.metric("Historical market premium", f"{market.mean() * YEAR - rf:.2%}")
        percent = {"Annual mean", "CAPM return", "Jensen's alpha", "Tracking error", "R²"}
        formats = {key: "{:.2%}" if key in percent else "{:.3f}" for key in metrics}
        st.dataframe(metrics.style.format(formats, na_rep="Undefined"))
        st.caption(
            "CAPM return uses the historical benchmark premium and the annual "
            "arithmetic rate above. Jensen's alpha is the annual mean minus that "
            "CAPM return. These in-sample estimates are not forecasts."
        )
        with st.expander("How to read the comparison"):
            st.write(
                "Beta measures sensitivity to the benchmark. Correlation shows the "
                "direction and strength of the linear relationship. R² is the share "
                "of portfolio return variance explained by a regression with an intercept."
            )
            st.write(
                "Tracking error is the annualized standard deviation of daily returns "
                "relative to the benchmark. The information ratio divides annualized "
                "active mean by tracking error. Undefined indicates a zero denominator."
            )
        st.subheader(f"Growth of $100 vs {ticker}")
        growth = matched.copy()
        growth[f"Benchmark ({ticker})"] = market
        growth = (1 + growth).cumprod() * 100
        growth.loc[start] = 100.0
        growth = growth.sort_index()
        st.line_chart(growth)
        st.caption(
            "Fixed strategy weights from the full sample, rebalanced daily. "
            "Only shared intervals are compounded."
        )
        st.download_button(
            "Download benchmark metrics",
            metrics.to_csv().encode(),
            file_name=prefix + f"capm_{ticker}.csv",
            mime="text/csv",
        )
        if yahoo:
            st.download_button(
                "Download growth comparison",
                growth.to_csv(index_label="Date").encode(),
                file_name=prefix + f"growth_{ticker}.csv",
                mime="text/csv",
            )


with risk_tab:
    st.header("Risk management")
    st.caption("Full portfolio sample · One-day loss estimates · Fixed weights · In-sample")
    confidence = st.radio(
        "Confidence level", [95, 99], format_func=lambda x: f"{x}%", horizontal=True
    )
    risk_daily = pd.DataFrame({name: p.daily for name, p in strategies.items()})
    report, underwater = risk_report(risk_daily, confidence, rf)
    mass = len(risk_daily) * (100 - confidence) / 100
    st.caption(
        f"{len(risk_daily)} returns · Tail size equivalent to {mass:.2f} observations "
        f"· Annual Sortino target {rf:.2%}"
    )
    if mass < 5:
        st.warning(
            "Fewer than five observations in the effective tail. Historical estimates "
            "are sensitive to individual days. Consider a longer period."
        )
    loss_cols = list(report.columns[:4])
    st.subheader(f"One-day losses at {confidence}% confidence")
    st.caption(
        "Positive values indicate losses. Negative values indicate gains. "
        "VaR is a threshold. CVaR is the average loss in the worst tail."
    )
    st.dataframe(report[loss_cols].style.format("{:.2%}"))
    with st.expander(f"Loss estimates on the initial capital of ${capital:,.2f}"):
        st.dataframe((report[loss_cols] * capital).style.format("${:,.2f}"))
    st.subheader("Downside risk & performance")
    st.dataframe(
        report.drop(columns=loss_cols).style.format(
            {
                "Max drawdown": "{:.2%}",
                "Downside deviation": "{:.2%}",
                "Sortino": "{:.3f}",
                "Calmar": "{:.3f}",
            },
            na_rep="Undefined",
        )
    )
    st.caption(
        "Max drawdown shows the magnitude of the worst decline. "
        "The chart shows each decline below the running peak."
    )
    underwater.loc[result.aligned.index[first]] = 0.0
    underwater = underwater.sort_index()
    st.line_chart(underwater * 100, y_label="Drawdown (%)")
    with st.expander("Calculation details"):
        st.write(
            "Historical VaR uses the empirical loss quantile. CVaR averages the worst "
            "tail, weighting the boundary observation proportionally. Normal estimates "
            "use the sample daily mean and standard deviation."
        )
        st.write(
            "Downside deviation uses all observations and shortfalls below the annual "
            "risk-free rate divided by 252. Sortino divides annual arithmetic excess "
            "return by annualized downside deviation. Calmar divides annualized compound "
            "growth over this sample by maximum drawdown. Zero denominators are undefined."
        )
        st.write(
            "CSV values are decimals. Missing intervals are skipped. The starting capital "
            "counts as the first peak. Historical estimates do not guarantee future outcomes."
        )
    st.download_button(
        "Download risk metrics",
        report.assign(confidence_pct=confidence, annual_target=rf, observations=len(risk_daily))
        .to_csv()
        .encode(),
        file_name=prefix + f"risk_{confidence}.csv",
        mime="text/csv",
    )
    if yahoo:
        st.download_button(
            "Download drawdowns",
            underwater.to_csv(index_label="Date").encode(),
            file_name=prefix + "drawdowns.csv",
            mime="text/csv",
        )


with home:
    overview(
        mode,
        capital,
        selected,
        curves[mode].sort_index(),
        report.loc[mode],
        excluded,
        source,
        None if demo_mode else stamp,
    )

with testing:
    st.header("Walk-forward backtest")
    st.caption("Out-of-sample · Rolling training window · Buy-and-hold benchmark")
    if benchmark is None:
        st.info("Enter a valid benchmark to run this comparison.")
    else:
        a, b, c = st.columns(3)
        window = a.selectbox("Training returns", [63, 126, 252, 504], index=1)
        frequency = b.selectbox("Rebalance", ["Monthly", "Quarterly", "Semiannual"], index=1)
        months = {"Monthly": 1, "Quarterly": 3, "Semiannual": 6}[frequency]
        fee = c.number_input(
            "Cost (basis points)",
            min_value=0,
            max_value=1000,
            value=10,
            help="10 bps = 0.10% of one-way turnover.",
        )
        shared = result.aligned.join(benchmark.rename("_proxy"), how="outer")
        common = shared.dropna()
        if len(common) < len(shared):
            st.warning(
                f"Excluded {len(shared) - len(common)} dates without shared closes. "
                "Returns span gaps. Long gaps may distort annualized volatility."
            )
        with st.expander("Execution and cost assumptions"):
            st.write(
                "Fit through the previous close. Trade at the next close, then let "
                "weights drift. Reset on the first shared close of each new calendar "
                "period. The first and last periods can be partial."
            )
            st.write(
                "All portfolios pay entry costs. Later fees apply to half the sum of "
                "absolute weight changes from drifted holdings. No exit fee. The first "
                "net interval includes entry costs. Volatility uses 252 intervals per year."
            )
            st.write(
                "The asset list, custom weights and risk-free rate are fixed assumptions. "
                "Choosing them using later information can bias results. No tax, spread "
                "or slippage beyond the stated fee. No historical index membership filter."
            )
        if len(common) < window + 32:
            st.info(
                f"Need {window + 32} shared closes for at least 30 test returns. "
                f"Found {len(common)}. Increase the historical period or shorten training."
            )
        else:
            with st.spinner("Rebalancing portfolios…"):
                options = dict(
                    window=window,
                    months=months,
                    bps=fee,
                    capital=capital,
                    rate=rf,
                    custom=weights if mode == "Custom" else None,
                )
                try:
                    summary, paths_bt, trades = run_backtest(
                        result.aligned, benchmark, mandate=mandate, **options
                    )
                except GuidedError as exc:
                    st.warning(f"Guided backtest omitted for the entire period. {exc}")
                    summary, paths_bt, trades = run_backtest(result.aligned, benchmark, **options)
            if "Guided" in paths_bt:
                st.caption(
                    "Guided targets are refitted at every rebalance. Weights can drift "
                    "beyond limits between trades. Preferences stay fixed throughout."
                )
            st.caption(
                f"Initial training through {common.index[window]:%Y-%m-%d} · "
                f"Test {paths_bt.index[0]:%Y-%m-%d} to {paths_bt.index[-1]:%Y-%m-%d} · "
                f"{len(paths_bt) - 1} net returns · {ticker} benchmark"
            )
            failures = trades[trades["Reason"] != ""]
            if len(failures):
                st.warning(
                    f"{len(failures)} optimization attempts were unavailable. "
                    "The strategy uses equal weights at entry or keeps existing "
                    "holdings later. See the trading log for dates and reasons."
                )
            st.dataframe(
                summary.style.format(
                    {k: "${:,.2f}" if k.endswith("USD") else "{:.2%}" for k in summary}
                )
            )
            st.caption("Turnover is cumulative and excludes entry. Costs include entry.")
            st.subheader("Net portfolio value (USD)")
            st.line_chart(paths_bt)
            with st.expander("Trading log and target weights"):
                st.dataframe(trades)
            for key, frame in [
                ("summary", summary),
                ("equity", paths_bt.rename_axis("Date")),
                ("trades", trades),
            ]:
                if not yahoo and key != "summary":
                    continue
                st.download_button(
                    f"Download backtest {key}",
                    frame.to_csv(index=key != "trades").encode(),
                    file_name=prefix + f"backtest_{key}.csv",
                    mime="text/csv",
                )


with reports:
    st.header("Portfolio report")
    st.caption(
        "12 pages in English · Current allocation, comparisons, risk and walk-forward results"
    )
    report_status(mode, frontier, metrics, summary)
    if st.button("Generate PDF report", type="primary"):
        profile_text = ""
        if guided:
            profile_text = (
                f"{profile} / {horizon}. Risk penalty {mandate.penalty:g}. "
                f"Volatility ceiling {ceiling}%. Maximum per ETF {cap}%. "
                f"Preferred ({floor}% minimum each): {', '.join(mandate.preferred) or 'none'}. "
                f"Excluded: {', '.join(blocked) or 'none'}."
            )
        availability = [f"{excluded} incomplete in-sample intervals excluded."]
        for name in ("Minimum variance", "Maximum Sharpe"):
            if name not in comparison.index:
                availability.append(f"{name} unavailable in sample.")
        test_block = None
        if summary is not None:
            test_block = (
                summary,
                paths_bt,
                f"{window} training returns / {frequency} / {fee} bps / "
                f"{paths_bt.index[0]:%d %b %Y} to {paths_bt.index[-1]:%d %b %Y}.",
                len(failures),
            )
            availability.append(f"{len(shared) - len(common)} unmatched test input dates removed.")
        with st.spinner("Preparing portfolio report…"):
            pdf_bytes = build_pdf(
                mode=mode,
                capital=capital,
                risk_free=rf,
                confidence=confidence,
                correlation=stats.correlation,
                targets=targets,
                comparison=comparison,
                curves=curves,
                risk=report,
                drawdowns=underwater,
                profile=profile_text,
                sample=demo_mode,
                source=(
                    f"Simulated weekday prices. Seed 42. Labels only. Period: {period}. "
                    f"Requested benchmark: {proxy.strip().upper()[:20]}."
                    if demo_mode
                    else f"Twelve Data adjusted closes. Last request {stamp:%d %b %Y %H:%M UTC}. Period: {period}. Benchmark: {ticker}."
                    if private
                    else f"Yahoo Finance adjusted closes via yfinance. Basket retrieved "
                    f"{stamp:%d %b %Y at %H:%M UTC}. Period: {period}. "
                    f"Requested benchmark: {proxy.strip().upper()[:20]}."
                ),
                frontier=(frontier, cloud, seed) if frontier is not None else None,
                capm=(metrics, growth) if metrics is not None else None,
                backtest=test_block,
                notes=availability,
            )
        st.download_button(
            "Download portfolio report",
            pdf_bytes,
            file_name=prefix + f"Quantfolio_{prices.index[-1]:%Y%m%d}.pdf",
            mime="application/pdf",
            on_click="ignore",
        )
