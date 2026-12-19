"""Presentation layer shared by the Quantfolio dashboard sections."""

import altair as alt
import streamlit as st

SECTIONS = [
    "Overview",
    "Portfolio builder",
    "Market analytics",
    "Optimization",
    "Risk management",
    "Backtesting",
    "Reports",
]


def masthead():
    st.markdown(
        """
    <style>
    [data-testid="stMainBlockContainer"] {padding: 4rem 3.2rem 3rem; max-width: 1540px}
    [data-testid="stSidebarUserContent"] {padding-top: 2rem}
    [data-testid="stMetric"] {border:1px solid #879eac44; border-radius:14px;
        padding:14px 16px; height:100%}
    [data-testid="stMetricValue"] {font-size:clamp(1.12rem,1.8vw,1.75rem);
        letter-spacing:-.03em; font-weight:600}
    [data-testid="stMetricLabel"] p {font-size:.84rem}
    [data-baseweb="tab-list"] {gap:1.35rem}
    [data-baseweb="tab"] p {font-size:.92rem; font-weight:550}
    h2 {font-size:1.65rem!important;letter-spacing:-.035em}
    h3 {font-size:1.17rem!important;letter-spacing:-.015em}
    .q-head {display:flex; align-items:center; justify-content:space-between;
        gap:12px; background:#102a40; color:white; padding:22px 27px; border-radius:16px}
    .q-name {display:flex; align-items:center; gap:12px; font-size:1.7rem;
        font-weight:650; letter-spacing:-.045em}
    .q-head small {color:#b4d7db; letter-spacing:.11em; font-size:.7rem; font-weight:600}
    .q-bars {display:flex; align-items:end; gap:3px; height:28px}
    .q-bars i {width:6px; height:42%; background:#63dfbe; border-radius:2px}
    .q-bars i:nth-child(2) {height:72%} .q-bars i:last-child {height:100%}
    @media(max-width:850px) {
      [data-testid="stMainBlockContainer"] {padding:4rem 1rem 2rem}
      .q-head {padding:14px 19px} .q-head small {display:none}
    }
    </style>
    <div class="q-head"><div class="q-name"><span class="q-bars" aria-hidden="true">
    <i></i><i></i><i></i></span>Quantfolio</div>
    <small>US EQUITIES &nbsp; / &nbsp; PORTFOLIO ANALYTICS &nbsp; / &nbsp; USD</small></div>
    """,
        unsafe_allow_html=True,
    )


def overview(mode, capital, selected, curve, risk, excluded, source, stamp):
    """Show only the selected in-sample strategy, using the portfolio's own dates."""
    end = curve.iloc[-1]
    st.caption(
        f"{mode}   ·   {curve.index[0]:%d %b %Y} – {curve.index[-1]:%d %b %Y}   ·   "
        f"{len(curve) - 1:,} returns   ·   In-sample, before costs"
    )
    a, b, c, d = st.columns(4)
    a.metric("Ending value", f"${end:,.2f}")
    b.metric("Total return", f"{end / capital - 1:+.2%}")
    c.metric("Annual volatility", f"{selected.annual_volatility:.2%}")
    d.metric("Max drawdown", f"{risk['Max drawdown']:.2%}")
    left, right = st.columns([1.85, 1])
    with left.container(border=True):
        st.subheader("Portfolio value")
        st.caption(f"Starting capital  ${capital:,.2f}  ·  Daily rebalancing")
        points = curve.rename("USD").rename_axis("Date").reset_index()
        chart = alt.Chart(points).encode(
            x=alt.X("Date:T", title=None, axis=alt.Axis(grid=False, tickCount=5)),
            y=alt.Y(
                "USD:Q",
                title=None,
                scale=alt.Scale(zero=False),
                axis=alt.Axis(format="$~s", tickCount=5),
            ),
            tooltip=[
                alt.Tooltip("Date:T", format="%d %b %Y"),
                alt.Tooltip("USD:Q", format="$,.2f"),
            ],
        )
        fill = alt.Gradient(
            gradient="linear",
            x1=0,
            x2=0,
            y1=0,
            y2=1,
            stops=[
                alt.GradientStop(color="#8bdec9", offset=0),
                alt.GradientStop(color="#f9fdfc", offset=1),
            ],
        )
        area = chart.mark_area(color=fill, clip=True).encode(y2=alt.Y2(datum=float(curve.min())))
        line = chart.mark_line(color="#00796e", strokeWidth=2.3)
        st.altair_chart((area + line).properties(height=235), width="stretch")
    with right.container(border=True):
        w = selected.allocation["Weight"].sort_values(ascending=False)
        held = w[w > 1e-10]
        st.subheader("Target weights")
        st.caption(f"{len(held)} holdings  ·  {len(w)} eligible assets")
        data = held.rename("Weight").rename_axis("Ticker").reset_index()
        data["USD"] = data.Weight * capital
        st.dataframe(
            data,
            hide_index=True,
            height=min(235, 38 + 35 * len(data)),
            width="stretch",
            column_config={
                "Weight": st.column_config.ProgressColumn(
                    "Weight", min_value=0.0, max_value=1.0, format="percent"
                ),
                "USD": st.column_config.NumberColumn("USD", format="dollar"),
            },
        )
    if excluded:
        st.warning(f"{excluded} incomplete intervals excluded. Only shared returns are compounded.")
    st.caption(
        (
            f"{source} · Last retrieval {stamp:%d %b %Y, %H:%M UTC} · "
            if stamp
            else "Synthetic demo · "
        )
        + "Open Backtesting to compare out-of-sample results after fees."
    )


def report_status(mode, frontier, metrics, summary):
    st.subheader("Report coverage")
    for title, available, hint in [
        ("Portfolio allocation and risk", True, ""),
        ("Efficient frontier", frontier is not None, "Check the assets in Optimization."),
        ("CAPM and benchmark", metrics is not None, "Review the benchmark in Market analytics."),
        (
            "Selected strategy backtest",
            summary is not None and mode in summary.index,
            "Review the simulation in Backtesting.",
        ),
    ]:
        if available:
            st.markdown(f":green[✓]  {title}")
        else:
            st.caption(f"{title} unavailable. {hint}")
