"""In-memory vector report from the same data displayed by Streamlit."""

from io import BytesIO

import numpy as np
import pandas as pd
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen.canvas import Canvas

INK, GREEN, MUTED, LIGHT = "#102A40", "#007669", "#456076", "#EFF5F6"
PALETTE = [GREEN, "#3256B0", "#AF5217", "#81459F", "#384C62"]
TITLES = [
    "Portfolio review",
    "Executive summary",
    "Portfolio allocation",
    "Asset correlations",
    "Efficient frontier",
    "Strategy performance",
    "Market sensitivity",
    "Downside risk",
    "Historical drawdowns",
    "Walk-forward backtest",
    "Methodology",
    "Limits and interpretation",
]


def fmt(x, spec=".2%"):
    return format(x, spec) if np.isfinite(x) else "N/A"


def money(x):
    return "$" + fmt(x, ",.2f")


class Sheet:
    def __init__(self, sample):
        self.buffer = BytesIO()
        self.c = Canvas(self.buffer, pagesize=(612, 792), pageCompression=1)
        self.c.setTitle("Quantfolio | Portfolio review")
        self.c.setAuthor("Quantfolio")
        self.tag = "SYNTHETIC DATA  /  DEMO" if sample else "HISTORICAL ANALYSIS  /  USD"

    def box(self, x, y, w, h, color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(x, 792 - y - h, w, h, stroke=0, fill=1)

    def text(self, x, y, value, size=11, color=INK, bold=False, width=528, align="left"):
        value = str(value)
        font = "Helvetica-Bold" if bold else "Helvetica"
        size = min(size, size * width / max(1, self.c.stringWidth(value, font, size)))
        self.c.setFont(font, size)
        self.c.setFillColor(HexColor(color))
        draw = {
            "left": self.c.drawString,
            "right": self.c.drawRightString,
            "center": self.c.drawCentredString,
        }[align]
        draw(x, 792 - y, value)

    def para(self, y, value):
        for line in simpleSplit(value, "Helvetica", 11, 523):
            self.text(42, y, line, 11, MUTED)
            y += 16
        return y

    def link(self, page, x, y, w, h):
        self.c.linkRect("", str(page), (x, 792 - y - h, x + w, 792 - y), thickness=0)

    def page(self, n, subtitle=""):
        if n > 1:
            self.c.showPage()
        self.c.bookmarkPage(str(n))
        self.c.addOutlineEntry(TITLES[n - 1], str(n))
        self.box(42, 749, 528, 1, "#D1DFE2")
        credit = "created by Gabriel Milani - "
        url = "https://www.linkedin.com/in/gbrmdc/"
        left = 306 - self.c.stringWidth(credit + url, "Helvetica", 9) / 2
        link_x = left + self.c.stringWidth(credit, "Helvetica", 9)
        self.text(left, 782, credit, 9, MUTED)
        self.text(link_x, 782, url, 9, GREEN)
        self.c.linkURL(url, (link_x, 7, 612 - left, 18), thickness=0)
        self.text(42, 769, self.tag, 8, MUTED, True)
        self.text(570, 769, f"{n:02}   /   12", 9, INK, True, align="right")
        if n > 1:
            self.text(306, 769, "CONTENTS", 8, GREEN, True, align="center")
            self.link(1, 268, 753, 76, 20)
            self.box(42, 32, 7, 15, GREEN)
            self.text(55, 45, "Quantfolio", 14, INK, True)
            self.text(570, 44, "PORTFOLIO REVIEW", 9, MUTED, True, align="right")
            self.text(42, 96, TITLES[n - 1], 29, INK, True)
            self.text(42, 120, subtitle, 11, GREEN, True)

    def cards(self, top, values):
        for i, (key, value) in enumerate(values):
            x = 42 + i * 179
            self.box(x, top, 170, 72, LIGHT)
            self.text(x + 12, top + 22, key.upper(), 8, MUTED, True, 146)
            self.text(x + 12, top + 52, value, 19, GREEN, True, 146)

    def table(self, top, header, rows, height=28):
        step = 404 / (len(header) - 1)
        for i, row in enumerate([header, *rows]):
            y = top + height * i
            self.box(42, y, 528, height, INK if not i else LIGHT if i % 2 else "#FFFFFF")
            for j, value in enumerate(row):
                self.text(
                    50 if not j else 158 + step * j,
                    y + height * 0.64,
                    value,
                    9.5,
                    "#FFFFFF" if not i else INK,
                    not i or not j,
                    108 if not j else step - 7,
                    "left" if not j else "right",
                )

    def plot(self, frame, title, *, percent=False, scatter=None):
        self.text(42, 161, title, 13, INK, True)
        if scatter is None:
            data = frame.to_numpy()
            low, high = data.min(), data.max()
            dates = frame.index
            xx = (dates - dates[0]) / (dates[-1] - dates[0])
            labels = list(frame)
        else:
            edge, dots = scatter
            xy = pd.concat([frame, edge, dots], ignore_index=True)
            left, low = xy.min()
            right, high = xy.max()
            labels = list(frame.index)
        span = max(high - low, 1e-8)

        def sy(v):
            return 411 - 214 * (v - low) / span

        for v in np.linspace(low, high, 5):
            self.box(106, sy(v), 458, 0.6, "#CCDADD")
            self.text(
                99,
                sy(v) + 3,
                fmt(v, ".2%" if percent else ",.1f"),
                9,
                MUTED,
                width=58,
                align="right",
            )

        def line(points, color, width):
            path = self.c.beginPath()
            for i, (x, y) in enumerate(points):
                (path.lineTo if i else path.moveTo)(x, 792 - y)
            self.c.setStrokeColor(HexColor(color))
            self.c.setLineWidth(width)
            self.c.drawPath(path)

        def dot(x, y, radius, color):
            self.c.setFillColor(HexColor(color))
            self.c.circle(x, 792 - y, radius, stroke=0, fill=1)

        if scatter is None:
            for i, series in enumerate(data.T):
                line(zip(106 + 458 * xx, sy(series)), PALETTE[i], 1.4)
            for k in range(5):
                d = dates[0] + (dates[-1] - dates[0]) * k / 4
                self.text(106 + k * 114.5, 430, d.strftime("%d %b %y"), 8, MUTED, align="center")
        else:

            def sx(v):
                return 106 + 458 * (v - left) / max(right - left, 1e-8)

            for x, y in dots.values:
                dot(sx(x), sy(y), 1.3, "#BDD2DC")
            line([(sx(x), sy(y)) for x, y in edge.values], INK, 2)
            for i, (x, y) in enumerate(frame.values):
                dot(sx(x), sy(y), 4, PALETTE[i])
            for v in np.linspace(left, right, 5) if right > left else [left]:
                self.text(sx(v), 430, fmt(v), 8, MUTED, align="center")
        for i, label in enumerate(labels):
            x, y = 44 + 174 * (i % 3), 456 + 18 * (i // 3)
            self.box(x, y - 7, 11, 7, PALETTE[i])
            self.text(x + 16, y, label, 9, INK, True, 153)

    def finish(self):
        self.c.save()
        return self.buffer.getvalue()


def build_pdf(
    *,
    mode,
    capital,
    risk_free,
    confidence,
    correlation,
    targets,
    comparison,
    curves,
    risk,
    drawdowns,
    source,
    profile="",
    frontier=None,
    capm=None,
    backtest=None,
    notes=(),
    sample=False,
):
    """Optional blocks are omitted explicitly if calculations are unavailable."""
    if mode not in targets or mode not in comparison.index:
        raise ValueError("Selected strategy is missing.")
    sheet = Sheet(sample)
    t, p, page = sheet.text, sheet.para, sheet.page
    curves = curves.sort_index()
    span = f"{curves.index[0]:%d %b %Y} to {curves.index[-1]:%d %b %Y}"
    weights = targets[mode].sort_values(ascending=False)
    row, r = comparison.loc[mode], risk.loc[mode]
    total = row["Ending value"] / capital - 1
    page(1)
    sheet.box(0, 0, 612, 326, INK)
    sheet.box(42, 44, 8, 20, "#58DFC0")
    t(58, 61, "Quantfolio", 18, "#FFFFFF", True)
    t(42, 128, sheet.tag, 11, "#58DFC0", True)
    t(42, 191, TITLES[0], 45, "#FFFFFF", True)
    t(42, 235, f"{mode}   /   {len(weights)} assets   /   {money(capital)}", 17, "#FFFFFF")
    t(42, 276, span, 14, "#B8D5DF")
    t(42, 363, "Investment profile", 15, INK, True)
    p(
        388,
        profile
        or "Manual selection. The target allocation is held constant through daily rebalancing.",
    )
    t(42, 478, "Contents", 15, INK, True)
    for i, title in enumerate(TITLES[1:]):
        x, y = 42 + 269 * (i // 6), 514 + 36 * (i % 6)
        t(x, y, f"{i + 2:02}", 10, GREEN, True)
        t(x + 26, y, title, 11, INK, True)
        sheet.link(i + 2, x, y - 16, 252, 25)

    page(2, f"{mode}   /   {span}   /   {len(curves) - 1} complete returns")
    sheet.cards(
        152,
        [
            ("Ending value", money(row["Ending value"])),
            ("Total return", fmt(total)),
            ("Annual volatility", fmt(row["Annual volatility"])),
        ],
    )
    t(42, 272, "What drove the exposure?", 16, INK, True)
    p(
        298,
        f"The largest holding was {weights.index[0]} at {weights.iloc[0]:.2%}. "
        f"The top {min(3, len(weights))} positions represented {weights.head(3).sum():.2%} of capital. "
        f"The portfolio held {(weights > 0.0001).sum()} positions above 0.01%.",
    )
    t(42, 390, "How much did the portfolio lose at its worst?", 16, INK, True)
    p(
        416,
        f"The deepest decline from a prior peak was {r['Max drawdown']:.2%}. "
        f"At {confidence}% confidence, the historical one-day loss threshold was "
        f"{fmt(r['Historical VaR'])}, or {money(capital * r['Historical VaR'])} on starting capital. "
        "A negative loss indicates a gain.",
    )
    t(42, 521, "How did it compare?", 16, INK, True)
    if backtest is not None and mode in backtest[0].index:
        bt = backtest[0]
        gap = bt.loc[mode, "Net return"] - bt.iloc[-1]["Net return"]
        p(
            547,
            f"In the separate walk-forward test, {mode} returned "
            f"{bt.loc[mode, 'Net return']:.2%} after costs. The difference versus {bt.index[-1]} "
            f"was {gap * 100:+.2f} percentage points. See page 10 for the test period.",
        )
    else:
        p(547, "No walk-forward comparison is available for this selection. See page 10.")
    p(
        663,
        "The figures at the top use the entire historical sample. Strategies fitted on those "
        "same observations may look unusually strong. Historical results cannot predict future returns.",
    )

    page(3, f"{mode}   /   Target positions at inception")
    t(42, 162, "Ticker", 10, MUTED, True)
    t(460, 162, "Weight", 10, MUTED, True, align="right")
    t(570, 162, "Target USD", 10, MUTED, True, align="right")
    for i, (name, w) in enumerate(weights.items()):
        y = 190 + i * min(36, 466 / len(weights))
        t(42, y, name, 10, INK, True, 72)
        sheet.box(122, y - 9, 260, 9, LIGHT)
        sheet.box(122, y - 9, 260 * w / weights.max(), 9, GREEN)
        t(460, y, fmt(w), 10, INK, True, align="right")
        t(570, y, money(w * capital), 10, INK, width=100, align="right")
    sheet.table(661, ["Total", fmt(weights.sum()), money(capital)], [])
    p(714, "Bars are scaled to the largest position. Dollar targets assume fractional holdings.")

    page(4, "Pearson correlation   /   Daily simple returns")
    n = len(correlation)
    cell = min(40, 440 / n)
    left = 330 - cell * n / 2
    for i, name in enumerate(correlation):
        t(left + (i + 0.5) * cell, 177, name, 9, INK, True, cell - 2, "center")
        t(left - 6, 185 + (i + 0.62) * cell, name, 9, INK, True, 57, "right")
        for j, v in enumerate(correlation.iloc[i]):
            color = "#EEF1F2"
            if np.isfinite(v):
                rgb = np.array([0, 113, 102] if v >= 0 else [174, 68, 31])
                color = "#%02x%02x%02x" % tuple((250 + (rgb - 250) * min(1, abs(v))).astype(int))
            sheet.box(left + j * cell, 185 + i * cell, cell - 1, cell - 1, color)
            t(
                left + (j + 0.5) * cell,
                185 + (i + 0.59) * cell,
                fmt(v, ".2f"),
                9,
                "#FFFFFF" if abs(v) > 0.64 else INK,
                False,
                cell - 3,
                "center",
            )
    p(
        658,
        "Teal indicates positive correlation and rust indicates negative correlation. "
        "Pale cells are close to zero. N/A indicates an undefined estimate.",
    )
    p(
        707,
        "Correlation describes the sample period. Relationships can change during market stress.",
    )

    def rows(frame, specs):
        return [
            [key, *(fmt(item[col], spec) for col, spec in specs)] for key, item in frame.iterrows()
        ]

    page(5, "Long-only portfolios   /   Annual arithmetic estimates")
    if frontier is None:
        p(
            180,
            "Frontier unavailable. Select at least two assets with measurable price variation "
            "and review the optimization warnings in the application.",
        )
    else:
        edge, dots, seed = frontier
        axes = ["Annual volatility", "Annual mean"]
        sheet.plot(
            comparison[axes],
            "Annual mean (vertical) vs volatility (horizontal)",
            percent=True,
            scatter=(edge[axes], dots[axes]),
        )
        sheet.cards(
            514,
            [
                ("Random portfolios", f"{len(dots):,}"),
                ("Random seed", seed),
                ("Frontier points", len(edge)),
            ],
        )
        p(
            626,
            "Each pale dot represents a different allocation of the same assets. The dark edge "
            "shows the lowest estimated volatility for each efficient return target. Colored points "
            "mark strategies. Points can overlap.",
        )
        p(
            700,
            "The frontier uses no guided weight limits. Random weights explore allocations "
            "without predicting future prices.",
        )

    page(6, "In-sample   /   Daily rebalancing   /   Before costs")
    sheet.plot(curves, "Portfolio value in USD")
    sheet.table(
        505,
        ["Strategy", "Annual mean", "Volatility", "Sharpe", "Ending USD"],
        rows(
            comparison,
            [
                ("Annual mean", ".2%"),
                ("Annual volatility", ".2%"),
                ("Sharpe", ".2f"),
                ("Ending value", ",.2f"),
            ],
        ),
    )
    p(
        686,
        f"Sharpe uses an annual risk-free rate of {risk_free:.2%}. Annual mean is the "
        "arithmetic average scaled by 252. Ending values compound individual daily returns.",
    )

    page(7, "CAPM   /   Matched intervals only")
    if capm is None:
        p(
            177,
            "Market statistics unavailable. Check the benchmark ticker, shared history "
            "and variation in benchmark returns. At least 30 matching intervals are required.",
        )
    else:
        metrics, growth = capm
        sheet.plot(growth, f"Growth of $100 over {len(growth) - 1} matched intervals")
        sheet.table(
            496,
            ["Strategy", "Beta", "Alpha", "CAPM return", "R²", "Tracking error", "Info ratio"],
            rows(
                metrics,
                [
                    ("Beta", ".2f"),
                    ("Jensen's alpha", ".2%"),
                    ("CAPM return", ".2%"),
                    ("R²", ".1%"),
                    ("Tracking error", ".2%"),
                    ("Information ratio", ".2f"),
                ],
            ),
        )
        p(
            669,
            "Beta measures sensitivity to the benchmark. Alpha is the annual mean above or below "
            "the CAPM estimate. R² measures the fraction of variance explained by the benchmark. "
            "Tracking error measures annualized variability in active returns.",
        )

    page(8, f"One-day losses   /   {confidence}% confidence")
    sheet.table(
        157,
        ["Strategy", "Hist. VaR", "Hist. CVaR", "Normal VaR", "Normal CVaR"],
        rows(risk, [(k, ".2%") for k in risk.columns[:4]]),
    )
    p(
        323,
        "Positive figures indicate losses. Historical estimates use observed returns. Normal "
        "estimates assume a Gaussian distribution. CVaR averages the worst tail beyond the threshold.",
    )
    t(42, 427, "Downside and recovery measures", 15, INK, True)
    sheet.table(
        452,
        ["Strategy", "Downside dev.", "Sortino", "Calmar", "Max decline"],
        rows(
            risk,
            [
                ("Downside deviation", ".2%"),
                ("Sortino", ".2f"),
                ("Calmar", ".2f"),
                ("Max drawdown", ".2%"),
            ],
        ),
    )
    mass = (len(curves) - 1) * (100 - confidence) / 100
    p(
        621,
        f"The effective historical tail contains {mass:.2f} observations. "
        + (
            "With fewer than five observations, individual losses can dominate the estimate."
            if mass < 5
            else "Boundary observations are weighted proportionally."
        ),
    )
    p(
        686,
        "Sortino uses the risk-free rate as the minimum acceptable return. Calmar divides "
        "annualized compound growth by the largest peak-to-trough decline.",
    )

    page(9, "Percentage below the running high   /   In-sample")
    sheet.plot(drawdowns, "Drawdown from the previous peak", percent=True)
    records = []
    for key, series in drawdowns.items():
        trough = series.idxmin()
        peak = series.loc[:trough].loc[lambda s: s == 0].index[-1]
        recovered = series.loc[trough:].loc[lambda s: s == 0]
        records.append(
            [
                key,
                fmt(abs(series.min())),
                peak.date(),
                trough.date(),
                recovered.index[0].date() if len(recovered) else "Open",
            ]
        )
    sheet.table(504, ["Strategy", "Depth", "Peak", "Trough", "Recovery"], records)
    p(
        678,
        "The table reports each strategy's deepest decline. Recovery is the first date "
        "the previous peak was reached again. Open means the loss remained unrecovered at sample end.",
    )

    page(10, "Out-of-sample   /   Net of modeled costs")
    if backtest is None:
        p(
            177,
            "No walk-forward results available. Check the benchmark and allow at least "
            "32 shared closing prices beyond the selected training window.",
        )
    else:
        summary, paths, setting, failed = backtest
        sheet.plot(paths, "Net portfolio value in USD")
        sheet.table(
            490,
            [
                "Strategy",
                "Ending USD",
                "Net return",
                "Volatility",
                "Max decline",
                "Turnover",
                "Fees USD",
            ],
            rows(
                summary,
                [
                    ("Ending USD", ",.2f"),
                    ("Net return", ".2%"),
                    ("Annual volatility", ".2%"),
                    ("Max drawdown", ".2%"),
                    ("Turnover ex entry", ".1%"),
                    ("Costs USD", ",.2f"),
                ],
            ),
            24,
        )
        p(657, setting)
        p(
            694,
            f"{len(paths) - 1} test returns. Turnover excludes entry. {failed} optimizer fallbacks "
            "used equal weights at entry or retained existing positions."
            + (
                " Guided was infeasible in at least one window and is omitted."
                if mode not in summary.index
                else ""
            ),
        )

    def sections(number, subtitle, items):
        page(number, subtitle)
        for i, (heading, body) in enumerate(items):
            y = 172 + 113 * i
            t(42, y, f"{i + 1:02}", 12, GREEN, True)
            t(71, y, heading, 15, INK, True)
            p(y + 24, body)

    sections(
        11,
        "Data, assumptions and calculation conventions",
        [
            ("Price history", source),
            (
                "Return conventions",
                f"Simple returns use complete shared intervals. Annualized estimates "
                f"use 252 periods. The fixed annual risk-free rate is {risk_free:.2%}. "
                "The initial capital is included when measuring declines.",
            ),
            (
                "Optimization",
                "Weights are long-only and sum to one. Minimum variance minimizes estimated "
                "variance. Maximum Sharpe requires positive estimated excess return. Guided mode balances "
                "historical mean against half the variance multiplied by the profile penalty.",
            ),
            (
                "Historical simulation",
                "The in-sample analysis resets weights daily. The rolling test "
                "estimates weights through the prior close and trades at the next close. Positions drift "
                "until the next scheduled reset. Test returns span gaps between shared prices.",
            ),
            (
                "Trading assumptions",
                "All strategies pay entry costs in the rolling test. Later charges "
                "apply to half the absolute change in weights from current holdings. The benchmark is held "
                "after purchase. No liquidation fee, taxes or additional slippage are modeled.",
            ),
        ],
    )
    sections(
        12,
        "Read before interpreting the results",
        [
            (
                "Scope",
                "This report supports education and historical analysis. It does not assess personal "
                "suitability or provide a recommendation to buy or sell any security.",
            ),
            (
                "Selection effects",
                "The basket is fixed retrospectively. Selection and survivorship bias "
                "may affect both simulations. A rolling test cannot remove biases in the original universe.",
            ),
            (
                "Model uncertainty",
                "Expected returns, volatility and correlations can change. Guided profiles "
                "are illustrative and include only equity sector funds. A volatility ceiling constrains an "
                "estimate at rebalance dates. Actual losses can exceed modeled thresholds.",
            ),
            ("Availability", "N/A indicates an undefined statistic. " + " ".join(notes)),
            (
                "Reproduction",
                "Keep the CSV exports and input settings with this report. Market data providers "
                "can revise adjusted prices. The application trading log lists individual rebalance dates, "
                "costs and fallback reasons.",
            ),
        ],
    )
    return sheet.finish()
