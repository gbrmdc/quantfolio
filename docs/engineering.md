[Quantfolio](../README.md) / Engineering

# How a portfolio request flows through the app

```mermaid
flowchart TD
    UI["Streamlit inputs"] --> Fetch["Validate tickers and period"]
    Fetch --> Cache{"Fresh SQLite snapshot?"}
    Cache -->|Yes| Prices["Aligned adjusted closes"]
    Cache -->|No or refresh| Yahoo["Yahoo Finance via yfinance"]
    Yahoo --> Store["Clean and cache snapshot"]
    Store --> Prices
    Prices --> Returns["Shared daily returns"]
    Returns --> Fit["Full-sample allocation"]
    Fit --> Risk["Risk and benchmark metrics"]
    Prices --> Rolling["Rolling training windows"]
    Rolling --> Trades["Weights, drift and fees"]
    Risk --> View["Dashboard and CSV exports"]
    Trades --> View
    View --> PDF["In-memory PDF on request"]
```

The diagram describes local Yahoo Finance mode. The [public demo](../demo.py) defaults to simulated prices and also offers session-only Twelve Data access. Its synthetic mode replaces the provider and SQLite steps with [deterministic simulated prices](../src/data/demo.py). It uses the same analytics and report generator.

The full-sample and rolling calculations start from the same price history. At each rolling rebalance the optimizer receives a training slice. Passing full-sample optimized weights to the backtest would leak later prices into earlier decisions.

## Code map

| Entry point | Responsibility |
|---|---|
| [app.py](../app.py) and [dashboard](../src/ui/dashboard.py) | Coordinate settings, the seven tabs, charts and downloads |
| [Market data](../src/data/market_data.py) | Validate symbols, request adjusted closes, align dates and persist snapshots |
| [Returns](../src/analytics/returns.py) and [portfolios](../src/analytics/portfolio.py) | Calculate simple and log returns, portfolio moments and wealth |
| [Markowitz](../src/optimization/markowitz.py), [frontier](../src/optimization/frontier.py) and [guided mode](../src/optimization/guided.py) | Solve constrained weights and sample random allocations |
| [Benchmark](../src/analytics/benchmark.py) and [risk](../src/analytics/risk.py) | Match intervals, estimate market exposure and calculate losses |
| [Backtest](../src/analytics/backtest.py) | Refit targets, apply trading costs and record decisions |
| [Calculation cache](../src/ui/calculations.py) | Reuse completed frontier and backtest calculations |
| [PDF generator](../src/reporting/pdf.py) | Build vector charts, bookmarks, page links and a downloadable report with ReportLab |

## Data and cache policy

- [Twelve Data](../src/data/twelve.py) uses a [session controller](../src/ui/sources.py) and bypasses SQLite and both shared calculation caches. See [deployment notes](deployment.md) for the provider gate and quota handling.
- Enter 1 to 20 distinct symbols. For Yahoo Finance only, the request key includes the period and sorted symbols. A cache hit restores the requested column order.
- Yahoo Finance adjusted daily prices are stored in `data/market.sqlite` for one hour. **Refresh prices** requests a fresh snapshot. Cached history is local to the running instance.
- For Demo and Yahoo Finance, Streamlit caches the frontier and rolling test separately for 15 minutes, with up to 12 entries each. Changing the underlying data or a relevant input produces a new key. The benchmark name is passed separately so equal values with different ticker labels remain distinct.
- The app builds the report in memory only when requested. A failed optimization or unavailable benchmark can leave a section unavailable. The report states what is missing.

## Validation

The local Python 3.12 run passed **137 tests**, with **92.54% combined statement and branch coverage**. The [coverage configuration](../.coveragerc) sets an 85% overall threshold. The badges are static snapshots. Refresh them after rerunning the suite if the figures change.

The [GitHub Actions workflow](../.github/workflows/ci.yml) runs for pull requests into main, pushes to main and manual dispatches. It installs development dependencies, checks package consistency and Ruff, runs offline tests, then probes the public demo health endpoint. A health response verifies server startup. The UI tests separately exercise the application with synthetic data.

| Failure mode | Check |
|---|---|
| A future price changes an earlier allocation | [Rolling-window tests](../tests/analytics/test_backtest.py) perturb later observations and compare earlier paths and trades. |
| A sector rule cannot be satisfied | [Guided tests](../tests/optimization/test_guided.py) exercise infeasible caps, floors and volatility limits. |
| The cache returns an obsolete result | [Cache tests](../tests/ui/test_calculations.py) change prices, tickers, fees, sampling settings and profiles. |
| A PDF loses navigation or attribution | [PDF tests](../tests/reporting/test_pdf.py) and [dashboard tests](../tests/ui/test_dashboard.py) inspect the generated document. |

To inspect untested lines locally, run the following from the project root after installing the [development requirements](../requirements-dev.txt).

```bash
python -m pytest -q tests --cov --cov-report=term-missing --cov-report=html
```

Open `htmlcov/index.html`. The offline suite can pass during a provider outage. Verify live retrieval separately before a public demonstration.

## Troubleshooting

| Symptom | Next check |
|---|---|
| No usable prices | Check the ticker spelling, data provider and network. Try a liquid US symbol and refresh. |
| Only price history appears | Choose a longer period. Analytics require at least 30 complete return intervals. |
| The backtest is unavailable | The UI requires at least the training window plus 32 shared closes. Try 5y or shorten the window. |
| SQLite cannot open the database | Check write permissions for the project data directory. |
| The guided strategy is missing from the test | Read the dated warning. A rolling window may violate the mandate even if the full-sample allocation is feasible. |
