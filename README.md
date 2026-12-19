# Quantfolio

**Build a portfolio, measure its downside and test how it would have performed after trading costs.**

![Python 3.12](docs/badges/python.svg)
[![GitHub Actions workflow](docs/badges/ci.svg)](.github/workflows/ci.yml)
[![137 tests passed locally](docs/badges/tests.svg)](docs/engineering.md)
[![92.54% local coverage](docs/badges/coverage.svg)](docs/engineering.md)

[Streamlit App](https://quantfoli0.streamlit.app) · [Sample report · 12 pages](docs/Quantfolio_sample.pdf) · [Financial models](docs/methodology.md) · [Architecture and tests](docs/engineering.md) · [Gabriel Milani](https://www.linkedin.com/in/gbrmdc/)
<!-- Add the verified Streamlit deployment URL to the links above after publication. -->

Quantfolio is a Python and Streamlit application for US stocks and ETFs. It uses adjusted closing prices to compare equal weights, user-defined allocations, minimum variance and maximum Sharpe portfolios. Guided mode adds sector preferences and risk constraints. Each analysis can be exported as a PDF or explored through CSV files.

![Quantfolio overview showing the simulated portfolio value, allocation and risk metrics](docs/images/overview.png)

*The screenshots and PDF use the same synthetic prices. Ticker names are labels. Both entry points start in Demo mode.*

## What changes when you test a strategy on new data?

The sample starts with USD 10,000 split equally between AAPL, MSFT, NVDA and SPY. SPY also serves as the benchmark. On page 6 of the [sample PDF](docs/Quantfolio_sample.pdf), the maximum Sharpe strategy finishes first after fitting its weights to the entire sample. On page 10, the ranking changes.

| Strategy | Full sample ending value | Walk-forward net return | Walk-forward maximum drawdown |
|---|---:|---:|---:|
| Equal weight | $11,055.81 | +4.73% | 10.17% |
| Minimum variance | $10,355.51 | +0.27% | 12.16% |
| Maximum Sharpe | $12,089.96 | +1.86% | 13.03% |

The full-sample calculation rebalances daily without costs. The walk-forward test estimates weights from the previous 126 returns, rebalances quarterly and charges 10 basis points on one-way turnover. It evaluates 124 subsequent returns. Compare strategies **within each column** because the dates and trading assumptions differ.

The test recorded two optimizer fallbacks. Open **Backtesting → Trading log and target weights** to inspect dates, weights, fees and reasons. A strategy label alone cannot tell you whether the optimizer found a solution at every rebalance.

![Walk-forward simulation showing the fallback warning, strategy comparison and net equity curves](docs/images/backtesting.png)

## Run locally

The two entry points share the same analytics. Use **demo.py** for a public demonstration. It opens in Demo mode and offers Twelve Data with a visitor-supplied key. Yahoo Finance is unavailable on this entry point. Demo generates reproducible synthetic prices, including the benchmark, without calling Yahoo Finance. Symbols are labels, and the weekday calendar ends on 31 October 2025. The default basket reproduces the example above. The dashboard and PDF identify the simulation, and exported filenames start with `synthetic_`.

Use **app.py** locally to choose a source in the sidebar.

| Source | Access | Storage |
| --- | --- | --- |
| Demo | No account or network request for prices | Deterministic simulation |
| Twelve Data | Enter your own key, then select **Connect and load** | Key and quotes in server session memory |
| Yahoo Finance | Local entry point only, via yfinance | SQLite cache on the local machine |

**Disconnect and clear** removes the private key and quotes from app session state. Changing source also clears them. Choosing Demo after an error is always explicit. Twelve Data and Demo offer allocation and analytics CSVs and a PDF without raw closing prices. Review [deployment and data use](docs/deployment.md) before hosting.

From the repository root, use Python 3.12 and a virtual environment. Yahoo Finance requires a writable local data directory.

**macOS or Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

For the public interface, replace `app.py` with `demo.py` in the launch command.

Open the local address printed by Streamlit, usually [localhost:8501](http://localhost:8501). Stop the server with Ctrl+C.

## Try a comparison

1. Select **Manual**, choose a few tickers and set the historical period to **5y**. Remove SPY from Assets if you want to use it only as a benchmark.
2. In **Portfolio builder**, compare equal weights with a custom allocation totaling 100%. **Overview** shows the selected portfolio before trading costs.
3. In **Market analytics**, inspect correlations and beta. In **Optimization**, compare portfolio weights and find the minimum-variance point on the frontier.
4. In **Risk management**, switch between 95% and 99% confidence. Check how many observations support each tail estimate.
5. In **Backtesting**, keep the window and rebalance schedule fixed. Compare 0 and 10 basis points to isolate the effect of modeled fees.
6. In **Reports**, review coverage, generate the PDF and download it. Rebuild the report after changing settings.

![Historical and normal loss estimates, downside measures and drawdown paths](docs/images/risk.png)

For a constrained portfolio, switch to **Guided**. Choose a profile and horizon, exclude sectors or set minimum weights for preferred funds. The app checks feasibility before presenting an allocation. The risk labels are relative to an equity-only universe.

## Development

With the environment activated, run the same quality checks as the [CI workflow](.github/workflows/ci.yml).

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
python -m ruff check app.py demo.py src tests
python -m ruff format --check app.py demo.py src tests
python -m pytest -q tests --cov --cov-report=term-missing
```

The test and coverage badges show a local snapshot. The workflow badge links to its configuration. See [engineering notes](docs/engineering.md) for the architecture, cache policy and validation details.

## Scope

Historical analysis for education and research. A fixed universe can introduce selection and survivorship bias. Volatility constraints use estimates, and losses can exceed modeled thresholds. The application does not assess personal suitability. See [model assumptions and limitations](docs/methodology.md).

Built by [Gabriel Milani](https://www.linkedin.com/in/gbrmdc/).
