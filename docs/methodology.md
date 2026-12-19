[Quantfolio](../README.md) / Financial models

# Financial models and assumptions

## 1. Prices, intervals and compounding

Let $P_{i,t}$ be the adjusted close of asset $i$. Returns are decimals. The app displays both simple and log returns and uses simple returns for portfolio calculations.

$$
r_{i,t}=\frac{P_{i,t}}{P_{i,t-1}}-1,\qquad
\ell_{i,t}=\log(P_{i,t}/P_{i,t-1})
$$

For $N$ retained intervals and 252 observations per year, the annual arithmetic mean vector and sample covariance matrix are $\mu=252\bar r$ and $\Sigma=252\,\mathrm{Cov}(r)$. With daily target weights $w$, annual volatility is $\sqrt{w^\top\Sigma w}$.

$$
V_T=V_0\prod_{t=1}^{N}(1+w^\top r_t),\qquad
g=(V_T/V_0)^{252/N}-1
$$

The annualized compound growth rate $g$ can differ from the annual arithmetic mean. A missing close invalidates both adjacent returns in the full-sample calculation. The CAPM comparison checks both interval boundaries. The backtest instead joins shared valid closes before differencing, so one interval can span a gap. Long gaps can distort annualized estimates.

## 2. Strategy construction

All portfolios are long-only and fully invested. Let $r_f$ denote the annual arithmetic risk-free rate. Enter 4 in the interface for 4%.

$$
\mathcal W=\{w:w_i\geq0,\ \mathbf 1^\top w=1\}
$$

| Strategy | Decision rule |
|---|---|
| Equal weight | Allocate the same fraction to each asset. |
| Custom | Use the entered target weights, which must sum to 100%. |
| Minimum variance | Find the feasible weights with the lowest estimated variance. |
| Maximum Sharpe | Seek the highest estimated excess return per unit of volatility. |
| Guided | Trade off estimated mean and variance subject to profile constraints. |

$$
w_{\rm MV}=\arg\min_{w\in\mathcal W} w^\top\Sigma w
$$

$$
w_{\rm SR}=\arg\max_{w\in\mathcal W}
\frac{w^\top\mu-r_f}{\sqrt{w^\top\Sigma w}}
$$

The [solver](../src/optimization/markowitz.py) uses SciPy SLSQP. For positive Sharpe, it fixes a scaled excess-return target, minimizes variance and normalizes the solution. A window with no positive estimated excess return cannot support this implementation. Zero volatility also makes Sharpe undefined.

The efficient frontier minimizes variance at successive target means from the minimum-variance portfolio to the highest feasible mean. Monte Carlo draws long-only weights from a Dirichlet distribution with every concentration parameter equal to one. Each dot is a different allocation of the same observations. The chart does not simulate future prices. The general frontier and comparison strategies do not inherit Guided limits.

## 3. Guided equity portfolios

The [guided model](../src/optimization/guided.py) uses up to 11 US equity sector ETFs. An exclusion removes a fund. Preferred funds receive individual minimum allocations. A cap applies to each eligible fund.

$$
\max_{w\in\mathcal W}\left(w^\top\mu-\frac{\lambda}{2}w^\top\Sigma w\right)
\quad\text{subject to}\quad
l_i\leq w_i\leq u,\quad w^\top\Sigma w\leq\sigma_{\max}^2
$$

| Profile | Base penalty | Default volatility ceiling | Default cap per ETF |
|---|---:|---:|---:|
| Conservative | 12 | 15% | 15% |
| Moderate | 6 | 22% | 25% |
| Aggressive | 3 | 35% | 40% |

Multiply the base penalty by 1.5 for horizons under three years, 1 for three to seven years and 0.75 for longer horizons. The horizon changes the penalty, not the historical sampling period. These parameters are illustrative. Even the conservative preset holds only equity funds.

For example, excluding five of eleven funds leaves six. At a 15% cap they can hold only 90% of capital. The app flags this conflict. It also checks minimum feasible volatility after applying the weight bounds.

An asset contributes $w_i\mu_i$ to annual mean. Its share of variance is $w_i(\Sigma w)_i/(w^\top\Sigma w)$ when variance is positive. A negative share can arise from offsetting co-movements.

## 4. Benchmark comparison

Let $p_t$ and $m_t$ be matched portfolio and benchmark returns. The benchmark can also be held as an asset when selected in the basket. Use a separate proxy if that overlap is undesirable.

$$
\beta=\frac{\mathrm{Cov}(p,m)}{\mathrm{Var}(m)},\qquad
\mu_{\rm CAPM}=r_f+\beta(252\bar m-r_f),\qquad
\alpha=252\bar p-\mu_{\rm CAPM}
$$

The historical benchmark premium drives this estimate. $R^2$ is the squared correlation for a single-factor regression with an intercept. Tracking error is $\sqrt{252}\,s(p-m)$, where $s$ is sample standard deviation. The information ratio divides annualized average active return by tracking error. A zero denominator yields an undefined ratio.

## 5. Losses and drawdowns

For loss $L=-p_t$ and confidence $c$ of 95% or 99%, historical VaR is the empirical quantile at $c$. Historical CVaR averages the largest $N(1-c)$ losses, giving a fractional weight to the boundary observation. With 252 observations and 99% confidence, the mean uses the two worst losses and 52% of the third, divided by 2.52.

With daily sample mean $\bar p$, standard deviation $s$, standard normal quantile $z_c$ and density $\phi$, the parametric estimates are

$$
\mathrm{VaR}_c=z_c s-\bar p,\qquad
\mathrm{CVaR}_c=\frac{s\phi(z_c)}{1-c}-\bar p
$$

Positive loss estimates mean losses. A negative estimate indicates a gain at that threshold. Dollar amounts use starting capital. Tail estimates can be unstable when the sample is short.

$$
D_t=\frac{V_t}{\max_{0\leq j\leq t}V_j}-1,\qquad
\mathrm{MDD}=-\min_t D_t
$$

The initial investment counts as the first peak. Charts show negative drawdowns and tables show maximum depth as a positive magnitude. Calmar is $g/\mathrm{MDD}$. Sortino uses the annualized arithmetic excess return divided by downside deviation.

$$
\sigma_d=\sqrt{\frac{252}{N}\sum_t\min(p_t-r_f/252,0)^2},\qquad
\mathrm{Sortino}=\frac{252\bar p-r_f}{\sigma_d}
$$

## 6. Walk-forward test

1. Select a rolling window of 63, 126, 252 or 504 complete returns. For a trade at close $t$, training ends at close $t-1$.
2. Execute at close $t$. The first portfolio return accrues from $t$ to $t+1$. The opening value is shown before entry costs.
3. Allow positions to drift with realized returns. Reset on the first shared trading close of each new calendar month, quarter or half-year. The first and last periods can be partial.
4. Apply fees to the pre-trade value. Include entry costs for all strategies, including the buy-and-hold benchmark. Exclude entry from the displayed cumulative turnover.
5. Record the date, training range, action, reason, target weights, one-way turnover and fees in the trading log.

For pre-trade weights $w^-$, target weights $w^+$, fee $b$ in basis points and pre-trade value $V^-$,

$$
\tau=\tfrac12\sum_i|w_i^+-w_i^-|,\qquad
\mathrm{fee}=V^-\tau\, b/10000
$$

At entry $\tau=1$. A shift from 60/40 to 50/50 implies 10% turnover. With USD 10,000 and a fee of 10 basis points, that rebalance costs USD 1.

If a minimum-variance or maximum-Sharpe fit fails, the simulation enters at equal weights or holds existing positions. Guided results are omitted for the whole test when any window is infeasible. A fixed universe, manually chosen weights and retrospective settings can introduce bias. There is no separate tax model, terminal liquidation fee, historical constituent reconstruction or slippage beyond the specified cost.

See the [backtest implementation](../src/analytics/backtest.py) and [timing tests](../tests/analytics/test_backtest.py).
