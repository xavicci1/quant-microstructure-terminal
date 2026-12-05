# QMSD Terminal

Quantitative microstructure and stochastic dynamics, by Xavier Cabré.

A local research terminal for turning a price tape into the quantities a portfolio decision actually uses: spread, impact, toxicity, noise-robust volatility, and the VaR, drawdown and execution cost of a stated notional. Daily and intraday bars come from Yahoo Finance when the feed answers. If it does not, the same screens open on a seeded synthetic large-cap tape. The limit-order book is always simulated, because consolidated depth is not on the free feed.

```bash
pip install -e .
qmsdt
```

Then open [http://127.0.0.1:8050](http://127.0.0.1:8050).

![Overview](docs/screenshots/overview.png)

## Why this matters for wealth management

A client does not experience close-to-close volatility. They experience the loss on a bad day, the further loss in the tail beyond that day, the spread paid to leave, and the path of a rebalance that has to be finished by a settlement date.

On SPY, Yahoo Finance, 5 December 2024 through 4 December 2026 (501 sessions), a $1,000,000 book had:

- a one-day 95% historical VaR of **$15,775** and a CVaR of **$25,500**
- a liquidity-adjusted VaR of **$16,861** after adding half the Corwin-Schultz spread, and **$18,093** with the Bangia spread-volatility cushion
- a worst peak-to-trough move of **18.8%** in the window; bootstrap paths of the same daily returns put the median one-year maximum drawdown at **13.6%** and the 95th percentile at **25.7%** ($257,300)
- an Almgren-Chriss schedule for the 1,373 shares, worked over five sessions at urgency κT = 1.5, with an expected implementation shortfall of **5.7 bp ($572)**, of which $400 is permanent impact that no schedule avoids

The variance filter put the latest session in the calm state with posterior 89%. GARCH(1,1) persistence was 0.950, a half-life of 13.5 sessions. An Ornstein-Uhlenbeck fit on 10-session rolling variance had a half-life of 16.8 sessions. A VaR frozen from a calm sample is the wrong number once that filter flips, and the half-life is how long the shock lasts.

![Portfolio risk](docs/screenshots/risk.png)

## Screens

**Microstructure.** Roll on log trade prints, Corwin-Schultz on daily highs and lows, Amihud illiquidity, a Kyle regression against a planted impact, VPIN, order-flow imbalance, the intraday U-shape, and realized variance against bipower, two-scale and kernel estimators. On this SPY sample the intraday realized volatility is 12.3%, the two-scale estimator 8.8%, the kernel 8.3%, and close-to-close volatility 17.5%. Most of that gap is the overnight move, which the intraday estimators exclude.

![Microstructure](docs/screenshots/microstructure.png)

**Stochastic dynamics.** GBM and Heston Monte Carlo fans, a Gaussian HMM, GARCH(1,1), and a Merton jump-diffusion compared with a diffusion that has the same annual volatility. The Merton threshold count on this sample is 4.0 jumps per year, and daily log returns have excess kurtosis 16.7.

![Stochastic dynamics](docs/screenshots/stochastic.png)

The order-book panel is a simulated session scaled to the last price and the sample volatility. Permanent impact is planted at 5.0 bp per 10,000 shares; the Kyle regression on that session estimates 5.3 bp (t-statistic 23.8). On the seeded synthetic tape (seed 7), where the generator's proportional spread is 8.0 bp, Roll on the trade prints recovers 7.5 bp. Corwin-Schultz, which only sees daily highs and lows, runs wider. That gap is the estimator, not a data error.

## Models

Time is in years unless a formula is marked as daily. A year is 252 sessions. Losses are reported as positive numbers.

### Roll spread

On price changes Δp, with a negative serial covariance,

```math
\hat s = 2\sqrt{-\mathrm{Cov}(\Delta p_t,\Delta p_{t-1})}.
```

Applied to log prices, the same expression is a proportional spread. A non-negative covariance, which is common when the efficient move swamps the bounce, returns a spread of zero. Roll (1984).

### Corwin-Schultz

For adjacent sessions, with β the sum of the two squared log high-low ranges and γ the squared log range of the two-day high and low,

```math
\alpha = (\sqrt{2}+1)(\sqrt{\beta}-\sqrt{\gamma}), \qquad
S = \frac{2(e^{\alpha}-1)}{1+e^{\alpha}}.
```

Negative alphas are set to zero before averaging, which biases the mean upward. Corwin and Schultz (2012).

### Kyle, Amihud, order-flow imbalance, VPIN

Kyle (1985): ordinary least squares of the mid-price change on signed volume. The slope is the permanent impact per share.

Amihud (2002): the mean of absolute return over dollar volume. The terminal shows it scaled by 10^6.

Order-flow imbalance at the best bid and ask follows Cont, Kukanov and Stoikov (2014).

VPIN packs volume into equal buckets and sets the buy fraction of a bucket to the normal cdf of its standardized price change. The series is the trailing mean of |buy − sell| / bucket volume. Easley, López de Prado and O'Hara (2012). On five-minute closes this is a proxy, not a trade-level classification.

### Realized variance

Realized variance is the sum of squared returns. Bipower variation,

```math
BV = \frac{\pi}{2}\sum |r_t|\,|r_{t-1}|,
```

is the jump-robust counterpart (Barndorff-Nielsen and Shephard). The share (RV − BV) / RV is the jump proxy reported on the close-to-close series.

The two-scale estimator subtracts a noise estimate taken from the finest returns from an average of sparse subsamples (Zhang, Mykland and Aït-Sahalia, 2005). The realized kernel is the Parzen-weighted autocovariance of returns, with bandwidth on the order of n to the power 2/3 (Barndorff-Nielsen, Hansen, Lunde and Shephard, 2008). Both are computed per session on log prices and then annualized. They do not include the overnight jump.

### GBM, Ornstein-Uhlenbeck, Heston

Geometric Brownian motion is simulated with the exact log transition. Drift and volatility are the usual annualized method-of-moments estimates.

The Ornstein-Uhlenbeck model dX = κ(θ − X) dt + σ dW is calibrated by the AR(1) regression of the variance proxy. The half-life is ln(2) / κ. When the free feed only has a few intraday days, the proxy is a 10-session rolling sum of squared close-to-close returns rather than a single squared return.

Heston variance uses full-truncation Euler (Lord, Koekkoek and van Dijk, 2010). κ, θ and the vol-of-vol are a moment match to the same variance proxy; ρ is the correlation of the return with the change in that proxy. It is not a full likelihood.

### Merton and GARCH

Merton (1976) jump-diffusion is simulated exactly over each step. The calibration labels a return as a jump when it exceeds three diffusion standard deviations, with the diffusion scale taken from bipower variation. Intensity and jump moments are the sample moments of those exceedances.

Gaussian GARCH(1,1) is estimated by quasi-maximum likelihood on daily log returns:

```math
\sigma_t^2 = \omega + \alpha \varepsilon_{t-1}^2 + \beta \sigma_{t-1}^2.
```

Persistence is α + β. The half-life of a shock, in sessions, is ln(2) / (−ln(α+β)).

### Hidden Markov model

A two-state Gaussian HMM is fit by Baum-Welch. States are ordered by variance, so state 0 is calm and state 1 is stressed. The shaded bands on the price chart are the Viterbi stressed state.

### VaR, liquidity, execution

Historical VaR and CVaR use the empirical tail of simple returns, including overlapping compounded returns at the 10-session horizon. The Gaussian closed forms are shown beside them.

Liquidity-adjusted VaR follows Bangia, Diebold, Schuermann and Stroughair. In return units, with z the standard-normal quantile and S the proportional spread,

```math
\mathrm{LVaR} = \mathrm{VaR} + \tfrac{1}{2}\bar S + \tfrac{1}{2} z\, \sigma_S.
```

The half-spread term alone is reported separately, because the spread-volatility term is only as good as the spread estimator.

Almgren-Chriss (2000), linear permanent impact γ and linear temporary impact η, for an order of X shares finished by time T:

```math
x(t) = X \frac{\sinh(\kappa(T-t))}{\sinh(\kappa T)}, \qquad
\kappa = \frac{\text{urgency}}{T}.
```

Permanent impact contributes ½ γ X² to every schedule that completes the order. Temporary impact and risk aversion set the shape. Urgency near zero is TWAP. The frontier sweeps urgency and plots expected shortfall against its standard deviation. Inputs are in basis points of notional: the temporary-impact field is the cost of finishing the whole order in one session at a constant rate.

Drawdown distributions come from a bootstrap that resamples the loaded daily returns for 252 sessions. That keeps the sample's skewness and kurtosis, which a Gaussian fan does not.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
qmsdt
```

Useful variants:

```bash
qmsdt serve --source synthetic          # never touches the network
qmsdt serve --symbol QQQ --port 8050
qmsdt report --symbol SPY --source yahoo
qmsdt report --symbol DEMO --source synthetic --notional 1000000
pytest
```

`auto` tries Yahoo Finance and falls back to the synthetic tape. The page says which one loaded. A direct link can select the screen, for example `http://127.0.0.1:8050/?view=risk&symbol=SPY&source=yahoo`.

Python 3.11 or newer. The core dependencies are NumPy, SciPy, pandas, Plotly and Dash. Yahoo Finance is optional at runtime; the synthetic path does not import it.

Tests run on GitHub Actions for every push and pull request (`.github/workflows/ci.yml`).

## Layout

```
qmsdt/
  microstructure/    spreads, Kyle, Amihud, OFI, VPIN, realized variance, seasonality, simulated book
  stochastic/        GBM, OU, Heston, Merton, GARCH, Gaussian HMM
  risk/              VaR, CVaR, liquidity adjustment, drawdowns, Almgren-Chriss
  data/              Yahoo Finance and the seeded synthetic tape
  dashboard/         Dash terminal
tests/               numerical checks, no network
```

## License

MIT. Copyright 2026 Xavier Cabré. See [LICENSE](LICENSE).

The terminal is a research tool. It is not investment advice, and the simulated book is not a live impact forecast.
