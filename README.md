# Quantitative Trading Strategy Research

**A rigorous, out-of-sample search for a real market edge — testing 18 strategy families across 16 markets and up to 30 years of data.**

This is a research project about **validation discipline**, not about a trading bot. The central question was simple and honest:

> *Is there a statistically robust, tradeable edge in liquid markets — and which strategy families actually survive honest validation once you account for overfitting, look-ahead bias, and real transaction costs?*

The answer turned out to be a lesson in intellectual honesty: **of 18 strategy families tested, only one survived.** Most of the work was disproving ideas — including several that looked spectacular until they were validated properly.

![Time-Series Momentum — 30-year out-of-sample equity curve](docs/equity_curve.png)

*The one surviving edge: a diversified, volatility-targeted momentum portfolio across 16 markets, net of costs, tested out-of-sample over ~30 years.*

---

## TL;DR — Key findings

| Finding | Detail |
|---|---|
| **Momentum is the only robust edge** | Time-Series Momentum (12-month lookback) is positive in **every 5-year sub-period from 2000–2026** (Sharpe +0.79 / +0.34 / +0.79 / +1.33), works in both crypto and traditional markets, and holds net of costs. |
| **Machine learning added nothing** | A LightGBM classifier on 23 technical indicators scored **AUC ≈ 0.50** out-of-sample — indistinguishable from a coin flip. |
| **Every intraday strategy died to costs** | 6+ intraday families (opening-range breakout, VWAP reversion, "magic hour", session breakouts) were tested down to 5-minute data. All were negative once realistic execution/slippage was modeled. |
| **A "Sharpe 4" strategy was a mirage** | An intraday breakout initially showed Sharpe > 4 — traced to an unrealistic fill assumption. With realistic execution it went to **zero**. A cautionary tale about backtest artifacts. |
| **The validated portfolio** | Combined momentum system: **Sharpe ≈ 0.80, ~8% CAGR, −25% max drawdown, positive in 24 of 30 years**, net of costs. Modest but real. |

The most valuable output is not the surviving strategy — it's the **methodology that separated the one real edge from seventeen plausible illusions.**

---

## Why this project is relevant to data analysis

The domain is finance, but the skills are general data-science fundamentals:

- **Hypothesis-driven experimentation** — 20+ structured experiments, each with a clear question and a pre-defined success criterion.
- **Guarding against the classic failure modes** — look-ahead bias, overfitting, data snooping / multiple-comparisons, and cost-blindness. Each has a concrete safeguard in the code.
- **Out-of-sample validation** — a strict *selection → confirmation* split (walk-forward). Parameters are chosen on early data and judged only on data never used for selection.
- **Honest negative results** — the project's core value is reporting what *didn't* work and why, not cherry-picking a winner.
- **Statistical thinking** — Monte Carlo simulation (ruin probability, path-dependent prop-firm rules), volatility drag, base-rate reasoning.
- **End-to-end data work** — data ingestion (multi-source APIs), cleaning, feature engineering, modeling, backtesting, and reporting.

---

## Methodology

Every strategy was put through the same honest gauntlet:

1. **Walk-forward validation.** Signals and any fitted models are trained only on data *prior* to each test window. Parameters/rules are selected on the first folds and confirmed on later folds that never influenced the choice.
2. **Realistic cost modeling.** Commission by asset class (crypto taker vs. futures) plus slippage. For intraday work, fills were modeled at the *available* price, not the ideal one — which is what killed most intraday edges.
3. **No look-ahead — verified by test.** The momentum engine has a unit test that perturbs the most recent price and asserts that **no past position changes** (`tests/test_trend_engine.py`).
4. **Long history.** Traditional markets validated over ~30 years (2000–2026); crypto over its full history. Short samples were treated as noise, not evidence.
5. **Monte Carlo for risk.** Bootstrap simulations for outcome distributions, drawdown, and probability of ruin under real position sizing.

---

## The research journey: 18 families, 1 survivor

| Family | Verdict | Why |
|---|---|---|
| **TSMOM (momentum, 12-month)** | ✅ **Survived** | Robust across 30 years & all sub-periods; works in crypto + TradFi |
| Cross-sectional momentum | ⚠️ Mixed | Strong recently, but weak over full 25-year history |
| Mean-reversion (RSI-2, daily) | ⚠️ Marginal | Flickers in indices; short reliable history |
| ML filter (LightGBM on indicators) | ❌ Killed | AUC ≈ 0.50 out-of-sample |
| Intraday breakout / Opening-Range | ❌ Killed | Sharpe 4 → 0 under realistic fills |
| Session-range breakout (Asia/London → NY) | ❌ Killed | Edge < cost; entry level is "stale" by open |
| VWAP reversion (5-min) | ❌ Killed | Turnover × taker cost is catastrophic |
| "Magic hour" time-of-day | ❌ Killed | Best hour is net-negative even in-sample |
| Intraday momentum (Gao et al.) | ❌ Killed | ~0 gross edge (effect decayed post-publication) |
| Overnight risk premium | ❌ Killed | Reversed/decayed in modern data |
| Statistical pairs (cointegration) | ❌ Killed | Negative out-of-sample |
| Funding-rate carry (crypto) | ❌ Killed | Price loss exceeds funding collected |
| Calendar / turn-of-month | ❌ Killed | Doesn't beat buy-and-hold |
| Short-term reversal (weekly) | ❌ Killed | Turnover destroys it |
| Volatility squeeze breakout | ❌ Killed | Weak, inconsistent |
| Copper/Gold macro filter | 🛡️ Useful | Not a return engine, but halves equity-index drawdowns |

> A recurring theme: **anything that trades intraday dies to transaction costs**, and **short backtest windows lie**. The edges that survive are slow, diversified, and boring — which is exactly why they persist.

---

## Headline result — momentum, 30 years, out-of-sample

Time-Series Momentum on a diversified basket (metals, energy, equity indices, bonds, FX, crypto), volatility-targeted, net of costs:

| Sub-period | Sharpe | Note |
|---|---|---|
| 2000–2008 | +0.79 | Dot-com bust, commodity boom |
| 2008–2015 | +0.34 | The hard years — still positive |
| 2015–2020 | +0.79 | |
| 2020–2026 | +1.33 | |
| **Full 30y** | **~0.66** | 24 / 30 years positive |

Bitcoin momentum (2014–2026) alone: **Sharpe 1.38**. The effect is real and it generalizes.

---

## Tech stack

`Python` · `pandas` · `NumPy` · `scikit-learn` · `Monte Carlo simulation` · `walk-forward cross-validation` · data via public market APIs.

---

## Repository structure

```
README.md                          # overview, methodology, headline results
docs/RESEARCH_FINDINGS.md          # detailed write-up of every phase and finding
src/strategy/trend_engine.py       # the validated momentum engine (vol-targeted TSMOM)
core/validate_momentum_longhist.py # reproduces the 30-year out-of-sample validation
core/fetch_daily_history.py        # multi-market data pipeline (public APIs)
tests/test_trend_engine.py         # correctness tests, incl. the no-look-ahead guarantee
config/assets.yaml                 # the market universe studied
```

## Reproducing the core result

```bash
pip install -r requirements.txt
export PYTHONPATH=.
python core/fetch_daily_history.py        # download ~30y of daily data (public APIs)
python core/validate_momentum_longhist.py # reproduce the 30-year momentum validation
python -m unittest tests.test_trend_engine # verify the no-look-ahead property
```

## Honest limitations

- Continuous futures series (via public APIs) are **not roll-adjusted**, which biases some commodity returns; noted where relevant.
- Momentum has **long flat stretches** (2008–2015 was Sharpe +0.34) — real, not a bug.
- The edge is **modest** (~0.7 Sharpe). This is a research finding, not an investment recommendation.

---

*This repository documents a personal research project. Nothing here is financial advice. Past performance does not guarantee future results.*
