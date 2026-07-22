# Research Findings — detailed write-up

This document walks through the quantitative research in depth: the starting point, the validation protocol, what was tested, what survived, and the general data-analysis lessons behind each result.

---

## 1. Starting point: auditing an over-fit system

The project began with an inherited strategy — a multi-signal system (mechanical signals + K-Means regime detection + a LightGBM probability filter) that reported attractive backtest results. The first task was **not to build, but to audit.**

The audit found the reported edge was an artifact of broken validation:

- The walk-forward script had a **runtime bug and had never actually executed** — the "validated" results didn't exist.
- The probability threshold was tuned on the **entire dataset, including training data** (data snooping).
- The strategy list ("which markets to trade") was selected by looking at the same results it was then evaluated on (selection bias).

After fixing the validation, the honest walk-forward result was **negative** (−$2,649 over 375 trades across 3 assets). **Lesson:** a good-looking backtest is worthless until you can prove the validation itself is sound. This reframed the entire project from "optimize the system" to "find out whether any edge is real."

---

## 2. The validation protocol

Every subsequent test followed the same rules:

- **Selection / confirmation split.** Parameters and market/direction rules are chosen using only the first folds (or first 60%) of history. Performance is then measured on the confirmation folds, which never influenced any choice. This directly controls for overfitting and selection bias.
- **Triple-barrier labeling** (for the ML work) aligned exactly to the backtest's stop-loss / take-profit, so the model predicts the trade that is actually executed — not a proxy.
- **Cost model by asset class.** Crypto taker (~0.1%/side) vs. futures (~0.01%/side) plus ATR-based slippage. This single correction changed which strategies were viable.
- **No look-ahead, enforced by test.** Positions are shifted one bar; a unit test perturbs the latest price and asserts no past position changes.
- **Base-rate discipline.** For a 1:1.5 reward:risk, breakeven is a 40% win rate — every result is judged against that bar, not against 50%.

---

## 3. What was tested, and what each result taught

### Machine learning on technical indicators — killed (AUC ≈ 0.50)
A LightGBM classifier over 23 indicators (RSI, MACD, ADX, Bollinger, etc.) was trained per-market with honest triple-barrier labels. Out-of-sample **AUC ≈ 0.50** across BTC, ETH, and silver — no discriminative power. The signals that "worked" before were an artifact of inflated labels.
**Lesson:** more features and a fancier model do not create signal that isn't there. Validate the target and the labels before trusting the model.

### Medium-term momentum — survived
Time-Series Momentum (sign of the trailing 12-month return), volatility-targeted, tested over ~30 years and 16 markets. Positive in **every** 5-year sub-period and in 24 of 30 calendar years. A shorter 60-day lookback was much weaker (Sharpe 0.30 vs 0.72), confirming the effect lives at the multi-month horizon.
**Lesson:** the robust signal is the *slow, boring, diversified* one. Robustness across regimes and parameters matters more than a high point-estimate.

### Intraday breakout — a textbook backtest artifact
An Initial-Balance / session-range breakout initially showed **Sharpe > 4** and triple-digit annual returns. Skepticism (numbers that good are usually wrong) led to a forensic check:
- Entries were assumed to fill at the exact breakout level. In reality, on hourly data the price is already *past* that level 44–67% of the time when the session opens — the fill was measuring a price that could never be obtained.
- Modeling the realistic fill (or dropping to 5-minute data) collapsed the edge to **zero**.
**Lesson:** the single most dangerous assumption in a backtest is the fill price. If a result looks too good, audit execution first.

### The rest of the intraday families — all killed by cost
Opening-range breakout (5-min, Zarattini-style), VWAP reversion, "magic hour" time-of-day drift, fade strategies, session breakouts using Asia/London ranges, intraday momentum (Gao–Han–Li–Zhou), and overnight risk premium. Even with 5-minute crypto data and the fill problem removed, the **gross intraday edge (a few bps) is smaller than realistic transaction costs.** The best "magic hour" was net-negative even in-sample.
**Lesson:** cost is not a footnote. For high-turnover strategies it is the whole story. Institutions run these because their costs are ~0; retail costs make them structurally unprofitable.

### Cross-sectional momentum, mean-reversion, pairs, funding carry, seasonality, short-term reversal, squeeze breakout — killed or marginal
Each looked promising in a short window and failed the long-history / out-of-sample test, or was destroyed by turnover. Cross-sectional momentum in particular showed Sharpe +1.4 over 2 recent years but ~0.1 over 25 years — a vivid illustration of why sample length matters.

### Copper/Gold macro filter — kept as a risk tool
The copper/gold ratio (industrial demand vs. safe haven) is a risk-on/off signal. It doesn't generate return, but restricting long equity-index exposure to "risk-on" periods **roughly halves drawdowns** (e.g., −25% vs −57% on the S&P) while keeping most of the return. Robust across sub-periods.
**Lesson:** not every useful signal is a return engine — some are risk overlays. Frame the finding by what it actually does.

---

## 4. Risk analysis with Monte Carlo

Beyond point estimates, the risk profile was modeled directly:

- **Volatility drag / leverage optimum.** Bootstrapping monthly returns showed that pushing leverage *past* an optimum *lowers* median growth while raising ruin probability — a concrete demonstration of the mathematics of position sizing (60% vol → +4.0%/mo median, 8% ruin; 120% vol → +3.5%/mo median, 43% ruin).
- **Prop-firm path simulation.** A block-bootstrap Monte Carlo through realistic prop-firm rules (daily-loss and total-loss limits, profit targets) showed that **a volatile strategy passes the challenge but fails to survive** — the daily-loss limit favors smooth, diversified equity curves, not aggression. This reframed "aggressive = better" as false under path-dependent constraints.

---

## 5. General lessons for a data practitioner

1. **Validate the validation first.** Most "edges" are broken test harnesses.
2. **Short samples lie.** Repeatedly, a 1–2 year result reversed over 20+ years.
3. **The most dangerous number is the one you like.** Every spectacular result here was an artifact.
4. **Cost/friction is a first-class variable**, not a post-hoc adjustment.
5. **Negative results are the deliverable.** Ruling out 17 hypotheses cleanly is more valuable than a lucky winner.
6. **Robustness > optimization.** The signal that works across regimes and parameters beats the one with the best in-sample score.

---

*All figures are from out-of-sample / walk-forward tests net of modeled costs. This is a research project, not financial advice.*
