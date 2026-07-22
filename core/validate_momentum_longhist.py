"""
Validación de momentum con historia larga (2000-2026, 16 streams diarios).

 A) TSMOM cartera: posición = signo del retorno K-días por stream, vol-target 15%
    (cap 2x), riesgo equitativo entre streams disponibles. Variantes K=20/60/90,
    L/S y Long-only. Canónico de la literatura: K=60..252 L/S; usamos K=60.
 B) XS-momentum: rank retorno 126d, rebalanceo 21d, long cuartil superior /
    short cuartil inferior del universo disponible.
 C) 50/50 TSMOM canónico + XS.

Sin ninguna selección de parámetros sobre estos datos: variantes canónicas
fijas. Todo el periodo es evidencia. Costes por clase + 5 pb slippage por lado.

Caveat: futuros continuos de yfinance sin ajuste por roll (sesgo en CL/NG).
"""
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from pathlib import Path

# Comisión por lado, por clase de activo (taker cripto ~0.1%, futuros ~0.01%).
_CRYPTO = {'BTC-USD', 'ETH-USD', 'SOL-USD'}
def commission_for(name):
    return 0.001 if name in _CRYPTO else 0.0001

DATA = Path(__file__).parent.parent / 'data' / 'raw' / 'daily'
SLIP = 0.0005
TARGET_VOL = 0.15
LEV_CAP = 2.0


def metrics(rets):
    rets = rets.dropna()
    if len(rets) < 60 or rets.std() == 0:
        return None
    years = (rets.index[-1] - rets.index[0]).total_seconds() / (365.25 * 86400)
    ppy = len(rets) / years
    eq = (1 + rets).cumprod()
    return {'sharpe': rets.mean() / rets.std() * np.sqrt(ppy),
            'cagr': eq.iloc[-1] ** (1 / years) - 1,
            'maxdd': (eq / eq.cummax() - 1).min(), 'years': years}


def tsmom_stream(close, k, long_only, cost_side):
    rets = close.pct_change()
    vol = rets.rolling(60).std() * np.sqrt(252)
    size = (TARGET_VOL / vol).clip(upper=LEV_CAP)
    pos = np.sign(close.pct_change(k))
    if long_only:
        pos = pos.clip(lower=0)
    pos = (pos * size).shift(1)
    return pos * rets - pos.diff().abs().fillna(0) * cost_side


def yearly_table(rets, label):
    print(f"\n  Retornos anuales — {label}:")
    by_year = rets.groupby(rets.index.year).apply(lambda r: (1 + r).prod() - 1)
    pos_years = (by_year > 0).sum()
    line = ""
    for y, r in by_year.items():
        mark = " " if r >= 0 else "*"
        line += f"  {y}:{r:+6.1%}{mark}"
        if len(line) > 90:
            print("  " + line); line = ""
    if line:
        print("  " + line)
    print(f"  Años positivos: {pos_years}/{len(by_year)}  (* = año negativo)")


def main():
    closes = {}
    for fp in sorted(DATA.glob('*_1D.parquet')):
        name = fp.name.replace('_1D.parquet', '')
        closes[name] = pd.read_parquet(fp)['Close']
    panel = pd.DataFrame(closes)
    print(f"Universo: {len(panel.columns)} streams | {panel.index[0].date()} -> {panel.index[-1].date()}")

    # ============ A) TSMOM cartera ============
    print("\n" + "=" * 90)
    print(" A) TSMOM CARTERA (vol-target 15%, riesgo equitativo)")
    print("=" * 90)
    print(f"  {'Variante':16s} | {'Sharpe':>6s} | {'CAGR':>7s} | {'MaxDD':>7s} | {'Años':>5s}")
    canonical = None
    for k in (20, 60, 90):
        for lo, tag in ((False, 'L/S'), (True, 'Long')):
            streams = {a: tsmom_stream(c.dropna(), k, lo, commission_for(a) + SLIP)
                       for a, c in panel.items()}
            port = pd.DataFrame(streams).mean(axis=1, skipna=True).dropna()
            m = metrics(port)
            if m:
                mark = '  <— canónico' if (k == 60 and not lo) else ''
                print(f"  TSMOM K={k:2d} {tag:4s} | {m['sharpe']:6.2f} | {m['cagr']:6.1%} | "
                      f"{m['maxdd']:6.1%} | {m['years']:5.1f}{mark}")
                if k == 60 and not lo:
                    canonical = port

    if canonical is not None:
        yearly_table(canonical, "TSMOM K=60 L/S")
        print("\n  Sharpe por sub-periodo (K=60 L/S):")
        for a, b in [('2000', '2008'), ('2008', '2015'), ('2015', '2020'), ('2020', '2027')]:
            sub = canonical[(canonical.index >= a) & (canonical.index < b)]
            m = metrics(sub)
            if m:
                print(f"    {a}-{b}: Sharpe {m['sharpe']:+.2f}, CAGR {m['cagr']:+.1%}, DD {m['maxdd']:.1%}")

    # ============ B) XS-momentum ============
    print("\n" + "=" * 90)
    print(" B) XS-MOMENTUM (rank 126d, rebalanceo 21d, long/short cuartiles)")
    print("=" * 90)
    rets_p = panel.pct_change()
    mom = panel.pct_change(126)
    w = pd.DataFrame(0.0, index=panel.index, columns=panel.columns)
    for i in range(126, len(panel), 21):
        row = mom.iloc[i].dropna()
        if len(row) < 8:
            continue
        q = max(2, len(row) // 4)
        rk = row.sort_values()
        end = min(i + 21, len(panel))
        w.loc[w.index[i:end], rk.index[-q:]] = 0.5 / q
        w.loc[w.index[i:end], rk.index[:q]] = -0.5 / q
    w = w.shift(1)
    cost_map = pd.Series({a: commission_for(a) + SLIP for a in panel.columns})
    xs = ((w * rets_p).sum(axis=1) - (w.diff().abs() * cost_map).sum(axis=1))
    xs = xs[w.abs().sum(axis=1) > 0].dropna()
    m = metrics(xs)
    if m:
        print(f"  Sharpe {m['sharpe']:.2f} | CAGR {m['cagr']:.1%} | MaxDD {m['maxdd']:.1%} | {m['years']:.1f} años")
        yearly_table(xs, "XS-momentum")

    # ============ C) Combinación 50/50 ============
    if canonical is not None and m:
        print("\n" + "=" * 90)
        print(" C) COMBINACIÓN 50% TSMOM + 50% XS-MOM")
        print("=" * 90)
        both = pd.concat([canonical, xs], axis=1).dropna()
        combo = both.mean(axis=1)
        mc = metrics(combo)
        corr = both.corr().iloc[0, 1]
        print(f"  Sharpe {mc['sharpe']:.2f} | CAGR {mc['cagr']:.1%} | MaxDD {mc['maxdd']:.1%} | "
              f"{mc['years']:.1f} años | correlación entre motores: {corr:+.2f}")
        yearly_table(combo, "Combo 50/50")


if __name__ == "__main__":
    main()
