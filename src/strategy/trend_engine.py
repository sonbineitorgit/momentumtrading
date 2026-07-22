"""
Motor de tendencia (TSMOM) — el core del sistema.

Time-Series Momentum multi-mercado con ensemble de lookbacks y vol-targeting.
Validado en 30 años (Sharpe ~0.72-0.87, positivo en todos los sub-periodos) y en
cripto (BTC Sharpe 1.38). Ver auditoría 2026-07-13.

Diseño:
 - Señal por activo = media de signo(retorno_k) para k en `lookbacks` (ensemble).
 - Tamaño por activo = vol_target / vol_realizada (cap `lev_cap`).  [equal-risk]
 - Cartera = media de los streams disponibles cada día.
 - Todo shift(1): la posición de hoy usa datos hasta el cierre de ayer (sin lookahead).
"""
import numpy as np
import pandas as pd


class TrendEngine:
    def __init__(self, lookbacks=(60, 120, 252), vol_target=0.15, lev_cap=2.0,
                 vol_window=60, long_only=False, ann=252):
        self.lookbacks = tuple(lookbacks)
        self.vol_target = vol_target
        self.lev_cap = lev_cap
        self.vol_window = vol_window
        self.long_only = long_only
        self.ann = ann  # barras/año para anualizar vol (252 diario)

    def _asset_signal(self, close: pd.Series) -> pd.Series:
        """Ensemble de signos de momentum en [-1, 1]."""
        sig = self._asset_signal_raw(close)
        if self.long_only:
            sig = sig.clip(lower=0)
        return sig

    def _asset_signal_raw(self, close: pd.Series) -> pd.Series:
        return pd.concat([np.sign(close.pct_change(k, fill_method=None)) for k in self.lookbacks], axis=1).mean(axis=1)

    def _asset_size(self, close: pd.Series) -> pd.Series:
        """Escalado inverso a la volatilidad realizada."""
        vol = close.pct_change(fill_method=None).rolling(self.vol_window).std() * np.sqrt(self.ann)
        return (self.vol_target / vol.replace(0, np.nan)).clip(upper=self.lev_cap)

    def positions(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Posición objetivo por activo (peso de nocional), lista para operar hoy.
        prices: DataFrame de cierres diarios, columnas = activos."""
        cols = {}
        for name, close in prices.items():
            close = close.dropna()
            pos = (self._asset_signal(close) * self._asset_size(close)).shift(1)
            cols[name] = pos
        return pd.DataFrame(cols).reindex(prices.index)

    def backtest(self, prices: pd.DataFrame, commissions: dict, slippage=0.0005) -> pd.Series:
        """Retorno diario neto de la cartera (equal-risk entre streams disponibles)."""
        pos = self.positions(prices)
        rets = prices.pct_change(fill_method=None)
        cost = pd.Series({c: commissions.get(c, 0.0005) + slippage for c in prices.columns})
        gross = pos * rets
        turnover_cost = pos.diff().abs() * cost
        stream_net = gross - turnover_cost
        # media de los streams que tienen posición definida ese día
        return stream_net.mean(axis=1, skipna=True)

    def latest_targets(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Tabla accionable: posición a ESTABLECER ahora, según el último cierre.
        Usa la señal SIN desfase (el shift(1) del backtest evita lookahead en la
        evaluación; para operar hoy se usa la señal del cierre más reciente)."""
        rows = []
        for name in prices.columns:
            close = prices[name].dropna()
            if len(close) < max(self.lookbacks) + self.vol_window:
                continue
            sig = float(self._asset_signal(close).iloc[-1])
            size = float(self._asset_size(close).iloc[-1])
            if not np.isfinite(sig) or not np.isfinite(size):
                continue
            w = sig * size
            rows.append({
                'asset': name,
                'direction': 'LONG' if w > 0.01 else ('SHORT' if w < -0.01 else 'FLAT'),
                'signal': round(sig, 2),
                'target_weight': round(w, 3),
                'price': round(float(close.iloc[-1]), 4),
            })
        return pd.DataFrame(rows).sort_values('target_weight', key=abs, ascending=False)


def portfolio_metrics(daily_ret: pd.Series, ann=252) -> dict:
    r = daily_ret.dropna()
    if len(r) < 60 or r.std() == 0:
        return {}
    years = (r.index[-1] - r.index[0]).total_seconds() / (365.25 * 86400)
    eq = (1 + r).cumprod()
    downside = r[r < 0].std()
    return {
        'sharpe': r.mean() / r.std() * np.sqrt(ann),
        'sortino': r.mean() / downside * np.sqrt(ann) if downside and downside > 0 else np.nan,
        'cagr': eq.iloc[-1] ** (1 / years) - 1,
        'vol': r.std() * np.sqrt(ann),
        'maxdd': (eq / eq.cummax() - 1).min(),
        'years': years,
        'pos_years': int((r.groupby(r.index.year).apply(lambda x: (1 + x).prod() - 1) > 0).sum()),
        'n_years': r.index.year.nunique(),
    }
