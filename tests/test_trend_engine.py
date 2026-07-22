"""Tests de correctitud del motor de tendencia. Lo crítico: ausencia de lookahead."""
import unittest
import numpy as np
import pandas as pd
from src.strategy.trend_engine import TrendEngine


class TestTrendEngine(unittest.TestCase):
    def setUp(self):
        idx = pd.date_range('2015-01-01', periods=800, freq='D')
        # tendencia alcista clara -> momentum debe ir largo
        up = pd.Series(np.linspace(100, 300, 800) + np.random.RandomState(0).randn(800), index=idx)
        self.prices = pd.DataFrame({'UP': up})
        self.eng = TrendEngine(lookbacks=(252,), vol_target=0.15)

    def test_no_lookahead(self):
        """La posición en t no puede depender de datos posteriores a t.
        Verificamos que cambiar un precio FUTURO no altera posiciones pasadas."""
        pos_a = self.eng.positions(self.prices)
        modified = self.prices.copy()
        modified.iloc[-1, 0] *= 1.5  # alteramos solo el último precio
        pos_b = self.eng.positions(modified)
        # todas las posiciones excepto la última deben ser idénticas
        pd.testing.assert_series_equal(pos_a['UP'].iloc[:-1], pos_b['UP'].iloc[:-1])

    def test_uptrend_goes_long(self):
        """En una tendencia alcista sostenida, la señal final debe ser larga."""
        sig = self.eng._asset_signal(self.prices['UP']).iloc[-1]
        self.assertGreater(sig, 0)

    def test_position_shifted(self):
        """La posición debe estar desfasada 1 barra respecto a señal*tamaño."""
        raw = (self.eng._asset_signal(self.prices['UP']) *
               self.eng._asset_size(self.prices['UP']))
        pos = self.eng.positions(self.prices)['UP']
        # pos(t) == raw(t-1)
        self.assertAlmostEqual(pos.iloc[-1], raw.iloc[-2], places=9)

    def test_backtest_runs(self):
        r = self.eng.backtest(self.prices, {'UP': 0.0002})
        self.assertEqual(len(r), len(self.prices))
        self.assertTrue(np.isfinite(r.dropna()).all())


if __name__ == '__main__':
    unittest.main()
