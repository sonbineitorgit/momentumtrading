"""
Descarga historia diaria completa (period=max) del universo momentum vía yfinance.
El límite de 730 días de yfinance aplica solo a intradía; en diario hay décadas.
Guarda en data/raw/daily/{name}_1D.parquet con índice de fechas normalizado.

Caveat conocido: los futuros continuos de yfinance NO están ajustados por roll;
en mercados con contango fuerte (CL, NG) el retorno del holding está sesgado.
Sirve para validar la señal de momentum; para producción, usar serie ajustada.
"""
import warnings
warnings.filterwarnings('ignore')
import logging
from pathlib import Path
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

OUT_DIR = Path(__file__).parent.parent / 'data' / 'raw' / 'daily'

# name -> (ticker yfinance, clase)
UNIVERSE = {
    'GC': ('GC=F', 'metal'), 'SI': ('SI=F', 'metal'), 'HG': ('HG=F', 'metal'), 'PL': ('PL=F', 'metal'),
    'CL': ('CL=F', 'energia'), 'NG': ('NG=F', 'energia'),
    'NQ': ('NQ=F', 'indice'), 'ES': ('ES=F', 'indice'), 'YM': ('YM=F', 'indice'),
    'ZB': ('ZB=F', 'bono'),
    'EURUSD': ('EURUSD=X', 'fx'), 'GBPUSD': ('GBPUSD=X', 'fx'),
    'USDJPY': ('USDJPY=X', 'fx'), 'AUDUSD': ('AUDUSD=X', 'fx'),
    'BTC-USD': ('BTC-USD', 'crypto'), 'ETH-USD': ('ETH-USD', 'crypto'),
}


def fetch_all():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, (ticker, klass) in UNIVERSE.items():
        try:
            df = yf.Ticker(ticker).history(period='max', interval='1d')
            if df.empty:
                logger.warning(f"{name}: sin datos")
                continue
            df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
            # Fecha normalizada, sin tz, resolución ns (alineación de panel limpia)
            df.index = pd.to_datetime(df.index.date).as_unit('ns')
            df = df[~df.index.duplicated(keep='last')]

            # Limpieza de ticks erróneos en FX (spikes conocidos de yfinance)
            if klass == 'fx':
                rets = df['Close'].pct_change().abs()
                bad = rets > 0.10  # un 10% diario en un major es error de datos
                if bad.any():
                    logger.info(f"{name}: eliminando {bad.sum()} ticks erróneos")
                    df = df[~bad]

            df.to_parquet(OUT_DIR / f'{name}_1D.parquet')
            logger.info(f"{name:8s}: {len(df):6d} filas ({df.index[0].date()} -> {df.index[-1].date()})")
        except Exception as e:
            logger.error(f"{name}: {e}")


if __name__ == "__main__":
    fetch_all()
