import pandas as pd
from ta.momentum import RSIIndicator
from ta.volume import MFIIndicator, OnBalanceVolumeIndicator
from ta.trend import EMAIndicator, MACD
from ta.volatility import BollingerBands, AverageTrueRange

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds technical indicators to the DataFrame.

    Parameters:
    df (pd.DataFrame): DataFrame containing 'open', 'high', 'low', 'close', and 'volume' columns.

    Returns:
    pd.DataFrame: DataFrame with added technical indicators.
    """
    df = df.copy()  # Create a copy of the DataFrame to avoid modifying the original

    close = df['Close']
    high = df['High']
    low = df['Low']
    volume = df['Volume']

    # momentum indicators
    df['rsi_14'] = RSIIndicator(close=close, window=14).rsi()
    df['mfi_14'] = MFIIndicator(high=high, low=low, close=close, volume=volume, window=14).money_flow_index()

    # trend indicators
    df['ema_9'] = EMAIndicator(close=close, window=9).ema_indicator()
    df['ema_21'] = EMAIndicator(close=close, window=21).ema_indicator()
    df['ema_200'] = EMAIndicator(close=close, window=200).ema_indicator()

    macd = MACD(close=close, window_slow=26, window_fast=12, window_sign=9)
    df['macd'] = macd.macd()
    df['macd_signal'] = macd.macd_signal()
    df['macd_hist'] = macd.macd_diff()

    # volatility indicators
    bb = BollingerBands(close=close, window=20, window_dev=2)
    df['bb_upper'] = bb.bollinger_hband()
    df['bb_middle'] = bb.bollinger_mavg()
    df['bb_lower'] = bb.bollinger_lband()

    df['atr_14'] = AverageTrueRange(high=high, low=low, close=close, window=14).average_true_range()

    # volume indicators
    df['obv'] = OnBalanceVolumeIndicator(close=close, volume=volume).on_balance_volume()
    
    return df