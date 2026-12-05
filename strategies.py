from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=window).mean()


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta.clip(upper=0.0))
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def _macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
    macd_line = _ema(close, fast) - _ema(close, slow)
    signal_line = _ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def _stochastic(high: pd.Series, low: pd.Series, close: pd.Series, k_period: int = 14, d_period: int = 3) -> Tuple[pd.Series, pd.Series]:
    lowest_low = low.rolling(window=k_period, min_periods=k_period).min()
    highest_high = high.rolling(window=k_period, min_periods=k_period).max()
    denom = (highest_high - lowest_low).replace(0.0, np.nan)
    k = ((close - lowest_low) / denom * 100.0).fillna(50.0)
    d = k.rolling(window=d_period, min_periods=1).mean().fillna(50.0)
    return k, d


def _bollinger(close: pd.Series, window: int = 20, num_std: float = 2.0) -> Tuple[pd.Series, pd.Series, pd.Series]:
    mid = _sma(close, window)
    std = close.rolling(window=window, min_periods=window).std()
    upper = mid + num_std * std
    lower = mid - num_std * std
    return upper, mid, lower


def _adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr_series = _atr(high, low, close, period=1)
    atr_val = tr_series.ewm(span=period, adjust=False).mean().replace(0.0, np.nan)

    plus_di = 100.0 * pd.Series(plus_dm, index=close.index).ewm(span=period, adjust=False).mean() / atr_val
    minus_di = 100.0 * pd.Series(minus_dm, index=close.index).ewm(span=period, adjust=False).mean() / atr_val

    dx = ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)) * 100.0
    return dx.ewm(span=period, adjust=False).mean().fillna(20.0)


def check_volatility_filter(
    df: pd.DataFrame,
    period: int = 14,
    min_atr_pct: float = 0.8,
    max_atr_pct: float = 6.0,
) -> Dict[str, Any]:
    if df is None or len(df) < period + 1:
        return {
            "passed": False,
            "atr_pct": 0.0,
            "regime": "UNBEKANNT",
            "reason": "Zu wenig Kerzendaten für ATR-Berechnung.",
        }

    atr_val = float(_atr(df["High"].astype(float), df["Low"].astype(float), df["Close"].astype(float), period=period).iloc[-1])
    close_val = float(df["Close"].astype(float).iloc[-1])

    if close_val <= 0:
        return {
            "passed": False,
            "atr_pct": 0.0,
            "regime": "FEHLER",
            "reason": "Ungültiger Schlusskurs (<= 0).",
        }

    atr_pct = round((atr_val / close_val) * 100.0, 2)

    if atr_pct < min_atr_pct:
        return {
            "passed": False,
            "atr_pct": atr_pct,
            "regime": "ZU_RUHIG",
            "reason": f"Volatilität niedrig ({atr_pct:.2f}% < {min_atr_pct:.2f}%) – ruhige / seitwärts geprägte Phase.",
        }

    if atr_pct > max_atr_pct:
        return {
            "passed": False,
            "atr_pct": atr_pct,
            "regime": "EXTREM",
            "reason": f"Volatilität hoch ({atr_pct:.2f}% > {max_atr_pct:.2f}%) – starke Ausschläge / erhöhtes Risiko.",
        }

    return {
        "passed": True,
        "atr_pct": atr_pct,
        "regime": "OPTIMAL",
        "reason": f"Volatilität im Zielbereich ({atr_pct:.2f}%).",
    }


STRATEGY_META: Dict[str, Dict[str, str]] = {
    "S01_EMA_Golden_Cross_20_50": {"name": "EMA Golden Cross (20/50)", "group": "Trendfolge"},
    "S02_EMA_Trend_200_Pullback": {"name": "EMA 200 Trend-Pullback", "group": "Trendfolge"},
    "S03_Triple_EMA_Alignment": {"name": "Triple EMA Ausrichtung (12/26/100)", "group": "Trendfolge"},
    "S04_SMA_50_200_Trend": {"name": "SMA 50/200 Langfrist-Trend", "group": "Trendfolge"},
    "S05_ADX_Strong_Trend_Break": {"name": "ADX > 25 Starktrend-Ausbruch", "group": "Trendfolge"},
    "S06_Donchian_20_Breakout": {"name": "Donchian 20-Tage Hoch-Ausbruch", "group": "Trendfolge"},
    "S07_Donchian_55_Turtle": {"name": "Donchian 55-Tage Turtle-Breakout", "group": "Trendfolge"},
    "S08_Linear_Slope_Uptrend": {"name": "Steigungs-Trendkanal (30d)", "group": "Trendfolge"},
    "S09_RSI_14_Oversold_Rebound": {"name": "RSI (14) Überverkauft-Rebound", "group": "Momentum"},
    "S10_RSI_7_Fast_Bounce": {"name": "RSI (7) Schneller Rückprall", "group": "Momentum"},
    "S11_RSI_Bullish_Momentum_55": {"name": "RSI Momentum-Zone (> 55)", "group": "Momentum"},
    "S12_MACD_Signal_Cross": {"name": "MACD Signal-Kreuzung Bullisch", "group": "Momentum"},
    "S13_MACD_Zero_Line_Surge": {"name": "MACD Nulllinien-Durchbruch", "group": "Momentum"},
    "S14_MACD_Histogram_Turn": {"name": "MACD Histogramm-Wende", "group": "Momentum"},
    "S15_Stochastic_Oversold_Cross": {"name": "Stochastik Überverkauft-Kreuzung", "group": "Momentum"},
    "S16_ROC_10_Momentum_Push": {"name": "ROC (10) Momentum-Schub", "group": "Momentum"},
    "S17_CCI_Oversold_Recovery": {"name": "CCI (20) Erholung aus Extremzone", "group": "Momentum"},
    "S18_Bollinger_Lower_Bounce": {"name": "Bollinger Unteres Band Rebound", "group": "Mean-Reversion"},
    "S19_Bollinger_Mid_Reclaim": {"name": "Bollinger Mitte Rückeroberung", "group": "Mean-Reversion"},
    "S20_ZScore_20_Mean_Reversion": {"name": "Z-Score (20) Mittelwert-Rückkehr", "group": "Mean-Reversion"},
    "S21_VWAP_Proxy_Reclaim": {"name": "Rollierender VWAP-Proxy Reclaim", "group": "Mean-Reversion"},
    "S22_Range_Low_Bounce_30d": {"name": "30-Tage Tiefpunkt-Rebound", "group": "Mean-Reversion"},
    "S23_Gap_Down_Fade_Reversal": {"name": "Gap-Down Reversal-Konter", "group": "Mean-Reversion"},
    "S24_RSI_Bollinger_Double_Oversold": {"name": "RSI + Bollinger Doppel-Tief", "group": "Mean-Reversion"},
    "S25_Bollinger_Squeeze_Breakout": {"name": "Bollinger Squeeze Ausbruch", "group": "Volatilität"},
    "S26_ATR_Expansion_Breakout": {"name": "ATR Volatilitäts-Expansion", "group": "Volatilität"},
    "S27_Keltner_Channel_Breakout": {"name": "Keltner-Kanal Ausbruch", "group": "Volatilität"},
    "S28_Low_Vol_Coiling_Launch": {"name": "Niedrig-Volatilität Startschuss", "group": "Volatilität"},
    "S29_Range_Expansion_Day": {"name": "Große Range-Kerze (Volatilitäts-Schub)", "group": "Volatilität"},
    "S30_Volume_Spike_Breakout": {"name": "Volumen-Spike Ausbruch (> 1.8x)", "group": "Volumen"},
    "S31_OBV_Trend_Confirmation": {"name": "OBV Volumen-Trend Bestätigung", "group": "Volumen"},
    "S32_Volume_Pullback_Accumulation": {"name": "Volumen-Akkumulation im Rücksetzer", "group": "Volumen"},
    "S33_High_Volume_Reversal_Candle": {"name": "Umkehrkerze mit hohem Volumen", "group": "Volumen"},
    "S34_Bullish_Engulfing": {"name": "Bullish Engulfing Kerzenmuster", "group": "Breakouts & Muster"},
    "S35_Hammer_Reversal": {"name": "Hammer Umkehrkerze im Trend", "group": "Breakouts & Muster"},
    "S36_Inside_Bar_Breakout": {"name": "Inside-Bar Ausbruch nach oben", "group": "Breakouts & Muster"},
    "S37_Three_White_Soldiers_Lite": {"name": "3 Aufwärtskerzen in Folge", "group": "Breakouts & Muster"},
    "S38_52W_High_Momentum_Break": {"name": "250-Tage Hoch Ausbruch", "group": "Breakouts & Muster"},
    "S39_Bullish_FVG": {"name": "Bullish Fair Value Gap (FVG)", "group": "Struktur & FVG"},
    "S40_Bearish_FVG_Reclaim": {"name": "Bearish FVG Bruch nach oben", "group": "Struktur & FVG"},
}


class StrategyEngine:
    def __init__(
        self,
        min_rr: float = 2.0,
        holding_horizon_days: int = 10,
        min_atr_pct: float = 0.8,
        max_atr_pct: float = 6.0,
    ):
        self.min_rr = max(2.0, float(min_rr))
        self.holding_horizon_days = int(holding_horizon_days)
        self.min_atr_pct = float(min_atr_pct)
        self.max_atr_pct = float(max_atr_pct)

    def _compute_all_signal_series(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        open_p = df["Open"].astype(float)
        high_p = df["High"].astype(float)
        low_p = df["Low"].astype(float)
        close_p = df["Close"].astype(float)
        vol_p = df["Volume"].astype(float)

        ema12 = _ema(close_p, 12)
        ema20 = _ema(close_p, 20)
        ema26 = _ema(close_p, 26)
        ema50 = _ema(close_p, 50)
        ema100 = _ema(close_p, 100)
        ema200 = _ema(close_p, 200)

        sma20 = _sma(close_p, 20)
        sma50 = _sma(close_p, 50)
        sma200 = _sma(close_p, 200)

        rsi14 = _rsi(close_p, 14)
        rsi7 = _rsi(close_p, 7)
        macd_line, sig_line, macd_hist = _macd(close_p, 12, 26, 9)
        stoch_k, stoch_d = _stochastic(high_p, low_p, close_p, 14, 3)
        bb_upper, bb_mid, bb_lower = _bollinger(close_p, 20, 2.0)
        atr14 = _atr(high_p, low_p, close_p, 14)
        adx14 = _adx(high_p, low_p, close_p, 14)

        vol_ma20 = vol_p.rolling(window=20, min_periods=1).mean().replace(0.0, np.nan)
        vol_ratio = (vol_p / vol_ma20).fillna(1.0)
        has_volume = (vol_ma20.fillna(0.0) > 0)

        typical_price = (high_p + low_p + close_p) / 3.0
        tp_vol = (typical_price * vol_p.replace(0.0, 1.0)).rolling(20, min_periods=1).sum()
        vol_sum20 = vol_p.replace(0.0, 1.0).rolling(20, min_periods=1).sum().replace(0.0, np.nan)
        vwap20 = (tp_vol / vol_sum20).fillna(close_p)

        std20 = close_p.rolling(20, min_periods=20).std().replace(0.0, np.nan)
        zscore20 = ((close_p - sma20) / std20).fillna(0.0)

        tp_sma20 = typical_price.rolling(20, min_periods=20).mean()
        tp_mad20 = typical_price.rolling(20, min_periods=20).apply(
            lambda x: np.mean(np.abs(x - np.mean(x))), raw=True
        ).replace(0.0, np.nan)
        cci20 = ((typical_price - tp_sma20) / (0.015 * tp_mad20)).fillna(0.0)

        prev_high_20 = high_p.shift(1).rolling(20, min_periods=20).max()
        prev_high_55 = high_p.shift(1).rolling(55, min_periods=55).max()
        prev_low_30 = low_p.shift(1).rolling(30, min_periods=30).min()
        prev_high_250 = high_p.shift(1).rolling(250, min_periods=60).max()

        prev_open = open_p.shift(1)
        prev_close = close_p.shift(1)
        prev_high = high_p.shift(1)
        prev_low = low_p.shift(1)

        body = (close_p - open_p).abs()
        candle_range = (high_p - low_p).replace(0.0, np.nan)
        lower_wick = np.minimum(open_p, close_p) - low_p
        upper_wick = high_p - np.maximum(open_p, close_p)

        ret_1d = close_p.pct_change().fillna(0.0)
        roc_10 = close_p.pct_change(10).fillna(0.0) * 100.0
        bb_width = ((bb_upper - bb_lower) / bb_mid.replace(0.0, np.nan)).fillna(0.0)
        bb_width_ma50 = bb_width.rolling(50, min_periods=20).mean().fillna(bb_width)

        bullish_fvg = (low_p > high_p.shift(2)) & (close_p.shift(1) > open_p.shift(1))
        bearish_fvg_gap = high_p < low_p.shift(2)
        bearish_fvg_reclaim = bearish_fvg_gap.shift(1).fillna(False) & (close_p > low_p.shift(3))

        signals: Dict[str, pd.Series] = {
            "S01_EMA_Golden_Cross_20_50": (ema20 > ema50) & (ema20.shift(1) <= ema50.shift(1)),
            "S02_EMA_Trend_200_Pullback": (close_p > ema200) & (low_p <= ema20 * 1.01) & (close_p > open_p),
            "S03_Triple_EMA_Alignment": (ema12 > ema26) & (ema26 > ema100) & (close_p > ema12),
            "S04_SMA_50_200_Trend": (sma50 > sma200) & (close_p > sma50),
            "S05_ADX_Strong_Trend_Break": (adx14 > 25.0) & (close_p > prev_high_20),
            "S06_Donchian_20_Breakout": close_p > prev_high_20,
            "S07_Donchian_55_Turtle": close_p > prev_high_55,
            "S08_Linear_Slope_Uptrend": ((close_p - close_p.shift(30)) / close_p.shift(30).replace(0.0, np.nan)).fillna(0.0) > 0.08,
            "S09_RSI_14_Oversold_Rebound": (rsi14.shift(1) < 32.0) & (rsi14 >= 32.0),
            "S10_RSI_7_Fast_Bounce": (rsi7.shift(1) < 25.0) & (rsi7 > rsi7.shift(1)),
            "S11_RSI_Bullish_Momentum_55": (rsi14 > 55.0) & (rsi14 < 75.0) & (close_p > ema20),
            "S12_MACD_Signal_Cross": (macd_line > sig_line) & (macd_line.shift(1) <= sig_line.shift(1)),
            "S13_MACD_Zero_Line_Surge": (macd_line > 0.0) & (macd_line.shift(1) <= 0.0),
            "S14_MACD_Histogram_Turn": (macd_hist > macd_hist.shift(1)) & (macd_hist.shift(1) < 0.0),
            "S15_Stochastic_Oversold_Cross": (stoch_k < 25.0) & (stoch_k > stoch_d) & (stoch_k.shift(1) <= stoch_d.shift(1)),
            "S16_ROC_10_Momentum_Push": (roc_10 > 4.0) & (roc_10.shift(1) <= 4.0),
            "S17_CCI_Oversold_Recovery": (cci20.shift(1) < -100.0) & (cci20 >= -100.0),
            "S18_Bollinger_Lower_Bounce": (low_p <= bb_lower * 1.005) & (close_p > bb_lower) & (close_p > open_p),
            "S19_Bollinger_Mid_Reclaim": (close_p > bb_mid) & (close_p.shift(1) <= bb_mid.shift(1)),
            "S20_ZScore_20_Mean_Reversion": (zscore20.shift(1) < -1.8) & (zscore20 > zscore20.shift(1)),
            "S21_VWAP_Proxy_Reclaim": (close_p > vwap20) & (close_p.shift(1) <= vwap20.shift(1)),
            "S22_Range_Low_Bounce_30d": (low_p <= prev_low_30 * 1.01) & (close_p > open_p) & (rsi14 < 45.0),
            "S23_Gap_Down_Fade_Reversal": (open_p < prev_close * 0.985) & (close_p > open_p) & (close_p > (open_p + high_p) * 0.5),
            "S24_RSI_Bollinger_Double_Oversold": (rsi14 < 35.0) & (close_p <= bb_lower * 1.02),
            "S25_Bollinger_Squeeze_Breakout": (bb_width.shift(1) < bb_width_ma50.shift(1) * 0.85) & (close_p > bb_upper),
            "S26_ATR_Expansion_Breakout": (atr14 > atr14.shift(5) * 1.15) & (close_p > open_p) & (close_p > ema20),
            "S27_Keltner_Channel_Breakout": (close_p > (ema20 + 1.5 * atr14)) & (close_p.shift(1) <= (ema20.shift(1) + 1.5 * atr14.shift(1))),
            "S28_Low_Vol_Coiling_Launch": (atr14.shift(1) < atr14.shift(10) * 0.80) & (ret_1d > 0.015),
            "S29_Range_Expansion_Day": (candle_range > atr14 * 1.5) & (close_p > open_p),
            "S30_Volume_Spike_Breakout": has_volume & (vol_ratio > 1.8) & (close_p > open_p) & (close_p > prev_high_20 * 0.99),
            "S31_OBV_Trend_Confirmation": has_volume & ((np.sign(close_p.diff()).fillna(0.0) * vol_p).cumsum() > _ema((np.sign(close_p.diff()).fillna(0.0) * vol_p).cumsum(), 20)) & (close_p > ema50),
            "S32_Volume_Pullback_Accumulation": has_volume & (close_p < ema20) & (close_p > ema50) & (vol_ratio > 1.3) & (close_p > open_p),
            "S33_High_Volume_Reversal_Candle": has_volume & (vol_ratio > 1.7) & (lower_wick > body * 1.5) & (close_p > open_p),
            "S34_Bullish_Engulfing": (prev_close < prev_open) & (close_p > open_p) & (open_p <= prev_close) & (close_p >= prev_open),
            "S35_Hammer_Reversal": (lower_wick >= body * 2.0) & (upper_wick <= body * 0.5) & (close_p >= ema50 * 0.97),
            "S36_Inside_Bar_Breakout": (prev_high < high_p.shift(2)) & (prev_low > low_p.shift(2)) & (close_p > prev_high),
            "S37_Three_White_Soldiers_Lite": (close_p > open_p) & (close_p.shift(1) > open_p.shift(1)) & (close_p.shift(2) > open_p.shift(2)),
            "S38_52W_High_Momentum_Break": close_p > prev_high_250,
            "S39_Bullish_FVG": bullish_fvg,
            "S40_Bearish_FVG_Reclaim": bearish_fvg_reclaim,
        }
        return {k: v.fillna(False).astype(bool) for k, v in signals.items()}

    def _detect_upcoming_patterns(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        alerts: List[Dict[str, Any]] = []
        if df is None or len(df) < 25:
            return alerts

        high_p = df["High"].astype(float)
        low_p = df["Low"].astype(float)
        close_p = df["Close"].astype(float)

        curr_close = float(close_p.iloc[-1])
        curr_low = float(low_p.iloc[-1])
        curr_high = float(high_p.iloc[-1])
        atr_val = float(_atr(high_p, low_p, close_p, period=14).iloc[-1])

        high_20 = float(high_p.iloc[-21:-1].max())
        if high_20 > 0:
            dist_to_high_pct = ((high_20 - curr_close) / high_20) * 100.0
            if 0.0 <= dist_to_high_pct <= 1.5:
                alerts.append({
                    "code": "NEAR_20D_BREAKOUT",
                    "title": "Ausbruch nahe 20-Tage-Hoch",
                    "probability_hint": "Hoch (Kurs unter 1,5 % unter Widerstand)",
                    "detail": f"Kurs ({curr_close:.4f}) liegt nur {dist_to_high_pct:.2f} % unter dem 20-Tage-Hoch ({high_20:.4f}).",
                })

        for idx in range(len(df) - 5, len(df) - 1):
            if idx >= 2:
                gap_low = float(high_p.iloc[idx - 2])
                gap_high = float(low_p.iloc[idx])
                if gap_high > gap_low:
                    zone_buffer = max(atr_val * 0.25, (gap_high - gap_low) * 0.2)
                    if (gap_low - zone_buffer) <= curr_low <= (gap_high + zone_buffer):
                        alerts.append({
                            "code": "BULLISH_FVG_RETEST",
                            "title": "Bullish FVG-Zone wird angelaufen",
                            "probability_hint": "Aktiv im Testbereich",
                            "detail": f"Kurs testet Bullish Fair Value Gap zwischen {gap_low:.4f} und {gap_high:.4f}.",
                        })
                        break

        prev_range = float(high_p.iloc[-2] - low_p.iloc[-2])
        curr_rng = curr_high - curr_low
        if atr_val > 0 and prev_range < atr_val * 0.65 and curr_rng < atr_val * 0.75:
            alerts.append({
                "code": "VOLATILITY_COMPRESSION",
                "title": "Enge Kerzen-Kompression",
                "probability_hint": "Mittel–Hoch (Schubbewegung wahrscheinlich)",
                "detail": "Mehrere kompakte Kerzen deuten auf aufgestauten Druck / bevorstehenden Impuls hin.",
            })

        return alerts

    def _evaluate_news_context(
        self,
        ticker: str,
        category: str,
        news_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if not news_context:
            return {
                "has_news": False,
                "sentiment_score": 0.0,
                "bias": "NEUTRAL",
                "score_adjustment": 0.0,
                "headlines": [],
                "summary": f"Kein Live-News-Feed für {ticker} ({category}) übergeben.",
            }

        raw_score = float(news_context.get("sentiment_score", 0.0))
        sentiment = float(np.clip(raw_score, -1.0, 1.0))
        headlines = list(news_context.get("headlines", []))[:5]
        macro_risk = str(news_context.get("macro_risk", "NORMAL")).upper()

        adj = sentiment * 8.0
        if macro_risk in {"HOCH", "HIGH", "RISK_OFF"}:
            adj -= 5.0

        bias = "BULLISCH" if sentiment >= 0.25 else ("BÄRISCH" if sentiment <= -0.25 else "NEUTRAL")
        summary_parts = [f"News-Bias: {bias} (Score {sentiment:+.2f})"]
        if macro_risk != "NORMAL":
            summary_parts.append(f"Makro-Risiko: {macro_risk}")
        if headlines:
            summary_parts.append(f"Top-Schlagzeile: {headlines[0]}")

        return {
            "has_news": True,
            "sentiment_score": round(sentiment, 2),
            "bias": bias,
            "score_adjustment": round(float(np.clip(adj, -15.0, 12.0)), 1),
            "headlines": headlines,
            "summary": " | ".join(summary_parts),
        }

    def _backtest_strategy(self, close: pd.Series, signal_series: pd.Series) -> Dict[str, Any]:
        horizon = self.holding_horizon_days
        n = len(close)
        closes_arr = close.to_numpy(dtype=float)
        sig_arr = signal_series.to_numpy(dtype=bool)

        trade_returns: List[float] = []
        wins = 0

        limit_idx = n - horizon - 1
        for i in range(max(0, limit_idx)):
            if sig_arr[i]:
                entry = closes_arr[i]
                if entry <= 0:
                    continue
                window_slice = closes_arr[i + 1: i + 1 + horizon]
                if len(window_slice) == 0:
                    continue
                max_ret = (np.max(window_slice) - entry) / entry * 100.0
                end_ret = (window_slice[-1] - entry) / entry * 100.0
                if max_ret >= 2.0 or end_ret > 0.0:
                    wins += 1
                trade_returns.append(end_ret)

        total_signals = len(trade_returns)
        if total_signals == 0:
            return {"signals_5y": 0, "winrate_pct": 50.0, "avg_return_pct": 0.0}

        return {
            "signals_5y": total_signals,
            "winrate_pct": round((wins / total_signals) * 100.0, 1),
            "avg_return_pct": round(float(np.mean(trade_returns)), 2),
        }

    def _build_trade_plan_and_scenarios(
        self,
        df: pd.DataFrame,
        winrate_pct: float,
        signal_active_now: bool,
        is_halal: bool,
        news_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        close_p = df["Close"].astype(float)
        high_p = df["High"].astype(float)
        low_p = df["Low"].astype(float)

        current_price = float(close_p.iloc[-1])
        atr_series = _atr(high_p, low_p, close_p, period=14)
        atr_val = float(atr_series.iloc[-1]) if not np.isnan(atr_series.iloc[-1]) and atr_series.iloc[-1] > 0 else current_price * 0.02

        risk_dist = max(atr_val * 1.5, current_price * 0.015)
        entry_price = current_price
        stop_loss = max(0.0001, entry_price - risk_dist)
        actual_risk = max(0.0001, entry_price - stop_loss)

        rr_ratio = max(self.min_rr, 2.2)
        target_price = entry_price + (actual_risk * rr_ratio)

        risk_pct = (actual_risk / entry_price) * 100.0
        reward_pct = ((target_price - entry_price) / entry_price) * 100.0
        realized_rr = reward_pct / risk_pct if risk_pct > 0 else 2.0

        prob_target = int(np.clip(round(winrate_pct * 0.65), 18, 72))
        prob_stop = int(np.clip(round((100.0 - winrate_pct) * 0.55), 12, 55))
        prob_open = max(5, 100 - prob_target - prob_stop)
        total_p = prob_target + prob_open + prob_stop
        prob_target = round(prob_target / total_p * 100)
        prob_stop = round(prob_stop / total_p * 100)
        prob_open = max(0, 100 - prob_target - prob_stop)

        scenarios = {
            "ziel": {
                "label": "Ziel-Szenario",
                "price": round(target_price, 4),
                "change_pct": round(reward_pct, 2),
                "probability_pct": prob_target,
                "description": f"Kurs erreicht Zielmarke bei {target_price:.4f} (+{reward_pct:.1f} %) mit CRV {realized_rr:.2f}:1.",
            },
            "offen": {
                "label": "Offen-Szenario",
                "price": round(entry_price + actual_risk * 0.8, 4),
                "change_pct": round(((entry_price + actual_risk * 0.8 - entry_price) / entry_price) * 100.0, 2),
                "probability_pct": prob_open,
                "description": "Seitwärts-Konsolidierung oder Zwischenbewegung zwischen Einstieg und Ziel.",
            },
            "stopp": {
                "label": "Stopp-Szenario",
                "price": round(stop_loss, 4),
                "change_pct": round(-risk_pct, 2),
                "probability_pct": prob_stop,
                "description": f"Kurs fällt unter Stopp-Loss bei {stop_loss:.4f} (-{risk_pct:.1f} %).",
            },
        }

        news_bearish = news_info.get("bias") == "BÄRISCH"

        if not is_halal:
            action_code = "MEIDEN"
            action_label = "Finger weg / Meiden (Nicht Halal-konform)"
            action_reason = "Asset erfüllt die strengen AAOIFI-Halal-Kriterien aktuell nicht – kein Einstieg."
        elif signal_active_now and realized_rr >= self.min_rr and winrate_pct >= 52.0 and not news_bearish:
            action_code = "JETZT"
            action_label = "Jetzt prüfen / Setup aktiv"
            action_reason = f"Aktives Signal, CRV {realized_rr:.2f}:1 (>= 2:1), Winrate {winrate_pct:.1f} %."
        else:
            action_code = "ABWARTEN"
            action_label = "Abwarten / Bestätigung abwarten"
            reasons = []
            if not signal_active_now:
                reasons.append("kein frisches Auslösesignal auf der letzten Kerze")
            if winrate_pct < 52.0:
                reasons.append(f"Winrate ({winrate_pct:.1f} %) unter 52 %")
            if realized_rr < self.min_rr:
                reasons.append(f"CRV unter {self.min_rr:.1f}:1")
            if news_bearish:
                reasons.append("negativer Nachrichten-Kontext")
            action_reason = "Abwarten, weil " + (", ".join(reasons) if reasons else "das Setup noch reifen muss") + "."

        return {
            "entry": round(entry_price, 4),
            "stop_loss": round(stop_loss, 4),
            "target": round(target_price, 4),
            "risk_pct": round(risk_pct, 2),
            "reward_pct": round(reward_pct, 2),
            "rr_ratio": round(realized_rr, 2),
            "scenarios": scenarios,
            "action_code": action_code,
            "action_label": action_label,
            "action_reason": action_reason,
        }

    def analyze_asset(
        self,
        ticker: str,
        df: pd.DataFrame,
        category: str = "Aktien",
        name: str = "",
        halal_info: Optional[Dict[str, Any]] = None,
        news_context: Optional[Dict[str, Any]] = None,
        use_volatility_filter: bool = True,
    ) -> Dict[str, Any]:
        is_halal = bool(halal_info.get("is_halal", False)) if halal_info else False
        news_info = self._evaluate_news_context(ticker=ticker, category=category, news_context=news_context)

        if df is None or df.empty or len(df) < 35:
            return {
                "ticker": ticker,
                "name": name or ticker,
                "category": category,
                "valid": False,
                "error": "Zu wenige Kursdaten für Strategieanalyse.",
                "is_halal": is_halal,
                "halal": halal_info or {},
                "volatility": {"passed": False, "atr_pct": 0.0, "regime": "UNBEKANNT", "reason": "Keine Daten."},
                "upcoming_patterns": [],
                "news": news_info,
                "action_code": "ABWARTEN",
                "action_label": "Abwarten (Daten unvollständig)",
                "action_reason": "Nicht genügend Kursdaten vorhanden.",
                "strategy_id": "NONE",
                "strategy_name": "Kein Signal",
                "strategy_group": "-",
                "score": 0.0,
                "winrate_pct": 0.0,
                "rr_ratio": 0.0,
                "entry": 0.0,
                "stop_loss": 0.0,
                "target": 0.0,
                "scenarios": {},
                "all_strategies": [],
            }

        vol_info = check_volatility_filter(
            df,
            period=14,
            min_atr_pct=self.min_atr_pct,
            max_atr_pct=self.max_atr_pct,
        )
        upcoming_patterns = self._detect_upcoming_patterns(df)

        close_p = df["Close"].astype(float)
        signal_map = self._compute_all_signal_series(df)

        evaluated: List[Dict[str, Any]] = []
        for strat_id, sig_series in signal_map.items():
            meta = STRATEGY_META.get(strat_id, {"name": strat_id, "group": "Technik"})
            bt = self._backtest_strategy(close_p, sig_series)
            active_now = bool(sig_series.iloc[-1])

            vol_adj = 0.0
            if use_volatility_filter:
                if vol_info["regime"] == "OPTIMAL":
                    vol_adj = 4.0
                elif vol_info["regime"] == "EXTREM":
                    vol_adj = -6.0
                elif vol_info["regime"] == "ZU_RUHIG":
                    vol_adj = -3.0

            raw_score = (
                (bt["winrate_pct"] * 0.65)
                + (np.clip(bt["avg_return_pct"], -10.0, 25.0) * 1.2)
                + (15.0 if active_now else 0.0)
                + vol_adj
                + news_info["score_adjustment"]
            )
            score = round(float(np.clip(raw_score, 0.0, 100.0)), 1)

            evaluated.append({
                "strategy_id": strat_id,
                "strategy_name": meta["name"],
                "strategy_group": meta["group"],
                "active_now": active_now,
                "winrate_pct": bt["winrate_pct"],
                "signals_5y": bt["signals_5y"],
                "avg_return_pct": bt["avg_return_pct"],
                "score": score,
            })

        evaluated.sort(
            key=lambda x: (1 if x["active_now"] else 0, x["score"], x["winrate_pct"]),
            reverse=True,
        )

        best = evaluated[0]
        plan = self._build_trade_plan_and_scenarios(
            df=df,
            winrate_pct=best["winrate_pct"],
            signal_active_now=best["active_now"],
            is_halal=is_halal,
            news_info=news_info,
        )

        last_close = float(close_p.iloc[-1])
        prev_close = float(close_p.iloc[-2]) if len(close_p) >= 2 else last_close
        change_1d_pct = ((last_close - prev_close) / prev_close * 100.0) if prev_close != 0 else 0.0

        return {
            "ticker": ticker,
            "name": name or ticker,
            "category": category,
            "valid": True,
            "last_price": round(last_close, 4),
            "change_1d_pct": round(change_1d_pct, 2),
            "is_halal": is_halal,
            "halal": halal_info or {},
            "volatility": vol_info,
            "upcoming_patterns": upcoming_patterns,
            "news": news_info,
            "strategy_id": best["strategy_id"],
            "strategy_name": best["strategy_name"],
            "strategy_group": best["strategy_group"],
            "active_now": best["active_now"],
            "winrate_pct": best["winrate_pct"],
            "signals_5y": best["signals_5y"],
            "avg_return_pct": best["avg_return_pct"],
            "score": best["score"],
            "entry": plan["entry"],
            "stop_loss": plan["stop_loss"],
            "target": plan["target"],
            "risk_pct": plan["risk_pct"],
            "reward_pct": plan["reward_pct"],
            "rr_ratio": plan["rr_ratio"],
            "scenarios": plan["scenarios"],
            "action_code": plan["action_code"],
            "action_label": plan["action_label"],
            "action_reason": plan["action_reason"],
            "all_strategies": evaluated,
        }

    def run_turbo_scan(
        self,
        assets_df: pd.DataFrame,
        history_map: Dict[str, pd.DataFrame],
        halal_map: Optional[Dict[str, Dict[str, Any]]] = None,
        news_map: Optional[Dict[str, Dict[str, Any]]] = None,
        only_halal: bool = False,
        min_rr: float = 2.0,
        action_filter: Optional[str] = None,
        use_volatility_filter: bool = True,
    ) -> List[Dict[str, Any]]:
        self.min_rr = max(2.0, float(min_rr))
        halal_map = halal_map or {}
        news_map = news_map or {}
        results: List[Dict[str, Any]] = []

        if assets_df is None or assets_df.empty:
            return results

        for row in assets_df.to_dict(orient="records"):
            ticker = str(row.get("ticker", "")).strip()
            name = str(row.get("name", ticker)).strip()
            category = str(row.get("category", "Aktien")).strip()

            h_info = halal_map.get(ticker)
            if h_info is None:
                h_info = {
                    "ticker": ticker,
                    "is_halal": category in {"Krypto", "Forex", "Rohstoffe"},
                    "status": "SPOT-KONFORM" if category in {"Krypto", "Forex", "Rohstoffe"} else "UNGEPRÜFT",
                    "badge": "Spot" if category in {"Krypto", "Forex", "Rohstoffe"} else "Ungeprüft",
                    "reason": "Kein expliziter Bilanz-Check im Schnellscan ausgeführt.",
                }

            if only_halal and not bool(h_info.get("is_halal", False)):
                continue

            df = history_map.get(ticker)
            analysis = self.analyze_asset(
                ticker=ticker,
                df=df,
                category=category,
                name=name,
                halal_info=h_info,
                news_context=news_map.get(ticker),
                use_volatility_filter=use_volatility_filter,
            )
            if not analysis.get("valid"):
                continue

            if analysis["rr_ratio"] < self.min_rr:
                continue

            if action_filter and action_filter != "ALLE":
                if analysis["action_code"] != action_filter:
                    continue

            results.append(analysis)

        results.sort(key=lambda x: (x["score"], x["winrate_pct"], x["rr_ratio"]), reverse=True)
        return results