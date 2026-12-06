import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import io
import os
from typing import Any, Dict, List, Optional, Tuple

from gtts import gTTS
import numpy as np
import pandas as pd
from PIL import Image
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components

from data_manager import DataManager, is_placeholder_ticker
from strategies import STRATEGY_META, StrategyEngine, _ema, _rsi

try:
    from google import genai
    from google.genai import types as genai_types
except Exception:
    genai = None
    genai_types = None

try:
    from update_tickers import fetch_news_context
except Exception:
    fetch_news_context = None


TIMEFRAME_OPTIONS: Dict[str, Tuple[str, str]] = {
    "1 Tag": ("1d", "5m"),
    "1 Woche": ("5d", "30m"),
    "1 Monat": ("1mo", "1d"),
    "6 Monate": ("6mo", "1d"),
    "1 Jahr": ("1y", "1d"),
    "2 Jahre": ("2y", "1d"),
    "5 Jahre": ("5y", "1d"),
}

MIN_PROFIT_PRESETS: Dict[str, float] = {
    "10 %": 10.0,
    "15 %": 15.0,
    "25 %": 25.0,
}

TRADING_KEYWORDS: List[str] = [
    "aktie",
    "kurs",
    "chart",
    "ziel",
    "gewinn",
    "stopp",
    "sl",
    "tp",
    "crv",
    "winrate",
    "trefferquote",
    "strategie",
    "muster",
    "fvg",
    "volatilität",
    "atr",
    "ema",
    "rsi",
    "halal",
    "aaoifi",
    "scharia",
    "news",
    "setup",
    "kaufen",
    "empfehl",
    "krypto",
    "forex",
    "etf",
    "rohstoff",
]


st.set_page_config(
    page_title="JARVIS // Agentic Trading & AAOIFI HUD",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _init_state() -> None:
    if "dm" not in st.session_state:
        st.session_state.dm = DataManager()
    if "se" not in st.session_state:
        st.session_state.se = StrategyEngine(min_rr=2.0, holding_horizon_days=10)

    defaults: Dict[str, Any] = {
        "active_page": "Dashboard",
        "hud_mode": "Auto",
        "hud_status": "Bereit",
        "selected_category": "Aktien",
        "selected_ticker": "AAPL",
        "selected_name": "Apple Inc.",
        "selected_batch_tickers": ["AAPL"],
        "asset_check_limit": 10,
        "timeframe_label": "1 Jahr",
        "chart_type": "Kerzen",
        "min_profit_preset": "10 %",
        "custom_min_profit_pct": 10.0,
        "scan_results": [],
        "last_scan_info": "Bereit für Turbo-Scan.",
        "halal_cache_map": {},
        "analysis_cache": {},
        "chart_vision_result": None,
        "voice_enabled": False,
        "is_speaking": False,
        "last_audio_b64": None,
        "last_spoken_text": "",
        "chat_history": [
            {
                "role": "assistant",
                "content": (
                    "Jarvis online. Ich analysiere 40 Strategien & Muster, Fair Value Gaps, "
                    "Volatilität, AAOIFI-Halal-Status, Chart-Screenshots, Markt-Nachrichten "
                    "und beantworte auch allgemeine Fragen."
                ),
            }
        ],
        "terminal_logs": [
            f"[{datetime.now().strftime('%H:%M:%S')}] JARVIS Fast-HUD aktiv ({len(STRATEGY_META)} Strategien/Muster)."
        ],
    }

    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


def get_target_profit_pct() -> float:
    preset = st.session_state.get("min_profit_preset", "10 %")
    if preset in MIN_PROFIT_PRESETS:
        return float(MIN_PROFIT_PRESETS[preset])
    return max(10.0, float(st.session_state.get("custom_min_profit_pct", 10.0)))


def realistic_winrate_and_expectancy(raw_wr: float, rr: float) -> Tuple[float, float]:
    # Realistischer Abzug für Slippage/Einstieg und Deckelung auf glaubwürdige Spanne (25 % - 68 %)
    wr = max(25.0, min(68.0, float(raw_wr) * 0.85))
    p = wr / 100.0
    exp_r = (p * float(rr)) - ((1.0 - p) * 1.0)
    return round(wr, 1), round(exp_r, 2)


def apply_profit_target_to_analysis(raw_analysis: Dict[str, Any], min_profit_pct: float, min_rr: float) -> Dict[str, Any]:
    out = dict(raw_analysis)
    entry = float(out.get("entry") or out.get("last_price") or 0.0)
    if entry <= 0:
        entry = float(out.get("last_price") or 1.0)

    rr = max(2.0, float(out.get("rr_ratio") or min_rr))
    target_price = round(entry * (1.0 + (min_profit_pct / 100.0)), 4)

    # Stopp so setzen, dass das Mindest-CRV bei mindestens min_profit_pct Gewinn sauber eingehalten wird
    risk_pct = max(0.5, min_profit_pct / rr)
    stop_price = round(max(0.0001, entry * (1.0 - (risk_pct / 100.0))), 4)
    open_price = round(entry * (1.0 + ((min_profit_pct * 0.45) / 100.0)), 4)

    raw_wr = float(out.get("winrate_pct") or 50.0)
    real_wr, exp_r = realistic_winrate_and_expectancy(raw_wr, rr)

    scenarios = dict(out.get("scenarios") or {})
    z_prob = float((scenarios.get("ziel") or {}).get("probability_pct") or real_wr)
    s_prob = float((scenarios.get("stopp") or {}).get("probability_pct") or max(10.0, 100.0 - real_wr))
    o_prob = max(5.0, round(100.0 - min(90.0, z_prob + s_prob), 1))

    scenarios["ziel"] = {"price": target_price, "probability_pct": round(z_prob, 1), "gain_pct": round(min_profit_pct, 1)}
    scenarios["offen"] = {"price": open_price, "probability_pct": o_prob}
    scenarios["stopp"] = {"price": stop_price, "probability_pct": round(s_prob, 1), "loss_pct": round(-risk_pct, 1)}

    out["entry"] = round(entry, 4)
    out["target"] = target_price
    out["stop_loss"] = stop_price
    out["rr_ratio"] = round(rr, 2)
    out["winrate_pct"] = real_wr
    out["expectancy_r"] = exp_r
    out["target_gain_pct"] = round(min_profit_pct, 1)
    out["scenarios"] = scenarios
    return out


def build_deep_rationale(analysis: Dict[str, Any], min_profit_pct: float) -> Dict[str, List[str]]:
    df = analysis.get("history")
    reasons: List[str] = []
    risks: List[str] = []

    if df is not None and not df.empty and len(df) >= 50:
        close_s = df["Close"].astype(float)
        last_c = float(close_s.iloc[-1])
        ema20_val = float(_ema(close_s, 20).iloc[-1])
        ema50_val = float(_ema(close_s, 50).iloc[-1])
        rsi_val = float(_rsi(close_s, 14).iloc[-1])

        if last_c > ema20_val and ema20_val > ema50_val:
            reasons.append(
                f"Aufwärtstrend intakt: Kurs ({last_c:.4f}) liegt über EMA 20 ({ema20_val:.4f}) und EMA 50 ({ema50_val:.4f})."
            )
        elif last_c < ema50_val:
            risks.append(
                f"Gegenwind durch Trend: Kurs ({last_c:.4f}) notiert unter EMA 50 ({ema50_val:.4f})."
            )
        else:
            reasons.append(
                f"Übergangsphase: Kurs ({last_c:.4f}) testet EMA 20 ({ema20_val:.4f}) / EMA 50 ({ema50_val:.4f})."
            )

        if rsi_val >= 70:
            risks.append(f"RSI (14) bei {rsi_val:.1f} (überkauft): Rücksetzergefahr vor weiterem Anstieg.")
        elif rsi_val <= 30:
            reasons.append(f"RSI (14) bei {rsi_val:.1f} (überverkauft): Rebound-Chance vorhanden.")
        else:
            reasons.append(f"RSI (14) bei {rsi_val:.1f} im neutralen Bereich – noch Spielraum nach oben.")

    vol_info = analysis.get("volatility") or {}
    atr_pct = float(vol_info.get("atr_pct") or 0.0)
    if atr_pct > 0:
        est_days = max(1, int(round(min_profit_pct / max(0.5, atr_pct * 0.7))))
        reasons.append(
            f"Bei {atr_pct:.2f} % ATR braucht ein +{min_profit_pct:.0f}%-Zug grob ~{est_days} Handelstage (ohne Rücksetzer)."
        )

    rr = float(analysis.get("rr_ratio") or 2.0)
    stop_p = float(analysis.get("stop_loss") or 0.0)
    entry_p = float(analysis.get("entry") or 0.0)
    if entry_p > 0 and stop_p > 0:
        sl_dist_pct = ((entry_p - stop_p) / entry_p) * 100.0
        risks.append(
            f"Bei +{min_profit_pct:.0f}% Ziel und CRV {rr:.1f}:1 liegt der rechnerische Stopp ca. -{sl_dist_pct:.1f}% unter Entry – auf Chart-Unterstützung achten."
        )

    halal_info = analysis.get("halal") or {}
    if not bool(halal_info.get("is_halal", False)):
        risks.append(f"AAOIFI-Hinweis: Status aktuell '{halal_info.get('status', 'Nicht konform')}'.")

    return {"reasons": reasons, "risks": risks}


def _read_gemini_api_key() -> str:
    secret_key = ""
    try:
        secrets_obj = st.secrets
        if "GEMINI_API_KEY" in secrets_obj:
            secret_key = str(secrets_obj["GEMINI_API_KEY"]).strip()
    except Exception:
        secret_key = ""
    if secret_key:
        return secret_key
    return os.getenv("GEMINI_API_KEY", "").strip()


def _get_gemini_client() -> Optional[Any]:
    if genai is None:
        return None
    key_val = _read_gemini_api_key()
    if not key_val:
        return None
    try:
        return genai.Client(api_key=key_val)
    except Exception:
        return None


def analyze_chart_image_with_ai(pil_img: Image.Image, ticker: str, min_profit_pct: float) -> str:
    client = _get_gemini_client()
    if client is None or genai_types is None:
        w, h = pil_img.size
        target_hint = f"+{min_profit_pct:.0f} %"
        return (
            f"**Lokale Bild-Vorprüfung ({ticker}, {w}x{h}px):**\n"
            f"- Hinweis: Für eine tiefe KI-Kerzen- und Struktur-Analyse bitte `GEMINI_API_KEY` in `.streamlit/secrets.toml` oder den Streamlit-Cloud-Secrets hinterlegen.\n"
            f"- Dein gewähltes Mindest-Gewinnziel liegt bei **{target_hint}**.\n"
            f"- Prüfe im Chart: Liegt über dem aktuellen Kurs genug Platz bis zum nächsten Widerstand (mind. {target_hint}) und sitzt dein Stopp unter dem letzten Swing-Tief, sodass das CRV mindestens **2:1** bleibt?"
        )

    img_copy = pil_img.copy()
    img_copy.thumbnail((1600, 1600))
    buf = io.BytesIO()
    img_copy.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    prompt = (
        f"Du bist ein präziser Trading- & Chart-Analyst für {ticker}. "
        f"Analysiere diesen Chart-Screenshot auf Deutsch in knappen, klaren Stichpunkten:\n"
        f"1. Trendrichtung, Kerzenstruktur & sichtbare Unterstützungen/Widerstände\n"
        f"2. Sichtbare Indikatoren / Muster / Volumen (falls erkennbar)\n"
        f"3. Konkreter Plan für ein Mindest-Gewinnziel von +{min_profit_pct:.0f} %: Einstiegszone, Stop-Loss, Gewinnziel und CRV (mindestens 2:1)\n"
        f"4. Klare Einschätzung (Jetzt prüfen / Abwarten / Meiden) inklusive Gegenargumenten/Risiko-Hinweis."
    )

    try:
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                genai_types.Part.from_bytes(data=img_bytes, mime_type="image/png"),
                prompt,
            ],
        )
        return (resp.text or "").strip() or "Keine Bild-Analyse erhalten."
    except Exception as exc:
        return f"Fehler bei der Chart-Bild-Analyse: {exc}"


def add_log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    st.session_state.terminal_logs.append(f"[{ts}] {msg}")
    st.session_state.terminal_logs = st.session_state.terminal_logs[-80:]


def set_hud_status(status: str) -> None:
    st.session_state.hud_status = status


def inject_matte_black_css() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #090a0d;
            color: #e5e7eb;
        }
        .block-container {
            padding-top: 0.6rem;
            padding-bottom: 2.2rem;
            max-width: 1540px;
        }
        .matte-card {
            background-color: #0e1015;
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 8px;
            padding: 10px 12px;
            margin-bottom: 10px;
        }
        .matte-label {
            font-size: 0.66rem;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #9ca3af;
            font-weight: 700;
        }
        .matte-val {
            font-size: 1.4rem;
            font-weight: 800;
            color: #f9fafb;
            line-height: 1.15;
            margin-top: 2px;
        }
        .matte-bar-bg {
            width: 100%;
            height: 4px;
            background-color: rgba(255, 255, 255, 0.08);
            border-radius: 999px;
            overflow: hidden;
            margin-top: 5px;
        }
        .matte-bar-fg {
            height: 100%;
            background-color: #d1d5db;
        }
        .pill-jetzt {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 5px;
            font-size: 0.68rem;
            font-weight: 800;
            background: rgba(16, 185, 129, 0.14);
            color: #34d399;
            border: 1px solid rgba(16, 185, 129, 0.35);
        }
        .pill-warten {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 5px;
            font-size: 0.68rem;
            font-weight: 800;
            background: rgba(245, 158, 11, 0.14);
            color: #fbbf24;
            border: 1px solid rgba(245, 158, 11, 0.35);
        }
        .pill-meiden {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 5px;
            font-size: 0.68rem;
            font-weight: 800;
            background: rgba(239, 68, 68, 0.14);
            color: #f87171;
            border: 1px solid rgba(239, 68, 68, 0.35);
        }
        .pill-halal {
            display: inline-block;
            padding: 2px 7px;
            border-radius: 5px;
            font-size: 0.68rem;
            font-weight: 700;
            background: rgba(34, 197, 94, 0.12);
            color: #4ade80;
            border: 1px solid rgba(34, 197, 94, 0.3);
        }
        .pill-nonhalal {
            display: inline-block;
            padding: 2px 7px;
            border-radius: 5px;
            font-size: 0.68rem;
            font-weight: 700;
            background: rgba(248, 113, 113, 0.12);
            color: #f87171;
            border: 1px solid rgba(248, 113, 113, 0.3);
        }
        .news-card {
            background-color: #11141c;
            border: 1px solid rgba(255, 255, 255, 0.09);
            border-radius: 10px;
            overflow: hidden;
            margin-bottom: 12px;
        }
        .news-card img {
            width: 100%;
            height: 155px;
            object-fit: cover;
            display: block;
        }
        .news-card-body {
            padding: 12px 14px;
        }
        .news-card-title {
            font-size: 0.96rem;
            font-weight: 700;
            color: #f9fafb;
            line-height: 1.35;
            margin-bottom: 6px;
        }
        .news-card-summary {
            font-size: 0.82rem;
            color: #cbd5e1;
            line-height: 1.45;
            margin-bottom: 8px;
        }
        .news-card-meta {
            font-size: 0.74rem;
            color: #94a3b8;
        }
        .matte-term {
            background-color: #07080a;
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 8px;
            padding: 12px;
            font-family: Consolas, "Courier New", monospace;
            font-size: 0.78rem;
            color: #d1d5db;
            max-height: 360px;
            overflow-y: auto;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_rotating_particle_sphere(status: str, ticker: str, score: float, is_speaking: bool = False) -> None:
    color_map = {
        "Bereit": "#e5e7eb",
        "Auto": "#e5e7eb",
        "Zuhören": "#c4b5fd",
        "Scan läuft": "#fbbf24",
        "Sprechen": "#34d399",
        "Fehler": "#f87171",
    }
    accent = "#34d399" if is_speaking else color_map.get(status, "#e5e7eb")
    speaking_flag = "true" if is_speaking else "false"
    display_status = "SPRECHEN • HERZSCHLAG AKTIV" if is_speaking else f"{status.upper()} • SCORE {score:.1f}"

    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <style>
        html, body {{
          margin: 0;
          padding: 0;
          background: #090a0d;
          overflow: hidden;
          width: 100%;
          height: 410px;
          font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }}
        canvas {{
          display: block;
          width: 100%;
          height: 410px;
        }}
      </style>
    </head>
    <body>
      <canvas id="hudCanvas"></canvas>
      <script>
        const canvas = document.getElementById("hudCanvas");
        const ctx = canvas.getContext("2d");
        const isSpeaking = {speaking_flag};

        function resize() {{
          const dpr = window.devicePixelRatio || 1;
          canvas.width = canvas.clientWidth * dpr;
          canvas.height = 410 * dpr;
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        }}
        resize();
        window.addEventListener("resize", resize);

        const N = 840;
        const pts = [];
        const goldenAngle = Math.PI * (3 - Math.sqrt(5));
        for (let i = 0; i < N; i++) {{
          const y = 1 - (i / (N - 1)) * 2;
          const radius = Math.sqrt(Math.max(0, 1 - y * y));
          const theta = goldenAngle * i;
          pts.push({{
            x: Math.cos(theta) * radius,
            y: y,
            z: Math.sin(theta) * radius,
            r: 1.15 + ((i % 5) * 0.25),
            phase: (i % 17) * 0.35
          }});
        }}

        const scatter = [];
        for (let s = 0; s < 140; s++) {{
          const ang = ((s * 73) % 360) * Math.PI / 180;
          const dist = 1.05 + ((s * 29) % 45) / 100;
          scatter.push({{
            x: 0.2 + Math.cos(ang * 0.45) * dist,
            y: Math.sin(ang * 0.7) * dist * 0.75,
            z: ((s % 20) - 10) / 25,
            sz: 1.0 + (s % 3) * 0.55
          }});
        }}

        const barCount = 44;
        const barBase = Array.from({{ length: barCount }}, (_, i) =>
          0.18 + 0.72 * Math.abs(Math.sin(i * 0.42 + {score:.1f} * 0.05))
        );

        let angleY = 0;
        let angleX = 0.22;

        function heartbeatFactor(tSec) {{
          const cycle = (tSec % 0.85) / 0.85;
          const beat1 = Math.exp(-Math.pow((cycle - 0.14) / 0.055, 2));
          const beat2 = 0.65 * Math.exp(-Math.pow((cycle - 0.32) / 0.065, 2));
          return beat1 + beat2;
        }}

        function draw(nowMs) {{
          const tSec = nowMs * 0.001;
          const hb = isSpeaking ? heartbeatFactor(tSec) : 0.12 * (0.5 + 0.5 * Math.sin(tSec * 2.2));
          const pulseScale = 1.0 + (isSpeaking ? 0.14 * hb : 0.015 * hb);

          const w = canvas.clientWidth;
          const h = 410;
          ctx.clearRect(0, 0, w, h);
          ctx.fillStyle = "#090a0d";
          ctx.fillRect(0, 0, w, h);

          const cx = w * 0.52;
          const cy = h * 0.46;
          const baseScale = Math.min(w, h) * 0.33;
          const scale = baseScale * pulseScale;

          angleY += isSpeaking ? 0.015 : 0.0085;

          const cosY = Math.cos(angleY), sinY = Math.sin(angleY);
          const cosX = Math.cos(angleX), sinX = Math.sin(angleX);

          ctx.strokeStyle = isSpeaking ? `rgba(52, 211, 153, ${{0.16 + 0.35 * hb}})` : "rgba(255,255,255,0.06)";
          ctx.lineWidth = isSpeaking ? (1.2 + 2.0 * hb) : 1;
          ctx.beginPath();
          ctx.arc(cx, cy, scale * (1.04 + 0.06 * hb), 0, Math.PI * 2);
          ctx.stroke();

          for (let i = 0; i < pts.length; i++) {{
            const p = pts[i];
            const ripple = isSpeaking ? (1.0 + 0.06 * hb * Math.sin(p.phase + tSec * 12.0)) : 1.0;
            let x1 = (p.x * ripple) * cosY - (p.z * ripple) * sinY;
            let z1 = (p.z * ripple) * cosY + (p.x * ripple) * sinY;
            let y2 = (p.y * ripple) * cosX - z1 * sinX;
            let z2 = z1 * cosX + (p.y * ripple) * sinX;

            const depth = (z2 + 1.2) / 2.4;
            const persp = 1.0 + 0.16 * z2;
            const sx = cx + x1 * scale * persp;
            const sy = cy + y2 * scale * persp;
            const alpha = Math.max(0.14, Math.min(0.95, 0.16 + depth * 0.72 + (isSpeaking ? 0.15 * hb : 0)));

            ctx.fillStyle = "{accent}";
            ctx.globalAlpha = alpha;
            ctx.beginPath();
            ctx.arc(sx, sy, p.r * (0.7 + 0.5 * depth + (isSpeaking ? 0.35 * hb : 0)), 0, Math.PI * 2);
            ctx.fill();
          }}

          ctx.fillStyle = "#e5e7eb";
          for (let s = 0; s < scatter.length; s++) {{
            const sc = scatter[s];
            const rotX = sc.x * Math.cos(angleY * 0.35) - sc.z * Math.sin(angleY * 0.35);
            const sx = cx + rotX * scale;
            const sy = cy + sc.y * scale;
            ctx.globalAlpha = 0.35;
            ctx.beginPath();
            ctx.arc(sx, sy, sc.sz, 0, Math.PI * 2);
            ctx.fill();
          }}

          ctx.globalAlpha = 1.0;

          const arrayW = Math.min(w * 0.46, 350);
          const startX = cx - arrayW * 0.5;
          const baseY = cy + baseScale * 1.22;
          const step = arrayW / barCount;
          for (let b = 0; b < barCount; b++) {{
            const wave = isSpeaking ? (0.35 + 0.95 * hb * Math.abs(Math.sin(tSec * 14 + b * 0.5))) : 1.0;
            const bh = barBase[b] * 22 * wave;
            ctx.fillStyle = isSpeaking
              ? "rgba(52, 211, 153, 0.65)"
              : (b % 3 === 0 ? "rgba(255,255,255,0.55)" : "rgba(156,163,175,0.28)");
            ctx.fillRect(startX + b * step, baseY - bh, Math.max(1.5, step * 0.45), bh);
          }}

          ctx.fillStyle = "#f9fafb";
          ctx.font = "700 16px -apple-system, sans-serif";
          ctx.textAlign = "center";
          ctx.fillText("{ticker}", cx, cy - 4);

          ctx.fillStyle = "{accent}";
          ctx.font = "600 10px -apple-system, sans-serif";
          ctx.fillText("{display_status}", cx, cy + 13);

          requestAnimationFrame(draw);
        }}

        requestAnimationFrame(draw);
      </script>
    </body>
    </html>
    """
    components.html(html_code, height=415, scrolling=False)


def build_price_chart(
    df: pd.DataFrame,
    ticker: str,
    chart_type: str,
    timeframe_label: str,
    analysis: Dict[str, Any],
) -> go.Figure:
    fig = go.Figure()
    if df is None or df.empty:
        fig.update_layout(
            paper_bgcolor="#0e1015",
            plot_bgcolor="#0e1015",
            font=dict(color="#e5e7eb"),
            height=380,
        )
        return fig

    plot_df = df.copy()
    close_s = plot_df["Close"].astype(float)
    ema20 = _ema(close_s, 20)
    ema50 = _ema(close_s, 50)

    if chart_type == "Kerzen":
        fig.add_trace(
            go.Candlestick(
                x=plot_df.index,
                open=plot_df["Open"],
                high=plot_df["High"],
                low=plot_df["Low"],
                close=plot_df["Close"],
                name=ticker,
                increasing_line_color="#10b981",
                decreasing_line_color="#ef4444",
            )
        )
    elif chart_type == "Balken":
        fig.add_trace(
            go.Bar(
                x=plot_df.index,
                y=plot_df["Close"],
                name=f"{ticker} Schlusskurs",
                marker_color="#d1d5db",
            )
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=plot_df.index,
                y=plot_df["Close"],
                mode="lines",
                name=f"{ticker} Linie",
                line=dict(color="#e5e7eb", width=2.2),
            )
        )

    fig.add_trace(go.Scatter(x=plot_df.index, y=ema20, mode="lines", name="EMA 20", line=dict(color="#38bdf8", width=1.3)))
    fig.add_trace(go.Scatter(x=plot_df.index, y=ema50, mode="lines", name="EMA 50", line=dict(color="#a78bfa", width=1.3)))

    scenarios = analysis.get("scenarios") or {}
    gain_pct = float(analysis.get("target_gain_pct") or get_target_profit_pct())
    if scenarios:
        ziel_p = scenarios.get("ziel", {}).get("price")
        offen_p = scenarios.get("offen", {}).get("price")
        stopp_p = scenarios.get("stopp", {}).get("price")
        if ziel_p is not None:
            fig.add_hline(y=float(ziel_p), line_dash="dash", line_color="#10b981", annotation_text=f"ZIEL (+{gain_pct:.0f}%) {float(ziel_p):.4f}", annotation_position="top left", annotation_font_color="#34d399")
        if offen_p is not None:
            fig.add_hline(y=float(offen_p), line_dash="dot", line_color="#f59e0b", annotation_text=f"OFFEN {float(offen_p):.4f}", annotation_position="bottom left", annotation_font_color="#fbbf24")
        if stopp_p is not None:
            fig.add_hline(y=float(stopp_p), line_dash="dash", line_color="#ef4444", annotation_text=f"STOPP {float(stopp_p):.4f}", annotation_position="bottom right", annotation_font_color="#f87171")

    fig.update_layout(
        title=f"{ticker} — {chart_type}diagramm ({timeframe_label}) • Mindestziel +{gain_pct:.0f} %",
        paper_bgcolor="#0e1015",
        plot_bgcolor="#0e1015",
        font=dict(color="#e5e7eb"),
        xaxis=dict(gridcolor="rgba(255,255,255,0.06)", rangeslider=dict(visible=False)),
        yaxis=dict(gridcolor="rgba(255,255,255,0.06)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=12, r=12, t=50, b=12),
        height=380,
    )
    return fig


def build_indicator_subchart(df: pd.DataFrame, ticker: str) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.5, 0.5],
        subplot_titles=(f"{ticker} RSI (14) Momentum", f"{ticker} Handelsvolumen"),
    )
    if df is None or df.empty:
        fig.update_layout(paper_bgcolor="#0e1015", plot_bgcolor="#0e1015", font=dict(color="#e5e7eb"), height=300)
        return fig

    close_s = df["Close"].astype(float)
    vol_s = df["Volume"].astype(float)
    rsi_s = _rsi(close_s, 14)

    fig.add_trace(go.Scatter(x=df.index, y=rsi_s, mode="lines", name="RSI 14", line=dict(color="#fbbf24", width=1.8)), row=1, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="#ef4444", row=1, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="#10b981", row=1, col=1)
    fig.add_trace(go.Bar(x=df.index, y=vol_s, name="Volumen", marker_color="#60a5fa"), row=2, col=1)

    fig.update_layout(paper_bgcolor="#0e1015", plot_bgcolor="#0e1015", font=dict(color="#e5e7eb"), showlegend=False, margin=dict(l=12, r=12, t=36, b=12), height=300)
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.06)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.06)")
    return fig


def build_comparison_chart(dm: DataManager, tickers: List[str], period: str, interval: str) -> go.Figure:
    fig = go.Figure()
    clean_list = [t for t in dict.fromkeys(tickers) if t and not is_placeholder_ticker(t)][:5]
    if not clean_list:
        clean_list = ["AAPL", "NVDA", "BTC-USD"]

    hist_map = dm.get_bulk_history(clean_list, period=period, interval=interval)
    colors = ["#34d399", "#60a5fa", "#fbbf24", "#f472b6", "#a78bfa"]

    for idx, sym in enumerate(clean_list):
        sub = hist_map.get(sym)
        if sub is not None and len(sub) >= 2:
            closes = sub["Close"].astype(float)
            base_val = float(closes.iloc[0])
            if base_val > 0:
                norm_pct = ((closes / base_val) - 1.0) * 100.0
                fig.add_trace(go.Scatter(x=sub.index, y=norm_pct, mode="lines", name=f"{sym} ({norm_pct.iloc[-1]:+.1f}%)", line=dict(width=2.0, color=colors[idx % len(colors)])))

    fig.update_layout(
        title="Performance-Vergleich in % (Multi-Asset)",
        paper_bgcolor="#0e1015",
        plot_bgcolor="#0e1015",
        font=dict(color="#e5e7eb"),
        xaxis=dict(gridcolor="rgba(255,255,255,0.06)"),
        yaxis=dict(title="Veränderung %", gridcolor="rgba(255,255,255,0.06)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=12, r=12, t=46, b=12),
        height=300,
    )
    return fig


def speak_german(text: str) -> Optional[str]:
    clean_text = (text or "").strip()
    if not clean_text:
        return None
    try:
        set_hud_status("Sprechen")
        st.session_state.is_speaking = True
        tts = gTTS(text=clean_text[:700], lang="de")
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        buf.seek(0)
        b64 = base64.b64encode(buf.read()).decode("utf-8")
        st.session_state.last_audio_b64 = b64
        st.session_state.last_spoken_text = clean_text[:700]
        add_log("Sprachausgabe (gTTS) erstellt — Herzschlag-Modus aktiv.")
        return b64
    except Exception as exc:
        set_hud_status("Fehler")
        st.session_state.is_speaking = False
        add_log(f"gTTS-Fehler: {exc}")
        return None


def answer_live_chat(prompt: str, current_analysis: Dict[str, Any]) -> str:
    dm: DataManager = st.session_state.dm
    se: StrategyEngine = st.session_state.se
    q = prompt.strip()
    q_low = q.lower()
    min_profit_pct = get_target_profit_pct()

    universe_df = dm.load_tickers(exclude_placeholders=True)
    matched_row = None
    for row in universe_df.to_dict(orient="records"):
        t_low = str(row["ticker"]).lower()
        n_low = str(row["name"]).lower()
        if f" {t_low} " in f" {q_low} " or (len(n_low) >= 4 and n_low in q_low):
            matched_row = row
            break

    target_analysis = current_analysis
    if matched_row and matched_row["ticker"] != current_analysis.get("ticker"):
        t_sym = matched_row["ticker"]
        t_cat = matched_row["category"]
        t_name = matched_row["name"]
        hist = dm.get_single_history(t_sym, period="1y", interval="1d")
        h_info = dm.check_halal_status(t_sym, category=t_cat, name=t_name, fast_mode=True)
        raw_a = se.analyze_asset(t_sym, hist, category=t_cat, name=t_name, halal_info=h_info, news_context=None)
        target_analysis = apply_profit_target_to_analysis(raw_a, min_profit_pct=min_profit_pct, min_rr=2.0)
        st.session_state.selected_ticker = t_sym
        st.session_state.selected_category = t_cat
        st.session_state.selected_name = t_name

    is_trading_q = any(k in q_low for k in TRADING_KEYWORDS) or (matched_row is not None)

    ticker = target_analysis.get("ticker", "N/A")
    name = target_analysis.get("name", ticker)
    action_label = target_analysis.get("action_label", "Abwarten")
    action_reason = target_analysis.get("action_reason", "")
    strat_name = target_analysis.get("strategy_name", "-")
    winrate = target_analysis.get("winrate_pct", 0.0)
    exp_r = target_analysis.get("expectancy_r", 0.0)
    rr = target_analysis.get("rr_ratio", 0.0)
    entry = target_analysis.get("entry", 0.0)
    stop_loss = target_analysis.get("stop_loss", 0.0)
    target_p = target_analysis.get("target", 0.0)
    halal_info = target_analysis.get("halal", {})
    halal_status = halal_info.get("status", "Ungeprüft")
    vol_info = target_analysis.get("volatility", {})

    client = _get_gemini_client()
    if client is not None:
        recent_history = st.session_state.chat_history[-6:]
        hist_txt = "\n".join(f"{m['role']}: {m['content']}" for m in recent_history)
        if is_trading_q:
            context_block = (
                f"Aktuelles Asset: {name} ({ticker}), Kurs: {target_analysis.get('last_price', entry)}, "
                f"Aktion: {action_label} ({action_reason}), Strategie: {strat_name}, "
                f"Realistische Winrate: {winrate} %, Erwartungswert: {exp_r} R, CRV: {rr}:1, "
                f"Mindest-Gewinnziel: +{min_profit_pct:.0f} %, Entry: {entry}, Stopp: {stop_loss}, Ziel: {target_p}, "
                f"Volatilität: {vol_info.get('regime', '-')} ({vol_info.get('atr_pct', 0.0)} % ATR), "
                f"AAOIFI-Halal: {halal_status} ({halal_info.get('reason', '')})."
            )
            ai_prompt = (
                f"Du bist JARVIS, ein direkter, sachlicher Trading-Assistent auf Deutsch. "
                f"Beantworte die Frage des Nutzers individuell, intensiv und mit konkreter Begründung sowie Risiken.\n"
                f"Kontext:\n{context_block}\n\n"
                f"Bisheriger Verlauf:\n{hist_txt}\n\n"
                f"Aktuelle Frage: {q}"
            )
        else:
            ai_prompt = (
                f"Du bist JARVIS, ein hilfsbereiter, klarer und sachlicher Assistent auf Deutsch. "
                f"Beantworte die allgemeine Frage direkt und verständlich.\n\n"
                f"Bisheriger Verlauf:\n{hist_txt}\n\n"
                f"Aktuelle Frage: {q}"
            )
        try:
            resp = client.models.generate_content(model="gemini-2.5-flash", contents=ai_prompt)
            ans_txt = (resp.text or "").strip()
            if ans_txt:
                return ans_txt
        except Exception as exc:
            add_log(f"Gemini-Chat Fallback aktiv: {exc}")

    if any(k in q_low for k in ["empfehl", "kaufen", "was tun", "setup", "gewinn", "ziel"]):
        return (
            f"**Plan für {name} ({ticker}) mit Mindestziel +{min_profit_pct:.0f} %:**\n"
            f"- Entscheidung: **{action_label}** ({action_reason})\n"
            f"- Strategie: **{strat_name}** • Realistische WR: **{winrate} %** (Erwartungswert **{exp_r:+.2f} R**, CRV **{rr}:1**)\n"
            f"- Einstieg: **{entry}** | Stopp: **{stop_loss}** | Ziel (+{min_profit_pct:.0f} %): **{target_p}**"
        )

    if any(k in q_low for k in ["muster", "fvg", "vorwarn", "volatilität"]):
        upcoming = target_analysis.get("upcoming_patterns", [])
        up_txt = ", ".join(u.get("title", "") for u in upcoming) if upcoming else "Keine unmittelbare Vorwarnung"
        return (
            f"**Muster & Volatilität für {name} ({ticker}):**\n"
            f"- Top-Signal: **{strat_name}** | Vorwarnungen: **{up_txt}**\n"
            f"- Volatilität: **{vol_info.get('regime', '-')} ({vol_info.get('atr_pct', 0.0)} % ATR)**"
        )

    if any(k in q_low for k in ["halal", "aaoifi", "scharia", "konform"]):
        return (
            f"**AAOIFI-Halal-Check für {name} ({ticker}):**\n"
            f"- Status: **{halal_status}** — {halal_info.get('reason', 'Keine Angabe')}"
        )

    return (
        f"**{name} ({ticker}):** {action_label}. {action_reason} "
        f"Strategie: {strat_name}, realistische Winrate {winrate} % ({exp_r:+.2f} R), CRV {rr}:1. "
        f"Einstieg {entry}, Stopp {stop_loss}, Ziel (+{min_profit_pct:.0f} %) {target_p}. Halal: {halal_status}."
    )


def _parse_comma_tickers(raw_query: str) -> List[str]:
    if not raw_query:
        return []
    parts = [p.strip().upper() for p in raw_query.split(",") if p.strip() and not is_placeholder_ticker(p.strip())]
    seen: List[str] = []
    for p in parts:
        if p not in seen:
            seen.append(p)
    return seen


def _build_news_map_fast(pairs: List[Tuple[str, str]], max_assets: int = 6) -> Dict[str, Dict[str, Any]]:
    if not fetch_news_context or not pairs:
        return {}
    subset = pairs[:max_assets]
    out: Dict[str, Dict[str, Any]] = {}
    pool = ThreadPoolExecutor(max_workers=6)
    try:
        futs = {pool.submit(fetch_news_context, t, c, 2): t for t, c in subset}
        try:
            for fut in as_completed(futs, timeout=2.5):
                sym = futs[fut]
                try:
                    out[sym] = fut.result(timeout=0.3)
                except Exception:
                    continue
        except TimeoutError:
            pass
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return out


def get_current_asset_analysis() -> Dict[str, Any]:
    dm: DataManager = st.session_state.dm
    se: StrategyEngine = st.session_state.se

    ticker = st.session_state.selected_ticker
    category = st.session_state.selected_category
    name = st.session_state.selected_name or ticker
    tf_label = st.session_state.timeframe_label
    min_profit_pct = get_target_profit_pct()
    cache_key = f"ana_{ticker}_{category}_{tf_label}_{min_profit_pct:.1f}"

    if cache_key in st.session_state.analysis_cache:
        return st.session_state.analysis_cache[cache_key]

    chart_period, chart_interval = TIMEFRAME_OPTIONS.get(tf_label, ("1y", "1d"))
    df_chart = dm.get_single_history(ticker=ticker, period=chart_period, interval=chart_interval)
    df_strategy = df_chart if (chart_interval == "1d" and len(df_chart) >= 35) else dm.get_single_history(ticker=ticker, period="1y", interval="1d")

    halal_info = dm.check_halal_status(ticker=ticker, category=category, name=name, fast_mode=True)
    st.session_state.halal_cache_map[ticker] = halal_info

    raw_analysis = se.analyze_asset(
        ticker=ticker,
        df=df_strategy,
        category=category,
        name=name,
        halal_info=halal_info,
        news_context=None,
    )
    analysis = apply_profit_target_to_analysis(raw_analysis, min_profit_pct=min_profit_pct, min_rr=2.0)
    analysis["history"] = df_chart if not df_chart.empty else df_strategy
    analysis["deep_rationale"] = build_deep_rationale(analysis, min_profit_pct=min_profit_pct)
    analysis["news_cards"] = dm.get_german_news(query=name or ticker, limit=6)
    analysis["market_news_cards"] = dm.get_german_news(query="Weltwirtschaft Börse Aktien Krypto", limit=6)

    st.session_state.analysis_cache[cache_key] = analysis
    return analysis


def render_action_pill(action_code: str) -> str:
    if action_code == "JETZT":
        return '<span class="pill-jetzt">JETZT PRÜFEN</span>'
    if action_code == "MEIDEN":
        return '<span class="pill-meiden">MEIDEN</span>'
    return '<span class="pill-warten">ABWARTEN</span>'


def render_top_bar(analysis: Dict[str, Any], total_assets: int) -> None:
    top_l, top_m1, top_m2, top_r = st.columns([2.6, 1.1, 1.1, 1.5])
    with top_l:
        src_used = st.session_state.dm.source_log.get(st.session_state.selected_ticker, "-")
        st.markdown(
            f"**JARVIS** • <span style='color:#9ca3af; font-size:0.8rem;'>Status: <b>{st.session_state.hud_status}</b> ({st.session_state.hud_mode}) • Quelle: <b>{src_used}</b> • Assets: <b>{total_assets}</b></span>",
            unsafe_allow_html=True,
        )
    with top_m1:
        if st.button("Dashboard", width="stretch", type="primary" if st.session_state.active_page == "Dashboard" else "secondary"):
            st.session_state.active_page = "Dashboard"
            st.rerun()
    with top_m2:
        if st.button("Terminal", width="stretch", type="primary" if st.session_state.active_page == "Terminal" else "secondary"):
            st.session_state.active_page = "Terminal"
            st.rerun()
    with top_r:
        m_sel = st.selectbox("Modus", ["Auto", "Manuell"], index=0 if st.session_state.hud_mode == "Auto" else 1, label_visibility="collapsed")
        st.session_state.hud_mode = m_sel

    wr = float(analysis.get("winrate_pct", 0.0))
    rr = float(analysis.get("rr_ratio", 0.0))
    gain_pct = float(analysis.get("target_gain_pct", get_target_profit_pct()))
    sc = float(analysis.get("score", 0.0))
    scan_n = len(st.session_state.scan_results)

    kpis = [
        ("WINRATE (REAL)", f"{wr:.1f}%", min(100.0, wr)),
        ("CRV RATIO", f"{rr:.2f}:1", min(100.0, rr * 22.0)),
        ("GEWINNZIEL MIN", f"+{gain_pct:.0f}%", min(100.0, gain_pct * 3.0)),
        ("SETUP SCORE", f"{sc:.1f}", min(100.0, sc)),
        ("SCAN TREFFER", f"{scan_n}", min(100.0, scan_n * 5.0)),
    ]
    k_cols = st.columns(5)
    for col, (lbl, val, pct) in zip(k_cols, kpis):
        with col:
            st.markdown(
                f"""
                <div class="matte-card" style="padding:8px 11px; margin-bottom:8px;">
                    <div class="matte-label">{lbl}</div>
                    <div class="matte-val" style="font-size:1.15rem;">{val}</div>
                    <div class="matte-bar-bg"><div class="matte-bar-fg" style="width:{pct:.0f}%;"></div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_dashboard_page() -> None:
    dm: DataManager = st.session_state.dm
    stats = dm.get_universe_stats()
    analysis = get_current_asset_analysis()
    df_hist = analysis.get("history", pd.DataFrame())
    min_profit_pct = get_target_profit_pct()

    render_top_bar(analysis, total_assets=stats.get("Gesamt", 0))

    left_col, mid_col, right_col = st.columns([1.1, 2.0, 1.2], gap="medium")

    with left_col:
        vol_info = analysis.get("volatility", {})
        upcoming = analysis.get("upcoming_patterns", [])
        up_summary = ", ".join(u.get("title", "") for u in upcoming) if upcoming else "Keine unmittelbare Vorwarnung"
        deep = analysis.get("deep_rationale") or build_deep_rationale(analysis, min_profit_pct)
        reasons_html = "".join(f"<li style='margin-bottom:3px;'>{r}</li>" for r in deep.get("reasons", []))
        risks_html = "".join(f"<li style='margin-bottom:3px;'>{rk}</li>" for rk in deep.get("risks", []))

        st.markdown(
            f"""
            <div class="matte-card">
                <div class="matte-label">JARVIS Empfehlung & Begründung</div>
                <div style="margin:5px 0;">{render_action_pill(analysis.get("action_code", "ABWARTEN"))}</div>
                <div style="font-size:0.78rem; color:#d1d5db;">{analysis.get("action_reason", "")}</div>
                <div style="font-size:0.72rem; color:#9ca3af; margin-top:6px;">
                    <b>Volatilität:</b> {vol_info.get("regime", "-")} ({vol_info.get("atr_pct", 0.0)} % ATR)<br>
                    <b>Vorwarnung:</b> {up_summary}
                </div>
                <div style="font-size:0.72rem; color:#cbd5e1; margin-top:8px;">
                    <b style="color:#34d399;">Argumente / Fakten:</b>
                    <ul style="padding-left:15px; margin:3px 0 6px 0;">{reasons_html}</ul>
                    <b style="color:#f87171;">Gegenargumente / Risiken:</b>
                    <ul style="padding-left:15px; margin:3px 0 0 0;">{risks_html}</ul>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        top_strats = analysis.get("all_strategies", [])[:3]
        if top_strats:
            strat_lines = "".join(
                f"<div style='margin-top:4px; font-size:0.74rem;'>• <b>{s['strategy_name']}</b> "
                f"({'AKTIV' if s['active_now'] else 'Bereit'} • WR {realistic_winrate_and_expectancy(float(s['winrate_pct']), float(analysis.get('rr_ratio', 2.0)))[0]}%)</div>"
                for s in top_strats
            )
            st.markdown(
                f"""
                <div class="matte-card">
                    <div class="matte-label">Top-Strategie-Empfehlungen</div>
                    {strat_lines}
                </div>
                """,
                unsafe_allow_html=True,
            )

        left_bars = [
            ("AKTIEN", stats.get("Aktien", 0), 500),
            ("KRYPTO", stats.get("Krypto", 0), 200),
            ("FOREX", stats.get("Forex", 0), 100),
            ("ETFS", stats.get("ETFs", 0), 100),
            ("ROHSTOFFE", stats.get("Rohstoffe", 0), 50),
        ]
        st.markdown('<div class="matte-card"><div class="matte-label">Universum (950)</div>', unsafe_allow_html=True)
        for lbl, v_cur, v_max in left_bars:
            pct = min(100.0, (v_cur / max(1, v_max)) * 100.0)
            st.markdown(
                f"""
                <div style="margin-top:7px;">
                    <div style="display:flex; justify-content:space-between; font-size:0.74rem;">
                        <span style="color:#9ca3af;">{lbl}</span>
                        <b>{v_cur}/{v_max}</b>
                    </div>
                    <div class="matte-bar-bg"><div class="matte-bar-fg" style="width:{pct:.0f}%;"></div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

        sc_map = analysis.get("scenarios", {})
        z = sc_map.get("ziel", {})
        o = sc_map.get("offen", {})
        s = sc_map.get("stopp", {})
        exp_r = float(analysis.get("expectancy_r", 0.0))
        st.markdown(
            f"""
            <div class="matte-card">
                <div class="matte-label">Plan & Szenarien (Min +{min_profit_pct:.0f}%)</div>
                <div style="font-size:0.76rem; line-height:1.45; margin-top:4px;">
                    <b>{analysis.get("strategy_name", "-")}</b> • Erwartungswert: <b>{exp_r:+.2f} R</b><br>
                    Entry <b>{analysis.get("entry", 0.0)}</b> • SL <b>{analysis.get("stop_loss", 0.0)}</b> • TP <b>{analysis.get("target", 0.0)}</b><br>
                    <span style="color:#34d399;">● Ziel (+{min_profit_pct:.0f}%):</span> {z.get("price")} ({z.get("probability_pct")}%)<br>
                    <span style="color:#fbbf24;">● Offen:</span> {o.get("price")} ({o.get("probability_pct")}%)<br>
                    <span style="color:#f87171;">● Stopp:</span> {s.get("price")} ({s.get("probability_pct")}%)
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with mid_col:
        render_rotating_particle_sphere(
            status=st.session_state.hud_status,
            ticker=st.session_state.selected_ticker,
            score=float(analysis.get("score", 50.0)),
            is_speaking=bool(st.session_state.is_speaking),
        )

        s1, s2, s3 = st.columns([1.0, 1.5, 1.0])
        with s1:
            cats = dm.get_available_categories()
            c_idx = cats.index(st.session_state.selected_category) if st.session_state.selected_category in cats else 0
            picked_cat = st.selectbox("Klasse", cats, index=c_idx, key="mid_cat")
        with s2:
            q_val = st.text_input("Suche (Komma)", placeholder="MU, NVDA, AAPL, BTC-USD...", key="mid_q")
        with s3:
            limit_opts = [10, 25, 50, 100, 250, 950]
            cur_lim = st.session_state.asset_check_limit if st.session_state.asset_check_limit in limit_opts else 10
            picked_lim = st.selectbox("Anzahl prüfen", limit_opts, index=limit_opts.index(cur_lim), key="mid_limit")
            st.session_state.asset_check_limit = picked_lim

        comma_list = _parse_comma_tickers(q_val)
        if comma_list:
            st.session_state.selected_batch_tickers = comma_list[: int(picked_lim)]
            first_sym = st.session_state.selected_batch_tickers[0]
            if first_sym != st.session_state.selected_ticker:
                st.session_state.selected_ticker = first_sym
                st.session_state.selected_name = first_sym
                st.session_state.selected_category = picked_cat
                st.rerun()
        elif picked_cat != st.session_state.selected_category:
            cat_df = dm.load_tickers(picked_cat, exclude_placeholders=True).head(int(picked_lim))
            if not cat_df.empty:
                r0 = cat_df.iloc[0]
                st.session_state.selected_category = picked_cat
                st.session_state.selected_ticker = str(r0["ticker"])
                st.session_state.selected_name = str(r0["name"])
                st.session_state.selected_batch_tickers = cat_df["ticker"].tolist()
                add_log(f"Klasse gewechselt auf {picked_cat} ({len(cat_df)} Assets).")
                st.rerun()

        st.markdown('<div class="matte-card" style="margin-top:8px;"><div class="matte-label">Mindest-Gewinnziel per Knopf (Standard min. 10 %)</div>', unsafe_allow_html=True)
        p_cols = st.columns(4)
        for idx_p, p_lbl in enumerate(["10 %", "15 %", "25 %", "Individuell"]):
            with p_cols[idx_p]:
                is_act = st.session_state.min_profit_preset == p_lbl
                if st.button(p_lbl, key=f"profit_btn_{p_lbl}", width="stretch", type="primary" if is_act else "secondary"):
                    st.session_state.min_profit_preset = p_lbl
                    if p_lbl in MIN_PROFIT_PRESETS:
                        st.session_state.custom_min_profit_pct = float(MIN_PROFIT_PRESETS[p_lbl])
                    st.rerun()

        if st.session_state.min_profit_preset == "Individuell":
            cust_val = st.number_input(
                "Eigenes Mindest-Gewinnziel (%)",
                min_value=10.0,
                max_value=200.0,
                value=max(10.0, float(st.session_state.custom_min_profit_pct)),
                step=1.0,
                key="cust_profit_input",
            )
            if float(cust_val) != float(st.session_state.custom_min_profit_pct):
                st.session_state.custom_min_profit_pct = float(cust_val)
                st.rerun()

        st.caption(
            f"Aktives Fokus-Asset: **{st.session_state.selected_ticker}** ({st.session_state.selected_category}) • "
            f"Gewinnziel: **+{min_profit_pct:.0f} %** • Scan-Anzahl: **{st.session_state.asset_check_limit}** Assets"
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
        h_info = analysis.get("halal", {})
        is_h = bool(h_info.get("is_halal", False))
        h_tag = '<span class="pill-halal">AAOIFI KONFORM</span>' if is_h else '<span class="pill-nonhalal">NICHT KONFORM</span>'

        st.markdown(
            f"""
            <div class="matte-card">
                <div class="matte-label">Halal-Status (AAOIFI)</div>
                <div style="margin:5px 0;">{h_tag} <b style="font-size:0.78rem;">{h_info.get("status", "-")}</b></div>
                <div style="font-size:0.75rem; color:#9ca3af;">{h_info.get("reason", "")}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="matte-card"><div class="matte-label">Schneller Turbo-Scan</div>', unsafe_allow_html=True)
        scan_area = st.selectbox(
            "Bereich",
            ["Alle Bereiche (gemischt)", "Auswahl / Suche (Komma)"] + dm.get_available_categories(),
            index=0,
        )
        scan_halal_only = st.checkbox("Nur Halal-konforme Assets", value=False)
        scan_use_news = st.checkbox("Markt- & Aktien-News einbeziehen", value=False)
        scan_min_rr = st.slider("Mindest-CRV", min_value=2.0, max_value=5.0, value=2.0, step=0.5)
        scan_action_filter = st.selectbox("Aktion", ["ALLE", "JETZT", "ABWARTEN", "MEIDEN"], index=0)

        if st.button("Turbo-Scan starten", width="stretch", type="primary"):
            set_hud_status("Scan läuft")
            max_n = int(st.session_state.asset_check_limit)
            comma_tickers = _parse_comma_tickers(st.session_state.get("mid_q", ""))

            if scan_area == "Auswahl / Suche (Komma)" and comma_tickers:
                t_df = pd.DataFrame(
                    [{"ticker": t, "name": t, "category": st.session_state.selected_category} for t in comma_tickers[:max_n]]
                )
            elif scan_area == "Auswahl / Suche (Komma)":
                batch_syms = [t for t in st.session_state.selected_batch_tickers if not is_placeholder_ticker(t)]
                if not batch_syms:
                    batch_syms = dm.load_tickers(st.session_state.selected_category, exclude_placeholders=True)["ticker"].head(max_n).tolist()
                t_df = pd.DataFrame(
                    [{"ticker": t, "name": t, "category": st.session_state.selected_category} for t in batch_syms[:max_n]]
                )
            elif scan_area == "Alle Bereiche (gemischt)":
                t_df = dm.load_tickers(None, exclude_placeholders=True).head(max_n)
            else:
                t_df = dm.load_tickers(scan_area, exclude_placeholders=True).head(max_n)

            prog = st.progress(0.0, text=f"Turbo-Scan lädt {len(t_df)} Assets...")

            def _p_cb(v: float) -> None:
                prog.progress(min(1.0, float(v)), text=f"Turbo-Scan läuft... {int(v * 100)}%")

            h_map = dm.get_bulk_history(
                t_df["ticker"].tolist(),
                period="1y",
                interval="1d",
                progress_callback=_p_cb,
            )
            halal_map = dm.check_halal_bulk(t_df, fast_mode=True)
            st.session_state.halal_cache_map.update(halal_map)

            news_map: Dict[str, Dict[str, Any]] = {}
            if scan_use_news:
                pairs = [
                    (str(r.get("ticker", "")), str(r.get("category", "Aktien")))
                    for r in t_df.to_dict(orient="records")
                ]
                news_map = _build_news_map_fast(pairs, max_assets=min(6, len(pairs)))

            raw_res = st.session_state.se.run_turbo_scan(
                t_df,
                h_map,
                halal_map=halal_map,
                news_map=news_map,
                only_halal=scan_halal_only,
                min_rr=scan_min_rr,
                action_filter=scan_action_filter,
            )
            res = [apply_profit_target_to_analysis(item, min_profit_pct=min_profit_pct, min_rr=scan_min_rr) for item in raw_res]
            prog.empty()
            st.session_state.scan_results = res
            if res:
                top_item = res[0]
                st.session_state.selected_ticker = top_item["ticker"]
                st.session_state.selected_category = top_item["category"]
                st.session_state.selected_name = top_item["name"]
            st.session_state.last_scan_info = f"{len(res)} Empfehlungen aus {len(t_df)} geprüften Assets."
            add_log(f"Turbo-Scan fertig: {st.session_state.last_scan_info}")
            set_hud_status("Bereit")
            st.rerun()

        st.caption(st.session_state.last_scan_info)
        st.markdown("</div>", unsafe_allow_html=True)

        if st.session_state.scan_results:
            st.markdown('<div class="matte-card"><div class="matte-label">Scan-Empfehlungen</div>', unsafe_allow_html=True)
            for idx_r, r_item in enumerate(st.session_state.scan_results[:6]):
                r_adj = apply_profit_target_to_analysis(r_item, min_profit_pct=min_profit_pct, min_rr=2.0)
                st.markdown(
                    f"""
                    <div style="border-bottom:1px solid rgba(255,255,255,0.07); padding:6px 0; font-size:0.76rem;">
                        <b>{r_adj['ticker']}</b> {render_action_pill(r_adj['action_code'])}<br>
                        <span style="color:#9ca3af;">{r_adj['strategy_name']} • CRV {r_adj['rr_ratio']}:1 • WR {r_adj['winrate_pct']}% • Ziel +{min_profit_pct:.0f}%</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(f"Fokus setzen: {r_adj['ticker']}", key=f"cbtn_{idx_r}_{r_adj['ticker']}", width="stretch"):
                    st.session_state.selected_ticker = r_adj["ticker"]
                    st.session_state.selected_category = r_adj["category"]
                    st.session_state.selected_name = r_adj["name"]
                    st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)

    b_left, b_right = st.columns([2.0, 1.2], gap="medium")

    with b_left:
        st.markdown('<div class="matte-card"><div class="matte-label">Multi-Chart, Szenarien & Chart-Bild-Analyser</div>', unsafe_allow_html=True)
        c_a, c_b, c_c = st.columns([1.2, 1.1, 1.0])
        with c_a:
            ctypes = ["Kerzen", "Linie", "Balken"]
            ci = ctypes.index(st.session_state.chart_type) if st.session_state.chart_type in ctypes else 0
            nc = st.radio("Chart-Typ", ctypes, index=ci, horizontal=True)
            if nc != st.session_state.chart_type:
                st.session_state.chart_type = nc
                st.rerun()
        with c_b:
            tf_keys = list(TIMEFRAME_OPTIONS.keys())
            ti = tf_keys.index(st.session_state.timeframe_label) if st.session_state.timeframe_label in tf_keys else 4
            ntf = st.selectbox("Zeitraum", tf_keys, index=ti)
            if ntf != st.session_state.timeframe_label:
                st.session_state.timeframe_label = ntf
                st.rerun()
        with c_c:
            st.metric(
                label=f"{analysis.get('ticker')} Kurs",
                value=f"{analysis.get('last_price', 0.0)}",
                delta=f"{analysis.get('change_1d_pct', 0.0):+.2f} %",
            )

        st.plotly_chart(
            build_price_chart(
                df_hist,
                st.session_state.selected_ticker,
                st.session_state.chart_type,
                st.session_state.timeframe_label,
                analysis,
            ),
            width="stretch",
        )

        st.markdown('<div class="matte-card" style="margin-top:8px;"><div class="matte-label">Chart-Bild-Analyser (Screenshot hochladen)</div>', unsafe_allow_html=True)
        uploaded_chart = st.file_uploader(
            "Chart-Screenshot auswählen (PNG, JPG, WEBP)",
            type=["png", "jpg", "jpeg", "webp"],
            key="chart_img_uploader",
        )
        if uploaded_chart is not None:
            pil_chart = Image.open(uploaded_chart).convert("RGB")
            st.image(pil_chart, caption=f"Hochgeladener Chart ({st.session_state.selected_ticker})", width="stretch")
            if st.button("Chart-Bild analysieren", key="btn_analyze_chart_img", type="primary", width="stretch"):
                set_hud_status("Scan läuft")
                vision_txt = analyze_chart_image_with_ai(
                    pil_img=pil_chart,
                    ticker=st.session_state.selected_ticker,
                    min_profit_pct=min_profit_pct,
                )
                st.session_state.chart_vision_result = vision_txt
                add_log(f"Chart-Bild-Analyse für {st.session_state.selected_ticker} durchgeführt.")
                set_hud_status("Bereit")
                st.rerun()

        if st.session_state.chart_vision_result:
            st.markdown(st.session_state.chart_vision_result)
        st.markdown("</div>", unsafe_allow_html=True)

        tab_ind, tab_cmp = st.tabs(["RSI & Volumen Chart", "Multi-Asset Vergleichschart"])
        with tab_ind:
            st.plotly_chart(build_indicator_subchart(df_hist, st.session_state.selected_ticker), width="stretch")
        with tab_cmp:
            cmp_syms = [st.session_state.selected_ticker] + [
                r["ticker"] for r in st.session_state.scan_results[:3] if r["ticker"] != st.session_state.selected_ticker
            ]
            if len(cmp_syms) == 1:
                cmp_syms.extend(["NVDA", "BTC-USD", "GC=F"])
            p_cmp, i_cmp = TIMEFRAME_OPTIONS.get(st.session_state.timeframe_label, ("1y", "1d"))
            st.plotly_chart(build_comparison_chart(dm, cmp_syms, p_cmp, i_cmp), width="stretch")

        st.markdown("</div>", unsafe_allow_html=True)

    with b_right:
        st.markdown('<div class="matte-card"><div class="matte-label">JARVIS Stimme & Live-Chat (Herzschlag-Kugel)</div>', unsafe_allow_html=True)
        v_c1, v_c2 = st.columns([1.2, 1.0])
        with v_c1:
            st.session_state.voice_enabled = st.toggle("Stimme aktiv", value=st.session_state.voice_enabled)
        with v_c2:
            if st.button("Empfehlung vorlesen", width="stretch"):
                summary_speech = (
                    f"Empfehlung für {analysis.get('name', st.session_state.selected_ticker)}: "
                    f"{analysis.get('action_label', 'Abwarten')}. Mindestziel plus {min_profit_pct:.0f} Prozent. "
                    f"{analysis.get('action_reason', '')}"
                )
                speak_german(summary_speech)
                st.rerun()

        if st.session_state.is_speaking:
            if st.button("Herzschlag / Sprechen beenden", width="stretch"):
                st.session_state.is_speaking = False
                set_hud_status("Bereit")
                st.rerun()

        a_in = st.audio_input("Spracheingabe")
        if a_in is not None:
            set_hud_status("Zuhören")
            add_log("Spracheingabe empfangen.")

        for msg in st.session_state.chat_history[-6:]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        p_in = st.chat_input("Frag Jarvis zu Chart, Ziel, CRV, Halal, News oder Allgemeines...")
        if p_in:
            st.session_state.chat_history.append({"role": "user", "content": p_in})
            ans = answer_live_chat(p_in, analysis)
            st.session_state.chat_history.append({"role": "assistant", "content": ans})
            if st.session_state.voice_enabled:
                speak_german(ans.replace("*", "").replace("#", "").replace("-", " "))
            st.rerun()

        if st.session_state.last_audio_b64:
            st.audio(f"data:audio/mp3;base64,{st.session_state.last_audio_b64}", format="audio/mp3", autoplay=True)

        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="matte-card"><div class="matte-label">Markt-, Welt- & Asset-Nachrichten (Live-Feed mit Bildern)</div>', unsafe_allow_html=True)
    news_tab1, news_tab2 = st.tabs([f"News zu {analysis.get('name', st.session_state.selected_ticker)}", "Allgemeine Markt- & Weltnachrichten"])

    def _render_news_grid(cards: List[Dict[str, str]]) -> None:
        if not cards:
            st.info("Aktuell keine Nachrichten verfügbar.")
            return
        cols = st.columns(3, gap="medium")
        for idx_n, card in enumerate(cards[:6]):
            with cols[idx_n % 3]:
                img_url = card.get("image", "")
                title = card.get("title", "")
                summary = card.get("summary", "")
                src = card.get("source", "")
                pub = card.get("published", "")
                link = card.get("link", "")
                link_html = f"<a href='{link}' target='_blank' style='color:#38bdf8; text-decoration:none; font-weight:600;'>Artikel öffnen →</a>" if link else ""
                st.markdown(
                    f"""
                    <div class="news-card">
                        <img src="{img_url}" alt="News Bild" />
                        <div class="news-card-body">
                            <div class="news-card-title">{title}</div>
                            <div class="news-card-summary">{summary}</div>
                            <div class="news-card-meta">{src} • {pub} &nbsp; {link_html}</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with news_tab1:
        _render_news_grid(analysis.get("news_cards", []))
    with news_tab2:
        _render_news_grid(analysis.get("market_news_cards", []))

    st.markdown("</div>", unsafe_allow_html=True)


def render_terminal_page() -> None:
    dm: DataManager = st.session_state.dm
    stats = dm.get_universe_stats()
    scan_res = st.session_state.scan_results

    t_top_l, t_top_r = st.columns([6, 1.3])
    with t_top_l:
        st.markdown("### JARVIS TERMINAL")
    with t_top_r:
        if st.button("Dashboard", width="stretch", type="primary"):
            st.session_state.active_page = "Dashboard"
            st.rerun()

    avg_wr = round(float(np.mean([r["winrate_pct"] for r in scan_res])), 1) if scan_res else 0.0
    m_cols = st.columns(4)
    m_cols[0].markdown(f'<div class="matte-card"><div class="matte-label">Assets</div><div class="matte-val">{stats.get("Gesamt", 0)}</div></div>', unsafe_allow_html=True)
    m_cols[1].markdown(f'<div class="matte-card"><div class="matte-label">Scan-Treffer</div><div class="matte-val">{len(scan_res)}</div></div>', unsafe_allow_html=True)
    m_cols[2].markdown(f'<div class="matte-card"><div class="matte-label">Ø Winrate (Real)</div><div class="matte-val">{avg_wr}%</div></div>', unsafe_allow_html=True)
    m_cols[3].markdown(f'<div class="matte-card"><div class="matte-label">Status</div><div class="matte-val">{st.session_state.hud_status}</div></div>', unsafe_allow_html=True)

    c_left, c_right = st.columns([1.5, 1.0], gap="medium")
    with c_left:
        st.markdown('<div class="matte-card"><div class="matte-label">System-Protokoll</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="matte-term">{"<br>".join(st.session_state.terminal_logs)}</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with c_right:
        st.markdown('<div class="matte-card"><div class="matte-label">Kommando</div>', unsafe_allow_html=True)
        cmd_txt = st.text_input("Befehl", placeholder="z. B. MU, NVDA, BTC-USD, news, reset")
        if st.button("Senden", width="stretch", type="primary"):
            cl = cmd_txt.strip().lower()
            if cl == "reset":
                st.session_state.terminal_logs = []
                add_log("Protokoll geleert.")
            elif cl == "news":
                for it in dm.get_german_news(query=st.session_state.selected_ticker, limit=3):
                    add_log(f"NEWS: {it['title']} ({it['source']})")
            elif cl:
                f_df = dm.search_assets(cl, limit=1)
                if not f_df.empty:
                    r0 = f_df.iloc[0]
                    st.session_state.selected_ticker = str(r0["ticker"])
                    st.session_state.selected_category = str(r0["category"])
                    st.session_state.selected_name = str(r0["name"])
                    st.session_state.active_page = "Dashboard"
                    add_log(f"Asset gesetzt auf {r0['ticker']}.")
            st.rerun()

        if st.button("Cache leeren", width="stretch"):
            dm.cache.clear()
            st.session_state.analysis_cache.clear()
            add_log("RAM- & Analyse-Cache geleert.")
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)


def main() -> None:
    inject_matte_black_css()
    if st.session_state.active_page == "Terminal":
        render_terminal_page()
    else:
        render_dashboard_page()


if __name__ == "__main__":
    main()