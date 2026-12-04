import streamlit as st
import yfinance as yf
import pandas as pd
import requests
import smtplib
from email.mime.text import MIMEText
from io import StringIO
from groq import Groq
import plotly.graph_objects as go

# ==========================================
# SEITEN-KONFIGURATION & DARK-MODE DESIGN
# ==========================================
st.set_page_config(page_title="Halal Trading Terminal", page_icon="📈", layout="wide")

st.markdown("""
<style>
    .stApp { background-color: #0B0F19; }
    div[data-testid="stMetric"] {
        background: rgba(17, 24, 39, 0.8);
        border: 1px solid rgba(255, 255, 255, 0.08);
        padding: 16px;
        border-radius: 12px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
    }
    .stButton>button {
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.2s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 14px rgba(16, 185, 129, 0.35);
    }
    .analysis-box {
        background: rgba(17, 24, 39, 0.9);
        border-left: 4px solid #10B981;
        padding: 20px;
        border-radius: 10px;
        margin-top: 15px;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# GROQ CLIENT & AKTUELLES MODELL
# ==========================================
api_key = st.secrets.get("GROQ_API_KEY", "")
if not api_key:
    api_key = st.sidebar.text_input("🔑 Groq API-Key eingeben", type="password")

@st.cache_data(ttl=3600)
def get_best_groq_model(_key):
    client = Groq(api_key=_key)
    models = [
        m.id for m in client.models.list().data
        if not any(x in m.id.lower() for x in ["whisper", "guard", "tts", "embed"])
    ]
    return next((m for m in models if "llama-4" in m or "70b" in m or "qwen" in m), models[0])

# ==========================================
# GMAIL-VERSAND FUNKTION
# ==========================================
def send_gmail(subject, body):
    sender = st.secrets.get("GMAIL_ADDRESS", "")
    password = st.secrets.get("GMAIL_APP_PASSWORD", "")
    if not sender or not password:
        st.warning("Gmail ist noch nicht in den Streamlit Secrets eingerichtet.")
        return
    msg = MIMEText(body, "plain", "utf-8")
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = sender
    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(sender, password)
        server.send_message(msg)
    st.toast("📧 Analyse wurde an dein Gmail-Postfach gesendet!", icon="✅")

# ==========================================
# HALAL-PRÜFER (AAOIFI)
# ==========================================
def check_halal_aaoifi(ticker_symbol):
    try:
        stock = yf.Ticker(ticker_symbol)
        info = stock.info
        haram_keywords = [
            "bank", "insurance", "financial", "gambling", "casino", "credit",
            "alcohol", "tobacco", "brewers", "distillers", "weapons", "defense",
            "aerospace", "entertainment", "resorts", "wineries"
        ]
        sector = str(info.get("sector", "")).lower()
        industry = str(info.get("industry", "")).lower()
        if any(w in sector or w in industry for w in haram_keywords):
            return False, f"Branche ({info.get('industry')})"

        market_cap = info.get("marketCap")
        total_debt = info.get("totalDebt")
        if not market_cap or total_debt is None:
            return False, "Bilanzdaten fehlen"

        debt_ratio = (total_debt / market_cap) * 100
        if debt_ratio >= 30.0:
            return False, f"Schulden {debt_ratio:.1f}% >= 30%"

        income_stmt = stock.financials
        zins_text = "Zinsen n.v."
        if not income_stmt.empty:
            rev = income_stmt.loc["Total Revenue"].iloc[0] if "Total Revenue" in income_stmt.index else None
            inc = income_stmt.loc["Interest Income"].iloc[0] if "Interest Income" in income_stmt.index else 0
            if rev and pd.notna(inc) and rev > 0:
                zins_ratio = (abs(inc) / rev) * 100
                if zins_ratio >= 5.0:
                    return False, f"Zinserträge {zins_ratio:.1f}% >= 5%"
                zins_text = f"Zinsen {zins_ratio:.1f}%"

        return True, f"Schulden {debt_ratio:.1f}% | {zins_text}"
    except Exception:
        return False, "Fehler beim Laden"

# ==========================================
# INTERAKTIVER DARK-MODE CHART
# ==========================================
def plot_chart(df, ticker):
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name=ticker,
        increasing_line_color="#10B981", decreasing_line_color="#EF4444"
    ))
    fig.add_trace(go.Scatter(x=df.index, y=df["EMA50"], line=dict(color="#3B82F6", width=1.5), name="EMA 50"))
    fig.add_trace(go.Scatter(x=df.index, y=df["EMA200"], line=dict(color="#F59E0B", width=1.5), name="EMA 200"))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B0F19",
        plot_bgcolor="#111827",
        height=420,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis_rangeslider_visible=False
    )
    return fig

# ==========================================
# HEADER & NAVIGATION
# ==========================================
st.title("📈 Halal AI Trading Terminal")
st.caption("AAOIFI-konformer Aktien-Analyst & 540+ Aktien Mega-Scanner")

tab1, tab2 = st.tabs(["🔍 Einzel-Aktie prüfen", "🚀 Mega-Scanner (540+ Aktien)"])

# ==========================================
# TAB 1: EINZEL-AKTIE
# ==========================================
with tab1:
    col_in, col_btn = st.columns([4, 1])
    with col_in:
        ticker_input = st.text_input("Aktien-Kürzel eingeben (z. B. NVDA, AAPL, SAP.DE)", value="NVDA").upper().strip()
    with col_btn:
        st.write("")
        st.write("")
        start_single = st.button("Analysieren", type="primary", use_container_width=True)

    if start_single and ticker_input:
        if not api_key:
            st.error("Bitte erst Groq API-Key in den Secrets oder links in der Sidebar eintragen.")
        else:
            with st.status(f"Prüfe {ticker_input}...", expanded=True) as status:
                st.write("🕌 Führe AAOIFI Halal-Check durch...")
                is_halal, halal_grund = check_halal_aaoifi(ticker_input)

                st.write("📊 Lade Kursdaten & Indikatoren...")
                df = yf.download(ticker_input, period="1y", interval="1d", progress=False, auto_adjust=True)
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)

                if df.empty or len(df) < 50:
                    status.update(label="Aktie nicht gefunden!", state="error")
                else:
                    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
                    df["EMA200"] = df["Close"].ewm(span=200, adjust=False).mean()
                    delta = df["Close"].diff()
                    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
                    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
                    df["RSI"] = 100 - (100 / (1 + gain / loss))

                    latest = df.iloc[-1]
                    week_change = ((latest["Close"] - df.iloc[-6]["Close"]) / df.iloc[-6]["Close"]) * 100
                    status.update(label="Daten geladen!", state="complete", expanded=False)

                    # Kennzahlen-Karten
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Aktueller Kurs", f"{latest['Close']:.2f}", f"{week_change:+.2f}% (1W)")
                    c2.metric("RSI (14)", f"{latest['RSI']:.1f}")
                    c3.metric("EMA 50 / 200", f"{latest['EMA50']:.1f} / {latest['EMA200']:.1f}")
                    c4.metric("Halal-Status", "✅ HALAL" if is_halal else "❌ HARAM", halal_grund)

                    # Interaktiver Chart
                    st.plotly_chart(plot_chart(df.tail(120), ticker_input), use_container_width=True)

                    if not is_halal:
                        st.error(f"⛔ Keine KI-Analyse: {ticker_input} erfüllt den AAOIFI-Standard nicht ({halal_grund}).")
                    else:
                        with st.spinner("🤖 KI-Analyst erstellt Handelsplan..."):
                            client = Groq(api_key=api_key)
                            modell = get_best_groq_model(api_key)
                            prompt = f"""
                            Analysiere die Halal-geprüfte Aktie {ticker_input} auf Deutsch (knackige Stichpunkte):
                            Kurs: {latest['Close']:.2f}, 1W: {week_change:+.2f}%, EMA50: {latest['EMA50']:.2f}, EMA200: {latest['EMA200']:.2f}, RSI: {latest['RSI']:.1f}, Halal: {halal_grund}.
                            Gib klar an:
                            - Entscheidung: JETZT KAUFEN, ABWARTEN oder FINGER WEG
                            - Einstiegsbereich, Kursziel, Stop-Loss & CRV-Berechnung (mindestens 2:1)
                            - Kurze Begründung.
                            """
                            res = client.chat.completions.create(
                                model=modell,
                                messages=[{"role": "user", "content": prompt}],
                                temperature=0.2
                            )
                            analyse = res.choices[0].message.content
                            st.session_state["last_analysis"] = (f"Aktien-Analyse: {ticker_input}", analyse)
                            st.markdown(f"<div class='analysis-box'>{analyse}</div>", unsafe_allow_html=True)

    if "last_analysis" in st.session_state:
        if st.button("📧 Letzte Analyse an mein Gmail senden"):
            send_gmail(*st.session_state["last_analysis"])

# ==========================================
# TAB 2: MEGA-SCANNER (540+ AKTIEN)
# ==========================================
with tab2:
    st.write("Scannt vollautomatisch den kompletten **S&P 500 + DAX 40** (~540 Aktien), filtert starke Aufwärtstrends, prüft auf **AAOIFI-Halal** und wählt die **Top 3 Trades**.")
    if st.button("🚀 Mega-Scanner starten (ca. 60 Sek.)", type="primary"):
        if not api_key:
            st.error("Bitte erst Groq API-Key eintragen.")
        else:
            progress = st.progress(0, text="Lade Aktien-Listen (S&P 500 + DAX)...")
            headers = {"User-Agent": "Mozilla/5.0"}
            tickers = [
                "ADS.DE", "AIR.DE", "ALV.DE", "BAS.DE", "BAYN.DE", "BEI.DE", "BMW.DE",
                "BNR.DE", "CBK.DE", "CON.DE", "1COV.DE", "DTG.DE", "DBK.DE", "DB1.DE",
                "DHL.DE", "DTE.DE", "EOAN.DE", "FRE.DE", "HNR1.DE", "HEI.DE", "HEN3.DE",
                "IFX.DE", "MBG.DE", "MRK.DE", "MTX.DE", "MUV2.DE", "P911.DE", "PAH3.DE",
                "QIA.DE", "RHM.DE", "RWE.DE", "SAP.DE", "SRT3.DE", "SIE.DE", "ENR.DE",
                "SHL.DE", "SY1.DE", "VOW3.DE", "VNA.DE", "ZAL.DE"
            ]
            try:
                html_sp = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", headers=headers, timeout=15).text
                sp500 = pd.read_html(StringIO(html_sp))[0]
                tickers = [str(t).replace(".", "-") for t in sp500["Symbol"].tolist()] + tickers
            except Exception:
                pass
            tickers = list(dict.fromkeys(tickers))

            tech_kandidaten = []
            chunk_size = 100
            total_chunks = (len(tickers) - 1) // chunk_size + 1

            for idx, i in enumerate(range(0, len(tickers), chunk_size)):
                batch = tickers[i:i + chunk_size]
                progress.progress(int((idx / total_chunks) * 60), text=f"Scanne Kursdaten Paket {idx+1}/{total_chunks}...")
                try:
                    raw = yf.download(batch, period="1y", interval="1d", group_by="ticker", auto_adjust=True, progress=False, threads=True)
                except Exception:
                    continue

                for t in batch:
                    try:
                        df = raw[t].dropna() if len(batch) > 1 else raw.dropna()
                        if len(df) < 200:
                            continue
                        df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
                        df["EMA200"] = df["Close"].ewm(span=200, adjust=False).mean()
                        delta = df["Close"].diff()
                        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
                        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
                        df["RSI"] = 100 - (100 / (1 + gain / loss))

                        latest = df.iloc[-1]
                        preis, ema50, ema200, rsi = float(latest["Close"]), float(latest["EMA50"]), float(latest["EMA200"]), float(latest["RSI"])
                        w_chg = ((preis - float(df.iloc[-6]["Close"])) / float(df.iloc[-6]["Close"])) * 100
                        m_chg = ((preis - float(df.iloc[-22]["Close"])) / float(df.iloc[-22]["Close"])) * 100

                        if preis > ema50 and ema50 > ema200 and 40 <= rsi <= 68 and w_chg > 0:
                            score = w_chg * 1.5 + m_chg * 0.5 - abs(rsi - 58) * 0.15
                            tech_kandidaten.append({
                                "Ticker": t, "Kurs": round(preis, 2), "1W %": round(w_chg, 2),
                                "1M %": round(m_chg, 2), "RSI": round(rsi, 1),
                                "EMA50": round(ema50, 2), "EMA200": round(ema200, 2), "score": score
                            })
                    except Exception:
                        continue

            tech_kandidaten.sort(key=lambda x: x["score"], reverse=True)
            top_tech = tech_kandidaten[:25]

            halal_top = []
            for idx, k in enumerate(top_tech):
                progress.progress(60 + int((idx / max(len(top_tech), 1)) * 30), text=f"AAOIFI Halal-Check ({idx+1}/{len(top_tech)}): {k['Ticker']}...")
                ok, grund = check_halal_aaoifi(k["Ticker"])
                if ok:
                    k["Halal-Info"] = grund
                    del k["score"]
                    halal_top.append(k)

            progress.progress(95, text="🤖 KI wählt die Top 3 Trades aus...")
            if not halal_top:
                progress.empty()
                st.warning("Heute hat kein Top-Kandidat den strengen Halal-Check bestanden.")
            else:
                st.subheader(f"✅ {len(halal_top)} Halal-Top-Kandidaten gefunden")
                st.dataframe(
                    pd.DataFrame(halal_top),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "1W %": st.column_config.NumberColumn(format="%+.2f %%"),
                        "1M %": st.column_config.NumberColumn(format="%+.2f %%"),
                        "RSI": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f")
                    }
                )

                client = Groq(api_key=api_key)
                modell = get_best_groq_model(api_key)
                prompt = f"""
                Du bist ein strenger Aktienanalyst. Aus 540+ Aktien haben diese {len(halal_top)} den Trend-Filter UND den AAOIFI-Halal-Check bestanden:
                {halal_top}
                Wähle die **3 besten Aktien** für die nächste Woche aus. Gib für jede einen knackigen Handelsplan auf Deutsch (Stichpunkte):
                - Entscheidung: JETZT KAUFEN oder ABWARTEN
                - Einstiegsbereich, Kursziel, Stop-Loss & CRV (mindestens 2:1)
                - Kurze Begründung + klares Fazit für Platz 1.
                """
                res = client.chat.completions.create(
                    model=modell,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2
                )
                progress.empty()
                st.toast("🔥 Mega-Scan abgeschlossen!", icon="🚀")
                st.markdown(f"<div class='analysis-box'>{res.choices[0].message.content}</div>", unsafe_allow_html=True)
                st.session_state["last_analysis"] = ("Mega-Scanner Top 3 Halal-Aktien", res.choices[0].message.content)
