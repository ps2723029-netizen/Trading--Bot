"""
Trade Alert Agents - 5 एजेंटों की टीम जो वोट करके बताती है कि ट्रेड का टाइम आया या नहीं।
सिर्फ़ ALERT भेजता है, खुद कोई ट्रेड नहीं लेता।

एजेंट:
  1. Trend    : EMA9 / EMA21
  2. Momentum : RSI(14)
  3. MACD     : MACD लाइन vs सिग्नल लाइन
  4. Volume   : आम से ज़्यादा वॉल्यूम + कैंडल की दिशा (इंडेक्स में वॉल्यूम नहीं होता, तब वोट नहीं देता)
  5. Breakout : पिछले 20 कैंडल का हाई/लो टूटना
कोऑर्डिनेटर : वोट गिनता है
रिस्क एजेंट : ATR से स्टॉपलॉस और टारगेट निकालता है

चलाने के तरीके:
  python main.py          -> सामान्य मोड (सिर्फ़ मार्केट टाइम में, सिर्फ़ नया सिग्नल आने पर मैसेज)
  python main.py --test   -> टेस्ट मोड (कभी भी चलता है, हर एजेंट का वोट रिपोर्ट के रूप में भेजता है)
"""

import datetime as dt
import os
import sys

import pandas as pd
import requests

# ----------------------- सेटिंग्स (यहाँ बदलें) -----------------------
WATCHLIST = {
    "NIFTY 50": "^NSEI",
    "BANK NIFTY": "^NSEBANK",
    # शेयर जोड़ने हों तो ऐसे: "RELIANCE": "RELIANCE.NS",
}
INTERVAL = "5m"        # कैंडल का साइज़
PERIOD = "5d"          # कितना पुराना डेटा लेना है
MIN_VOTES = 3          # कम से कम कितने एजेंट एक दिशा में हों तो सिग्नल बने
ATR_SL = 1.5           # स्टॉपलॉस = एंट्री से 1.5 x ATR दूर
ATR_TARGET = 2.5       # टारगेट = एंट्री से 2.5 x ATR दूर
MAX_CANDLE_AGE_MIN = 15  # इससे पुराना डेटा हो तो सिग्नल नहीं भेजेंगे
# ---------------------------------------------------------------------

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


def market_open(now):
    if now.weekday() >= 5:
        return False
    open_t = now.replace(hour=9, minute=15, second=0, microsecond=0)
    close_t = now.replace(hour=15, minute=30, second=0, microsecond=0)
    return open_t <= now <= close_t


# ----------------------------- इंडिकेटर -----------------------------
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0)
    down = -d.clip(upper=0)
    rs = up.ewm(alpha=1 / n, adjust=False).mean() / down.ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + rs)


def atr(df, n=14):
    pc = df["Close"].shift()
    tr = pd.concat(
        [df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def add_indicators(df):
    d = df.copy()
    d["ema9"] = ema(d["Close"], 9)
    d["ema21"] = ema(d["Close"], 21)
    d["rsi"] = rsi(d["Close"])
    d["macd"] = ema(d["Close"], 12) - ema(d["Close"], 26)
    d["macd_sig"] = ema(d["macd"], 9)
    d["atr"] = atr(d)
    d["hh20"] = d["High"].rolling(20).max().shift(1)
    d["ll20"] = d["Low"].rolling(20).min().shift(1)
    d["vol_avg"] = d["Volume"].rolling(20).mean().shift(1)
    return d


# ------------------------------- एजेंट -------------------------------
# हर एजेंट (वोट, कारण) लौटाता है। वोट: +1 तेज़ी, -1 मंदी, 0 कोई राय नहीं।
def agent_trend(r):
    if r["ema9"] > r["ema21"] and r["Close"] > r["ema21"]:
        return 1, "Trend: EMA9 > EMA21 (ऊपर)"
    if r["ema9"] < r["ema21"] and r["Close"] < r["ema21"]:
        return -1, "Trend: EMA9 < EMA21 (नीचे)"
    return 0, "Trend: साफ़ नहीं"


def agent_momentum(r):
    v = r["rsi"]
    if v >= 55:
        return 1, f"Momentum: RSI {v:.0f} (मज़बूत)"
    if v <= 45:
        return -1, f"Momentum: RSI {v:.0f} (कमज़ोर)"
    return 0, f"Momentum: RSI {v:.0f} (बीच में)"


def agent_macd(r):
    if r["macd"] > r["macd_sig"] and r["macd"] > 0:
        return 1, "MACD: ऊपर"
    if r["macd"] < r["macd_sig"] and r["macd"] < 0:
        return -1, "MACD: नीचे"
    return 0, "MACD: साफ़ नहीं"


def agent_volume(r):
    va = r["vol_avg"]
    if pd.isna(va) or va <= 0:
        return 0, "Volume: डेटा नहीं (इंडेक्स)"
    if r["Volume"] > 1.5 * va:
        if r["Close"] > r["Open"]:
            return 1, "Volume: भारी खरीदारी"
        if r["Close"] < r["Open"]:
            return -1, "Volume: भारी बिकवाली"
    return 0, "Volume: आम"


def agent_breakout(r):
    if pd.notna(r["hh20"]) and r["Close"] > r["hh20"]:
        return 1, "Breakout: 20-कैंडल हाई के ऊपर"
    if pd.notna(r["ll20"]) and r["Close"] < r["ll20"]:
        return -1, "Breakout: 20-कैंडल लो के नीचे"
    return 0, "Breakout: रेंज के अंदर"


AGENTS = [agent_trend, agent_momentum, agent_macd, agent_volume, agent_breakout]


def coordinator(row):
    """सारे एजेंटों के वोट जोड़कर दिशा तय करता है।"""
    votes = [a(row) for a in AGENTS]
    score = sum(v for v, _ in votes)
    if score >= MIN_VOTES:
        direction = 1
    elif score <= -MIN_VOTES:
        direction = -1
    else:
        direction = 0
    return direction, score, [reason for _, reason in votes]


def risk_agent(row, direction):
    """स्टॉपलॉस/टारगेट तय करता है। बहुत सपाट मार्केट में सिग्नल रोक देता है।"""
    price = float(row["Close"])
    a = float(row["atr"])
    if price <= 0 or a / price < 0.0002:
        return None
    sl = price - direction * ATR_SL * a
    tgt = price + direction * ATR_TARGET * a
    return {"entry": price, "sl": sl, "target": tgt, "rr": ATR_TARGET / ATR_SL}


# ------------------------------ डेटा/मैसेज ------------------------------
def fetch(symbol):
    import yfinance as yf

    df = yf.Ticker(symbol).history(period=PERIOD, interval=INTERVAL)
    return df.dropna(subset=["Close"])


def analyse(name, symbol, now, df=None):
    if df is None:
        df = fetch(symbol)
    if df is None or len(df) < 40:
        return None
    # चालू (अधूरी) कैंडल हटाओ ताकि सिर्फ़ पूरी हो चुकी कैंडल पर फ़ैसला हो
    if market_open(now):
        df = df.iloc[:-1]
    d = add_indicators(df)
    last, prev = d.iloc[-1], d.iloc[-2]
    dir_now, score, reasons = coordinator(last)
    dir_prev, _, _ = coordinator(prev)
    age_min = None
    try:
        age_min = (now - d.index[-1].to_pydatetime()).total_seconds() / 60
    except Exception:
        pass
    return {
        "name": name,
        "time": d.index[-1],
        "dir_now": dir_now,
        "dir_prev": dir_prev,
        "score": score,
        "reasons": reasons,
        "risk": risk_agent(last, dir_now) if dir_now else None,
        "age_min": age_min,
    }


def signal_text(res):
    side = "BUY / CALL (CE) तरफ़ 📈" if res["dir_now"] == 1 else "SELL / PUT (PE) तरफ़ 📉"
    rk = res["risk"]
    lines = [
        f"🚨 ट्रेड का टाइम: {res['name']}",
        f"दिशा: {side}",
        f"वोट: {abs(res['score'])}/{len(AGENTS)} एजेंट सहमत",
        "",
        f"एंट्री (लगभग): {rk['entry']:.2f}",
        f"स्टॉपलॉस: {rk['sl']:.2f}",
        f"टारगेट: {rk['target']:.2f}",
        f"रिस्क:रिवॉर्ड = 1:{rk['rr']:.1f}",
        "",
        "कारण:",
    ] + [f"• {r}" for r in res["reasons"]]
    lines += ["", "⚠️ यह सिर्फ़ अलर्ट है, सलाह नहीं। ट्रेड अपने विवेक से लें।"]
    return "\n".join(lines)


def test_text(res):
    d = {1: "तेज़ी", -1: "मंदी", 0: "कोई सिग्नल नहीं"}[res["dir_now"]]
    lines = [
        f"🧪 टेस्ट रिपोर्ट: {res['name']}",
        f"आख़िरी कैंडल: {res['time']}",
        f"स्कोर: {res['score']:+d} -> {d}",
        "",
    ] + [f"• {r}" for r in res["reasons"]]
    if res["risk"]:
        rk = res["risk"]
        lines += ["", f"SL {rk['sl']:.2f} | टारगेट {rk['target']:.2f}"]
    return "\n".join(lines)


def send(text):
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print(text)
        print("\n[TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID सेट नहीं हैं, इसलिए सिर्फ़ प्रिंट हुआ]")
        return False
    r = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={"chat_id": chat, "text": text},
        timeout=20,
    )
    print("Telegram:", r.status_code, r.text[:200])
    return r.ok


def main():
    test = "--test" in sys.argv
    now = dt.datetime.now(IST)

    if not test and not market_open(now):
        print("मार्केट बंद है, कुछ नहीं करना।", now)
        return

    if test:
        if not send("✅ ट्रेड अलर्ट एजेंट चालू हैं। नीचे टेस्ट रिपोर्ट आ रही है।"):
            sys.exit(1)

    for name, symbol in WATCHLIST.items():
        try:
            res = analyse(name, symbol, now)
        except Exception as e:  # एक सिंबल फ़ेल हो तो बाकी चलते रहें
            print(f"{name}: गड़बड़ {e}")
            continue
        if res is None:
            print(f"{name}: डेटा नहीं मिला")
            continue

        if test:
            send(test_text(res))
            continue

        fresh = res["age_min"] is None or res["age_min"] <= MAX_CANDLE_AGE_MIN
        is_new = res["dir_now"] != 0 and res["dir_now"] != res["dir_prev"]
        if is_new and fresh and res["risk"]:
            send(signal_text(res))
        else:
            print(f"{name}: नया सिग्नल नहीं (स्कोर {res['score']:+d})")


if __name__ == "__main__":
    main()
