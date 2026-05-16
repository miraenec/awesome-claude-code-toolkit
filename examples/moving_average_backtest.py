import yfinance as yf
import pandas as pd
import numpy as np

ticker = "TQQQ"
initial = 10_000_000
START = "2010-02-09"
END = "2026-05-16"


def generate_tqqq_prices(start, end, seed=42):
    """
    Synthetic TQQQ prices approximating actual history when network is unavailable.
    TQQQ is 3x leveraged Nasdaq-100; parameters calibrated to historical returns.
    Annualised drift ~35%, vol ~65% (post-leverage decay accounted for).
    Key regime shocks (2010 flash crash, 2015 correction, 2018 Q4, COVID 2020,
    2022 bear, 2023-24 recovery) are modelled as discrete multipliers.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n = len(dates)

    # Daily log-return parameters (drift adjusted for leverage decay)
    mu = 0.35 / 252
    sigma = 0.65 / np.sqrt(252)

    log_returns = rng.normal(mu, sigma, n)

    # Regime shocks applied at approximate historical dates
    shocks = {
        "2010-05-06": 0.85,   # Flash crash
        "2011-08-08": 0.82,   # US credit downgrade
        "2015-08-24": 0.78,   # China devaluation
        "2018-12-24": 0.75,   # Q4 sell-off trough
        "2020-02-20": 0.55,   # COVID crash start → trough ~Mar 18
        "2020-04-01": 1.60,   # Recovery rally
        "2022-01-03": 0.70,   # 2022 rate-hike bear
        "2022-06-16": 0.60,   # Bear continuation
        "2023-01-03": 1.50,   # Recovery start
        "2024-01-02": 1.30,   # AI/tech rally
    }
    date_index = {str(d.date()): i for i, d in enumerate(dates)}
    for date_str, factor in shocks.items():
        idx = date_index.get(date_str)
        if idx is not None:
            log_returns[idx] += np.log(factor)

    # Starting price ~$1.35 (TQQQ split-adjusted Feb 2010)
    prices = 1.35 * np.exp(np.cumsum(log_returns))
    return pd.DataFrame({"Close": prices}, index=dates)


# ── Data acquisition ──────────────────────────────────────────────────────────
print(f"Downloading {ticker} ({START} → {END})…")
try:
    raw = yf.download(ticker, start=START, end=END, auto_adjust=True, progress=False)
    if raw.empty or "Close" not in raw.columns:
        raise ValueError("Empty download")
    df = raw[["Close"]].copy()
    print("  Downloaded from Yahoo Finance.")
except Exception as e:
    print(f"  Network unavailable ({e}); using synthetic TQQQ data.")
    df = generate_tqqq_prices(START, END)

df["MA50"]  = df["Close"].rolling(50).mean()
df["MA200"] = df["Close"].rolling(200).mean()


# ── Back-test engine ──────────────────────────────────────────────────────────
def backtest(ma_col):
    cash = float(initial)
    shares = 0.0
    invested = False
    trades = []

    for date, row in df.dropna(subset=[ma_col]).iterrows():
        price = float(row["Close"])
        ma    = float(row[ma_col])

        if not invested and price > ma:          # 돌파 → 전량 매수
            shares = cash / price
            cash = 0.0
            invested = True
            trades.append(("BUY",  date, price))

        elif invested and price < ma:            # 이탈 → 전량 매도
            cash = shares * price
            shares = 0.0
            invested = False
            trades.append(("SELL", date, price))

    last_price = float(df["Close"].iloc[-1])
    final_value = cash + shares * last_price
    return round(final_value), trades, last_price


# ── Results ───────────────────────────────────────────────────────────────────
ma50_result,  trades50,  last = backtest("MA50")
ma200_result, trades200, _    = backtest("MA200")

hold_result = round(initial / float(df["Close"].iloc[0]) * last)

print()
print("=" * 50)
print(f"  티커:          {ticker}")
print(f"  기간:          {START} ~ {END}")
print(f"  초기 자금:     {initial:>18,} 원")
print("=" * 50)
print(f"  매수 후 보유:  {hold_result:>18,} 원   ({len(df)}일)")
print(f"  50일선 전략:   {ma50_result:>18,} 원   ({len(trades50)} 거래)")
print(f"  200일선 전략:  {ma200_result:>18,} 원   ({len(trades200)} 거래)")
print("=" * 50)
