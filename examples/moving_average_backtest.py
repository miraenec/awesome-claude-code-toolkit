import yfinance as yf
import pandas as pd
import numpy as np

INITIAL = 10_000_000
START = "2010-02-09"
END = "2026-05-16"


def generate_synthetic(start, end, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n = len(dates)

    mu_tqqq, sig_tqqq = 0.35 / 252, 0.65 / np.sqrt(252)
    mu_tmf,  sig_tmf  = 0.06 / 252, 0.50 / np.sqrt(252)

    cov = [
        [sig_tqqq**2,               -0.50 * sig_tqqq * sig_tmf],
        [-0.50 * sig_tqqq * sig_tmf, sig_tmf**2],
    ]
    raw = rng.multivariate_normal([mu_tqqq, mu_tmf], cov, n)
    lr_t, lr_m = raw[:, 0], raw[:, 1]

    date_idx = {str(d.date()): i for i, d in enumerate(dates)}

    # (tqqq_factor, tmf_factor) at key historical dates
    events = {
        "2010-05-06": (0.85, 1.15),   # Flash crash
        "2011-08-08": (0.82, 1.20),   # US downgrade / flight to safety
        "2015-08-24": (0.78, 1.10),   # China shock
        "2018-12-24": (0.75, 1.15),   # Q4 sell-off
        "2020-02-20": (0.55, 1.30),   # COVID crash
        "2020-04-01": (1.60, 0.85),   # COVID recovery rally
        "2022-01-03": (0.70, 0.65),   # Fed rate hike regime begins
        "2022-06-16": (0.60, 0.55),   # Aggressive Fed hikes: both assets fall
        "2023-01-03": (1.50, 1.20),   # Pivot hopes
        "2024-01-02": (1.30, 0.90),   # AI rally / higher-for-longer
    }
    for date_str, (tf, mf) in events.items():
        idx = date_idx.get(date_str)
        if idx is not None:
            lr_t[idx] += np.log(tf)
            lr_m[idx] += np.log(mf)

    tqqq = 1.35  * np.exp(np.cumsum(lr_t))
    tmf  = 14.00 * np.exp(np.cumsum(lr_m))
    return pd.DataFrame({"TQQQ": tqqq, "TMF": tmf}, index=dates)


# ── Data ─────────────────────────────────────────────────────────────────────
print(f"Downloading TQQQ + TMF ({START} → {END})…")
try:
    raw = yf.download(["TQQQ", "TMF"], start=START, end=END,
                      auto_adjust=True, progress=False)
    if raw.empty:
        raise ValueError("empty")
    df = raw["Close"][["TQQQ", "TMF"]].dropna()
    print("  Yahoo Finance 실데이터 사용.")
except Exception as e:
    print(f"  네트워크 차단 ({e}). 합성 데이터 사용.")
    df = generate_synthetic(START, END)


# ── Strategies ────────────────────────────────────────────────────────────────

def s_hold(df):
    shares = INITIAL / df["TQQQ"].iloc[0]
    return round(shares * df["TQQQ"].iloc[-1]), 1


def s_ma(df, window):
    ma = df["TQQQ"].rolling(window).mean()
    cash, shares, invested, trades = float(INITIAL), 0.0, False, 0
    for i in range(window, len(df)):
        p, m = df["TQQQ"].iloc[i], ma.iloc[i]
        if not invested and p > m:
            shares = cash / p; cash = 0.0; invested = True; trades += 1
        elif invested and p < m:
            cash = shares * p; shares = 0.0; invested = False; trades += 1
    return round(cash + shares * df["TQQQ"].iloc[-1]), trades


def s_hfea(df, tqqq_w=0.55, rebal_days=63):
    """TQQQ 55% + TMF 45%, 분기 리밸런싱"""
    st = INITIAL * tqqq_w    / df["TQQQ"].iloc[0]
    sm = INITIAL * (1-tqqq_w) / df["TMF"].iloc[0]
    trades, counter = 0, 0
    for i in range(1, len(df)):
        pt, pm = df["TQQQ"].iloc[i], df["TMF"].iloc[i]
        counter += 1
        if counter >= rebal_days:
            total = st * pt + sm * pm
            st = total * tqqq_w    / pt
            sm = total * (1-tqqq_w) / pm
            counter = 0; trades += 1
    final = st * df["TQQQ"].iloc[-1] + sm * df["TMF"].iloc[-1]
    return round(final), trades


def s_vol_target(df, target_vol=0.40, rebal_thresh=0.05):
    """20일 실현변동성 기반 비중 조절 (현금 비중으로 완충)"""
    rets = df["TQQQ"].pct_change()
    realized = rets.rolling(20).std() * np.sqrt(252)
    cash, shares, trades = float(INITIAL), 0.0, 0
    for i in range(20, len(df)):
        rv = realized.iloc[i]
        if pd.isna(rv) or rv == 0:
            continue
        pt = df["TQQQ"].iloc[i]
        weight = min(1.0, target_vol / rv)
        total = cash + shares * pt
        target = total * weight
        if abs(target - shares * pt) > total * rebal_thresh:
            delta = (target - shares * pt) / pt
            shares += delta; cash -= delta * pt; trades += 1
    return round(cash + shares * df["TQQQ"].iloc[-1]), trades


def s_dca(df):
    """초기자금을 월별로 균등 분할 매수 후 보유"""
    months = pd.date_range(df.index[0], df.index[-1], freq="MS")
    tranche = INITIAL / len(months)
    cash, shares = float(INITIAL), 0.0
    invested = set()
    for date in df.index:
        ym = (date.year, date.month)
        if ym not in invested:
            buy = min(tranche, cash)
            shares += buy / df["TQQQ"].loc[date]
            cash   -= buy
            invested.add(ym)
    return round(cash + shares * df["TQQQ"].iloc[-1]), len(invested)


# ── Run ───────────────────────────────────────────────────────────────────────
results = [
    ("매수 후 보유",       *s_hold(df)),
    ("50일선 전략",        *s_ma(df, 50)),
    ("200일선 전략",       *s_ma(df, 200)),
    ("HFEA (55/45 분기)",  *s_hfea(df)),
    ("변동성 조절 (40%)",  *s_vol_target(df, 0.40)),
    ("DCA (월 분할)",      *s_dca(df)),
]

print()
print(f"{'전략':<22}  {'최종 금액':>18}  {'수익률':>8}  {'거래':>6}")
print("─" * 64)
for name, final, trades in results:
    ret = (final / INITIAL - 1) * 100
    mark = " ◀" if final == max(r[1] for r in results) else ""
    print(f"{name:<22}  {final:>18,} 원  {ret:>7.1f}%  {trades:>5}회{mark}")
print("─" * 64)
print(f"  기간: {START} ~ {END}  |  초기: {INITIAL:,} 원")
