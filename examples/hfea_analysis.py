"""
HFEA (Hedgefundie's Excellent Adventure) 전략 상세 분석
=======================================================
기본 아이디어: TQQQ(3x Nasdaq-100)와 TMF(3x 장기채)의
음(-)의 상관관계를 활용해 분기마다 리밸런싱 → 저점 자동 매수 효과

변형 3가지:
  A. HFEA Classic  : 55% TQQQ + 45% TMF, 분기 리밸런싱
  B. HFEA Trend    : MA200 트렌드 필터 추가 (하락장 현금 대피)
  C. HFEA Adaptive : TQQQ 비중을 변동성으로 동적 조절
"""

import yfinance as yf
import pandas as pd
import numpy as np

INITIAL    = 10_000_000
START      = "2010-02-09"
END        = "2026-05-16"
REBAL_DAYS = 63          # 약 분기(3개월 ≈ 63 거래일)
TQQQ_W     = 0.55
TMF_W      = 0.45


# ── 합성 데이터 ────────────────────────────────────────────────────────────────
def generate_synthetic(start, end, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n = len(dates)
    mu_t, sig_t = 0.35 / 252, 0.65 / np.sqrt(252)
    mu_m, sig_m = 0.06 / 252, 0.50 / np.sqrt(252)
    cov = [[sig_t**2, -0.50*sig_t*sig_m],
           [-0.50*sig_t*sig_m, sig_m**2]]
    raw = rng.multivariate_normal([mu_t, mu_m], cov, n)
    lr_t, lr_m = raw[:, 0], raw[:, 1]
    date_idx = {str(d.date()): i for i, d in enumerate(dates)}
    events = {
        "2010-05-06": (0.85, 1.15), "2011-08-08": (0.82, 1.20),
        "2015-08-24": (0.78, 1.10), "2018-12-24": (0.75, 1.15),
        "2020-02-20": (0.55, 1.30), "2020-04-01": (1.60, 0.85),
        "2022-01-03": (0.70, 0.65), "2022-06-16": (0.60, 0.55),
        "2023-01-03": (1.50, 1.20), "2024-01-02": (1.30, 0.90),
    }
    for ds, (tf, mf) in events.items():
        idx = date_idx.get(ds)
        if idx is not None:
            lr_t[idx] += np.log(tf)
            lr_m[idx] += np.log(mf)
    return pd.DataFrame({
        "TQQQ": 1.35  * np.exp(np.cumsum(lr_t)),
        "TMF":  14.00 * np.exp(np.cumsum(lr_m)),
    }, index=dates)


print(f"데이터 로딩 중 ({START} ~ {END})…")
try:
    raw = yf.download(["TQQQ", "TMF"], start=START, end=END,
                      auto_adjust=True, progress=False)
    if raw.empty:
        raise ValueError("empty")
    df = raw["Close"][["TQQQ", "TMF"]].dropna()
    print("  실제 데이터 사용 (Yahoo Finance)")
except Exception:
    print("  네트워크 차단 → 합성 데이터 사용")
    df = generate_synthetic(START, END)

df["MA200_TQQQ"] = df["TQQQ"].rolling(200).mean()


# ── 지표 계산 유틸 ─────────────────────────────────────────────────────────────
def calc_metrics(values: list, label: str) -> dict:
    arr = np.array(values, dtype=float)
    rets = np.diff(arr) / arr[:-1]
    cagr = (arr[-1] / arr[0]) ** (252 / len(arr)) - 1
    # MDD
    peak, mdd = arr[0], 0.0
    for v in arr:
        peak = max(peak, v)
        mdd  = min(mdd, (v - peak) / peak)
    sharpe = (rets.mean() - 0.02/252) / rets.std() * np.sqrt(252) if rets.std() > 0 else 0
    return dict(label=label, final=round(arr[-1]),
                cagr=cagr, mdd=mdd, sharpe=sharpe)


# ══════════════════════════════════════════════════════════════════════════════
# A. HFEA Classic — 55/45, 분기 리밸런싱
# ══════════════════════════════════════════════════════════════════════════════
#
# [매수 조건]
#   ① 전략 시작: TQQQ 55%, TMF 45% 비율로 전액 분할 매수
#   ② 분기 리밸런싱일에 TQQQ 비중 < 55%:
#      → TQQQ 추가 매수 + TMF 매도 (목표 비중 복구)
#
# [매도 조건]
#   ③ 분기 리밸런싱일에 TQQQ 비중 > 55%:
#      → TQQQ 일부 매도 + TMF 추가 매수 (목표 비중 복구)
#
# 핵심 원리:
#   TQQQ 폭락 → 비중 자동으로 55% 아래로 하락
#   → 리밸런싱 시 TMF 팔아 TQQQ 저가 매수 (자동 저점 매수)
#   TQQQ 급등 → 비중 55% 초과
#   → 리밸런싱 시 TQQQ 고점 매도, 수익 확보 (자동 고점 매도)

def hfea_classic(df, verbose=False):
    st = INITIAL * TQQQ_W / df["TQQQ"].iloc[0]
    sm = INITIAL * TMF_W  / df["TMF"].iloc[0]
    portfolio_values = []
    rebal_log = []
    counter = 0

    for i, (date, row) in enumerate(df.iterrows()):
        pt, pm = row["TQQQ"], row["TMF"]
        total = st * pt + sm * pm
        portfolio_values.append(total)
        counter += 1

        if counter >= REBAL_DAYS and i > 0:
            w_tqqq = (st * pt) / total
            w_tmf  = (sm * pm) / total
            action = "TQQQ 매수" if w_tqqq < TQQQ_W else "TQQQ 매도"
            delta  = abs(w_tqqq - TQQQ_W) * total / pt   # 거래 주식 수

            new_st = total * TQQQ_W / pt
            new_sm = total * TMF_W  / pm
            rebal_log.append({
                "날짜": str(date.date()),
                "리밸런싱 전 TQQQ%": f"{w_tqqq*100:.1f}%",
                "리밸런싱 전 TMF%":  f"{w_tmf*100:.1f}%",
                "액션": action,
                "거래금액": f"{abs(new_st - st) * pt:,.0f} 원",
                "리밸런싱 후 TQQQ%": f"{TQQQ_W*100:.0f}%",
            })
            st, sm = new_st, new_sm
            counter = 0

    final = st * df["TQQQ"].iloc[-1] + sm * df["TMF"].iloc[-1]
    portfolio_values[-1] = final

    if verbose:
        print("\n[A] HFEA Classic 리밸런싱 로그 (전체)")
        print(f"  {'날짜':<12} {'리밸 전 TQQQ':>12} {'리밸 전 TMF':>11} {'액션':<10} {'거래금액':>16}")
        print("  " + "─" * 66)
        for r in rebal_log:
            print(f"  {r['날짜']:<12} {r['리밸런싱 전 TQQQ%']:>12} {r['리밸런싱 전 TMF%']:>11} "
                  f"{r['액션']:<10} {r['거래금액']:>16}")

    return round(final), len(rebal_log), portfolio_values, rebal_log


# ══════════════════════════════════════════════════════════════════════════════
# B. HFEA + Trend Filter (MA200)
# ══════════════════════════════════════════════════════════════════════════════
#
# Classic에 트렌드 필터 추가:
#
# [매수 조건]
#   ① TQQQ > MA200 (상승 트렌드): 정상 55/45 비중 유지 + 분기 리밸런싱
#   ② TQQQ가 MA200 위로 복귀 시: TMF → TQQQ 55%로 재진입
#
# [매도 조건]
#   ③ TQQQ < MA200 (하락 트렌드): TQQQ 전량 매도 → TMF 100%로 대피
#      → 대형 하락장(2022 같은 상황)에서 TQQQ 손실 차단
#
# 트레이드오프: 상승 초기 재진입 지연, 거래 비용 증가

def hfea_trend(df, verbose=False):
    st = INITIAL * TQQQ_W / df["TQQQ"].iloc[0]
    sm = INITIAL * TMF_W  / df["TMF"].iloc[0]
    in_market = True   # True = TQQQ 보유 / False = TMF 100% 대피 중
    portfolio_values = []
    trade_log = []
    counter = 0

    for i, (date, row) in enumerate(df.iterrows()):
        pt, pm = row["TQQQ"], row["TMF"]
        ma200  = row["MA200_TQQQ"]

        if pd.isna(ma200):
            portfolio_values.append(st * pt + sm * pm)
            continue

        total = st * pt + sm * pm

        # ③ 하락 트렌드 진입: TQQQ → TMF 100% 대피
        if in_market and pt < ma200:
            sm = total / pm
            st = 0.0
            in_market = False
            trade_log.append((str(date.date()), "하락이탈→TMF 100%", f"{total:,.0f}"))
            counter = 0

        # ② 상승 복귀: TMF → 55/45 재진입
        elif not in_market and pt > ma200:
            st = total * TQQQ_W / pt
            sm = total * TMF_W  / pm
            in_market = True
            trade_log.append((str(date.date()), "상승복귀→55/45 재진입", f"{total:,.0f}"))
            counter = 0

        # ① 정상 시장: 분기 리밸런싱
        elif in_market:
            counter += 1
            if counter >= REBAL_DAYS:
                st = total * TQQQ_W / pt
                sm = total * TMF_W  / pm
                counter = 0
                trade_log.append((str(date.date()), "정기 리밸런싱", f"{total:,.0f}"))

        portfolio_values.append(st * pt + sm * pm)

    if verbose:
        print("\n[B] HFEA Trend Filter 매매 로그")
        print(f"  {'날짜':<12} {'액션':<22} {'포트폴리오 가치':>16}")
        print("  " + "─" * 55)
        for d, act, val in trade_log:
            print(f"  {d:<12} {act:<22} {val:>14} 원")

    final = st * df["TQQQ"].iloc[-1] + sm * df["TMF"].iloc[-1]
    return round(final), len(trade_log), portfolio_values


# ══════════════════════════════════════════════════════════════════════════════
# C. HFEA Adaptive (변동성 기반 동적 비중)
# ══════════════════════════════════════════════════════════════════════════════
#
# TQQQ 비중을 변동성에 따라 40%~70% 사이에서 동적 조절
#
# [비중 결정 공식]
#   기준 변동성 = 40% (연간)
#   조정 비중   = 55% × (기준 변동성 / 현재 20일 실현변동성)
#   TQQQ 비중   = max(40%, min(70%, 조정 비중))
#
# [매수 조건]
#   ① 실현변동성 하락 → TQQQ 비중 상향 → TQQQ 매수 + TMF 매도
#
# [매도 조건]
#   ② 실현변동성 상승 → TQQQ 비중 하향 → TQQQ 매도 + TMF 매수
#   ③ 분기마다 위 계산으로 비중 재조정
#
# 효과: 저변동성 상승장 → TQQQ 최대 70%로 공격적
#       고변동성 폭락장 → TQQQ 최소 40%로 방어적

def hfea_adaptive(df, verbose=False):
    rets = df["TQQQ"].pct_change()
    realized_vol = rets.rolling(20).std() * np.sqrt(252)

    BASE_VOL  = 0.40
    W_MIN, W_MAX = 0.40, 0.70

    valid_start = realized_vol.first_valid_index()
    start_idx = df.index.get_loc(valid_start)

    st = INITIAL * TQQQ_W / df["TQQQ"].iloc[start_idx]
    sm = INITIAL * TMF_W  / df["TMF"].iloc[start_idx]
    portfolio_values = [INITIAL] * start_idx
    trade_log = []
    counter = 0

    for i in range(start_idx, len(df)):
        date = df.index[i]
        pt, pm = df["TQQQ"].iloc[i], df["TMF"].iloc[i]
        rv = realized_vol.iloc[i]
        total = st * pt + sm * pm
        portfolio_values.append(total)
        counter += 1

        if counter >= REBAL_DAYS and not pd.isna(rv) and rv > 0:
            adj_w  = TQQQ_W * (BASE_VOL / rv)
            new_w  = max(W_MIN, min(W_MAX, adj_w))
            prev_w = (st * pt) / total

            st = total * new_w       / pt
            sm = total * (1 - new_w) / pm
            counter = 0
            trade_log.append({
                "날짜": str(date.date()),
                "실현변동성": f"{rv*100:.1f}%",
                "TQQQ 비중": f"{new_w*100:.1f}%",
                "방향": "공격↑" if new_w > prev_w else "방어↓",
            })

    if verbose:
        print("\n[C] HFEA Adaptive 리밸런싱 로그")
        print(f"  {'날짜':<12} {'실현변동성':>10} {'TQQQ 비중':>10} {'방향':>5}")
        print("  " + "─" * 44)
        for r in trade_log:
            print(f"  {r['날짜']:<12} {r['실현변동성']:>10} {r['TQQQ 비중']:>10} {r['방향']:>5}")

    final = st * df["TQQQ"].iloc[-1] + sm * df["TMF"].iloc[-1]
    return round(final), len(trade_log), portfolio_values


# ── 실행 ──────────────────────────────────────────────────────────────────────
print("\n" + "=" * 68)
print("  HFEA 전략 상세 분석")
print("=" * 68)

final_a, trades_a, vals_a, rebal_log = hfea_classic(df, verbose=True)
final_b, trades_b, vals_b             = hfea_trend(df,   verbose=True)
final_c, trades_c, vals_c             = hfea_adaptive(df, verbose=True)

metrics = [
    calc_metrics(vals_a, "A. HFEA Classic  (55/45 분기)"),
    calc_metrics(vals_b, "B. HFEA Trend    (MA200 필터)"),
    calc_metrics(vals_c, "C. HFEA Adaptive (변동성 비중)"),
]

print("\n" + "=" * 68)
print("  전략 성과 비교")
print("=" * 68)
print(f"  {'전략':<30}  {'최종금액':>16}  {'CAGR':>6}  {'MDD':>7}  {'샤프':>5}  {'거래':>4}")
print("  " + "─" * 66)
trade_counts = [trades_a, trades_b, trades_c]
for i, m in enumerate(metrics):
    best = "◀" if m["final"] == max(x["final"] for x in metrics) else " "
    print(f"  {m['label']:<30}  {m['final']:>14,} 원  "
          f"{m['cagr']*100:>5.1f}%  {m['mdd']*100:>6.1f}%  "
          f"{m['sharpe']:>5.2f}  {trade_counts[i]:>3}회 {best}")
print("  " + "─" * 66)

print("""
  [매수 조건 요약]
  ──────────────────────────────────────────────────────────────
  A. Classic  : ① 시작 시 TQQQ 55% + TMF 45% 매수
                ② 분기 리밸런싱 날 TQQQ 비중 < 55% → TQQQ 추매

  B. Trend    : ① TQQQ > MA200 이고 분기 리밸런싱일 → 55/45 유지
                ② TQQQ가 MA200 위로 복귀 → TMF 팔아 TQQQ 55% 재진입

  C. Adaptive : ① 분기 리밸런싱 시 실현변동성 낮음 → TQQQ 최대 70%
                ② 실현변동성 기준(40%) 이하면 → TQQQ 비중 상향 매수

  [매도 조건 요약]
  ──────────────────────────────────────────────────────────────
  A. Classic  : ① 분기 리밸런싱 날 TQQQ 비중 > 55% → TQQQ 일부 매도

  B. Trend    : ① TQQQ < MA200 이탈 → TQQQ 전량 매도, TMF 100% 대피
                ② 분기 리밸런싱 날 TQQQ 비중 > 55% → 일부 매도

  C. Adaptive : ① 분기 리밸런싱 시 실현변동성 높음 → TQQQ 최소 40%
                ② 실현변동성 기준 초과 → TQQQ 비중 하향 매도

  [핵심 원리: 왜 HFEA가 작동하는가]
  ──────────────────────────────────────────────────────────────
  TQQQ 폭락 → TMF 상승 (주식↓ 채권↑ 음의 상관관계)
  → 리밸런싱: 오른 TMF를 팔아 떨어진 TQQQ를 저가 매수
  → 반등 시 TQQQ 비중이 많아 수익 극대화

  TQQQ 급등 → TMF 하락
  → 리밸런싱: 오른 TQQQ를 팔아 TMF 매수 (수익 확보)
  → 다음 하락 시 완충 역할
""")
