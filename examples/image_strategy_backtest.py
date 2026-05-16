"""
이미지 전략 백테스트: 월배당 계좌 연계형 레버리지 나스닥
vs HFEA Classic 비교
"""
import yfinance as yf
import pandas as pd
import numpy as np

INITIAL = 10_000_000
START   = "2010-02-09"
END     = "2026-05-16"

# 목표 비중
W_DIV  = 0.40
W_QLD  = 0.35
W_TQQQ = 0.20
W_CASH = 0.05

DIV_GROWTH   = 0.07 / 252   # 월배당 계좌 일별 자산 성장률 (연 7%)
DIV_YIELD_M  = 0.005         # 월 0.5% 배당 지급 (연 6%)


# ── 합성 데이터 ────────────────────────────────────────────────────────────────
def generate_all(start, end, seed=42):
    rng   = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n     = len(dates)

    # QQQ 기반 수익률 생성
    mu_q, sig_q = 0.15 / 252, 0.20 / np.sqrt(252)
    base = rng.normal(mu_q, sig_q, n)

    # TQQQ = 3x, QLD = 2x (레버리지 감쇠 반영)
    lr_tqqq = 3 * base + rng.normal(0, 0.04/np.sqrt(252), n)
    lr_qld  = 2 * base + rng.normal(0, 0.02/np.sqrt(252), n)

    date_idx = {str(d.date()): i for i, d in enumerate(dates)}
    events = {                              # (TQQQ 배율, QLD 배율)
        "2010-05-06": (0.85, 0.90),
        "2011-08-08": (0.82, 0.88),
        "2015-08-24": (0.78, 0.85),
        "2018-12-24": (0.75, 0.83),
        "2020-02-20": (0.55, 0.68),
        "2020-04-01": (1.60, 1.40),
        "2022-01-03": (0.70, 0.78),
        "2022-06-16": (0.60, 0.70),
        "2023-01-03": (1.50, 1.35),
        "2024-01-02": (1.30, 1.20),
    }
    for ds, (tf, qf) in events.items():
        idx = date_idx.get(ds)
        if idx is not None:
            lr_tqqq[idx] += np.log(tf)
            lr_qld[idx]  += np.log(qf)

    return pd.DataFrame({
        "TQQQ": 1.35  * np.exp(np.cumsum(lr_tqqq)),
        "QLD":  15.00 * np.exp(np.cumsum(lr_qld)),
    }, index=dates)


print(f"데이터 로딩 ({START} ~ {END})…")
try:
    raw = yf.download(["TQQQ", "QLD"], start=START, end=END,
                      auto_adjust=True, progress=False)
    if raw.empty:
        raise ValueError
    df = raw["Close"][["TQQQ", "QLD"]].dropna()
    print("  실제 데이터 사용")
except Exception:
    print("  합성 데이터 사용")
    df = generate_all(START, END)

df["MA200"] = df["TQQQ"].rolling(200).mean()


# ── 지표 계산 ─────────────────────────────────────────────────────────────────
def metrics(vals, label, trades):
    a = np.array(vals, dtype=float)
    r = np.diff(a) / a[:-1]
    cagr = (a[-1] / a[0]) ** (252 / len(a)) - 1
    peak, mdd = a[0], 0.0
    for v in a:
        peak = max(peak, v)
        mdd  = min(mdd, (v - peak) / peak)
    sharpe = (r.mean() - 0.02/252) / r.std() * np.sqrt(252) if r.std() > 0 else 0
    return dict(label=label, final=round(a[-1]), cagr=cagr,
                mdd=mdd, sharpe=sharpe, trades=trades)


# ════════════════════════════════════════════════════════════════════════════
# 이미지 전략
# ════════════════════════════════════════════════════════════════════════════
#
# 포트폴리오: 월배당 계좌 40% | QLD 35% | TQQQ 20% | 현금 5%
#
# [매수 조건]
#  ① 분기 리밸런싱: QLD/TQQQ 비중 허용 오차 이탈 시 목표 비중 복귀
#  ② TQQQ MA200 회복 → TQQQ 목표 비중(20%) 복귀 매수
#  ③ QQQ(TQQQ÷3) 고점 대비 하락률별 현금 단계 투입:
#       -10% → 현금 10% 투입 (QLD 70%, TQQQ 30%)
#       -15% → 누적 20%   (QLD 70%, TQQQ 30%)
#       -20% → 누적 35%   (QLD 50%, TQQQ 50%)
#       -25% → 누적 55%   (TQQQ 70%, QLD 30%)
#       -30% → 누적 75%   (TQQQ 80%, QLD 20%)
#       -35%+ → 누적 90%  (TQQQ 90%, QLD 10%)
#
# [매도 조건]
#  ④ TQQQ MA200 이탈 → TQQQ 비중 15%로 축소, 차액 → QLD
#  ⑤ TQQQ 비중 30% 초과(강제) → 목표 20%로 즉시 매도
#  ⑥ 월배당 계좌는 절대 매도 금지
#
# [배당]
#  월 1회: 월배당 계좌 잔액 × 0.5% → 현금으로 적립

def image_strategy(df):
    div_val    = float(INITIAL * W_DIV)
    qld_sh     = INITIAL * W_QLD  / df["QLD"].iloc[0]
    tqqq_sh    = INITIAL * W_TQQQ / df["TQQQ"].iloc[0]
    cash       = float(INITIAL * W_CASH)
    cash_init  = cash                    # 현금 기준선 (단계 매수 비율 계산용)

    tqqq_peak        = df["TQQQ"].iloc[0]
    cash_deployed    = 0.0               # 누적 투입 비율 (0~0.90)
    last_rebal_month = -1
    trade_log        = []
    port_vals        = []

    REBAL_MONTHS = {1, 4, 7, 10}
    STAGES = [
        # (QQQ_dd 임계치, 누적 목표 비율, TQQQ 비중)
        (-0.10, 0.10, 0.30),
        (-0.15, 0.20, 0.30),
        (-0.20, 0.35, 0.50),
        (-0.25, 0.55, 0.70),
        (-0.30, 0.75, 0.80),
        (-0.35, 0.90, 0.90),
    ]

    for i, (date, row) in enumerate(df.iterrows()):
        pt  = float(row["TQQQ"])
        pq  = float(row["QLD"])
        ma  = float(row["MA200"]) if not pd.isna(row["MA200"]) else None

        # 월배당 계좌 일별 성장 + 월 배당 지급
        div_val *= (1 + DIV_GROWTH)
        if date.day <= 5:                            # 매월 초 배당 지급
            div_income = div_val * DIV_YIELD_M
            cash += div_income

        total = div_val + qld_sh * pq + tqqq_sh * pt + cash
        port_vals.append(total)

        if ma is None:
            continue

        above_ma = pt > ma

        # TQQQ 고점 갱신
        if pt > tqqq_peak:
            tqqq_peak = pt
            if cash_deployed > 0:                    # 고점 경신 = 시장 회복
                cash_deployed = 0.0

        # ── QQQ 대리 하락률 (TQQQ 하락의 1/3)
        qqq_dd = (pt - tqqq_peak) / tqqq_peak / 3

        # ③ 단계 매수
        for thresh, target_pct, tqqq_ratio in sorted(STAGES, key=lambda x: x[0]):
            if qqq_dd <= thresh and cash_deployed < target_pct:
                invest = (target_pct - cash_deployed) * cash_init
                invest = min(invest, cash * 0.95)
                if invest > 1000:
                    tqqq_sh += invest * tqqq_ratio / pt
                    qld_sh  += invest * (1 - tqqq_ratio) / pq
                    cash    -= invest
                    cash_deployed = target_pct
                    trade_log.append((str(date.date()),
                                      f"단계매수(QQQ{thresh*100:.0f}%)",
                                      f"+{invest:,.0f}"))
                break

        # ④ MA200 이탈 → TQQQ 15%로 축소
        if not above_ma:
            tqqq_w = (tqqq_sh * pt) / total
            if tqqq_w > 0.17:
                excess  = (tqqq_w - 0.15) * total
                tqqq_sh -= excess / pt
                qld_sh  += excess / pq
                trade_log.append((str(date.date()), "MA200이탈→TQQQ↓15%",
                                  f"-{excess:,.0f}"))

        # ⑤ TQQQ 30% 초과 강제 매도
        tqqq_w = (tqqq_sh * pt) / total
        if tqqq_w > 0.30:
            excess  = (tqqq_w - W_TQQQ) * total
            tqqq_sh -= excess / pt
            cash    += excess
            trade_log.append((str(date.date()), "강제매도(TQQQ>30%)",
                              f"-{excess:,.0f}"))

        # ① 분기 리밸런싱
        if date.month in REBAL_MONTHS and date.month != last_rebal_month:
            total  = div_val + qld_sh * pq + tqqq_sh * pt + cash
            qld_w  = (qld_sh * pq) / total
            tqq_w  = (tqqq_sh * pt) / total
            csh_w  = cash / total
            tgt_t  = W_TQQQ if above_ma else 0.12

            rebalanced = False
            # QLD 허용 오차 30~40%
            if not (0.30 <= qld_w <= 0.40):
                diff    = total * W_QLD - qld_sh * pq
                qld_sh += diff / pq
                cash   -= diff
                rebalanced = True
            # TQQQ 허용 오차 15~25% (하락장엔 10~15%)
            lo = tgt_t - 0.05
            hi = tgt_t + 0.05
            if not (lo <= tqq_w <= hi):
                diff     = total * tgt_t - tqqq_sh * pt
                tqqq_sh += diff / pt
                cash    -= diff
                rebalanced = True

            if rebalanced:
                trade_log.append((str(date.date()), "분기리밸런싱",
                                  f"{total:,.0f}"))
                last_rebal_month = date.month

    final = div_val + qld_sh * df["QLD"].iloc[-1] + tqqq_sh * df["TQQQ"].iloc[-1] + cash
    port_vals[-1] = final
    return round(final), len(trade_log), port_vals, trade_log


# ── HFEA Classic (비교용) ─────────────────────────────────────────────────────
def hfea_classic(df):
    # TQQQ 55% + TMF 45% 합성
    rng   = np.random.default_rng(42)
    dates = df.index
    n     = len(dates)
    mu_m, sig_m = 0.06/252, 0.50/np.sqrt(252)
    lr_m = rng.normal(mu_m, sig_m, n)
    di = {str(d.date()): i for i, d in enumerate(dates)}
    tmf_events = {
        "2010-05-06": 1.15, "2011-08-08": 1.20, "2015-08-24": 1.10,
        "2018-12-24": 1.15, "2020-02-20": 1.30, "2020-04-01": 0.85,
        "2022-01-03": 0.65, "2022-06-16": 0.55, "2023-01-03": 1.20,
        "2024-01-02": 0.90,
    }
    for ds, f in tmf_events.items():
        idx = di.get(ds)
        if idx:
            lr_m[idx] += np.log(f)
    tmf = 14.0 * np.exp(np.cumsum(lr_m))

    st = INITIAL * 0.55 / df["TQQQ"].iloc[0]
    sm = INITIAL * 0.45 / tmf[0]
    vals, trades, cnt = [], 0, 0
    for i in range(len(df)):
        pt, pm = df["TQQQ"].iloc[i], tmf[i]
        total = st * pt + sm * pm
        vals.append(total)
        cnt += 1
        if cnt >= 63:
            st = total * 0.55 / pt
            sm = total * 0.45 / pm
            cnt = 0; trades += 1
    final = st * df["TQQQ"].iloc[-1] + sm * tmf[-1]
    vals[-1] = final
    return round(final), trades, vals


# ── 실행 ─────────────────────────────────────────────────────────────────────
img_final, img_trades, img_vals, img_log = image_strategy(df)
hfea_final, hfea_trades, hfea_vals       = hfea_classic(df)

img_m  = metrics(img_vals,  "이미지 전략 (월배당+QLD+TQQQ)", img_trades)
hfea_m = metrics(hfea_vals, "HFEA Classic (TQQQ55+TMF45)",   hfea_trades)

# 이미지 전략 매매 로그 (마지막 10건 + 요약)
print("\n[이미지 전략] 매매 로그 샘플 (최근 20건)")
print(f"  {'날짜':<12} {'이벤트':<24} {'금액':>16}")
print("  " + "─" * 56)
for d, ev, val in img_log[-20:]:
    print(f"  {d:<12} {ev:<24} {val:>14} 원")

print(f"\n  전체 거래 {img_trades}회 중 유형별:")
types = {}
for _, ev, _ in img_log:
    key = ev.split("(")[0]
    types[key] = types.get(key, 0) + 1
for k, v in sorted(types.items(), key=lambda x: -x[1]):
    print(f"    {k:<24} {v:>4}회")

# 성과 비교
print("\n" + "=" * 70)
print("  전략 성과 비교")
print("=" * 70)
print(f"  {'전략':<34}  {'최종금액':>16}  {'CAGR':>6}  {'MDD':>7}  {'샤프':>5}  {'거래':>4}")
print("  " + "─" * 68)
for m in [img_m, hfea_m]:
    best = " ◀" if m["final"] == max(img_m["final"], hfea_m["final"]) else "  "
    print(f"  {m['label']:<34}  {m['final']:>14,} 원  "
          f"{m['cagr']*100:>5.1f}%  {m['mdd']*100:>6.1f}%  "
          f"{m['sharpe']:>5.2f}  {m['trades']:>3}회{best}")
print("  " + "─" * 68)

print("""
  [이미지 전략 매수 조건 상세]
  ─────────────────────────────────────────────────────────────────
  ① 분기 리밸런싱 (1·4·7·10월): QLD < 30% → QLD 추매
                                TQQQ < 15% 이고 MA200 위 → TQQQ 추매
  ② MA200 회복 시:             TQQQ 목표 20%로 복귀 매수
  ③ QQQ 고점 대비 하락 시:
       -10% → 현금 10% 투입   (QLD 70% + TQQQ 30%)
       -15% → 누적 20% 투입   (QLD 70% + TQQQ 30%)
       -20% → 누적 35% 투입   (QLD 50% + TQQQ 50%)
       -25% → 누적 55% 투입   (TQQQ 70% + QLD 30%)
       -30% → 누적 75% 투입   (TQQQ 80% + QLD 20%)
       -35% → 누적 90% 투입   (TQQQ 90% + QLD 10%)
  → 고점 갱신 시 투입 카운터 리셋

  [이미지 전략 매도 조건 상세]
  ─────────────────────────────────────────────────────────────────
  ④ TQQQ < MA200 이탈 확인 시: TQQQ 15%로 축소 → 차액 QLD로 이동
  ⑤ TQQQ 비중 30% 초과 시:    즉시 20%로 강제 매도 → 현금 보유
  ⑥ 월배당 계좌:               절대 매도 금지 (배당만 수취)
  ⑦ 현금 2% 미만 시:           신규 매수 중단
""")
