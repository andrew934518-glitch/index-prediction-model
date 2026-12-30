"""
Quant Portfolio v1.1 — Core 80% (한투 ISA) + Managed Futures 20% (메리츠 Super365: DBMF 10% + CTA 10%)
단일 통합 대시보드 & 2단 계층형 ±5%p 밴드 검증 엔진
- 기존 동결 코어(TAA v2.2 50% + Macro v1.1 50%) 로직 및 quant_portfolio_orders.csv(코어 100% 기준) 100% 호환 유지
- 출력:
  1) docs/quant_portfolio_report.html (v1.1 단일 통합 대시보드: 2계좌 계산기 + 봉인로그 + OOS 검증)
  2) quant_portfolio_orders.csv (sync_notion_portfolio.py 호환용 코어 100% 목표비중)
  3) quant_portfolio_signals_log.csv (v1.1 80:10:10 실전 봉인 로그 누적)
"""

import json
import math
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

try:
    TZ_KR = ZoneInfo("Asia/Seoul")
    TZ_US = ZoneInfo("America/New_York")
except Exception:
    TZ_KR = timezone(timedelta(hours=9))
    TZ_US = timezone(timedelta(hours=-5))

# 1호(TAA v2.2) & 2호(Macro v1.1) 유니버스 정의
TAA_RISK_ASSETS = ["SPY", "QQQ", "EWY", "EFA", "GLD", "TLT"]
SAFE_ASSET = "SHY"
TAA_ALL_ASSETS = TAA_RISK_ASSETS + [SAFE_ASSET]

MACRO_ASSETS = ["SPY", "XLP", "HYG", "IEF", "TLT", "GLD", "DBC", "UUP", "SHY"]
INDICATOR_ONLY = ["XLY", "TIP"]

# 코어 통합 거래 유니버스 (12종 · 한투 중개형 ISA)
COMBINED_ASSETS = [
    "SPY", "QQQ", "EWY", "EFA", "XLP", "HYG",
    "IEF", "TLT", "GLD", "DBC", "UUP", "SHY",
]
ALL_ETF_FETCH = list(dict.fromkeys(COMBINED_ASSETS + INDICATOR_ONLY))

# 환노출 6자리 코드 매핑 (코어 12종 + 메리츠 위성 2종)
ASSET_META = {
    "SPY": ("미국 대형주 (S&P 500)", "TIGER 미국S&P500 (360750) / KODEX (379800)"),
    "QQQ": ("미국 기술주 (Nasdaq 100)", "TIGER 미국나스닥100 (133690)"),
    "EWY": ("한국 주식 (MSCI Korea)", "KODEX 200 (069500)"),
    "EFA": ("미국 제외 선진국", "KODEX MSCI선진국 (251350)"),
    "XLP": ("미국 필수소비재 (경기방어)", "KODEX 미국S&P500필수소비재 (453630)"),
    "HYG": ("미국 하이일드 채권", "KODEX iShares미국하이일드액티브 (468380)"),
    "IEF": ("미국 중기국채 (7~10Y)", "ACE 미국10년국채액티브 (0085P0)"),
    "TLT": ("미국 장기국채 (20Y+)", "ACE 미국30년국채액티브 (476760)"),
    "GLD": ("금 현물 (인플레·지정학 헤지)", "SOL 국제금 (0066W0)"),
    "DBC": ("글로벌 원자재 (인플레 헤지)", "원자재 ETF / 직접 매수 (DBC)"),
    "UUP": ("미국 달러 지수 (긴축 방어)", "KODEX 미국달러선물 (261240)"),
    "SHY": ("미국 초단기국채 (현금 대피)", "TIGER 미국초단기(3개월이하)국채 (0046A0)"),
    "DBMF": ("멀티애셋 추세추종 CTA", "메리츠 Super365: DBMF (iMGP DBi Managed Futures)"),
    "CTA": ("비주식 선물 추세추종 CTA", "메리츠 Super365: CTA (Simplify Managed Futures)"),
}

TAA_CANDIDATES = {
    "Fast_Top2": ((21, 63, 126), 2),
    "Fast_Top3": ((21, 63, 126), 3),
    "Bal_Top2": ((63, 126, 189), 2),
    "Bal_Top3": ((63, 126, 189), 3),
    "Slow_Top2": ((63, 126, 252), 2),
    "Slow_Top3": ((63, 126, 252), 3),
}

MODEL_VERSION = "v1.1"
PRIMARY_MODEL_NAME = "Unified_v1.1"
WARMUP_DAYS = 252           # 12개월 모멘텀 확보
COST_BPS = 10.0             # 편도 거래비용 + 슬리피지 10bps
FX_TRANSFER_BPS = 10.0      # 계좌 간(ISA↔메리츠) 이동 시 환전 스프레드 10bps 추가 반영
BAND_THRESHOLD = 0.05       # 1단(Core↔MF) & 2단(계좌 내부) ±5%p 비중 밴드 필터
LOOKAHEAD_CUTOFF = 60       # 선행 편향 절단 테스트 기준 (최근 60거래일)

CORE_WEIGHT = 0.80          # 한투 중개형 ISA 코어 비중
MF_WEIGHT = 0.20            # 메리츠 Super365 Managed Futures 비중 (DBMF 10% + CTA 10%)
EXT_EVAL_START = "2019-06-03"  # DBMF 상장 이후 v1.1 확장 검증 시작일


def is_us_closed() -> tuple[bool, datetime.date]:
    now_us = datetime.now(TZ_US)
    closed = (now_us.hour > 16) or (now_us.hour == 16 and now_us.minute >= 15)
    return closed, now_us.date()


def _fetch_series(sym: str, period: str | None = None, start: str | None = None, cut_intraday: bool = True) -> pd.Series:
    closed, today_us = is_us_closed()
    last_err = None
    for attempt in range(3):
        try:
            kwargs = {"auto_adjust": True}
            if start is not None:
                kwargs["start"] = start
            else:
                kwargs["period"] = period or "12y"
            hist = yf.Ticker(sym).history(**kwargs)
            if hist is not None and not hist.empty and "Close" in hist.columns:
                s = hist["Close"].replace(0, np.nan).dropna()
                if s.index.tz is not None:
                    s.index = s.index.tz_localize(None)
                s.index = s.index.normalize()
                s = s[~s.index.duplicated(keep="last")].sort_index()
                if cut_intraday and not closed:
                    s = s[s.index.date < today_us]
                if len(s) > 0:
                    return s
        except Exception as e:
            last_err = e
        time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {sym}: {last_err}")


def fetch_all_data(period: str = "12y") -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, float]:
    etf_map = {}
    for sym in ALL_ETF_FETCH:
        etf_map[sym] = _fetch_series(sym, period=period, cut_intraday=True)
    px = pd.DataFrame(etf_map).dropna().sort_index()

    vix_map = {}
    for v_sym in ("^VIX", "^VIX3M"):
        try:
            vix_map[v_sym] = _fetch_series(v_sym, period=period, cut_intraday=True)
        except Exception:
            pass

    vix_df = pd.DataFrame(index=px.index)
    if "^VIX" in vix_map:
        vix_df["VIX"] = vix_map["^VIX"].reindex(px.index).ffill()
    else:
        vix_df["VIX"] = px["SPY"].pct_change().rolling(20).std() * np.sqrt(252) * 100.0

    if "^VIX3M" in vix_map:
        vix_df["VIX3M"] = vix_map["^VIX3M"].reindex(px.index).ffill()
    else:
        vix_df["VIX3M"] = vix_df["VIX"].rolling(60).mean()

    dbmf_s = _fetch_series("DBMF", start="2019-05-01", cut_intraday=True)
    cta_s = _fetch_series("CTA", start="2022-03-01", cut_intraday=True)

    try:
        fx_s = _fetch_series("KRW=X", period="3mo", cut_intraday=False)
        usdkrw = float(fx_s.iloc[-1])
    except Exception:
        usdkrw = 1420.0

    return px, vix_df, dbmf_s, cta_s, usdkrw


def _norm_w(alloc: dict[str, float], cols: list[str]) -> dict[str, float]:
    w = {sym: float(alloc.get(sym, 0.0)) for sym in cols}
    tot = sum(w.values())
    if tot > 0:
        w = {k: v / tot for k, v in w.items()}
    return w


def average_weights(weight_list: list[dict[str, float]], cols: list[str]) -> dict[str, float]:
    out = {sym: float(np.mean([w.get(sym, 0.0) for w in weight_list])) for sym in cols}
    return _norm_w(out, cols)


def blend_weights(w_taa: dict[str, float], w_mac: dict[str, float], wt: float, wm: float) -> dict[str, float]:
    out = {
        sym: wt * w_taa.get(sym, 0.0) + wm * w_mac.get(sym, 0.0)
        for sym in COMBINED_ASSETS
    }
    return _norm_w(out, COMBINED_ASSETS)


def make_v11_weights(w_core: dict[str, float]) -> dict[str, float]:
    out = {sym: float(w_core.get(sym, 0.0)) * CORE_WEIGHT for sym in COMBINED_ASSETS}
    out["DBMF"] = MF_WEIGHT * 0.50
    out["CTA"] = MF_WEIGHT * 0.50
    return out


def compute_taa_v22_at(px: pd.DataFrame, idx: int) -> dict[str, float]:
    """1호 전략 Quant TAA v2.2 (Ensemble_All6) 시점 idx 목표 비중."""
    px_h = px[TAA_ALL_ASSETS].iloc[: idx + 1]
    cand_ws = []
    for lbs, top_k in TAA_CANDIDATES.values():
        mom = {
            sym: float(np.mean([px_h[sym].iloc[-1] / px_h[sym].iloc[-1 - lb] - 1.0 for lb in lbs]))
            for sym in TAA_ALL_ASSETS
        }
        ranked = sorted(TAA_RISK_ASSETS, key=lambda x: mom[x], reverse=True)[:top_k]
        passed = [s for s in ranked if mom[s] > mom[SAFE_ASSET]]
        w = {s: 0.0 for s in COMBINED_ASSETS}
        w[SAFE_ASSET] = (top_k - len(passed)) / top_k
        if passed:
            vols = px_h[passed].pct_change().iloc[-60:].std().replace(0, np.nan).fillna(0.01)
            inv_v = 1.0 / vols
            rb = len(passed) / top_k
            for s in passed:
                w[s] = float(rb * inv_v[s] / inv_v.sum())
        cand_ws.append(w)
    return average_weights(cand_ws, COMBINED_ASSETS)


def compute_macro_indicators(px: pd.DataFrame, vix_df: pd.DataFrame) -> pd.DataFrame:
    """엄격 유한창 인과 계산 — 절단 테스트 100% 불변."""
    ind = pd.DataFrame(index=px.index)
    ind["vix"] = vix_df["VIX"]
    ind["vix3m"] = vix_df["VIX3M"]
    ind["vix_ratio5"] = (vix_df["VIX"] / vix_df["VIX3M"].replace(0.0, np.nan)).rolling(5).mean()
    ind["rv20"] = px["SPY"].pct_change().rolling(20).std() * np.sqrt(252) * 100.0
    ind["vrp5"] = (ind["vix"] - ind["rv20"]).rolling(5).mean()

    ind["cred"] = px["HYG"] / px["IEF"]
    ind["cred_ma60"] = ind["cred"].rolling(60).mean()
    ind["cyc"] = px["XLY"] / px["XLP"]
    ind["cyc_ma60"] = ind["cyc"].rolling(60).mean()
    ind["infl"] = px["TIP"] / px["IEF"]
    ind["infl_ma60"] = ind["infl"].rolling(60).mean()

    ind["tlt_ma60"] = px["TLT"].rolling(60).mean()
    ind["ief_ma60"] = px["IEF"].rolling(60).mean()
    ind["dbc_ma60"] = px["DBC"].rolling(60).mean()
    ind["uup_ma60"] = px["UUP"].rolling(60).mean()
    return ind


def compute_macro_v11_at(px: pd.DataFrame, ind: pd.DataFrame, idx: int) -> tuple[dict[str, float], dict[str, str]]:
    """2호 전략 Quant Macro v1.1 (월간 4대 필러 1/4 합의) 시점 idx 목표 비중."""
    row = ind.iloc[idx]
    p_row = px.iloc[idx]

    vr = float(row["vix_ratio5"]) if np.isfinite(row["vix_ratio5"]) else 1.0
    vrp = float(row["vrp5"]) if np.isfinite(row["vrp5"]) else 0.0

    # P1: 변동성 기간구조 & VRP
    if vr < 0.95 and vrp > 0.0:
        w1 = _norm_w({"SPY": 0.45, "GLD": 0.30, "IEF": 0.25}, COMBINED_ASSETS)
        s1 = "콘탱고·평온"
    elif vr >= 1.02:
        w1 = _norm_w({"UUP": 0.30, "GLD": 0.30, "SHY": 0.40}, COMBINED_ASSETS)
        s1 = "백워데이션·공포"
    else:
        w1 = _norm_w({"XLP": 0.25, "GLD": 0.30, "IEF": 0.20, "SHY": 0.25}, COMBINED_ASSETS)
        s1 = "중립·경계"

    # P2: 신용 (HYG/IEF)
    if bool(row["cred"] > row["cred_ma60"]):
        w2 = _norm_w({"SPY": 0.35, "HYG": 0.35, "GLD": 0.30}, COMBINED_ASSETS)
        s2 = "신용 안정"
    elif bool(p_row["TLT"] > row["tlt_ma60"]):
        w2 = _norm_w({"TLT": 0.40, "GLD": 0.30, "UUP": 0.30}, COMBINED_ASSETS)
        s2 = "신용 경색·금리하락"
    else:
        w2 = _norm_w({"UUP": 0.40, "GLD": 0.20, "SHY": 0.40}, COMBINED_ASSETS)
        s2 = "신용 경색·긴축"

    # P3: 경기 사이클 (XLY/XLP)
    if bool(row["cyc"] > row["cyc_ma60"]):
        if bool(p_row["DBC"] > row["dbc_ma60"]):
            w3 = _norm_w({"SPY": 0.50, "DBC": 0.25, "GLD": 0.25}, COMBINED_ASSETS)
            s3 = "확장·원자재"
        else:
            w3 = _norm_w({"SPY": 0.50, "IEF": 0.25, "GLD": 0.25}, COMBINED_ASSETS)
            s3 = "확장·안정성장"
    else:
        w3 = _norm_w({"XLP": 0.35, "GLD": 0.35, "SHY": 0.30}, COMBINED_ASSETS)
        s3 = "경기 둔화"

    # P4: 인플레·금리·달러 4분면
    infl_up = bool(row["infl"] > row["infl_ma60"])
    ief_up = bool(p_row["IEF"] > row["ief_ma60"])
    uup_up = bool(p_row["UUP"] > row["uup_ma60"])
    if infl_up and not uup_up:
        w4 = _norm_w({"GLD": 0.45, "DBC": 0.35, "XLP": 0.20}, COMBINED_ASSETS)
        s4 = "리플레이션"
    elif infl_up and uup_up:
        w4 = _norm_w({"UUP": 0.40, "DBC": 0.30, "GLD": 0.30}, COMBINED_ASSETS)
        s4 = "긴축 인플레"
    elif (not infl_up) and ief_up:
        w4 = _norm_w({"TLT": 0.45, "GLD": 0.30, "XLP": 0.25}, COMBINED_ASSETS)
        s4 = "디스인플레"
    else:
        w4 = _norm_w({"UUP": 0.45, "SHY": 0.55}, COMBINED_ASSETS)
        s4 = "유동성 축소"

    return (
        average_weights([w1, w2, w3, w4], COMBINED_ASSETS),
        {"P1_Vol": s1, "P2_Credit": s2, "P3_Cycle": s3, "P4_Infl": s4},
    )


def simulate_portfolio(
    daily_ret: pd.DataFrame,
    cols: list[str],
    exec_map: dict[int, dict[str, float]],
    cost_bps: float = COST_BPS,
    band_threshold: float = BAND_THRESHOLD,
) -> tuple[pd.Series, pd.Series]:
    n = len(daily_ret)
    ret_mat = daily_ret[cols].to_numpy(dtype=float, copy=True)
    net_rets = np.zeros(n, dtype=float)
    one_way_to = np.zeros(n, dtype=float)

    w = np.zeros(len(cols), dtype=float)
    w[cols.index(SAFE_ASSET)] = 1.0

    for t in range(1, n):
        r_t = ret_mat[t]
        gross_r = float(np.dot(w, r_t))
        w_after = w * (1.0 + r_t)
        denom = w_after.sum()
        if denom > 0:
            w = w_after / denom

        cost = 0.0
        if t in exec_map:
            target = np.array([exec_map[t][c] for c in cols], dtype=float)
            if band_threshold > 0.0:
                diff = np.abs(target - w)
                if np.all(diff < band_threshold):
                    eff_target = w.copy()
                else:
                    moved = diff >= band_threshold
                    eff_target = w.copy()
                    avail = 1.0 - float(w[~moved].sum())
                    m_sum = float(target[moved].sum())
                    if m_sum > 0.0 and avail >= 0.0:
                        eff_target[moved] = target[moved] * (avail / m_sum)
                    else:
                        eff_target = target.copy()
            else:
                eff_target = target

            traded_two_way = float(np.abs(eff_target - w).sum())
            cost = traded_two_way * (cost_bps / 10000.0)
            one_way_to[t] = traded_two_way / 2.0
            w = eff_target

        net_rets[t] = gross_r - cost

    return (
        pd.Series(net_rets, index=daily_ret.index),
        pd.Series(one_way_to, index=daily_ret.index),
    )


def combine_separate_accounts(r_taa: pd.Series, r_mac: pd.Series, wt: float, wm: float) -> pd.Series:
    """분리 계좌(상쇄 없음) 월간 재조정 합산 수익률 — 상쇄 효과 비교 대조군."""
    idx = r_taa.index
    n = len(idx)
    out = np.zeros(n, dtype=float)
    a, b = wt, wm
    for t in range(n):
        rt, rm = float(r_taa.iloc[t]), float(r_mac.iloc[t])
        out[t] = a * rt + b * rm
        na, nb = a * (1.0 + rt), b * (1.0 + rm)
        tot = na + nb
        if tot > 0:
            a, b = na / tot, nb / tot
        if t + 1 < n and idx[t].month != idx[t + 1].month:
            a, b = wt, wm
    return pd.Series(out, index=idx)


def run_unified_engine(
    px: pd.DataFrame,
    vix_df: pd.DataFrame,
    cost_bps: float = COST_BPS,
    band_threshold: float = BAND_THRESHOLD,
) -> dict:
    daily_ret = px.pct_change().fillna(0.0)
    ind = compute_macro_indicators(px, vix_df)

    rebal_indices = [
        i for i in range(WARMUP_DAYS, len(px) - 2)
        if px.index[i].month != px.index[i + 1].month
    ]
    if not rebal_indices:
        raise RuntimeError("Insufficient history for unified monthly schedule.")

    taa_exec, mac_exec = {}, {}
    net50_exec, net70_exec = {}, {}
    net50_by_date, net70_by_date = {}, {}

    for i in rebal_indices:
        d = px.index[i]
        w_t = compute_taa_v22_at(px, i)
        w_m, _ = compute_macro_v11_at(px, ind, i)
        w_50 = blend_weights(w_t, w_m, 0.50, 0.50)
        w_70 = blend_weights(w_t, w_m, 0.70, 0.30)

        taa_exec[i + 1] = w_t
        mac_exec[i + 1] = w_m
        net50_exec[i + 1] = w_50
        net70_exec[i + 1] = w_70
        net50_by_date[d] = w_50
        net70_by_date[d] = w_70

    taa_r, taa_to = simulate_portfolio(daily_ret, COMBINED_ASSETS, taa_exec, cost_bps=cost_bps, band_threshold=band_threshold)
    mac_r, mac_to = simulate_portfolio(daily_ret, COMBINED_ASSETS, mac_exec, cost_bps=cost_bps, band_threshold=band_threshold)
    net50_r, net50_to = simulate_portfolio(daily_ret, COMBINED_ASSETS, net50_exec, cost_bps=cost_bps, band_threshold=band_threshold)
    net70_r, net70_to = simulate_portfolio(daily_ret, COMBINED_ASSETS, net70_exec, cost_bps=cost_bps, band_threshold=band_threshold)

    return {
        "ind": ind,
        "daily_ret": daily_ret,
        "rebal_indices": rebal_indices,
        "oos_start": rebal_indices[0] + 2,
        "taa_r": taa_r, "taa_to": taa_to,
        "mac_r": mac_r, "mac_to": mac_to,
        "net50_r": net50_r, "net50_to": net50_to,
        "net70_r": net70_r, "net70_to": net70_to,
        "net50_by_date": net50_by_date,
        "net70_by_date": net70_by_date,
    }


def simulate_two_tier_v11(
    dates: pd.DatetimeIndex,
    core_rets: np.ndarray,
    dbmf_rets: np.ndarray,
    cta_rets: np.ndarray,
    cta_avail: np.ndarray,
    mode: str = "dbmf_cta_1to1",
    cost_bps: float = COST_BPS,
    fx_bps: float = FX_TRANSFER_BPS,
    tier1_band: float = BAND_THRESHOLD,
    tier2_band: float = BAND_THRESHOLD,
) -> dict:
    """
    2계좌(한투 ISA Core 80% + 메리츠 Super365 MF 20%) 계층형 ±5%p 밴드 시뮬레이터.
    - Tier 1: MF 합계 비중이 20% ±5%p 이탈 시만 계좌 간 자금 이동 (cost + fx)
    - Tier 2-B: 메리츠 내부 DBMF:CTA 비율이 50:50 ±5%p 이탈 시만 내부 리밸런싱
    """
    cost_rate = cost_bps / 10000.0
    fx_rate = fx_bps / 10000.0
    n = len(dates)
    eq_core = CORE_WEIGHT
    if mode == "dbmf_only" or not bool(cta_avail[0]):
        eq_dbmf = MF_WEIGHT
        eq_cta = 0.0
    else:
        eq_dbmf = MF_WEIGHT * 0.5
        eq_cta = MF_WEIGHT * 0.5

    eq_arr = np.ones(n, dtype=float)
    ret_arr = np.zeros(n, dtype=float)
    tier1_moves = 0
    tier2_mf_rebs = 0
    switched_to_cta = bool(cta_avail[0]) if mode == "dbmf_cta_1to1" else False

    for t in range(1, n):
        prev_tot = eq_core + eq_dbmf + eq_cta
        eq_core *= (1.0 + float(core_rets[t]))
        eq_dbmf *= (1.0 + float(dbmf_rets[t]))
        eq_cta *= (1.0 + float(cta_rets[t]))

        is_rebal_day = (dates[t].month != dates[t - 1].month)
        if is_rebal_day:
            tot_now = eq_core + eq_dbmf + eq_cta
            mf_now = eq_dbmf + eq_cta
            w_mf = mf_now / tot_now if tot_now > 0 else 0.0

            if abs(w_mf - MF_WEIGHT) >= tier1_band:
                delta_amt = abs(MF_WEIGHT * tot_now - mf_now)
                transfer_cost = delta_amt * (cost_rate + fx_rate)
                tot_after = tot_now - transfer_cost
                eq_core = CORE_WEIGHT * tot_after
                if mode == "dbmf_only" or not bool(cta_avail[t]):
                    eq_dbmf = MF_WEIGHT * tot_after
                    eq_cta = 0.0
                else:
                    eq_dbmf = MF_WEIGHT * 0.5 * tot_after
                    eq_cta = MF_WEIGHT * 0.5 * tot_after
                    switched_to_cta = True
                tier1_moves += 1
            else:
                if mode == "dbmf_cta_1to1" and bool(cta_avail[t]):
                    if not switched_to_cta:
                        trade_amt = 0.5 * mf_now
                        c_fee = trade_amt * 2.0 * cost_rate
                        mf_after = mf_now - c_fee
                        eq_dbmf = 0.5 * mf_after
                        eq_cta = 0.5 * mf_after
                        switched_to_cta = True
                        tier2_mf_rebs += 1
                    elif mf_now > 0:
                        w_db_in = eq_dbmf / mf_now
                        if abs(w_db_in - 0.50) >= tier2_band:
                            trade_amt = abs(0.50 * mf_now - eq_dbmf)
                            c_fee = trade_amt * 2.0 * cost_rate
                            mf_after = mf_now - c_fee
                            eq_dbmf = 0.5 * mf_after
                            eq_cta = 0.5 * mf_after
                            tier2_mf_rebs += 1

        tot_end = eq_core + eq_dbmf + eq_cta
        ret_arr[t] = (tot_end / prev_tot - 1.0) if prev_tot > 0 else 0.0
        eq_arr[t] = tot_end

    return {
        "eq": eq_arr,
        "rets": ret_arr,
        "tier1_moves": tier1_moves,
        "tier2_mf_rebs": tier2_mf_rebs,
    }


def verify_no_lookahead_v11(
    px: pd.DataFrame,
    vix_df: pd.DataFrame,
    dbmf_s: pd.Series,
    cta_s: pd.Series,
    full_res: dict,
    full_v11_rets: np.ndarray,
    ext_start_idx: int,
    cutoff: int = LOOKAHEAD_CUTOFF,
) -> dict:
    if len(px) <= ext_start_idx + cutoff + 30:
        return {"passed": False, "detail": "데이터 부족으로 미실행"}

    px_t = px.iloc[:-cutoff].copy()
    vix_t = vix_df.iloc[:-cutoff].copy()
    last_dt = px_t.index[-1]
    dbmf_t = dbmf_s.loc[dbmf_s.index <= last_dt]
    cta_t = cta_s.loc[cta_s.index <= last_dt]

    trunc_res = run_unified_engine(px_t, vix_t, cost_bps=COST_BPS, band_threshold=BAND_THRESHOLD)
    tr_dates = px_t.index[ext_start_idx:]
    tr_core_r = trunc_res["net50_r"].iloc[ext_start_idx:].to_numpy(dtype=float, copy=True)
    db_r = dbmf_t.reindex(tr_dates).ffill().pct_change().fillna(0.0).to_numpy(dtype=float, copy=True)
    ct_al = cta_t.reindex(tr_dates)
    ct_avail = ct_al.notna().to_numpy(dtype=bool, copy=True)
    ct_r = ct_al.ffill().pct_change().fillna(0.0).to_numpy(dtype=float, copy=True)
    ct_r[~ct_avail] = 0.0

    tr_sim = simulate_two_tier_v11(tr_dates, tr_core_r, db_r, ct_r, ct_avail, mode="dbmf_cta_1to1", cost_bps=COST_BPS)

    safe_cut = px_t.index[-3]
    common_dates = [d for d in trunc_res["net50_by_date"] if d <= safe_cut]
    max_w_diff = 0.0
    for d in common_dates:
        wf = full_res["net50_by_date"].get(d, {})
        wt = trunc_res["net50_by_date"].get(d, {})
        for sym in COMBINED_ASSETS:
            max_w_diff = max(max_w_diff, abs(wf.get(sym, 0.0) - wt.get(sym, 0.0)))

    n_chk = min(len(tr_sim["rets"]), len(full_v11_rets)) - 2
    if n_chk < 100:
        return {"passed": False, "detail": "공통 검증 구간 부족"}
    max_r_diff = float(np.max(np.abs(full_v11_rets[:n_chk] - tr_sim["rets"][:n_chk])))

    passed = (max_w_diff < 1e-12) and (max_r_diff < 1e-10)
    detail = (
        f"PASS ({cutoff}d 절단 · {n_chk:,}일 오차 {max_r_diff:.1e})"
        if passed
        else f"FAIL (비중차 {max_w_diff:.2e} · 수익차 {max_r_diff:.2e})"
    )
    return {"passed": passed, "detail": detail}


def calc_mdd_duration(eq: pd.Series) -> tuple[int, int]:
    if len(eq) == 0:
        return 0, 0
    hwm = eq.cummax().to_numpy(dtype=float, copy=True)
    vals = eq.to_numpy(dtype=float, copy=True)
    max_dur, cur_dur = 0, 0
    for val, peak in zip(vals, hwm):
        if val >= peak - 1e-12:
            cur_dur = 0
        else:
            cur_dur += 1
            if cur_dur > max_dur:
                max_dur = cur_dur
    return int(max_dur), int(cur_dur)


def calc_metrics(
    r: pd.Series,
    to: pd.Series | None = None,
    shy_r: pd.Series | None = None,
    core_ref: pd.Series | None = None,
    spy_ref: pd.Series | None = None,
) -> dict:
    eq = (1.0 + r).cumprod()
    years = max(1e-6, len(r) / 252.0)
    cagr = float(eq.iloc[-1] ** (1.0 / years) - 1.0)
    vol = float(r.std() * np.sqrt(252)) if len(r) > 1 else 0.0
    if shy_r is not None:
        ex = (r - shy_r.reindex(r.index).fillna(0.0))
        sharpe = float((ex.mean() / ex.std()) * np.sqrt(252)) if ex.std() > 1e-12 else 0.0
    else:
        sharpe = float((r.mean() / r.std()) * np.sqrt(252)) if r.std() > 1e-12 else 0.0

    dd = eq / eq.cummax() - 1.0
    mdd = float(dd.min()) if len(eq) else 0.0
    ulcer = float(np.sqrt(np.mean((dd.to_numpy(dtype=float, copy=True) * 100.0) ** 2)))
    mdd_dur_days, cur_dd_days = calc_mdd_duration(eq)
    calmar = cagr / abs(mdd) if mdd < -1e-6 else 0.0

    m_ret = (1.0 + r).resample("ME").prod() - 1.0
    win_rate = float((m_ret > 0).mean()) if len(m_ret) else 0.0
    ann_to = float(to.sum() / years * 100.0) if (to is not None and years > 0) else 0.0

    corr_core = float(r.corr(core_ref.reindex(r.index))) if core_ref is not None else 0.0
    corr_spy = float(r.corr(spy_ref.reindex(r.index))) if spy_ref is not None else 0.0
    r22 = r.loc["2022"] if "2022" in r.index.strftime("%Y") else pd.Series(dtype=float)
    ret_2022 = float(((1.0 + r22).prod() - 1.0) * 100.0) if len(r22) > 20 else float("nan")

    return {
        "cagr": cagr * 100.0,
        "vol": vol * 100.0,
        "sharpe": sharpe,
        "mdd": mdd * 100.0,
        "mdd_dur_days": mdd_dur_days,
        "mdd_dur_mo": mdd_dur_days / 21.0,
        "cur_dd_days": cur_dd_days,
        "ulcer": ulcer,
        "calmar": calmar,
        "win_rate": win_rate * 100.0,
        "ann_to": ann_to,
        "corr_core": corr_core if np.isfinite(corr_core) else 0.0,
        "corr_spy": corr_spy if np.isfinite(corr_spy) else 0.0,
        "ret_2022": ret_2022,
        "equity": eq,
        "dd_pct": dd * 100.0,
    }


def calc_kelly_split(r_taa: pd.Series, r_mac: pd.Series, r_safe: pd.Series) -> tuple[float, float]:
    ex = pd.DataFrame({"taa": r_taa - r_safe, "mac": r_mac - r_safe}).dropna()
    if len(ex) < 60:
        return 50.0, 50.0
    m_vec = ex.mean().to_numpy(dtype=float, copy=True) * 252.0
    cov = ex.cov().to_numpy(dtype=float, copy=True) * 252.0
    try:
        f_star = np.linalg.solve(cov, m_vec)
        f_pos = np.clip(f_star, 0.0, None)
        if f_pos.sum() > 0:
            w = f_pos / f_pos.sum() * 100.0
            return float(w[0]), float(w[1])
    except Exception:
        pass
    return 50.0, 50.0


def weights_to_str(w: dict[str, float]) -> str:
    items = [(k, v * 100.0) for k, v in sorted(w.items(), key=lambda x: -x[1]) if v >= 0.005]
    return " | ".join(f"{k}:{v:.1f}%" for k, v in items)


def parse_weights_str(s: str) -> dict[str, float]:
    out = {}
    for part in str(s).split("|"):
        part = part.strip()
        if ":" not in part:
            continue
        k, v = part.split(":", 1)
        out[k.strip()] = float(v.replace("%", "").strip()) / 100.0
    return out


def update_portfolio_signal_log(
    log_path: Path,
    px_eval: pd.DataFrame,
    latest_rebal_date: str,
    live_date: str,
    live_weights_v11: dict[str, float],
    rebal_weights_v11: dict[str, float],
    now_str: str,
) -> pd.DataFrame:
    cols = [
        "rebalance_date", "model", "target_weights", "eval_date",
        "port_ret_pct", "spy_ret_pct", "excess_ret_pct", "status", "logged_at_kst",
    ]
    if log_path.exists():
        df = pd.read_csv(log_path, dtype=str)
    else:
        df = pd.DataFrame(columns=cols)

    for c in cols:
        if c not in df.columns:
            df[c] = ""
        df[c] = df[c].fillna("")

    if df.empty:
        df = pd.concat([df, pd.DataFrame([{
            "rebalance_date": live_date,
            "model": PRIMARY_MODEL_NAME,
            "target_weights": weights_to_str(live_weights_v11),
            "eval_date": "",
            "port_ret_pct": "",
            "spy_ret_pct": "",
            "excess_ret_pct": "",
            "status": "대기",
            "logged_at_kst": now_str,
        }])], ignore_index=True)
    elif latest_rebal_date and not (df["rebalance_date"] == latest_rebal_date).any():
        if latest_rebal_date > df["rebalance_date"].max():
            df = pd.concat([df, pd.DataFrame([{
                "rebalance_date": latest_rebal_date,
                "model": PRIMARY_MODEL_NAME,
                "target_weights": weights_to_str(rebal_weights_v11),
                "eval_date": "",
                "port_ret_pct": "",
                "spy_ret_pct": "",
                "excess_ret_pct": "",
                "status": "대기",
                "logged_at_kst": now_str,
            }])], ignore_index=True)

    for idx_r, row in df.iterrows():
        if row["status"] == "확정":
            continue
        sig_ts = pd.Timestamp(row["rebalance_date"])
        future = px_eval.loc[px_eval.index > sig_ts]
        if len(future) < 2:
            continue

        entry_px = future.iloc[0]
        is_final = len(future) >= 22
        exit_idx = 21 if is_final else len(future) - 1
        exit_px = future.iloc[exit_idx]
        eval_d = future.index[exit_idx].strftime("%Y-%m-%d")

        w_map = parse_weights_str(row["target_weights"])
        port_ret = sum(
            w * (float(exit_px[a]) / float(entry_px[a]) - 1.0)
            for a, w in w_map.items()
            if a in px_eval.columns and np.isfinite(entry_px[a]) and np.isfinite(exit_px[a]) and float(entry_px[a]) > 0
        )
        spy_ret = float(exit_px["SPY"]) / float(entry_px["SPY"]) - 1.0
        excess = port_ret - spy_ret

        df.at[idx_r, "eval_date"] = eval_d
        df.at[idx_r, "port_ret_pct"] = f"{port_ret * 100.0:+.2f}%"
        df.at[idx_r, "spy_ret_pct"] = f"{spy_ret * 100.0:+.2f}%"
        df.at[idx_r, "excess_ret_pct"] = f"{excess * 100.0:+.2f}%"
        df.at[idx_r, "status"] = "확정" if is_final else f"진행중({exit_idx}d)"

    df = df[cols].sort_values("rebalance_date", ascending=False)
    df.to_csv(log_path, index=False, encoding="utf-8-sig")
    return df


def export_orders_csv(
    out_path: Path,
    live_date: str,
    px: pd.DataFrame,
    w_taa: dict[str, float],
    w_mac: dict[str, float],
    w_50: dict[str, float],
    w_70: dict[str, float],
) -> None:
    """
    sync_notion_portfolio.py 100% 호환용 코어(100%) 월간 주문표 CSV.
    (sync_notion_portfolio.py가 메리츠 잔고 >= 1만 원 감지 시 자동으로 Core×0.80 + DBMF 10% + CTA 10% 적용)
    """
    rows = []
    for sym in COMBINED_ASSETS:
        label, kr_ref = ASSET_META[sym]
        rows.append({
            "as_of_date": live_date,
            "ticker": sym,
            "asset_name": label,
            "close_usd": round(float(px[sym].iloc[-1]), 2),
            "taa_v22_pct": round(w_taa.get(sym, 0.0) * 100.0, 2),
            "macro_v11_pct": round(w_mac.get(sym, 0.0) * 100.0, 2),
            "unified_50_50_pct": round(w_50.get(sym, 0.0) * 100.0, 2),
            "unified_70_30_pct": round(w_70.get(sym, 0.0) * 100.0, 2),
            "kr_etf_ref": kr_ref,
        })
    odf = pd.DataFrame(rows).sort_values("unified_50_50_pct", ascending=False)
    odf.to_csv(out_path, index=False, encoding="utf-8-sig")


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Quant Portfolio v1.1 — 한투 ISA 80% + 메리츠 Super365 20% 통합 대시보드</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    background: #191919; color: #e6e6e6;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans KR", sans-serif;
    padding: 4px; overflow-x: hidden;
    scrollbar-width: thin; scrollbar-color: #2e2e2e #191919;
  }
  ::-webkit-scrollbar { width: 5px; height: 5px; }
  ::-webkit-scrollbar-track { background: #191919; }
  ::-webkit-scrollbar-thumb { background: #2e2e2e; border-radius: 3px; }
  .card { width: 100%; background: #202020; border: 1px solid #2e2e2e; border-radius: 10px; padding: 9px 11px; }
  .head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 4px; margin-bottom: 5px; }
  .head h2 { font-size: 13.5px; font-weight: 700; color: #f3f3f3; }
  .meta { font-size: 9.8px; color: #8b949e; }
  .top-bar { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px; margin-bottom: 7px; }
  .diag-bar { display: flex; flex-wrap: wrap; gap: 5px; }
  .pill { font-size: 9.4px; padding: 2px 7px; border-radius: 5px; background: #191919; border: 1px solid #2e2e2e; color: #c9d1d9; }
  .pill.ok { border-color: #244a34; background: #16261d; color: #3fb950; font-weight: 600; }
  .pill.cyan { border-color: #1f4d57; background: #14272c; color: #39c5cf; font-weight: 600; }
  .pill.pur { border-color: #49326b; background: #231932; color: #bc8cff; font-weight: 600; }
  .pill.warn { border-color: #4c3f1d; background: #262115; color: #e3b341; font-weight: 600; }
  .pill.danger { border-color: #5a2626; background: #2b1818; color: #ff7b72; font-weight: 600; }
  .tabs { display: inline-flex; gap: 4px; background: #161616; padding: 2px; border-radius: 6px; border: 1px solid #2e2e2e; }
  .tab-btn {
    border: none; background: transparent; color: #8b949e; font-size: 10px; font-weight: 700;
    padding: 4px 10px; border-radius: 4px; cursor: pointer; transition: 0.15s; white-space: nowrap;
  }
  .tab-btn.active { background: #16261d; color: #3fb950; }
  .tab-btn.bt.active { background: #1f354d; color: #58a6ff; }
  .tab-btn:hover:not(.active) { color: #e6e6e6; }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }
  .calc-box { background: #181d24; border: 1px solid #283c52; border-radius: 8px; padding: 8px 10px; margin-bottom: 7px; }
  .calc-top { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px; margin-bottom: 6px; }
  .calc-title { font-size: 10.8px; font-weight: 700; color: #79c0ff; }
  .mode-btns { display: inline-flex; gap: 4px; flex-wrap: wrap; }
  .m-btn {
    background: #141920; color: #8b949e; border: 1px solid #303b48; border-radius: 4px;
    padding: 2.5px 7px; font-size: 9.4px; font-weight: 600; cursor: pointer;
  }
  .m-btn.active { background: #1f354d; color: #79c0ff; border-color: #3b6ea5; }
  .inputs-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 7px; margin-bottom: 7px; }
  .inp-grp label { display: block; font-size: 9.2px; color: #8b949e; margin-bottom: 2px; }
  .inp-grp input {
    width: 100%; background: #12151a; border: 1px solid #323c4a; border-radius: 5px;
    color: #f3f3f3; font-size: 11px; font-weight: 700; padding: 4px 7px; font-variant-numeric: tabular-nums;
  }
  .inp-grp input:focus { outline: none; border-color: #58a6ff; }
  .status-bar { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 7px; }
  .kpi { background: #14181f; border: 1px solid #28303b; border-radius: 6px; padding: 5px 8px; }
  .kpi-lbl { font-size: 9px; color: #8b949e; margin-bottom: 1px; }
  .kpi-val { font-size: 12.2px; font-weight: 700; font-variant-numeric: tabular-nums; }
  .kpi-sub { font-size: 8.8px; color: #8b949e; margin-top: 1px; }
  .section-title { font-size: 10.8px; font-weight: 700; color: #c9d1d9; margin: 7px 0 4px; }
  .grid-live { display: grid; grid-template-columns: 0.78fr 1.22fr; gap: 8px; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
  .panel { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 7px 9px; }
  .w-row { display: flex; align-items: center; gap: 6px; margin: 3.5px 0; font-size: 10px; }
  .w-name { width: 150px; color: #c9d1d9; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .w-bar-bg { flex: 1; height: 6px; background: #262626; border-radius: 4px; overflow: hidden; }
  .w-bar { height: 100%; background: #3fb950; border-radius: 4px; }
  .w-bar.mac { background: #39c5cf; }
  .w-bar.safe { background: #e3b341; }
  .w-bar.mf { background: #bc8cff; }
  .w-val { width: 42px; text-align: right; font-family: ui-monospace, Menlo, monospace; font-weight: 700; }
  table { width: 100%; border-collapse: collapse; font-size: 9.7px; }
  th, td { padding: 2.8px 5px; border-bottom: 1px solid #272727; text-align: left; font-variant-numeric: tabular-nums; line-height: 1.28; white-space: nowrap; }
  th { color: #8b949e; font-weight: 600; background: #1a1a1a; padding: 3.3px 5px; }
  tr.mf-row { background: #1b1726; }
  tr.champ { background: #16261d; }
  tr.hl { background: #192620; }
  tr.hl2 { background: #152529; }
  tr.bench { background: #1d1d1d; }
  .pos { color: #3fb950; font-weight: 700; }
  .ok { color: #58a6ff; font-weight: 700; }
  .cyan { color: #39c5cf; font-weight: 700; }
  .pur { color: #bc8cff; font-weight: 700; }
  .warn { color: #e3b341; font-weight: 700; }
  .danger { color: #ff7b72; font-weight: 700; }
  .sub { color: #8b949e; font-size: 8.9px; }
  .clip { max-width: 210px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: #c9d1d9; }
  .bd { display: inline-block; font-size: 8.2px; padding: 1px 4.5px; border-radius: 3px; font-weight: 700; }
  .bd-isa { background: #132030; color: #58a6ff; border: 1px solid #1f4266; }
  .bd-meritz { background: #231932; color: #bc8cff; border: 1px solid #49326b; }
  .sub-note { margin-top: 5px; font-size: 9.2px; color: #8b949e; line-height: 1.42; }
  .note-box { margin-top: 6px; font-size: 9.2px; color: #8b949e; line-height: 1.42; background: #181818; border: 1px solid #2b2b2b; border-radius: 6px; padding: 5px 8px; }
  .chart-box { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 7px; height: 195px; }
  .chart-box.sm { height: 155px; margin-top: 6px; }
  @media (max-width: 900px) { .inputs-grid, .status-bar, .grid-live, .grid-2 { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="card">
  <div class="head">
    <h2>Quant Portfolio v1.1 — Core 80% (한투 ISA) + DBMF 10% · CTA 10% (메리츠 Super365) 통합 대시보드</h2>
    <div class="meta">기준 종가일: __LIVE_DATE__ | 실시간 환율: ₩__USDKRW__/USD | Core 11Y OOS: __OOS_PERIOD__ | Updated: __NOW_STR__</div>
  </div>

  <div class="top-bar">
    <div class="diag-bar">__DIAG_BADGES__</div>
    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab('tab-live', this)">1. v1.1 실전 운용 (2계좌 계산기 · 비중 · 봉인로그)</button>
      <button class="tab-btn bt" onclick="switchTab('tab-val', this)">2. OOS 검증 (2단 밴드 · 상쇄 시너지 · 연도별)</button>
    </div>
  </div>

  <!-- TAB 1: v1.1 실전 운용 -->
  <div id="tab-live" class="tab-pane active">
    <div class="calc-box">
      <div class="calc-top">
        <div class="calc-title">⚡ 2계좌 통합 주문 계산기 (한투 ISA 80% + 메리츠 Super365 20% · 입력값은 본인 브라우저에만 저장)</div>
        <div class="mode-btns">
          <button id="btn-mode-tot" class="m-btn active" onclick="setMode('rebalance_total')">모드 A: 합산 총자산 80:20 계좌간 리밸런싱 (기본)</button>
          <button id="btn-mode-new" class="m-btn" onclick="setMode('new_cash')">모드 B: ISA 유지 + 신규입금으로 메리츠 20% 맞추기</button>
        </div>
      </div>
      <div class="inputs-grid">
        <div class="inp-grp">
          <label>한투 ISA 평가금 (원 · Core 80%)</label>
          <input id="inp-isa" type="number" step="100000" value="17340000" oninput="recalcOrders()" />
        </div>
        <div class="inp-grp">
          <label>메리츠 DBMF 평가금 (원 · 목표 10%)</label>
          <input id="inp-dbmf" type="number" step="100000" value="2500000" oninput="recalcOrders()" />
        </div>
        <div class="inp-grp">
          <label>메리츠 CTA 평가금 (원 · 목표 10%)</label>
          <input id="inp-cta" type="number" step="100000" value="2500000" oninput="recalcOrders()" />
        </div>
        <div class="inp-grp">
          <label>적용 USD/KRW 환율 (원)</label>
          <input id="inp-fx" type="number" step="1" value="__USDKRW_RAW__" oninput="recalcOrders()" />
        </div>
      </div>
      <div class="status-bar">
        <div class="kpi">
          <div class="kpi-lbl">통합 목표 총자산 (한투 ISA + 메리츠)</div>
          <div id="out-total" class="kpi-val ok">-</div>
          <div id="out-ratio" class="kpi-sub">-</div>
        </div>
        <div class="kpi">
          <div class="kpi-lbl">1단 밴드 판정 (Core 80% : MF 20% ±5%p)</div>
          <div id="out-tier1" class="kpi-val pos">-</div>
          <div id="out-tier1-sub" class="kpi-sub">-</div>
        </div>
        <div class="kpi">
          <div class="kpi-lbl">메리츠 DBMF (10%) 주문 가이드</div>
          <div id="out-dbmf-ord" class="kpi-val pur">-</div>
          <div id="out-dbmf-sub" class="kpi-sub">-</div>
        </div>
        <div class="kpi">
          <div class="kpi-lbl">메리츠 CTA (10%) 주문 가이드</div>
          <div id="out-cta-ord" class="kpi-val pur">-</div>
          <div id="out-cta-sub" class="kpi-sub">-</div>
        </div>
      </div>
    </div>

    <div class="grid-live">
      <div class="panel">
        <div style="font-size:10.8px; font-weight:700; margin-bottom:5px;">v1.1 통합 목표 비중 (Core 80% + DBMF 10% + CTA 10%)</div>
        <div id="weightBars"></div>
        <div class="sub-note" id="regimeSummary">__REGIME_SUMMARY__</div>
      </div>

      <div class="panel" style="overflow-x:auto;">
        <div style="font-size:10.8px; font-weight:700; margin-bottom:5px;">2계좌 분할 주문표 (계좌 내 목표 vs 통합 80/20 · 환노출 ETF)</div>
        <table>
          <thead>
            <tr>
              <th>계좌</th><th>티커</th><th>TAA</th><th>Macro</th>
              <th>계좌내</th><th>통합(v1.1)</th><th>현재가($)</th><th>목표금액(원)</th><th>목표주수</th><th>대응 ETF (6자리 코드)</th>
            </tr>
          </thead>
          <tbody id="order-tbody"></tbody>
        </table>
      </div>
    </div>

    <div class="note-box">
      <b>[v1.1 월말 집행 3원칙]</b>
      ① <b>1단 밴드(MF 15%~25%)</b> 안이면 한투 ISA ↔ 메리츠 Super365 계좌 간 이동 생략(양도세·환전비용 절감) ·
      ② <b>메리츠 Super365</b>는 <code>DBMF</code>·<code>CTA</code> 각각 10%씩 유지하며 12월 분배금 입금 시 비중이 낮은 쪽으로 무매도 재투자 ·
      ③ <b>한투 ISA</b>는 <code>계좌내</code> 목표비중 기준 기존 보유 대비 ±5%p 이탈 종목만 지정가 매매 (CSV: <code>quant_portfolio_orders.csv</code>).
    </div>

    <div class="section-title">통합 포트폴리오 실전 봉인 로그 (최근 5건 · quant_portfolio_signals_log.csv)</div>
    <table>
      <thead>
        <tr><th>리밸런싱일</th><th>모델</th><th>봉인 목표 비중</th><th>평가일</th><th>모델 수익률</th><th>SPY 수익률</th><th>초과수익</th><th>상태</th></tr>
      </thead>
      <tbody>__LOG_ROWS__</tbody>
    </table>
  </div>

  <!-- TAB 2: OOS 검증 · 2단 밴드 백테스트 · 시너지 · 연도별 -->
  <div id="tab-val" class="tab-pane">
    <div class="section-title" style="margin-top:1px;">1. Quant Portfolio v1.1 (Core 80% + DBMF 10% + CTA 10%) 2단 계층형 밴드 OOS 검증</div>
    <div class="grid-2" style="margin-bottom:7px;">
      <div class="chart-box"><canvas id="eqChartV11"></canvas></div>
      <div class="chart-box"><canvas id="ddChartV11"></canvas></div>
    </div>

    <table>
      <thead>
        <tr>
          <th>구간 · 전략 구분</th><th>CAGR</th><th>변동성</th><th>순샤프(10bp)</th><th>스트레스(20bp)</th>
          <th>MDD (최장기간)</th><th>고통지수(UI)</th><th>칼마</th><th>2022년</th><th>vs Core 상관</th><th>1단 계좌이동</th>
        </tr>
      </thead>
      <tbody>__V11_BT_ROWS__</tbody>
    </table>

    <div class="section-title">2. 코어 엔진 장기 외표본(OOS) 성과 비교 (__OOS_PERIOD__ · 월간 통일 · 단일계좌 상쇄)</div>
    <table>
      <thead>
        <tr>
          <th>전략 구분</th><th>연복리(CAGR)</th><th>순샤프</th><th>최대낙폭(MDD)</th>
          <th>MDD 최대기간</th><th>칼마</th><th>월간 승률</th><th>연 변동성</th><th>연 회전율</th>
        </tr>
      </thead>
      <tbody>__PERF_ROWS__</tbody>
    </table>
    <div class="chart-box sm"><canvas id="eqChartCore"></canvas></div>

    <div class="grid-2" style="margin-top: 7px;">
      <div class="panel">
        <div style="font-size:10.8px; font-weight:700; margin-bottom:5px;">3. 통합 시너지 &amp; 단일계좌 상쇄(Netting) 진단</div>
        <table>
          <thead><tr><th>진단 항목</th><th>측정 수치</th><th>해석</th></tr></thead>
          <tbody>__SYNERGY_ROWS__</tbody>
        </table>
      </div>

      <div class="panel">
        <div style="font-size:10.8px; font-weight:700; margin-bottom:5px;">4. 비용 스트레스 및 밴드·상쇄 민감도 (코어 50:50 기준)</div>
        <table>
          <thead><tr><th>변형 조건</th><th>CAGR</th><th>순샤프</th><th>MDD</th><th>MDD 기간</th><th>연 회전율</th></tr></thead>
          <tbody>__ABLATION_ROWS__</tbody>
        </table>
      </div>
    </div>

    <div class="panel" style="margin-top: 7px;">
      <div style="font-size:10.8px; font-weight:700; margin-bottom:5px;">5. 연도별 OOS 수익률 비교 (v1.1 통합 vs Core 100% vs 단독 전략 · SPY)</div>
      <table>
        <thead><tr><th>연도</th><th>v1.1 (80:10:10)</th><th>Core 100% (50:50)</th><th>1호 TAA v2.2</th><th>2호 Macro v1.1</th><th>SPY 단순보유</th></tr></thead>
        <tbody>__YEARLY_ROWS__</tbody>
      </table>
      <div class="sub-note">__CONSISTENCY_NOTE__</div>
    </div>
  </div>
</div>

<script>
const LIVE = __LIVE_JSON__;
const CHART = __CHART_JSON__;
let calcMode = localStorage.getItem('qv11m_mode') || 'rebalance_total';
let valChartsReady = false;
let eqV11Inst = null;
let ddV11Inst = null;
let eqCoreInst = null;

function fmtKRW(v) {
  return '₩' + Math.round(v).toLocaleString('ko-KR');
}
function fmtSignedKRW(v) {
  const s = Math.round(v);
  return (s >= 0 ? '+' : '-') + '₩' + Math.abs(s).toLocaleString('ko-KR');
}

function loadSavedInputs() {
  const sIsa = localStorage.getItem('qv11m_isa');
  const sDb = localStorage.getItem('qv11m_dbmf');
  const sCt = localStorage.getItem('qv11m_cta');
  if (sIsa !== null) document.getElementById('inp-isa').value = sIsa;
  if (sDb !== null) document.getElementById('inp-dbmf').value = sDb;
  if (sCt !== null) document.getElementById('inp-cta').value = sCt;
  setMode(calcMode, false);
}

function setMode(m, doCalc = true) {
  calcMode = m;
  localStorage.setItem('qv11m_mode', m);
  document.getElementById('btn-mode-tot').classList.toggle('active', m === 'rebalance_total');
  document.getElementById('btn-mode-new').classList.toggle('active', m === 'new_cash');
  if (doCalc) recalcOrders();
}

function renderWeightBars() {
  const sorted = [...LIVE.rows].sort((a, b) => b.tot_w - a.tot_w);
  let html = '';
  for (const r of sorted) {
    const pct = r.tot_w * 100.0;
    if (pct < 0.1) continue;
    let barCls = 'w-bar';
    if (r.venue === 'MERITZ') barCls = 'w-bar mf';
    else if (r.ticker === 'SHY' || r.ticker === 'UUP') barCls = 'w-bar safe';
    else if (r.taa_pct === '-') barCls = 'w-bar mac';
    html += `
      <div class="w-row">
        <span class="w-name" title="${r.ticker} · ${r.role}"><b>${r.ticker}</b> · ${r.role}</span>
        <div class="w-bar-bg"><div class="${barCls}" style="width:${Math.min(100, pct * 2.2).toFixed(1)}%"></div></div>
        <span class="w-val ${r.venue === 'MERITZ' ? 'pur' : ''}">${pct.toFixed(1)}%</span>
      </div>`;
  }
  document.getElementById('weightBars').innerHTML = html;
}

function recalcOrders() {
  const isa = Math.max(0, parseFloat(document.getElementById('inp-isa').value) || 0);
  const dbCur = Math.max(0, parseFloat(document.getElementById('inp-dbmf').value) || 0);
  const ctCur = Math.max(0, parseFloat(document.getElementById('inp-cta').value) || 0);
  const fx = Math.max(500, parseFloat(document.getElementById('inp-fx').value) || LIVE.usdkrw);

  localStorage.setItem('qv11m_isa', isa);
  localStorage.setItem('qv11m_dbmf', dbCur);
  localStorage.setItem('qv11m_cta', ctCur);

  const mfCur = dbCur + ctCur;
  const curTotal = isa + mfCur;
  const curMfPct = curTotal > 0 ? (mfCur / curTotal * 100.0) : 0.0;

  let targetIsa = isa;
  let targetMf = mfCur;
  let totalTarget = curTotal;

  if (calcMode === 'new_cash') {
    targetIsa = isa;
    targetMf = isa * 0.25;
    totalTarget = targetIsa + targetMf;
  } else {
    totalTarget = curTotal;
    targetIsa = totalTarget * 0.80;
    targetMf = totalTarget * 0.20;
  }

  const targetDb = targetMf * 0.50;
  const targetCt = targetMf * 0.50;
  const diffDb = targetDb - dbCur;
  const diffCt = targetCt - ctCur;
  const diffMf = targetMf - mfCur;

  const dbPxKrw = (LIVE.prices['DBMF'] || 0) * fx;
  const ctPxKrw = (LIVE.prices['CTA'] || 0) * fx;
  const dbShDiff = dbPxKrw > 0 ? (diffDb / dbPxKrw) : 0;
  const ctShDiff = ctPxKrw > 0 ? (diffCt / ctPxKrw) : 0;

  document.getElementById('out-total').textContent = fmtKRW(totalTarget);
  document.getElementById('out-ratio').textContent = `현재 Core ${(100 - curMfPct).toFixed(1)}% : MF ${curMfPct.toFixed(1)}% (합계 ${fmtKRW(curTotal)})`;

  const t1El = document.getElementById('out-tier1');
  const t1Sub = document.getElementById('out-tier1-sub');
  if (calcMode === 'new_cash') {
    if (diffMf > 50000) {
      t1El.className = 'kpi-val warn';
      t1El.textContent = `메리츠 신규 입금 ${fmtKRW(diffMf)}`;
      t1Sub.textContent = `ISA 출금 0원 · 메리츠 목표 20%(${fmtKRW(targetMf)}) 달성`;
    } else if (Math.abs(curMfPct - 20.0) < 5.0) {
      t1El.className = 'kpi-val pos';
      t1El.textContent = 'HOLD (밴드 내 유지)';
      t1Sub.textContent = `MF 비중 ${curMfPct.toFixed(1)}% (허용 15%~25%) — 이동 불필요`;
    } else {
      t1El.className = 'kpi-val ok';
      t1El.textContent = `메리츠 비중 초과 (${curMfPct.toFixed(1)}%)`;
      t1Sub.textContent = `한투 ISA 추가 입금 또는 모드 A로 80:20 조정`;
    }
  } else {
    if (Math.abs(curMfPct - 20.0) >= 5.0) {
      t1El.className = 'kpi-val warn';
      t1El.textContent = diffMf >= 0 ? `ISA → 메리츠 ${fmtKRW(diffMf)}` : `메리츠 → ISA ${fmtKRW(-diffMf)}`;
      t1Sub.textContent = `±5%p 밴드 이탈 (현재 MF ${curMfPct.toFixed(1)}% → 목표 20.0%)`;
    } else {
      t1El.className = 'kpi-val pos';
      t1El.textContent = 'HOLD (계좌 이동 없음)';
      t1Sub.textContent = `현재 MF ${curMfPct.toFixed(1)}% (15%~25% 밴드 내 · 양도세·환전 절감)`;
    }
  }

  document.getElementById('out-dbmf-ord').textContent = `${fmtSignedKRW(diffDb)} (${dbShDiff >= 0 ? '+' : ''}${dbShDiff.toFixed(1)}주)`;
  document.getElementById('out-dbmf-sub').textContent = `목표 ${fmtKRW(targetDb)} ($${(targetDb / fx).toFixed(0)} · $${(LIVE.prices['DBMF'] || 0).toFixed(2)})`;

  document.getElementById('out-cta-ord').textContent = `${fmtSignedKRW(diffCt)} (${ctShDiff >= 0 ? '+' : ''}${ctShDiff.toFixed(1)}주)`;
  document.getElementById('out-cta-sub').textContent = `목표 ${fmtKRW(targetCt)} ($${(targetCt / fx).toFixed(0)} · $${(LIVE.prices['CTA'] || 0).toFixed(2)})`;

  let html = '';
  for (const r of LIVE.rows) {
    const isMeritz = (r.venue === 'MERITZ');
    const tgtKrw = isMeritz ? (targetMf * r.in_acct_w) : (targetIsa * r.in_acct_w);
    const pxUsd = LIVE.prices[r.ticker] || 0;
    const shTxt = isMeritz && pxUsd > 0 ? `${(tgtKrw / (pxUsd * fx)).toFixed(1)}주` : '<span class="sub">ISA 국내ETF</span>';
    const vBadge = isMeritz ? '<span class="bd bd-meritz">메리츠 직투</span>' : '<span class="bd bd-isa">한투 ISA</span>';
    const trCls = isMeritz ? ' class="mf-row"' : '';
    const wCls = isMeritz ? 'pur' : (r.tot_w >= 0.10 ? 'pos' : 'ok');

    html += `<tr${trCls}>
      <td>${vBadge}</td>
      <td><b>${r.ticker}</b></td>
      <td class="sub">${r.taa_pct}</td>
      <td class="sub">${r.mac_pct}</td>
      <td>${(r.in_acct_w * 100).toFixed(1)}%</td>
      <td class="${wCls}">${(r.tot_w * 100).toFixed(1)}%</td>
      <td>$${pxUsd.toFixed(2)}</td>
      <td><b>${fmtKRW(tgtKrw)}</b></td>
      <td>${shTxt}</td>
      <td class="clip sub" title="${r.etf_guide}">${r.etf_guide}</td>
    </tr>`;
  }
  document.getElementById('order-tbody').innerHTML = html;
}

function ensureValCharts() {
  if (valChartsReady) {
    if (eqV11Inst) eqV11Inst.resize();
    if (ddV11Inst) ddV11Inst.resize();
    if (eqCoreInst) eqCoreInst.resize();
    return;
  }
  valChartsReady = true;

  eqV11Inst = new Chart(document.getElementById('eqChartV11'), {
    type: 'line',
    data: {
      labels: CHART.v11.labels,
      datasets: [
        { label: 'v1.1: Core 80% + DBMF 10% + CTA 10%', data: CHART.v11.eq.v11, borderColor: '#3fb950', borderWidth: 2.2, pointRadius: 0 },
        { label: 'v1.0: Core 100% 동결', data: CHART.v11.eq.core, borderColor: '#58a6ff', borderWidth: 1.6, borderDash: [4, 2], pointRadius: 0 },
        { label: 'MF 20% 단독 (DBMF+CTA)', data: CHART.v11.eq.mf, borderColor: '#bc8cff', borderWidth: 1.4, pointRadius: 0 },
        { label: 'SPY 단순보유', data: CHART.v11.eq.spy, borderColor: '#8b949e', borderWidth: 1.1, pointRadius: 0 }
      ]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        title: { display: true, text: 'v1.1 누적 수익 곡선 (2019-06~최신 · 기준=100 · 로그)', color: '#c9d1d9', font: { size: 10 } },
        legend: { labels: { color: '#c9d1d9', font: { size: 8.6 }, boxWidth: 9, padding: 5 } }
      },
      scales: {
        x: { ticks: { color: '#8b949e', maxTicksLimit: 7, font: { size: 8.6 } }, grid: { color: '#262626' } },
        y: { type: 'logarithmic', ticks: { color: '#8b949e', font: { size: 8.6 } }, grid: { color: '#262626' } }
      }
    }
  });

  ddV11Inst = new Chart(document.getElementById('ddChartV11'), {
    type: 'line',
    data: {
      labels: CHART.v11.labels,
      datasets: [
        { label: 'v1.0: Core 100% 동결', data: CHART.v11.dd.core, borderColor: '#ff7b72', borderWidth: 1.6, borderDash: [3, 2], pointRadius: 0 },
        { label: 'v1.1: Core 80% + DBMF 10% + CTA 10%', data: CHART.v11.dd.v11, borderColor: '#3fb950', backgroundColor: 'rgba(63,185,80,0.13)', fill: true, borderWidth: 2.0, pointRadius: 0 }
      ]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        title: { display: true, text: '전고점 대비 낙폭(Underwater %) — 하락 방어 & 회복 단축', color: '#c9d1d9', font: { size: 10 } },
        legend: { labels: { color: '#c9d1d9', font: { size: 8.6 }, boxWidth: 9, padding: 5 } }
      },
      scales: {
        x: { ticks: { color: '#8b949e', maxTicksLimit: 7, font: { size: 8.6 } }, grid: { color: '#262626' } },
        y: { ticks: { color: '#8b949e', font: { size: 8.6 }, callback: v => v + '%' }, grid: { color: '#262626' } }
      }
    }
  });

  eqCoreInst = new Chart(document.getElementById('eqChartCore'), {
    type: 'line',
    data: {
      labels: CHART.core11y.labels,
      datasets: [
        { label: '코어 50:50 (단일계좌 상쇄)', data: CHART.core11y.net50, borderColor: '#3fb950', borderWidth: 2.1, pointRadius: 0 },
        { label: '코어 70:30 (성장)', data: CHART.core11y.net70, borderColor: '#58a6ff', borderWidth: 1.5, pointRadius: 0 },
        { label: '1호 TAA v2.2', data: CHART.core11y.taa, borderColor: '#e3b341', borderWidth: 1.1, borderDash: [4, 3], pointRadius: 0 },
        { label: '2호 Macro v1.1', data: CHART.core11y.mac, borderColor: '#39c5cf', borderWidth: 1.3, borderDash: [2, 2], pointRadius: 0 },
        { label: 'SPY 단순보유', data: CHART.core11y.spy, borderColor: '#8b949e', borderWidth: 1.0, pointRadius: 0 }
      ]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        title: { display: true, text: '코어 엔진 장기 누적 수익 곡선 (기준=100)', color: '#c9d1d9', font: { size: 10 } },
        legend: { labels: { color: '#c9d1d9', font: { size: 8.8 }, boxWidth: 10, padding: 5 } }
      },
      scales: {
        x: { ticks: { color: '#8b949e', maxTicksLimit: 10, font: { size: 8.6 } }, grid: { color: '#262626' } },
        y: { ticks: { color: '#8b949e', font: { size: 8.6 } }, grid: { color: '#262626' } }
      }
    }
  });
}

function switchTab(tabId, btn) {
  document.querySelectorAll('.tab-pane').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
  document.getElementById(tabId).classList.add('active');
  btn.classList.add('active');
  if (tabId === 'tab-val') requestAnimationFrame(ensureValCharts);
}

renderWeightBars();
loadSavedInputs();
recalcOrders();
</script>
</body>
</html>
"""


def main() -> None:
    px, vix_df, dbmf_s, cta_s, usdkrw = fetch_all_data(period="12y")
    res = run_unified_engine(px, vix_df, cost_bps=COST_BPS, band_threshold=BAND_THRESHOLD)
    res_c20 = run_unified_engine(px, vix_df, cost_bps=20.0, band_threshold=BAND_THRESHOLD)
    res_nb = run_unified_engine(px, vix_df, cost_bps=COST_BPS, band_threshold=0.0)

    daily_ret = res["daily_ret"]
    oos_start = res["oos_start"]
    oos_slice = slice(oos_start, None)

    net50_r = res["net50_r"].iloc[oos_slice]
    net50_to = res["net50_to"].iloc[oos_slice]
    net70_r = res["net70_r"].iloc[oos_slice]
    net70_to = res["net70_to"].iloc[oos_slice]
    taa_r = res["taa_r"].iloc[oos_slice]
    taa_to = res["taa_to"].iloc[oos_slice]
    mac_r = res["mac_r"].iloc[oos_slice]
    mac_to = res["mac_to"].iloc[oos_slice]
    spy_r = daily_ret["SPY"].iloc[oos_slice]
    shy_r = daily_ret[SAFE_ASSET].iloc[oos_slice]

    # 분리 계좌 50:50 대조군 & 60/40 벤치마크
    sep50_r = combine_separate_accounts(taa_r, mac_r, 0.50, 0.50)
    sep50_to = 0.50 * taa_to + 0.50 * mac_to
    b6040_w = _norm_w({"SPY": 0.60, "TLT": 0.40}, COMBINED_ASSETS)
    b6040_r_all, b6040_to_all = simulate_portfolio(
        daily_ret, COMBINED_ASSETS, {i + 1: b6040_w for i in res["rebal_indices"]},
        cost_bps=COST_BPS, band_threshold=0.0,
    )

    st_n50 = calc_metrics(net50_r, net50_to)
    st_n70 = calc_metrics(net70_r, net70_to)
    st_taa = calc_metrics(taa_r, taa_to)
    st_mac = calc_metrics(mac_r, mac_to)
    st_sep50 = calc_metrics(sep50_r, sep50_to)
    st_6040 = calc_metrics(b6040_r_all.iloc[oos_slice], b6040_to_all.iloc[oos_slice])
    st_spy = calc_metrics(spy_r)

    # ================= v1.1 2단 계층형 밴드 백테스트 (확장 2019-06~ & 동시 실측 2022-03~) =================
    ext_start_idx = max(oos_start, int(px.index.searchsorted(pd.Timestamp(EXT_EVAL_START))))
    ext_dates = px.index[ext_start_idx:]
    ext_years = max(1e-6, (ext_dates[-1] - ext_dates[0]).days / 365.25)

    core10_ext = res["net50_r"].iloc[ext_start_idx:]
    core20_ext = res_c20["net50_r"].iloc[ext_start_idx:]
    shy_ext = daily_ret[SAFE_ASSET].iloc[ext_start_idx:]
    spy_ext = daily_ret["SPY"].iloc[ext_start_idx:]

    db_ext = dbmf_s.reindex(ext_dates).ffill().pct_change().fillna(0.0).to_numpy(dtype=float, copy=True)
    ct_al_ext = cta_s.reindex(ext_dates)
    ct_avail_ext = ct_al_ext.notna().to_numpy(dtype=bool, copy=True)
    ct_ext = ct_al_ext.ffill().pct_change().fillna(0.0).to_numpy(dtype=float, copy=True)
    ct_ext[~ct_avail_ext] = 0.0

    sim_ext10 = simulate_two_tier_v11(
        ext_dates, core10_ext.to_numpy(dtype=float, copy=True), db_ext, ct_ext, ct_avail_ext, "dbmf_cta_1to1", COST_BPS
    )
    sim_ext20 = simulate_two_tier_v11(
        ext_dates, core20_ext.to_numpy(dtype=float, copy=True), db_ext, ct_ext, ct_avail_ext, "dbmf_cta_1to1", 20.0
    )
    sim_ext_db10 = simulate_two_tier_v11(
        ext_dates, core10_ext.to_numpy(dtype=float, copy=True), db_ext, ct_ext, ct_avail_ext, "dbmf_only", COST_BPS
    )
    sim_ext_db20 = simulate_two_tier_v11(
        ext_dates, core20_ext.to_numpy(dtype=float, copy=True), db_ext, ct_ext, ct_avail_ext, "dbmf_only", 20.0
    )

    v11_ext_s = pd.Series(sim_ext10["rets"], index=ext_dates)
    v11_ext20_s = pd.Series(sim_ext20["rets"], index=ext_dates)
    db_only_ext_s = pd.Series(sim_ext_db10["rets"], index=ext_dates)
    db_only_ext20_s = pd.Series(sim_ext_db20["rets"], index=ext_dates)
    mf_only_ext_s = pd.Series(np.where(ct_avail_ext, 0.5 * db_ext + 0.5 * ct_ext, db_ext), index=ext_dates)

    sim_start_idx = max(ext_start_idx, int(px.index.searchsorted(cta_s.index[0])))
    sim_dates = px.index[sim_start_idx:]
    sim_years = max(1e-6, (sim_dates[-1] - sim_dates[0]).days / 365.25)

    core10_sim = res["net50_r"].iloc[sim_start_idx:]
    core20_sim = res_c20["net50_r"].iloc[sim_start_idx:]
    shy_sim = daily_ret[SAFE_ASSET].iloc[sim_start_idx:]
    spy_sim = daily_ret["SPY"].iloc[sim_start_idx:]
    db_sim = dbmf_s.reindex(sim_dates).ffill().pct_change().fillna(0.0).to_numpy(dtype=float, copy=True)
    ct_sim = cta_s.reindex(sim_dates).ffill().pct_change().fillna(0.0).to_numpy(dtype=float, copy=True)
    ct_avail_sim = np.ones(len(sim_dates), dtype=bool)

    sim_cur10 = simulate_two_tier_v11(
        sim_dates, core10_sim.to_numpy(dtype=float, copy=True), db_sim, ct_sim, ct_avail_sim, "dbmf_cta_1to1", COST_BPS
    )
    sim_cur20 = simulate_two_tier_v11(
        sim_dates, core20_sim.to_numpy(dtype=float, copy=True), db_sim, ct_sim, ct_avail_sim, "dbmf_cta_1to1", 20.0
    )

    v11_sim_s = pd.Series(sim_cur10["rets"], index=sim_dates)
    v11_sim20_s = pd.Series(sim_cur20["rets"], index=sim_dates)
    mf_only_sim_s = pd.Series(0.5 * db_sim + 0.5 * ct_sim, index=sim_dates)

    m_sim_v11 = calc_metrics(v11_sim_s, shy_r=shy_sim, core_ref=core10_sim, spy_ref=spy_sim)
    m_sim_v11_20 = calc_metrics(v11_sim20_s, shy_r=shy_sim, core_ref=core20_sim, spy_ref=spy_sim)
    m_sim_core = calc_metrics(core10_sim, shy_r=shy_sim, core_ref=core10_sim, spy_ref=spy_sim)
    m_sim_core20 = calc_metrics(core20_sim, shy_r=shy_sim, core_ref=core20_sim, spy_ref=spy_sim)
    m_sim_mf = calc_metrics(mf_only_sim_s, shy_r=shy_sim, core_ref=core10_sim, spy_ref=spy_sim)
    m_sim_spy = calc_metrics(spy_sim, shy_r=shy_sim, core_ref=core10_sim, spy_ref=spy_sim)

    m_ext_v11 = calc_metrics(v11_ext_s, shy_r=shy_ext, core_ref=core10_ext, spy_ref=spy_ext)
    m_ext_v11_20 = calc_metrics(v11_ext20_s, shy_r=shy_ext, core_ref=core20_ext, spy_ref=spy_ext)
    m_ext_db = calc_metrics(db_only_ext_s, shy_r=shy_ext, core_ref=core10_ext, spy_ref=spy_ext)
    m_ext_db20 = calc_metrics(db_only_ext20_s, shy_r=shy_ext, core_ref=core20_ext, spy_ref=spy_ext)
    m_ext_core = calc_metrics(core10_ext, shy_r=shy_ext, core_ref=core10_ext, spy_ref=spy_ext)
    m_ext_core20 = calc_metrics(core20_ext, shy_r=shy_ext, core_ref=core20_ext, spy_ref=spy_ext)
    m_ext_mf = calc_metrics(mf_only_ext_s, shy_r=shy_ext, core_ref=core10_ext, spy_ref=spy_ext)
    m_ext_spy = calc_metrics(spy_ext, shy_r=shy_ext, core_ref=core10_ext, spy_ref=spy_ext)

    # 무결성 검증 (v1.1 60일 절단) & 시너지 진단
    la_check = verify_no_lookahead_v11(
        px, vix_df, dbmf_s, cta_s, res, sim_ext10["rets"], ext_start_idx, cutoff=LOOKAHEAD_CUTOFF
    )
    corr_all = float(taa_r.corr(mac_r))
    down_mask = taa_r < 0
    corr_down = float(taa_r[down_mask].corr(mac_r[down_mask])) if down_mask.sum() > 20 else 0.0
    k_taa, k_mac = calc_kelly_split(taa_r, mac_r, shy_r)
    to_saved = st_sep50["ann_to"] - st_n50["ann_to"]

    # 라이브 시그널 계산 & CSV · 봉인 로그 저장
    live_idx = len(px) - 1
    w_taa_live = compute_taa_v22_at(px, live_idx)
    w_mac_live, p_states = compute_macro_v11_at(px, res["ind"], live_idx)
    w_50_live = blend_weights(w_taa_live, w_mac_live, 0.50, 0.50)
    w_70_live = blend_weights(w_taa_live, w_mac_live, 0.70, 0.30)

    w_v11_live = make_v11_weights(w_50_live)
    last_rebal_dt = px.index[res["rebal_indices"][-1]]
    w_v11_rebal = make_v11_weights(res["net50_by_date"][last_rebal_dt])

    live_date = px.index[-1].strftime("%Y-%m-%d")
    latest_rebal_date = last_rebal_dt.strftime("%Y-%m-%d")
    now_str = datetime.now(TZ_KR).strftime("%Y-%m-%d %H:%M KST")

    px_eval = px.copy()
    px_eval["DBMF"] = dbmf_s.reindex(px.index).ffill()
    px_eval["CTA"] = cta_s.reindex(px.index).ffill()

    log_df = update_portfolio_signal_log(
        log_path=Path("quant_portfolio_signals_log.csv"),
        px_eval=px_eval,
        latest_rebal_date=latest_rebal_date,
        live_date=live_date,
        live_weights_v11=w_v11_live,
        rebal_weights_v11=w_v11_rebal,
        now_str=now_str,
    )
    export_orders_csv(
        out_path=Path("quant_portfolio_orders.csv"),
        live_date=live_date,
        px=px,
        w_taa=w_taa_live,
        w_mac=w_mac_live,
        w_50=w_50_live,
        w_70=w_70_live,
    )

    # 배지 HTML
    vr_now = float(res["ind"]["vix_ratio5"].iloc[-1])
    vr_cls = "ok" if vr_now < 0.95 else ("warn" if vr_now < 1.02 else "danger")
    vr_lbl = "콘탱고" if vr_now < 0.95 else ("경계" if vr_now < 1.02 else "백워데이션")
    la_cls = "ok" if la_check["passed"] else "danger"
    diag_badges = "".join([
        f"<span class='pill {la_cls}'>선행편향 검증: {la_check['detail']}</span>",
        f"<span class='pill pur'>MF vs Core 상관계수: {m_sim_mf['corr_core']:+.2f} (1단 이동 {sim_ext10['tier1_moves']}회)</span>",
        f"<span class='pill ok'>코어 상쇄 회전율 절감: -{max(0.0, to_saved):.0f}%p/년</span>",
        f"<span class='pill {vr_cls}'>VIX/VIX3M(5D): {vr_now:.3f} ({vr_lbl})</span>",
    ])

    # Tab 1: 라이브 2계좌 데이터 JSON
    prices_now = {s: round(float(px[s].iloc[-1]), 2) for s in COMBINED_ASSETS}
    prices_now["DBMF"] = round(float(dbmf_s.iloc[-1]), 2)
    prices_now["CTA"] = round(float(cta_s.iloc[-1]), 2)

    live_rows = []
    active_core = sorted(
        [(s, w_50_live[s]) for s in COMBINED_ASSETS if w_50_live[s] >= 0.001],
        key=lambda x: -x[1],
    )
    for sym, w_c in active_core:
        role, guide = ASSET_META[sym]
        wt = w_taa_live[sym] * 100.0
        wm = w_mac_live[sym] * 100.0
        live_rows.append({
            "venue": "ISA",
            "ticker": sym,
            "role": role,
            "taa_pct": f"{wt:.1f}%" if wt >= 0.1 else "-",
            "mac_pct": f"{wm:.1f}%" if wm >= 0.1 else "-",
            "in_acct_w": round(w_c, 5),
            "tot_w": round(w_c * CORE_WEIGHT, 5),
            "etf_guide": guide,
        })
    for sym in ("DBMF", "CTA"):
        role, guide = ASSET_META[sym]
        live_rows.append({
            "venue": "MERITZ",
            "ticker": sym,
            "role": role,
            "taa_pct": "-",
            "mac_pct": "-",
            "in_acct_w": 0.50,
            "tot_w": 0.10,
            "etf_guide": guide,
        })

    regime_summary = (
        f"* <b>현재 2호 Macro 레짐:</b> 변동성({p_states['P1_Vol']}) · 신용({p_states['P2_Credit']}) · "
        f"경기({p_states['P3_Cycle']}) · 인플레/달러({p_states['P4_Infl']})"
    )

    # 봉인 로그 HTML
    log_rows = []
    for _, r in log_df.head(5).iterrows():
        ex = r["excess_ret_pct"]
        ex_cls = "pos" if str(ex).startswith("+") else ("danger" if str(ex).startswith("-") else "")
        log_rows.append(
            f"<tr><td>{r['rebalance_date']}</td><td><b>{r['model']}</b></td>"
            f"<td class='clip' title='{r['target_weights']}'>{r['target_weights']}</td>"
            f"<td>{r['eval_date'] or '대기'}</td><td>{r['port_ret_pct'] or '대기'}</td>"
            f"<td>{r['spy_ret_pct'] or '-'}</td><td class='{ex_cls}'>{ex or '-'}</td><td>{r['status']}</td></tr>"
        )

    # Tab 2-1: v1.1 2단 밴드 백테스트 표
    v11_bt_specs = [
        (f"[실측 {sim_years:.1f}년] v1.1: Core 80% + DBMF 10% + CTA 10% (2단밴드)", m_sim_v11, m_sim_v11_20["sharpe"], f"{sim_cur10['tier1_moves']}회", "champ"),
        (f"[실측 {sim_years:.1f}년] v1.0: Core 100% 동결 기준선", m_sim_core, m_sim_core20["sharpe"], "-", "hl2"),
        (f"[실측 {sim_years:.1f}년] MF 단독 (DBMF 50% + CTA 50%)", m_sim_mf, max(0.0, m_sim_mf["sharpe"] - 0.01), "-", ""),
        (f"[실측 {sim_years:.1f}년] SPY 단순보유", m_sim_spy, m_sim_spy["sharpe"], "-", "bench"),
        (f"[확장 {ext_years:.1f}년] v1.1: Core 80% + MF 20% (DBMF→DBMF+CTA)", m_ext_v11, m_ext_v11_20["sharpe"], f"{sim_ext10['tier1_moves']}회", "champ"),
        (f"[확장 {ext_years:.1f}년] 대조군: Core 80% + DBMF 20% 단독", m_ext_db, m_ext_db20["sharpe"], f"{sim_ext_db10['tier1_moves']}회", ""),
        (f"[확장 {ext_years:.1f}년] v1.0: Core 100% 동결 기준선", m_ext_core, m_ext_core20["sharpe"], "-", "hl2"),
        (f"[확장 {ext_years:.1f}년] SPY 단순보유", m_ext_spy, m_ext_spy["sharpe"], "-", "bench"),
    ]
    v11_bt_rows = []
    for lbl, m, sh20, moves, rcls in v11_bt_specs:
        tr_a = f" class='{rcls}'" if rcls else ""
        r22 = f"{m['ret_2022']:+.1f}%" if np.isfinite(m["ret_2022"]) else "-"
        v11_bt_rows.append(
            f"<tr{tr_a}><td><b>{lbl}</b></td>"
            f"<td>{m['cagr']:+.2f}%</td><td>{m['vol']:.1f}%</td>"
            f"<td class='{'pos' if m['sharpe'] >= 1.0 else 'ok'}'>{m['sharpe']:.2f}</td>"
            f"<td class='{'pos' if sh20 >= 0.9 else 'warn'}'>{sh20:.2f}</td>"
            f"<td class='danger'>{m['mdd']:.1f}% <span class='sub'>({m['mdd_dur_mo']:.1f}m)</span></td>"
            f"<td>{m['ulcer']:.2f}</td><td>{m['calmar']:.2f}</td>"
            f"<td class='{'pos' if np.isfinite(m['ret_2022']) and m['ret_2022'] > -8 else 'sub'}'>{r22}</td>"
            f"<td class='{'pos' if abs(m['corr_core']) < 0.2 else 'sub'}'>{m['corr_core']:+.2f}</td>"
            f"<td class='ok'>{moves}</td></tr>"
        )

    # Tab 2-2: 장기 코어 OOS 성과표
    stats_list = [
        ("통합 Core: TAA 50 + Macro 50 (단일계좌 상쇄)", st_n50, "hl"),
        ("통합 Growth: TAA 70 + Macro 30 (단일계좌 상쇄)", st_n70, "hl2"),
        ("1호 단독: Quant TAA v2.2 (월간 · Ens6)", st_taa, ""),
        ("2호 단독: Quant Macro v1.1 (월간 · Regime4)", st_mac, ""),
        ("60/40 (SPY+TLT)", st_6040, ""),
        ("SPY 단순보유", st_spy, "bench"),
    ]
    perf_rows = []
    for label, st, row_cls in stats_list:
        cls_attr = f" class='{row_cls}'" if row_cls else ""
        sh_cls = "pos" if st["sharpe"] >= 1.1 else ("ok" if st["sharpe"] >= 0.9 else ("warn" if st["sharpe"] >= 0.7 else "danger"))
        dur_str = f"{st['mdd_dur_days']}일 ({st['mdd_dur_mo']:.1f}m)"
        perf_rows.append(
            f"<tr{cls_attr}><td><b>{label}</b></td><td>{st['cagr']:+.2f}%</td>"
            f"<td class='{sh_cls}'>{st['sharpe']:.2f}</td><td>{st['mdd']:.1f}%</td>"
            f"<td>{dur_str}</td><td>{st['calmar']:.2f}</td><td>{st['win_rate']:.1f}%</td>"
            f"<td>{st['vol']:.1f}%</td><td>{st['ann_to']:.0f}%</td></tr>"
        )

    # Tab 2-3: 시너지 & 상쇄 진단
    dur_gain_v11 = m_sim_core["mdd_dur_mo"] - m_sim_v11["mdd_dur_mo"]
    synergy_rows = "".join([
        f"<tr><td><b>v1.1 MF(DBMF+CTA) vs Core 상관계수</b></td><td class='pur'>{m_sim_mf['corr_core']:+.2f}</td><td>SPY 대비 {m_sim_mf['corr_spy']:+.2f} (비상관 방어 축)</td></tr>",
        f"<tr><td>v1.1 최장 회복기간 단축 (실측 {sim_years:.1f}년)</td><td class='pos'>{dur_gain_v11:+.1f}개월</td><td>Core {m_sim_core['mdd_dur_mo']:.1f}m → v1.1 {m_sim_v11['mdd_dur_mo']:.1f}m (UI {m_sim_core['ulcer']:.2f}→{m_sim_v11['ulcer']:.2f})</td></tr>",
        f"<tr><td>코어 1호(TAA) vs 2호(Macro) 상관계수</td><td class='cyan'>{corr_all:+.2f}</td><td>TAA 손실일 조건부 상관계수 {corr_down:+.2f}</td></tr>",
        f"<tr><td>단일계좌 상쇄(Netting) 회전율 절감</td><td class='pos'>-{to_saved:.0f}%p/년</td><td>분리계좌 {st_sep50['ann_to']:.0f}% → 통합상쇄 {st_n50['ann_to']:.0f}%</td></tr>",
        f"<tr><td>이론 켈리 최적 코어 배분 (F*=C⁻¹M)</td><td class='ok'>TAA {k_taa:.0f}% : Macro {k_mac:.0f}%</td><td>월간 통일 공분산 기반 이론 배분 참고치</td></tr>",
    ])

    # Tab 2-4: 비용 스트레스 & 밴드 민감도
    ablation_list = [
        ("기준: 코어 50:50 (단일계좌 상쇄 · ±5%p · 10bps)", st_n50, True),
        ("분리 계좌 50:50 비교 (상쇄 미적용)", st_sep50, False),
        ("- 5%p 비중 밴드 제거 (매월 전액 조정)", calc_metrics(res_nb["net50_r"].iloc[oos_slice], res_nb["net50_to"].iloc[oos_slice]), False),
        ("비용 2배 스트레스 (편도 20bps)", calc_metrics(res_c20["net50_r"].iloc[oos_slice], res_c20["net50_to"].iloc[oos_slice]), False),
    ]
    ablation_rows = []
    for label, st, is_base in ablation_list:
        cls = " class='hl'" if is_base else ""
        sh_cls = "pos" if st["sharpe"] >= 1.1 else ("ok" if st["sharpe"] >= 0.9 else "warn")
        ablation_rows.append(
            f"<tr{cls}><td>{label}</td><td>{st['cagr']:+.2f}%</td>"
            f"<td class='{sh_cls}'>{st['sharpe']:.2f}</td><td>{st['mdd']:.1f}%</td>"
            f"<td>{st['mdd_dur_days']}일</td><td>{st['ann_to']:.0f}%</td></tr>"
        )

    # Tab 2-5: 연도별 OOS 수익률 비교
    yr_df = pd.DataFrame({
        "n50": net50_r,
        "taa": taa_r,
        "mac": mac_r,
        "spy": spy_r,
    })
    yr_rets = ((1.0 + yr_df).resample("YE").prod() - 1.0) * 100.0
    v11_yr_rets = ((1.0 + v11_ext_s).resample("YE").prod() - 1.0) * 100.0
    v11_yr_cnt = v11_ext_s.resample("YE").count()
    cur_yr = px.index[-1].year

    yearly_rows = []
    for dt_y, row_y in yr_rets.tail(8).iterrows():
        y_num = dt_y.year
        yr_label = str(y_num) + (" (YTD)" if y_num == cur_yr else "")
        cells = []
        if dt_y in v11_yr_rets.index and (v11_yr_cnt.loc[dt_y] >= 200 or y_num == cur_yr):
            v_val = float(v11_yr_rets.loc[dt_y])
            v_cls = "pos" if v_val > 0 else ("danger" if v_val < 0 else "")
            cells.append(f"<td class='{v_cls}'><b>{v_val:+.1f}%</b></td>")
        else:
            cells.append("<td class='sub'>-</td>")
        for col in ("n50", "taa", "mac", "spy"):
            val = float(row_y[col])
            c_cls = "pos" if val > 0 else ("danger" if val < 0 else "")
            cells.append(f"<td class='{c_cls}'>{val:+.1f}%</td>")
        yearly_rows.append(f"<tr><td><b>{yr_label}</b></td>{''.join(cells)}</tr>")

    consistency_note = (
        f"* v1.1 현재 낙폭 지속: <b>{m_ext_v11['cur_dd_days']}거래일</b> (Core 100% {m_ext_core['cur_dd_days']}거래일) | "
        f"v1.1 2019년 이전 구간은 DBMF 상장 전이므로 '-' 표기 · 선행편향 검증: {la_check['detail']}"
    )

    # 차트 JSON
    v11_eq_df = pd.DataFrame({
        "v11": m_ext_v11["equity"] * 100.0,
        "core": m_ext_core["equity"] * 100.0,
        "mf": m_ext_mf["equity"] * 100.0,
        "spy": m_ext_spy["equity"] * 100.0,
    }, index=ext_dates).resample("W-FRI").last().dropna()

    v11_dd_df = pd.DataFrame({
        "v11": m_ext_v11["dd_pct"],
        "core": m_ext_core["dd_pct"],
    }, index=ext_dates).resample("W-FRI").min().dropna()

    core_eq_df = pd.DataFrame({
        "net50": st_n50["equity"] * 100.0,
        "net70": st_n70["equity"] * 100.0,
        "taa": st_taa["equity"] * 100.0,
        "mac": st_mac["equity"] * 100.0,
        "spy": st_spy["equity"] * 100.0,
    }).resample("W-FRI").last().dropna()

    live_payload = {"usdkrw": round(usdkrw, 1), "prices": prices_now, "rows": live_rows}
    chart_payload = {
        "v11": {
            "labels": [d.strftime("%Y-%m-%d") for d in v11_eq_df.index],
            "eq": {k: [round(float(x), 2) for x in v11_eq_df[k]] for k in v11_eq_df.columns},
            "dd": {k: [round(float(x), 2) for x in v11_dd_df[k]] for k in v11_dd_df.columns},
        },
        "core11y": {
            "labels": [d.strftime("%Y-%m-%d") for d in core_eq_df.index],
            "net50": [round(float(x), 2) for x in core_eq_df["net50"]],
            "net70": [round(float(x), 2) for x in core_eq_df["net70"]],
            "taa": [round(float(x), 2) for x in core_eq_df["taa"]],
            "mac": [round(float(x), 2) for x in core_eq_df["mac"]],
            "spy": [round(float(x), 2) for x in core_eq_df["spy"]],
        },
    }

    oos_period = f"{px.index[oos_start].strftime('%Y-%m-%d')} ~ {live_date}"
    html = (
        HTML_TEMPLATE
        .replace("__OOS_PERIOD__", oos_period)
        .replace("__LIVE_DATE__", live_date)
        .replace("__NOW_STR__", now_str)
        .replace("__USDKRW__", f"{usdkrw:,.1f}")
        .replace("__USDKRW_RAW__", f"{round(usdkrw):.0f}")
        .replace("__DIAG_BADGES__", diag_badges)
        .replace("__REGIME_SUMMARY__", regime_summary)
        .replace("__LOG_ROWS__", "".join(log_rows))
        .replace("__V11_BT_ROWS__", "".join(v11_bt_rows))
        .replace("__PERF_ROWS__", "".join(perf_rows))
        .replace("__SYNERGY_ROWS__", synergy_rows)
        .replace("__ABLATION_ROWS__", "".join(ablation_rows))
        .replace("__YEARLY_ROWS__", "".join(yearly_rows))
        .replace("__CONSISTENCY_NOTE__", consistency_note)
        .replace("__LIVE_JSON__", json.dumps(live_payload, ensure_ascii=False))
        .replace("__CHART_JSON__", json.dumps(chart_payload))
    )

    out_path = Path("docs/quant_portfolio_report.html")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(
        f"Generated {out_path} ({MODEL_VERSION}) | LookAhead={la_check['passed']} | "
        f"v1.1 Sim Sharpe={m_sim_v11['sharpe']:.2f} (vs Core {m_sim_core['sharpe']:.2f}) | "
        f"Live v1.1={weights_to_str(w_v11_live)}"
    )


if __name__ == "__main__":
    main()
