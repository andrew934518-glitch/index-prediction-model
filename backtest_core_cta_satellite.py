"""
Core (Quant Portfolio v1.0: TAA v2.2 50% + Macro v1.1 50%) + Managed Futures (CTA ETF) 20%
상관계수 · 위기 조건부 상관 · MDD · 회복기간(Duration) · 고통지수(Ulcer Index) · 비중 스윕 검증기

- 실행: python backtest_core_cta_satellite.py
- 출력: docs/core_cta_satellite_report.html, core_cta_satellite_summary.csv
"""

import json
import logging
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

try:
    TZ_KR = ZoneInfo("Asia/Seoul")
    TZ_US = ZoneInfo("America/New_York")
except Exception:
    TZ_KR = timezone(timedelta(hours=9))
    TZ_US = timezone(timedelta(hours=-5))

# 1) Core (Quant Portfolio v1.0) 유니버스 및 고정 상수
TAA_RISK_ASSETS = ["SPY", "QQQ", "EWY", "EFA", "GLD", "TLT"]
SAFE_ASSET = "SHY"
TAA_COLS = TAA_RISK_ASSETS + [SAFE_ASSET]

MACRO_ASSETS = ["SPY", "XLP", "HYG", "IEF", "TLT", "GLD", "DBC", "UUP", "SHY"]
MACRO_INDICATORS = ["XLY", "TIP", "^VIX", "^VIX3M"]
CORE_ASSETS = list(dict.fromkeys(TAA_COLS + MACRO_ASSETS))

# 2) Managed Futures (CTA ETF) 후보군
CTA_ETFS = ["DBMF", "KMLM", "CTA", "WTMF"]
ALL_FETCH = list(dict.fromkeys(CORE_ASSETS + MACRO_INDICATORS + CTA_ETFS))

SUB_CANDIDATES = {
    "Fast_Top2": ((21, 63, 126), 2),
    "Fast_Top3": ((21, 63, 126), 3),
    "Bal_Top2": ((63, 126, 189), 2),
    "Bal_Top3": ((63, 126, 189), 3),
    "Slow_Top2": ((63, 126, 252), 2),
    "Slow_Top3": ((63, 126, 252), 3),
}

WARMUP_DAYS = 252
BAND_THRESHOLD = 0.05
COST_BPS = 10.0
LOOKAHEAD_CUTOFF = 60

OUT_HTML = Path("docs/core_cta_satellite_report.html")
OUT_CSV = Path("core_cta_satellite_summary.csv")
CUSTOM_CORE_CSV = Path("core_daily_returns.csv")


def is_us_closed() -> tuple[bool, datetime.date]:
    now_us = datetime.now(TZ_US)
    closed = (now_us.hour > 16) or (now_us.hour == 16 and now_us.minute >= 15)
    return closed, now_us.date()


def fetch_price_panel(period: str = "12y") -> pd.DataFrame:
    """SPY 거래일 달력 기준 정렬. CTA ETF 상장 전 구간은 bfill 절대 금지(엄격 인과)."""
    closed, today_us = is_us_closed()
    raw = yf.download(
        tickers=ALL_FETCH,
        period=period,
        auto_adjust=True,
        threads=True,
        progress=False,
    )
    if raw is None or raw.empty:
        raise RuntimeError("yfinance download failed")

    close_df = raw["Close"].copy() if isinstance(raw.columns, pd.MultiIndex) else raw.copy()
    if close_df.index.tz is not None:
        close_df.index = close_df.index.tz_localize(None)
    close_df.index = close_df.index.normalize()
    close_df = close_df[np.logical_not(close_df.index.duplicated(keep="last"))].sort_index()
    if not closed:
        close_df = close_df[close_df.index.date < today_us]

    if "SPY" not in close_df.columns or SAFE_ASSET not in close_df.columns:
        raise RuntimeError("Missing SPY or SHY")

    master_idx = close_df["SPY"].replace(0, np.nan).dropna().index
    close_df = close_df.reindex(master_idx).replace(0, np.nan)

    # 코어 자산 및 지표는 모두 2014년 이전 상장 -> 최대 3일 ffill
    for sym in CORE_ASSETS + MACRO_INDICATORS:
        if sym in close_df.columns:
            close_df[sym] = close_df[sym].ffill(limit=3)
        else:
            close_df[sym] = np.nan

    # CTA ETF는 상장 이후 결측만 최대 2일 ffill, 상장 전 NaN은 절대 채우지 않음
    for sym in CTA_ETFS:
        if sym in close_df.columns:
            close_df[sym] = close_df[sym].ffill(limit=2)
        else:
            close_df[sym] = np.nan

    return close_df


def calc_taa_v22_weights(px: pd.DataFrame, ret_df: pd.DataFrame, idx_i: int) -> dict[str, float]:
    """TAA v2.2: 6종 모델 평균화 앙상블 + SHY 절대모멘텀 + 60일 역변동성."""
    sub_ws = []
    r_win = ret_df.iloc[idx_i - 59 : idx_i + 1]
    for lbs, top_k in SUB_CANDIDATES.values():
        shy_p0 = float(px[SAFE_ASSET].iloc[idx_i])
        shy_mom = float(np.mean([shy_p0 / float(px[SAFE_ASSET].iloc[idx_i - lb]) - 1.0 for lb in lbs]))
        mom = {}
        vol = {}
        for sym in TAA_RISK_ASSETS:
            p0 = float(px[sym].iloc[idx_i])
            mom[sym] = float(np.mean([p0 / float(px[sym].iloc[idx_i - lb]) - 1.0 for lb in lbs]))
            v = float(r_win[sym].std(ddof=1))
            vol[sym] = max(v if np.isfinite(v) else 0.01, 0.003)

        ranked = sorted(TAA_RISK_ASSETS, key=lambda s: mom[s], reverse=True)[:top_k]
        passed = [s for s in ranked if mom[s] > shy_mom]

        w = {c: 0.0 for c in CORE_ASSETS}
        w[SAFE_ASSET] = (top_k - len(passed)) / top_k
        if passed:
            inv_v = {s: 1.0 / vol[s] for s in passed}
            tot_iv = sum(inv_v.values())
            rb = len(passed) / top_k
            for s in passed:
                w[s] = float(rb * inv_v[s] / tot_iv)
        sub_ws.append(w)

    out = {c: float(np.mean([sw[c] for sw in sub_ws])) for c in CORE_ASSETS}
    s_tot = sum(out.values())
    return {c: v / s_tot for c, v in out.items()} if s_tot > 0 else out


def calc_macro_v11_weights(px: pd.DataFrame, idx_i: int) -> dict[str, float]:
    """
    Macro v1.1 (4대 매크로 필러 동일 가중 25%씩 · 월간 리밸런싱).
    P1: VIX/VIX3M 5일 평균 (0.95 / 1.02 임계치)
    P2: HYG/IEF 60일 추세 (신용)
    P3: XLY/XLP 60일 추세 (경기)
    P4: TIP/IEF · IEF · UUP 60일 추세 (인플레·금리·달러)
    """
    hist = px.iloc[: idx_i + 1]
    w_total = {c: 0.0 for c in CORE_ASSETS}

    def add_pillar(alloc: dict[str, float], weight: float = 0.25) -> None:
        for k, v in alloc.items():
            if k in w_total:
                w_total[k] += v * weight

    # P1: 변동성 기간구조
    vix = hist["^VIX"].dropna()
    vix3m = hist["^VIX3M"].dropna()
    if len(vix) >= 5 and len(vix3m) >= 5:
        ratio_5d = float((hist["^VIX"] / hist["^VIX3M"]).dropna().iloc[-5:].mean())
    else:
        ratio_5d = 0.96

    if ratio_5d < 0.95:
        add_pillar({"SPY": 0.45, "HYG": 0.25, "GLD": 0.15, "IEF": 0.15})
    elif ratio_5d < 1.02:
        add_pillar({"SPY": 0.25, "XLP": 0.25, "GLD": 0.25, "SHY": 0.25})
    else:
        add_pillar({"SHY": 0.45, "GLD": 0.30, "UUP": 0.25})

    # P2: 신용 스프레드 (HYG/IEF 60일선)
    hyg_ief = (hist["HYG"] / hist["IEF"]).dropna()
    tlt_s = hist["TLT"].dropna()
    credit_ok = len(hyg_ief) >= 60 and float(hyg_ief.iloc[-1]) > float(hyg_ief.iloc[-60:].mean())
    tlt_up = len(tlt_s) >= 60 and float(tlt_s.iloc[-1]) > float(tlt_s.iloc[-60:].mean())
    if credit_ok:
        add_pillar({"SPY": 0.40, "HYG": 0.35, "GLD": 0.25})
    elif tlt_up:
        add_pillar({"TLT": 0.45, "IEF": 0.30, "GLD": 0.25})
    else:
        add_pillar({"SHY": 0.45, "UUP": 0.30, "GLD": 0.25})

    # P3: 경기 사이클 (XLY/XLP 60일선)
    xly_xlp = (hist["XLY"] / hist["XLP"]).dropna()
    cycle_up = len(xly_xlp) >= 60 and float(xly_xlp.iloc[-1]) > float(xly_xlp.iloc[-60:].mean())
    if cycle_up:
        add_pillar({"SPY": 0.45, "DBC": 0.20, "IEF": 0.20, "GLD": 0.15})
    else:
        add_pillar({"XLP": 0.35, "GLD": 0.30, "IEF": 0.20, "SHY": 0.15})

    # P4: 인플레 · 금리 · 달러
    tip_ief = (hist["TIP"] / hist["IEF"]).dropna()
    ief_s = hist["IEF"].dropna()
    uup_s = hist["UUP"].dropna()
    infl_up = len(tip_ief) >= 60 and float(tip_ief.iloc[-1]) > float(tip_ief.iloc[-60:].mean())
    bond_up = len(ief_s) >= 60 and float(ief_s.iloc[-1]) > float(ief_s.iloc[-60:].mean())
    usd_up = len(uup_s) >= 60 and float(uup_s.iloc[-1]) > float(uup_s.iloc[-60:].mean())

    if infl_up and not bond_up:
        add_pillar({"DBC": 0.35, "GLD": 0.30, "UUP": 0.20, "SHY": 0.15})
    elif infl_up and bond_up:
        add_pillar({"GLD": 0.40, "DBC": 0.25, "IEF": 0.20, "SPY": 0.15})
    elif (not infl_up) and bond_up:
        add_pillar({"TLT": 0.40, "IEF": 0.30, "GLD": 0.20, "XLP": 0.10})
    else:
        if usd_up:
            add_pillar({"UUP": 0.40, "SHY": 0.40, "GLD": 0.20})
        else:
            add_pillar({"SHY": 0.50, "GLD": 0.30, "XLP": 0.20})

    tot = sum(w_total.values())
    return {c: v / tot for c, v in w_total.items()} if tot > 0 else w_total


def simulate_core_engine(
    close_df: pd.DataFrame,
    band_threshold: float = BAND_THRESHOLD,
    cost_bps: float = COST_BPS,
) -> dict:
    """Core (TAA v2.2 50% + Macro v1.1 50%) 통합 시뮬레이션 (내부 상쇄 + ±5%p 밴드 + t+1 체결)."""
    px = close_df[CORE_ASSETS].copy()
    ret_df = px.pct_change(fill_method=None).fillna(0.0)
    idx = px.index
    n = len(idx)

    rebal_indices = [
        i for i in range(WARMUP_DAYS, n - 2)
        if idx[i].month != idx[i + 1].month
    ]
    if not rebal_indices:
        raise RuntimeError("No rebalance dates found")

    exec_core: dict[int, dict[str, float]] = {}
    exec_taa: dict[int, dict[str, float]] = {}
    exec_mac: dict[int, dict[str, float]] = {}

    for i in rebal_indices:
        w_t = calc_taa_v22_weights(close_df, ret_df, i)
        w_m = calc_macro_v11_weights(close_df, i)
        w_c = {c: 0.5 * w_t[c] + 0.5 * w_m[c] for c in CORE_ASSETS}
        exec_taa[i + 1] = w_t
        exec_mac[i + 1] = w_m
        exec_core[i + 1] = w_c

    def run_nav(exec_map: dict[int, dict[str, float]]) -> tuple[pd.Series, pd.Series]:
        ret_mat = ret_df[CORE_ASSETS].values.astype(float)
        net_r = np.zeros(n, dtype=float)
        one_way_to = np.zeros(n, dtype=float)
        w = np.zeros(len(CORE_ASSETS), dtype=float)
        w[CORE_ASSETS.index(SAFE_ASSET)] = 1.0

        for t in range(1, n):
            r_t = ret_mat[t]
            gross_r = float(np.dot(w, r_t))
            w_after = w * (1.0 + r_t)
            if w_after.sum() > 0:
                w = w_after / w_after.sum()

            cost = 0.0
            if t in exec_map:
                target = np.array([exec_map[t][c] for c in CORE_ASSETS], dtype=float)
                if band_threshold > 0:
                    diff = np.abs(target - w)
                    if np.all(diff < band_threshold):
                        eff = w.copy()
                    else:
                        moved = diff >= band_threshold
                        eff = w.copy()
                        avail = 1.0 - float(w[np.logical_not(moved)].sum())
                        m_sum = float(target[moved].sum())
                        if m_sum > 0.0 and avail >= 0.0:
                            eff[moved] = target[moved] * (avail / m_sum)
                        else:
                            eff = target.copy()
                else:
                    eff = target.copy()

                traded = float(np.abs(eff - w).sum())
                cost = traded * (cost_bps / 10000.0)
                one_way_to[t] = traded / 2.0
                w = eff

            net_r[t] = gross_r - cost

        return pd.Series(net_r, index=idx), pd.Series(one_way_to, index=idx)

    core_r, core_to = run_nav(exec_core)
    taa_r, taa_to = run_nav(exec_taa)
    mac_r, mac_to = run_nav(exec_mac)

    return {
        "core_r": core_r,
        "core_to": core_to,
        "taa_r": taa_r,
        "mac_r": mac_r,
        "oos_start": rebal_indices[0] + 1,
        "exec_core": exec_core,
    }


def build_causal_cta_basket(
    close_df: pd.DataFrame,
    members: list[str],
    cost_bps: float = COST_BPS,
) -> pd.Series:
    """
    상장된 CTA ETF만 인과적으로 동일가중 편입하는 바스켓 (상장 전 bfill 0%).
    월말 종가 기준으로 가용 종목 확정 -> t+1 종가 리밸런싱.
    """
    px = close_df[members].copy()
    rets = px.pct_change(fill_method=None)
    idx = px.index
    n = len(idx)

    exec_map: dict[int, np.ndarray] = {}
    for i in range(1, n - 2):
        if idx[i].month != idx[i + 1].month:
            avail = np.array([pd.notna(px[m].iloc[i]) and pd.notna(rets[m].iloc[i]) for m in members], dtype=bool)
            if avail.any():
                w_tgt = np.where(avail, 1.0 / float(avail.sum()), 0.0)
                exec_map[i + 1] = w_tgt

    out = np.full(n, np.nan, dtype=float)
    w = np.zeros(len(members), dtype=float)
    active = False

    for t in range(1, n):
        r_row = rets.iloc[t].values.astype(float)
        if active:
            r_clean = np.where(np.isfinite(r_row), r_row, 0.0)
            gross_r = float(np.dot(w, r_clean))
            w_after = w * (1.0 + r_clean)
            if w_after.sum() > 0:
                w = w_after / w_after.sum()
        else:
            gross_r = np.nan

        cost = 0.0
        if t in exec_map:
            tgt = exec_map[t]
            if not active:
                w = tgt.copy()
                active = True
                out[t] = 0.0
                continue
            traded = float(np.abs(tgt - w).sum())
            cost = traded * (cost_bps / 10000.0)
            w = tgt.copy()

        if active:
            out[t] = gross_r - cost

    return pd.Series(out, index=idx)


def simulate_blend(
    core_r: pd.Series,
    sat_r: pd.Series,
    w_sat: float,
    band_threshold: float = BAND_THRESHOLD,
    cost_bps: float = COST_BPS,
    core_to: pd.Series | None = None,
) -> tuple[pd.Series, pd.Series, int]:
    """
    Core (1 - w_sat) + Satellite (w_sat) 합산 시뮬레이션.
    월말 종가 괴리 판정 -> t+1 종가 리밸런싱 (±band_threshold 필터 적용).
    """
    common = core_r.dropna().index.intersection(sat_r.dropna().index)
    cr = core_r.loc[common].values.astype(float)
    sr = sat_r.loc[common].values.astype(float)
    n = len(common)

    w_c_tgt = 1.0 - w_sat
    w_s_tgt = w_sat

    w_c, w_s = w_c_tgt, w_s_tgt
    net_r = np.zeros(n, dtype=float)
    overlay_to = np.zeros(n, dtype=float)
    rebal_hits = 0

    rebal_exec_days = set()
    for i in range(0, n - 2):
        if common[i].month != common[i + 1].month:
            rebal_exec_days.add(i + 1)

    for t in range(n):
        gross_r = w_c * cr[t] + w_s * sr[t]
        nc = w_c * (1.0 + cr[t])
        ns = w_s * (1.0 + sr[t])
        tot = nc + ns
        if tot > 0:
            w_c, w_s = nc / tot, ns / tot

        cost = 0.0
        if t in rebal_exec_days and w_sat > 0.0:
            drift = abs(w_s - w_s_tgt)
            if band_threshold <= 0.0 or drift >= band_threshold:
                traded = abs(w_c_tgt - w_c) + abs(w_s_tgt - w_s)
                cost = traded * (cost_bps / 10000.0)
                overlay_to[t] = traded / 2.0
                w_c, w_s = w_c_tgt, w_s_tgt
                rebal_hits += 1

        net_r[t] = gross_r - cost

    to_series = pd.Series(overlay_to, index=common)
    if core_to is not None:
        to_series = to_series + (1.0 - w_sat) * core_to.reindex(common).fillna(0.0)

    return pd.Series(net_r, index=common), to_series, rebal_hits


def calc_mdd_duration(eq: pd.Series) -> tuple[int, int]:
    if len(eq) == 0:
        return 0, 0
    hwm = eq.cummax().values
    vals = eq.values
    max_dur = 0
    cur_dur = 0
    for val, peak in zip(vals, hwm):
        if val >= peak - 1e-12:
            cur_dur = 0
        else:
            cur_dur += 1
            if cur_dur > max_dur:
                max_dur = cur_dur
    return int(max_dur), int(cur_dur)


def calc_metrics(r: pd.Series, to: pd.Series | None = None) -> dict:
    r = r.dropna()
    eq = (1.0 + r).cumprod()
    years = len(r) / 252.0
    cagr = float(eq.iloc[-1] ** (1.0 / years) - 1.0) if (years > 0 and eq.iloc[-1] > 0) else 0.0
    vol = float(r.std(ddof=1) * np.sqrt(252.0)) if len(r) > 1 else 0.0
    sharpe = float((r.mean() / r.std(ddof=1)) * np.sqrt(252.0)) if (len(r) > 1 and r.std(ddof=1) > 0) else 0.0
    dd = eq / eq.cummax() - 1.0
    mdd = float(dd.min()) if len(dd) else 0.0
    mdd_dur_days, cur_dd_days = calc_mdd_duration(eq)
    calmar = cagr / abs(mdd) if mdd < 0 else 0.0
    ulcer = float(np.sqrt(np.mean((dd.values * 100.0) ** 2))) if len(dd) else 0.0
    m_ret = (1.0 + r).resample("ME").prod() - 1.0
    win_rate = float((m_ret > 0).mean()) if len(m_ret) else 0.0
    worst_yr_df = (1.0 + r).resample("YE").prod() - 1.0
    ret_2022 = float(worst_yr_df.loc["2022"].iloc[0] * 100.0) if "2022" in worst_yr_df.index.strftime("%Y") else np.nan
    ann_to = float(to.reindex(r.index).fillna(0.0).sum() / years * 100.0) if (to is not None and years > 0) else 0.0

    return {
        "cagr": cagr * 100.0,
        "vol": vol * 100.0,
        "sharpe": sharpe,
        "mdd": mdd * 100.0,
        "mdd_dur_days": mdd_dur_days,
        "mdd_dur_mo": mdd_dur_days / 21.0,
        "cur_dd_days": cur_dd_days,
        "calmar": calmar,
        "ulcer": ulcer,
        "win_rate": win_rate * 100.0,
        "ret_2022": ret_2022,
        "ann_to": ann_to,
        "equity": eq,
        "dd": dd * 100.0,
    }


def calc_corr_profile(core_r: pd.Series, sat_r: pd.Series, spy_r: pd.Series) -> dict:
    """일반 상관계수 + 위기 조건부 상관계수(코어 하위 10% 하락일 & 월간 손실 구간)."""
    common = core_r.dropna().index.intersection(sat_r.dropna().index).intersection(spy_r.dropna().index)
    c = core_r.loc[common]
    s = sat_r.loc[common]
    sp = spy_r.loc[common]

    corr_all = float(c.corr(s))
    corr_spy = float(sp.corr(s))

    q10 = float(c.quantile(0.10))
    dn_mask = c <= q10
    corr_dn_day = float(c.loc[dn_mask].corr(s.loc[dn_mask])) if dn_mask.sum() >= 20 else np.nan
    sat_avg_on_core_crash = float(s.loc[dn_mask].mean() * 100.0) if dn_mask.sum() >= 20 else np.nan
    core_avg_on_crash = float(c.loc[dn_mask].mean() * 100.0) if dn_mask.sum() >= 20 else np.nan

    cm = (1.0 + c).resample("ME").prod() - 1.0
    sm = (1.0 + s).resample("ME").prod() - 1.0
    corr_m_all = float(cm.corr(sm)) if len(cm) >= 12 else np.nan
    dn_m = cm < 0
    corr_m_dn = float(cm.loc[dn_m].corr(sm.loc[dn_m])) if dn_m.sum() >= 8 else np.nan
    sat_pos_rate_dn_m = float((sm.loc[dn_m] > 0).mean() * 100.0) if dn_m.sum() >= 8 else np.nan

    return {
        "n_days": len(common),
        "corr_all": corr_all,
        "corr_spy": corr_spy,
        "corr_dn_day": corr_dn_day,
        "core_avg_crash": core_avg_on_crash,
        "sat_avg_crash": sat_avg_on_core_crash,
        "corr_m_all": corr_m_all,
        "corr_m_dn": corr_m_dn,
        "sat_pos_rate_dn_m": sat_pos_rate_dn_m,
    }


def verify_no_lookahead(close_df: pd.DataFrame, full_core: dict, cutoff: int = LOOKAHEAD_CUTOFF) -> dict:
    """최근 60거래일 절단 테스트: Core + CTA 바스켓 80:20 일별 수익률 100% 일치 확인."""
    if len(close_df) <= WARMUP_DAYS + cutoff + 60:
        return {"passed": False, "detail": "데이터 부족"}

    trunc_df = close_df.iloc[:-cutoff].copy()
    trunc_core = simulate_core_engine(trunc_df, band_threshold=BAND_THRESHOLD, cost_bps=COST_BPS)

    full_bask = build_causal_cta_basket(close_df, ["DBMF", "KMLM", "CTA"], cost_bps=COST_BPS)
    trunc_bask = build_causal_cta_basket(trunc_df, ["DBMF", "KMLM", "CTA"], cost_bps=COST_BPS)

    full_8020, _, _ = simulate_blend(full_core["core_r"], full_bask, 0.20, BAND_THRESHOLD, COST_BPS)
    trunc_8020, _, _ = simulate_blend(trunc_core["core_r"], trunc_bask, 0.20, BAND_THRESHOLD, COST_BPS)

    check_idx = trunc_8020.index[:-2].intersection(full_8020.index)
    if len(check_idx) < 30:
        return {"passed": False, "detail": "공통 구간 부족"}

    max_diff = float(np.max(np.abs(full_8020.loc[check_idx].values - trunc_8020.loc[check_idx].values)))
    passed = max_diff < 1e-12
    detail = (
        f"PASS ({cutoff}d 절단 · {len(check_idx)}거래일 오차 {max_diff:.1e})"
        if passed
        else f"FAIL (최대 수익차 {max_diff:.2e})"
    )
    return {"passed": passed, "detail": detail}


def fmt(v: float, f: str = "+.2f", suffix: str = "") -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "-"
    return f"{v:{f}}{suffix}"


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Core 80% + Managed Futures(CTA) 20% 검증 리포트</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { background: #191919; color: #e6e6e6; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans KR", sans-serif; padding: 8px; }
  .card { max-width: 1280px; margin: 0 auto; background: #202020; border: 1px solid #2e2e2e; border-radius: 10px; padding: 14px 16px; }
  .head { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }
  .head h2 { font-size: 15px; font-weight: 700; color: #f3f3f3; }
  .meta { font-size: 10.5px; color: #8b949e; }
  .diag-bar { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
  .pill { font-size: 10px; padding: 3px 8px; border-radius: 5px; background: #191919; border: 1px solid #2e2e2e; color: #c9d1d9; }
  .pill.ok { border-color: #244a34; background: #16261d; color: #3fb950; font-weight: 600; }
  .pill.blue { border-color: #1f4266; background: #132030; color: #58a6ff; font-weight: 600; }
  .pill.danger { border-color: #5a2626; background: #2b1818; color: #ff7b72; font-weight: 600; }
  .verdict { background: #18212b; border: 1px solid #26425f; border-radius: 8px; padding: 10px 12px; margin-bottom: 12px; font-size: 11.2px; line-height: 1.62; }
  .section-title { font-size: 12px; font-weight: 700; color: #c9d1d9; margin: 14px 0 6px; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; margin-top: 8px; }
  .chart-box { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 8px; height: 240px; }
  table { width: 100%; border-collapse: collapse; font-size: 10.6px; }
  th, td { padding: 5px 6px; border-bottom: 1px solid #2a2a2a; text-align: left; font-variant-numeric: tabular-nums; }
  th { color: #8b949e; font-weight: 600; background: #1a1a1a; }
  tr.hl { background: #16261d; }
  tr.hl2 { background: #152230; }
  .pos { color: #3fb950; font-weight: 700; }
  .ok { color: #58a6ff; font-weight: 700; }
  .warn { color: #e3b341; font-weight: 700; }
  .danger { color: #ff7b72; font-weight: 700; }
  .sub { color: #8b949e; font-size: 9.5px; }
  .note { margin-top: 12px; font-size: 10.2px; color: #8b949e; line-height: 1.55; background: #181818; border: 1px solid #2b2b2b; border-radius: 6px; padding: 9px 11px; }
  @media (max-width: 960px) { .grid-2 { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="card">
  <div class="head">
    <h2>Core 80% + Managed Futures(CTA ETF) 20% — 상관관계 · MDD · 회복기간 개선 검증</h2>
    <div class="meta">메인 검증 구간: __MAIN_PERIOD__ | Updated: __NOW_STR__</div>
  </div>
  <div class="diag-bar">__BADGES__</div>
  <div class="verdict">__VERDICT__</div>

  <div class="grid-2">
    <div class="chart-box"><canvas id="eqChart"></canvas></div>
    <div class="chart-box"><canvas id="ddChart"></canvas></div>
  </div>

  <div class="section-title">1. 메인 검증 구간 (__MAIN_PERIOD__) — Core 단독 vs Core 80% + CTA 20% 성과 비교</div>
  <table>
    <thead>
      <tr>
        <th>포트폴리오 구성</th><th>CAGR</th><th>연변동성</th><th>순샤프</th><th>MDD</th>
        <th>최장 회복기간</th><th>고통지수(UI)</th><th>칼마</th><th>2022년</th><th>연 회전율</th>
      </tr>
    </thead>
    <tbody>__MAIN_ROWS__</tbody>
  </table>

  <div class="section-title">2. 상관관계 및 위기 시 방어력 진단 (코어 하락일 · 하락월 조건부 분석)</div>
  <table>
    <thead>
      <tr>
        <th>비교 대상 (vs Core)</th><th>전체 일간 상관</th><th>vs SPY 상관</th>
        <th>코어 최악 10% 하락일 상관</th><th>코어 급락일 평균(Core / CTA)</th>
        <th>월간 상관(전체 / 코어 하락월)</th><th>코어 하락월 CTA 플러스 비율</th>
      </tr>
    </thead>
    <tbody>__CORR_ROWS__</tbody>
  </table>

  <div class="grid-2" style="margin-top:12px;">
    <div>
      <div class="section-title" style="margin-top:0;">3. CTA 비중 민감도 스윕 (Core + CTA_Basket · ±5%p 밴드)</div>
      <table>
        <thead>
          <tr><th>CTA 비중</th><th>CAGR</th><th>순샤프</th><th>MDD</th><th>최장 회복기간</th><th>고통지수</th><th>밴드 교체횟수</th></tr>
        </thead>
        <tbody>__SWEEP_ROWS__</tbody>
      </table>
    </div>
    <div class="chart-box" style="height:265px;"><canvas id="sweepChart"></canvas></div>
  </div>

  <div class="section-title">4. 보조 교차검증 — ① 3종 CTA 동시 비교 (__RECENT_PERIOD__) &amp; ② 11년 초장기 참고 (WTMF · __LONG_PERIOD__)</div>
  <table>
    <thead>
      <tr>
        <th>구간 / 전략 구성</th><th>CAGR</th><th>순샤프</th><th>MDD</th><th>최장 회복기간</th><th>고통지수(UI)</th><th>칼마</th>
      </tr>
    </thead>
    <tbody>__SUB_PERIOD_ROWS__</tbody>
  </table>

  <div class="note">
    <b>[검증 규칙 및 해석 포인트]</b><br />
    1) <b>CTA_Basket (인과적 동일가중):</b> 상장 전 역보간(bfill) 없이 2019-06부터 DBMF 단독으로 시작해 2021-01 KMLM, 2022-04 CTA가 상장된 월말 이후에만 인과적으로 편입됩니다.<br />
    2) <b>고통지수(Ulcer Index):</b> 단순 MDD는 단 하루 저점만 보지만, 고통지수는 낙폭의 깊이와 지속 기간을 함께 반영하므로 수치가 낮을수록 심리적 유지력이 크게 좋아집니다.<br />
    3) <b>세후·운용 팁:</b> ±5%p 밴드 필터로 연간 Core-CTA 간 자금 이동 횟수를 최소화하면 거래비용뿐 아니라 토스 해외직투 양도세 과세 이벤트를 크게 줄일 수 있습니다.
  </div>
</div>

<script>
const eqData = __EQ_JSON__;
const ddData = __DD_JSON__;
const swData = __SWEEP_JSON__;

new Chart(document.getElementById('eqChart'), {
  type: 'line',
  data: {
    labels: eqData.labels,
    datasets: [
      { label: 'Core 80% + CTA_Basket 20%', data: eqData.bask20, borderColor: '#3fb950', borderWidth: 2.3, pointRadius: 0 },
      { label: 'Core 80% + DBMF 20%', data: eqData.dbmf20, borderColor: '#58a6ff', borderWidth: 1.8, pointRadius: 0 },
      { label: 'Core 100% (TAA+Macro)', data: eqData.core, borderColor: '#ffa657', borderWidth: 1.7, borderDash: [4, 2], pointRadius: 0 },
      { label: 'SPY 단순보유', data: eqData.spy, borderColor: '#8b949e', borderWidth: 1.1, pointRadius: 0 }
    ]
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    interaction: { mode: 'index', intersect: false },
    plugins: {
      title: { display: true, text: '누적 수익 곡선 (기준=100, 로그 스케일)', color: '#c9d1d9', font: { size: 11 } },
      legend: { labels: { color: '#c9d1d9', font: { size: 9.2 }, boxWidth: 10 } }
    },
    scales: {
      x: { ticks: { color: '#8b949e', maxTicksLimit: 8, font: { size: 9 } }, grid: { color: '#262626' } },
      y: { type: 'logarithmic', ticks: { color: '#8b949e', font: { size: 9 } }, grid: { color: '#262626' } }
    }
  }
});

new Chart(document.getElementById('ddChart'), {
  type: 'line',
  data: {
    labels: ddData.labels,
    datasets: [
      { label: 'Core 80% + CTA_Basket 20%', data: ddData.bask20, borderColor: '#3fb950', backgroundColor: '#3fb95022', fill: true, borderWidth: 2.0, pointRadius: 0 },
      { label: 'Core 100% (기존)', data: ddData.core, borderColor: '#ff7b72', borderWidth: 1.5, borderDash: [3, 2], pointRadius: 0 }
    ]
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    interaction: { mode: 'index', intersect: false },
    plugins: {
      title: { display: true, text: '전고점 대비 낙폭(Underwater Drawdown %) — 회복기간 단축 확인', color: '#c9d1d9', font: { size: 11 } },
      legend: { labels: { color: '#c9d1d9', font: { size: 9.2 }, boxWidth: 10 } }
    },
    scales: {
      x: { ticks: { color: '#8b949e', maxTicksLimit: 8, font: { size: 9 } }, grid: { color: '#262626' } },
      y: { ticks: { color: '#8b949e', font: { size: 9 }, callback: v => v + '%' }, grid: { color: '#262626' } }
    }
  }
});

new Chart(document.getElementById('sweepChart'), {
  type: 'bar',
  data: {
    labels: swData.labels,
    datasets: [
      { label: '순샤프 비율 (좌축)', data: swData.sharpe, backgroundColor: '#58a6ffaa', borderColor: '#58a6ff', borderWidth: 1, yAxisID: 'y' },
      { label: '최장 회복기간 개월 (우축)', data: swData.dur_mo, type: 'line', borderColor: '#ffa657', backgroundColor: '#ffa657', borderWidth: 2.2, pointRadius: 3, yAxisID: 'y1' }
    ]
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    plugins: {
      title: { display: true, text: 'CTA 비중별 순샤프 vs 최장 회복기간(개월) 스위트 스팟', color: '#c9d1d9', font: { size: 11 } },
      legend: { labels: { color: '#c9d1d9', font: { size: 9.2 }, boxWidth: 10 } }
    },
    scales: {
      x: { ticks: { color: '#8b949e', font: { size: 9.5 } }, grid: { color: '#262626' } },
      y: { position: 'left', ticks: { color: '#58a6ff', font: { size: 9 } }, grid: { color: '#262626' } },
      y1: { position: 'right', ticks: { color: '#ffa657', font: { size: 9 }, callback: v => v + 'm' }, grid: { drawOnChartArea: false } }
    }
  }
});
</script>
</body>
</html>
"""


def main() -> None:
    close_df = fetch_price_panel(period="12y")
    daily_ret = close_df.pct_change(fill_method=None)

    core_res = simulate_core_engine(close_df, band_threshold=BAND_THRESHOLD, cost_bps=COST_BPS)
    core_source_label = "내장 재현 엔진 (TAA v2.2 50% + Macro v1.1 50%)"

    # 선택 사항: 저장소에 core_daily_returns.csv가 있으면 실제 코어 수익률로 덮어쓰기
    if CUSTOM_CORE_CSV.exists():
        cdf = pd.read_csv(CUSTOM_CORE_CSV)
        if {"date", "core_ret"}.issubset(set(cdf.columns)):
            cdf["date"] = pd.to_datetime(cdf["date"])
            s_custom = cdf.set_index("date")["core_ret"].astype(float).reindex(close_df.index).dropna()
            if len(s_custom) >= 500:
                core_res["core_r"] = s_custom
                core_source_label = f"실계좌/외부 파일 로드 ({CUSTOM_CORE_CSV.name})"

    core_r_full = core_res["core_r"].iloc[core_res["oos_start"] :]
    core_to_full = core_res["core_to"].iloc[core_res["oos_start"] :]
    spy_r_full = daily_ret["SPY"].reindex(core_r_full.index).fillna(0.0)

    # CTA 수익률 시리즈 구축
    cta_basket_r = build_causal_cta_basket(close_df, ["DBMF", "KMLM", "CTA"], cost_bps=COST_BPS)
    dbmf_r = daily_ret["DBMF"].dropna()
    kmlm_r = daily_ret["KMLM"].dropna()
    cta_etf_r = daily_ret["CTA"].dropna()
    wtmf_r = daily_ret["WTMF"].dropna()

    # 메인 비교 구간: DBMF 상장 후 월말 편입 완료 시점부터 (2019-06 ~ 현재)
    main_idx = core_r_full.index.intersection(cta_basket_r.dropna().index).intersection(dbmf_r.index)
    core_m = core_r_full.loc[main_idx]
    core_to_m = core_to_full.loc[main_idx]
    spy_m = spy_r_full.loc[main_idx]
    bask_m = cta_basket_r.loc[main_idx]
    dbmf_m = dbmf_r.loc[main_idx]

    # 핵심 조합 시뮬레이션 (메인 구간)
    r_bask20, to_bask20, hits_bask20 = simulate_blend(core_m, bask_m, 0.20, BAND_THRESHOLD, COST_BPS, core_to_m)
    r_bask20_noband, to_bask20_nb, hits_bask20_nb = simulate_blend(core_m, bask_m, 0.20, 0.0, COST_BPS, core_to_m)
    r_bask20_c20, to_bask20_c20, _ = simulate_blend(core_m, bask_m, 0.20, BAND_THRESHOLD, 20.0, core_to_m)
    r_dbmf20, to_dbmf20, hits_dbmf20 = simulate_blend(core_m, dbmf_m, 0.20, BAND_THRESHOLD, COST_BPS, core_to_m)

    st_core = calc_metrics(core_m, core_to_m)
    st_bask20 = calc_metrics(r_bask20, to_bask20)
    st_bask20_nb = calc_metrics(r_bask20_noband, to_bask20_nb)
    st_bask20_c20 = calc_metrics(r_bask20_c20, to_bask20_c20)
    st_dbmf20 = calc_metrics(r_dbmf20, to_dbmf20)
    st_bask100 = calc_metrics(bask_m)
    st_dbmf100 = calc_metrics(dbmf_m)
    st_spy = calc_metrics(spy_m)

    # 선행편향 60거래일 절단 테스트
    la = verify_no_lookahead(close_df, core_res, cutoff=LOOKAHEAD_CUTOFF)

    # 상관관계 진단
    corr_items = [
        ("CTA_Basket (DBMF·KMLM·CTA 인과 바스켓)", calc_corr_profile(core_m, bask_m, spy_m)),
        ("DBMF 단독 (2019-06 이후)", calc_corr_profile(core_m, dbmf_m, spy_m)),
        ("KMLM 단독 (2020-12 이후 · 주식 제외)", calc_corr_profile(core_r_full, kmlm_r, spy_r_full)),
        ("CTA 단독 (2022-03 이후 · 주식 제외)", calc_corr_profile(core_r_full, cta_etf_r, spy_r_full)),
        ("WTMF 단독 (초장기 11년 참고)", calc_corr_profile(core_r_full, wtmf_r, spy_r_full)),
    ]

    # 비중 스윕 (0% -> 40%, 5%p 단위)
    sweep_weights = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
    sweep_results = []
    for ws in sweep_weights:
        if ws == 0.0:
            r_sw, to_sw, h_sw = core_m, core_to_m, 0
        else:
            r_sw, to_sw, h_sw = simulate_blend(core_m, bask_m, ws, BAND_THRESHOLD, COST_BPS, core_to_m)
        ms = calc_metrics(r_sw, to_sw)
        sweep_results.append({"w_pct": int(round(ws * 100)), "hits": h_sw, **ms})

    # 보조 교차검증 ① 최근 3종 CTA 동시 비교 구간 (2022-04 ~ 현재)
    rec_idx = core_r_full.index.intersection(cta_etf_r.index).intersection(kmlm_r.index).intersection(dbmf_r.index)
    core_rec = core_r_full.loc[rec_idx]
    bask_rec = build_causal_cta_basket(close_df.loc[: rec_idx[-1]], ["DBMF", "KMLM", "CTA"], COST_BPS).reindex(rec_idx).dropna()
    rec_idx = core_rec.index.intersection(bask_rec.index)
    core_rec = core_r_full.loc[rec_idx]

    sub_rows_data = [
        ("최근 3종 구간 | Core 100% 단독", calc_metrics(core_rec)),
        ("최근 3종 구간 | Core 80% + DBMF 20%", calc_metrics(simulate_blend(core_rec, dbmf_r.loc[rec_idx], 0.20, BAND_THRESHOLD, COST_BPS)[0])),
        ("최근 3종 구간 | Core 80% + KMLM 20%", calc_metrics(simulate_blend(core_rec, kmlm_r.loc[rec_idx], 0.20, BAND_THRESHOLD, COST_BPS)[0])),
        ("최근 3종 구간 | Core 80% + CTA(Simplify) 20%", calc_metrics(simulate_blend(core_rec, cta_etf_r.loc[rec_idx], 0.20, BAND_THRESHOLD, COST_BPS)[0])),
        ("최근 3종 구간 | Core 80% + 3종 균등 바스켓 20%", calc_metrics(simulate_blend(core_rec, bask_rec.loc[rec_idx], 0.20, BAND_THRESHOLD, COST_BPS)[0])),
    ]

    # 보조 교차검증 ② 초장기 11년 구간 (WTMF 활용)
    long_idx = core_r_full.index.intersection(wtmf_r.index)
    core_lg = core_r_full.loc[long_idx]
    r_wtmf20, _, _ = simulate_blend(core_lg, wtmf_r.loc[long_idx], 0.20, BAND_THRESHOLD, COST_BPS)
    sub_rows_data.extend([
        ("11년 초장기 | Core 100% 단독", calc_metrics(core_lg)),
        ("11년 초장기 | Core 80% + WTMF 20%", calc_metrics(r_wtmf20)),
    ])

    # 요약 CSV 저장
    csv_rows = []
    for name, st in [
        ("Core_100", st_core),
        ("Core80_CTABasket20_Band5", st_bask20),
        ("Core80_CTABasket20_Monthly", st_bask20_nb),
        ("Core80_DBMF20_Band5", st_dbmf20),
        ("CTA_Basket_100", st_bask100),
        ("SPY_100", st_spy),
    ]:
        csv_rows.append({
            "portfolio": name,
            "cagr_pct": round(st["cagr"], 3),
            "vol_pct": round(st["vol"], 3),
            "sharpe": round(st["sharpe"], 3),
            "mdd_pct": round(st["mdd"], 2),
            "mdd_dur_days": st["mdd_dur_days"],
            "ulcer_index": round(st["ulcer"], 3),
            "calmar": round(st["calmar"], 3),
            "ret_2022_pct": round(st["ret_2022"], 2) if not math.isnan(st["ret_2022"]) else np.nan,
            "ann_turnover_pct": round(st["ann_to"], 1),
        })
    pd.DataFrame(csv_rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    # HTML 렌더링
    d_mdd = st_bask20["mdd"] - st_core["mdd"]
    d_dur = st_bask20["mdd_dur_days"] - st_core["mdd_dur_days"]
    d_sh = st_bask20["sharpe"] - st_core["sharpe"]
    d_ui = st_bask20["ulcer"] - st_core["ulcer"]
    c_main = corr_items[0][1]
    best_sw = max(sweep_results, key=lambda x: x["sharpe"])

    verdict_html = (
        f"<b>[핵심 판정 — Core 80% + CTA_Basket 20% (±5%p 밴드)]</b><br />"
        f"• <b>상관관계 · 위기 방어:</b> 전체 일간 상관계수 <b>{c_main['corr_all']:+.2f}</b> (SPY 대비 {c_main['corr_spy']:+.2f}) | "
        f"코어 최악 10% 급락일 평균 수익률: Core <b>{c_main['core_avg_crash']:+.2f}%</b> vs CTA <b>{c_main['sat_avg_crash']:+.2f}%</b> "
        f"(코어 하락월 CTA 플러스 방어율 <b>{c_main['sat_pos_rate_dn_m']:.1f}%</b>).<br />"
        f"• <b>MDD · 회복기간 · 샤프 변화:</b> MDD <b>{st_core['mdd']:.1f}% → {st_bask20['mdd']:.1f}%</b> ({d_mdd:+.1f}%p), "
        f"최장 회복기간 <b>{st_core['mdd_dur_days']}일({st_core['mdd_dur_mo']:.1f}m) → {st_bask20['mdd_dur_days']}일({st_bask20['mdd_dur_mo']:.1f}m)</b> ({d_dur:+d}일), "
        f"고통지수(UI) <b>{st_core['ulcer']:.2f} → {st_bask20['ulcer']:.2f}</b> ({d_ui:+.2f}), 순샤프 <b>{st_core['sharpe']:.2f} → {st_bask20['sharpe']:.2f}</b> ({d_sh:+.2f}).<br />"
        f"• <b>비중 스위트 스팟 &amp; 리밸런싱:</b> 순샤프 기준 최적 CTA 비중은 <b>{best_sw['w_pct']}%</b> (샤프 {best_sw['sharpe']:.2f} · 최장 회복기간 {best_sw['mdd_dur_mo']:.1f}개월)이며, "
        f"±5%p 밴드 적용 시 전체 기간 코어-CTA 자금 이동은 단 <b>{hits_bask20}회</b>로 축소됐습니다 (무밴드 매월 교체: {hits_bask20_nb}회)."
    )

    main_table_items = [
        ("Core 80% + CTA_Basket 20% (±5%p 밴드 · 주력)", st_bask20, "hl"),
        ("Core 80% + DBMF 20% (±5%p 밴드 · 단일 ETF)", st_dbmf20, "hl2"),
        ("Core 80% + CTA_Basket 20% (매월 정률 · 무밴드)", st_bask20_nb, ""),
        ("Core 80% + CTA_Basket 20% (비용 2배 20bps 스트레스)", st_bask20_c20, ""),
        ("Core 100% 단독 (TAA v2.2 50 + Macro v1.1 50)", st_core, ""),
        ("CTA_Basket 100% 단독 (참고)", st_bask100, ""),
        ("DBMF 100% 단독 (참고)", st_dbmf100, ""),
        ("SPY 100% 단순보유 (벤치마크)", st_spy, ""),
    ]
    main_rows = []
    for lbl, st, cls in main_table_items:
        attr = f" class='{cls}'" if cls else ""
        sh_c = "pos" if st["sharpe"] >= 1.0 else ("ok" if st["sharpe"] >= 0.85 else "warn")
        main_rows.append(
            f"<tr{attr}><td><b>{lbl}</b></td><td>{st['cagr']:+.2f}%</td><td>{st['vol']:.1f}%</td>"
            f"<td class='{sh_c}'>{st['sharpe']:.2f}</td><td>{st['mdd']:.1f}%</td>"
            f"<td>{st['mdd_dur_days']}일 ({st['mdd_dur_mo']:.1f}m)</td><td>{st['ulcer']:.2f}</td>"
            f"<td>{st['calmar']:.2f}</td><td>{fmt(st['ret_2022'], '+.1f', '%')}</td><td>{st['ann_to']:.0f}%</td></tr>"
        )

    corr_rows = []
    for lbl, cp in corr_items:
        c_cls = "pos" if cp["corr_all"] <= 0.10 else ("ok" if cp["corr_all"] <= 0.25 else "warn")
        s_cls = "pos" if (not math.isnan(cp["sat_avg_crash"]) and cp["sat_avg_crash"] > 0) else "danger"
        corr_rows.append(
            f"<tr><td><b>{lbl}</b> <span class='sub'>({cp['n_days']:,}일)</span></td>"
            f"<td class='{c_cls}'>{cp['corr_all']:+.2f}</td><td>{cp['corr_spy']:+.2f}</td>"
            f"<td>{fmt(cp['corr_dn_day'], '+.2f')}</td>"
            f"<td>{fmt(cp['core_avg_crash'], '+.2f', '%')} / <span class='{s_cls}'>{fmt(cp['sat_avg_crash'], '+.2f', '%')}</span></td>"
            f"<td>{fmt(cp['corr_m_all'], '+.2f')} / {fmt(cp['corr_m_dn'], '+.2f')}</td>"
            f"<td><b>{fmt(cp['sat_pos_rate_dn_m'], '.1f', '%')}</b></td></tr>"
        )

    sweep_rows = []
    for sw in sweep_results:
        cls = " class='hl'" if sw["w_pct"] == 20 else (" class='hl2'" if sw["w_pct"] == best_sw["w_pct"] else "")
        sweep_rows.append(
            f"<tr{cls}><td><b>{sw['w_pct']}%</b></td><td>{sw['cagr']:+.2f}%</td><td>{sw['sharpe']:.2f}</td>"
            f"<td>{sw['mdd']:.1f}%</td><td>{sw['mdd_dur_days']}일 ({sw['mdd_dur_mo']:.1f}m)</td>"
            f"<td>{sw['ulcer']:.2f}</td><td>{sw['hits']}회</td></tr>"
        )

    sub_rows = []
    for lbl, st in sub_rows_data:
        cls = " class='hl'" if ("바스켓 20%" in lbl or "WTMF 20%" in lbl) else ""
        sub_rows.append(
            f"<tr{cls}><td><b>{lbl}</b></td><td>{st['cagr']:+.2f}%</td><td>{st['sharpe']:.2f}</td>"
            f"<td>{st['mdd']:.1f}%</td><td>{st['mdd_dur_days']}일 ({st['mdd_dur_mo']:.1f}m)</td>"
            f"<td>{st['ulcer']:.2f}</td><td>{st['calmar']:.2f}</td></tr>"
        )

    # 주간 리샘플링 차트 데이터
    eq_df = pd.DataFrame({
        "bask20": st_bask20["equity"] * 100.0,
        "dbmf20": st_dbmf20["equity"] * 100.0,
        "core": st_core["equity"] * 100.0,
        "spy": st_spy["equity"] * 100.0,
    }).resample("W-FRI").last().dropna()

    dd_df = pd.DataFrame({
        "bask20": st_bask20["dd"],
        "core": st_core["dd"],
    }).resample("W-FRI").min().dropna()

    eq_json = {
        "labels": [d.strftime("%Y-%m-%d") for d in eq_df.index],
        "bask20": [round(float(x), 2) for x in eq_df["bask20"]],
        "dbmf20": [round(float(x), 2) for x in eq_df["dbmf20"]],
        "core": [round(float(x), 2) for x in eq_df["core"]],
        "spy": [round(float(x), 2) for x in eq_df["spy"]],
    }
    dd_json = {
        "labels": [d.strftime("%Y-%m-%d") for d in dd_df.index],
        "bask20": [round(float(x), 2) for x in dd_df["bask20"]],
        "core": [round(float(x), 2) for x in dd_df["core"]],
    }
    sweep_json = {
        "labels": [f"{x['w_pct']}%" for x in sweep_results],
        "sharpe": [round(x["sharpe"], 3) for x in sweep_results],
        "dur_mo": [round(x["mdd_dur_mo"], 1) for x in sweep_results],
    }

    main_period = f"{main_idx[0].strftime('%Y-%m-%d')} – {main_idx[-1].strftime('%Y-%m-%d')}"
    recent_period = f"{rec_idx[0].strftime('%Y-%m-%d')} – {rec_idx[-1].strftime('%Y-%m-%d')}"
    long_period = f"{long_idx[0].strftime('%Y-%m-%d')} – {long_idx[-1].strftime('%Y-%m-%d')}"
    now_str = datetime.now(TZ_KR).strftime("%Y-%m-%d %H:%M KST")

    la_cls = "ok" if la["passed"] else "danger"
    badges = "".join([
        f"<span class='pill blue'>코어 소스: {core_source_label}</span>",
        f"<span class='pill {la_cls}'>선행편향: {la['detail']}</span>",
        "<span class='pill ok'>상장 전 역보간(bfill): 0% (인과 편입)</span>",
        "<span class='pill'>체결/비용: 월말 시그널 → t+1 체결 · 편도 10bps · ±5%p 밴드</span>",
    ])

    html = (
        HTML_TEMPLATE
        .replace("__MAIN_PERIOD__", main_period)
        .replace("__RECENT_PERIOD__", recent_period)
        .replace("__LONG_PERIOD__", long_period)
        .replace("__NOW_STR__", now_str)
        .replace("__BADGES__", badges)
        .replace("__VERDICT__", verdict_html)
        .replace("__MAIN_ROWS__", "".join(main_rows))
        .replace("__CORR_ROWS__", "".join(corr_rows))
        .replace("__SWEEP_ROWS__", "".join(sweep_rows))
        .replace("__SUB_PERIOD_ROWS__", "".join(sub_rows))
        .replace("__EQ_JSON__", json.dumps(eq_json))
        .replace("__DD_JSON__", json.dumps(dd_json))
        .replace("__SWEEP_JSON__", json.dumps(sweep_json))
    )

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")

    print(f"[DONE] LookAhead={la['passed']} ({la['detail']})")
    print(f"  Core 100%             : CAGR {st_core['cagr']:+.2f}% | Sharpe {st_core['sharpe']:.2f} | MDD {st_core['mdd']:.1f}% | Dur {st_core['mdd_dur_days']}d ({st_core['mdd_dur_mo']:.1f}m) | UI {st_core['ulcer']:.2f}")
    print(f"  Core 80 + CTA_Bask 20 : CAGR {st_bask20['cagr']:+.2f}% | Sharpe {st_bask20['sharpe']:.2f} | MDD {st_bask20['mdd']:.1f}% | Dur {st_bask20['mdd_dur_days']}d ({st_bask20['mdd_dur_mo']:.1f}m) | UI {st_bask20['ulcer']:.2f}")
    print(f"  Core 80 + DBMF 20     : CAGR {st_dbmf20['cagr']:+.2f}% | Sharpe {st_dbmf20['sharpe']:.2f} | MDD {st_dbmf20['mdd']:.1f}% | Dur {st_dbmf20['mdd_dur_days']}d ({st_dbmf20['mdd_dur_mo']:.1f}m) | UI {st_dbmf20['ulcer']:.2f}")
    print(f"  HTML 저장: {OUT_HTML.resolve()}")


if __name__ == "__main__":
    main()
