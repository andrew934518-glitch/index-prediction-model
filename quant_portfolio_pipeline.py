import json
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

# 단일 계좌 통합 거래 유니버스 (12종 · 4종 공통 상쇄: SPY, GLD, TLT, SHY)
COMBINED_ASSETS = [
    "SPY", "QQQ", "EWY", "EFA", "XLP", "HYG",
    "IEF", "TLT", "GLD", "DBC", "UUP", "SHY",
]
ALL_ETF_FETCH = list(dict.fromkeys(COMBINED_ASSETS + INDICATOR_ONLY))

ASSET_META = {
    "SPY": ("미국 대형주 (S&P 500)", "TIGER 미국S&P500 (360750) / VOO"),
    "QQQ": ("미국 기술주 (Nasdaq 100)", "TIGER 미국나스닥100 (133690)"),
    "EWY": ("한국 주식 (MSCI Korea)", "KODEX 200 (069500)"),
    "EFA": ("미국 제외 선진국", "KODEX MSCI선진국 (251350) / EFA"),
    "XLP": ("미국 필수소비재 (경기방어)", "KODEX 미국S&P500필수소비재 (453630)"),
    "HYG": ("미국 하이일드 채권", "KODEX iShares미국하이일드액티브 (468380)"),
    "IEF": ("미국 중기국채 (7~10Y)", "ACE 미국10년국채액티브 (0085P0)"),
    "TLT": ("미국 장기국채 (20Y+)", "ACE 미국30년국채액티브 (476760)"),
    "GLD": ("금 (인플레·지정학 헤지)", "SOL 국제금 (0066W0)"),
    "DBC": ("글로벌 원자재 (인플레 헤지)", "원자재 ETF / 직접 매수 (DBC)"),
    "UUP": ("미국 달러 지수 (긴축 방어)", "KODEX 미국달러선물 (261240)"),
    "SHY": ("미국 단기국채 (현금 대피)", "TIGER 미국초단기국채 (0046A0)"),
}

TAA_CANDIDATES = {
    "Fast_Top2": ((21, 63, 126), 2),
    "Fast_Top3": ((21, 63, 126), 3),
    "Bal_Top2": ((63, 126, 189), 2),
    "Bal_Top3": ((63, 126, 189), 3),
    "Slow_Top2": ((63, 126, 252), 2),
    "Slow_Top3": ((63, 126, 252), 3),
}

MODEL_VERSION = "v1.0"
PRIMARY_MODEL_NAME = "Unified_50_50"
WARMUP_DAYS = 252       # 12개월 모멘텀 확보
COST_BPS = 10.0         # 편도 거래비용 + 슬리피지 10bps
BAND_THRESHOLD = 0.05   # 통합 계좌 ±5%p 비중 밴드 필터
LOOKAHEAD_CUTOFF = 60   # 선행 편향 절단 테스트 기준 (최근 60거래일)


def is_us_closed() -> tuple[bool, datetime.date]:
    now_us = datetime.now(TZ_US)
    closed = (now_us.hour > 16) or (now_us.hour == 16 and now_us.minute >= 15)
    return closed, now_us.date()


def fetch_all_data(period: str = "12y") -> tuple[pd.DataFrame, pd.DataFrame]:
    closed, today_us = is_us_closed()
    etf_map = {}
    for sym in ALL_ETF_FETCH:
        hist = yf.Ticker(sym).history(period=period, auto_adjust=True)
        if hist.empty:
            raise RuntimeError(f"Failed to fetch {sym}")
        s = hist["Close"].replace(0, np.nan).dropna()
        if s.index.tz is not None:
            s.index = s.index.tz_localize(None)
        s.index = s.index.normalize()
        s = s[~s.index.duplicated(keep="last")].sort_index()
        if not closed:
            s = s[s.index.date < today_us]
        etf_map[sym] = s

    px = pd.DataFrame(etf_map).dropna().sort_index()

    vix_map = {}
    for v_sym in ("^VIX", "^VIX3M"):
        try:
            vh = yf.Ticker(v_sym).history(period=period)
            if not vh.empty:
                vs = vh["Close"].replace(0, np.nan).dropna()
                if vs.index.tz is not None:
                    vs.index = vs.index.tz_localize(None)
                vs.index = vs.index.normalize()
                vs = vs[~vs.index.duplicated(keep="last")].sort_index()
                if not closed:
                    vs = vs[vs.index.date < today_us]
                vix_map[v_sym] = vs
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

    return px, vix_df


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
    ret_mat = daily_ret[cols].values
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

    # 매월 말 통일 리밸런싱 일정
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


def verify_no_lookahead_unified(
    px: pd.DataFrame, vix_df: pd.DataFrame, full_res: dict, cutoff: int = LOOKAHEAD_CUTOFF
) -> dict:
    if len(px) <= WARMUP_DAYS + cutoff + 30:
        return {"passed": False, "detail": "데이터 부족으로 미실행"}

    px_t = px.iloc[:-cutoff].copy()
    vix_t = vix_df.iloc[:-cutoff].copy()
    trunc_res = run_unified_engine(px_t, vix_t)

    safe_cut = px_t.index[-3]
    common_dates = [d for d in trunc_res["net50_by_date"] if d <= safe_cut]
    if not common_dates:
        return {"passed": False, "detail": "공통 리밸런싱 구간 없음"}

    max_w_diff = 0.0
    for d in common_dates:
        wf = full_res["net50_by_date"].get(d, {})
        wt = trunc_res["net50_by_date"].get(d, {})
        for sym in COMBINED_ASSETS:
            max_w_diff = max(max_w_diff, abs(wf.get(sym, 0.0) - wt.get(sym, 0.0)))

    ret_start = px.index[full_res["oos_start"]]
    ret_end = px_t.index[-2]
    s_full = full_res["net50_r"].loc[ret_start:ret_end]
    s_trunc = trunc_res["net50_r"].loc[ret_start:ret_end]
    if len(s_full) != len(s_trunc):
        return {"passed": False, "detail": "수익률 길이 불일치"}
    max_r_diff = float(np.max(np.abs(s_full.values - s_trunc.values)))

    passed = (max_w_diff < 1e-12) and (max_r_diff < 1e-12)
    detail = (
        f"PASS ({cutoff}d 절단 · {len(common_dates)}개월 100% 일치)"
        if passed
        else f"FAIL (비중차 {max_w_diff:.2e} · 수익차 {max_r_diff:.2e})"
    )
    return {"passed": passed, "detail": detail}


def calc_mdd_duration(eq: pd.Series) -> tuple[int, int]:
    if len(eq) == 0:
        return 0, 0
    hwm = eq.cummax().values
    vals = eq.values
    max_dur, cur_dur = 0, 0
    for val, peak in zip(vals, hwm):
        if val >= peak - 1e-12:
            cur_dur = 0
        else:
            cur_dur += 1
            if cur_dur > max_dur:
                max_dur = cur_dur
    return int(max_dur), int(cur_dur)


def calc_metrics(r: pd.Series, to: pd.Series | None = None) -> dict:
    eq = (1.0 + r).cumprod()
    years = len(r) / 252.0
    cagr = float(eq.iloc[-1] ** (1.0 / years) - 1.0) if years > 0 else 0.0
    vol = float(r.std() * np.sqrt(252)) if len(r) > 1 else 0.0
    sharpe = float((r.mean() / r.std()) * np.sqrt(252)) if r.std() > 0 else 0.0
    mdd = float((eq / eq.cummax() - 1.0).min()) if len(eq) else 0.0
    mdd_dur_days, cur_dd_days = calc_mdd_duration(eq)
    calmar = cagr / abs(mdd) if mdd < 0 else 0.0

    m_ret = (1.0 + r).resample("ME").prod() - 1.0
    win_rate = float((m_ret > 0).mean()) if len(m_ret) else 0.0
    wins = m_ret[m_ret > 0].sum()
    losses = abs(m_ret[m_ret < 0].sum())
    pf = float(wins / losses) if losses > 0 else 0.0
    ann_to = float(to.sum() / years * 100.0) if (to is not None and years > 0) else 0.0

    return {
        "cagr": cagr * 100.0,
        "vol": vol * 100.0,
        "sharpe": sharpe,
        "mdd": mdd * 100.0,
        "mdd_dur_days": mdd_dur_days,
        "mdd_dur_mo": mdd_dur_days / 21.0,
        "cur_dd_days": cur_dd_days,
        "calmar": calmar,
        "win_rate": win_rate * 100.0,
        "pf": pf,
        "ann_to": ann_to,
        "equity": eq,
    }


def calc_kelly_split(r_taa: pd.Series, r_mac: pd.Series, r_safe: pd.Series) -> tuple[float, float]:
    ex = pd.DataFrame({"taa": r_taa - r_safe, "mac": r_mac - r_safe}).dropna()
    if len(ex) < 60:
        return 50.0, 50.0
    m_vec = ex.mean().values * 252.0
    cov = ex.cov().values * 252.0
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
    px: pd.DataFrame,
    latest_rebal_date: str,
    live_date: str,
    live_weights: dict[str, float],
    rebal_weights: dict[str, float],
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
            "target_weights": weights_to_str(live_weights),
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
                "target_weights": weights_to_str(rebal_weights),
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
        future = px.loc[px.index > sig_ts]
        if len(future) < 2:
            continue

        entry_px = future.iloc[0]
        is_final = len(future) >= 22
        exit_idx = 21 if is_final else len(future) - 1
        exit_px = future.iloc[exit_idx]
        eval_d = future.index[exit_idx].strftime("%Y-%m-%d")

        w_map = parse_weights_str(row["target_weights"])
        port_ret = sum(w * (float(exit_px[a]) / float(entry_px[a]) - 1.0) for a, w in w_map.items() if a in px.columns)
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
    """반자동 집행·검수용 최신 월간 합산 주문표 CSV 생성."""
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
<title>Quant Portfolio v1.0 — TAA v2.2 + Macro v1.1 월간 통합 주문 대시보드</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    background: #191919;
    color: #e6e6e6;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans KR", sans-serif;
    padding: 3px;
    overflow-x: hidden;
    scrollbar-width: thin;
    scrollbar-color: #2e2e2e #191919;
  }
  ::-webkit-scrollbar { width: 5px; height: 5px; }
  ::-webkit-scrollbar-track { background: #191919; }
  ::-webkit-scrollbar-thumb { background: #2e2e2e; border-radius: 3px; }
  .card { background: #202020; border: 1px solid #2e2e2e; border-radius: 10px; padding: 8px 10px; }
  .head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 4px; margin-bottom: 5px; }
  .head h2 { font-size: 13px; font-weight: 700; color: #f3f3f3; }
  .meta { font-size: 10px; color: #8b949e; }
  .top-bar { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px; margin-bottom: 6px; }
  .diag-bar { display: flex; flex-wrap: wrap; gap: 5px; }
  .pill { font-size: 9.5px; padding: 2px 7px; border-radius: 5px; background: #191919; border: 1px solid #2e2e2e; color: #c9d1d9; }
  .pill.ok { border-color: #244a34; background: #16261d; color: #3fb950; font-weight: 600; }
  .pill.cyan { border-color: #1f4d57; background: #14272c; color: #39c5cf; font-weight: 600; }
  .pill.warn { border-color: #4c3f1d; background: #262115; color: #e3b341; font-weight: 600; }
  .pill.danger { border-color: #5a2626; background: #2b1818; color: #ff7b72; font-weight: 600; }
  .tabs { display: inline-flex; gap: 4px; background: #161616; padding: 2px; border-radius: 6px; border: 1px solid #2e2e2e; }
  .tab-btn {
    border: none; background: transparent; color: #8b949e; font-size: 10px; font-weight: 700;
    padding: 3px 9px; border-radius: 4px; cursor: pointer; transition: 0.15s;
  }
  .tab-btn.active { background: #16261d; color: #3fb950; }
  .tab-btn:hover:not(.active) { color: #e6e6e6; }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }
  .section-title { font-size: 11px; font-weight: 700; color: #c9d1d9; margin: 6px 0 3px; }
  .grid-order { display: grid; grid-template-columns: 0.92fr 1.08fr; gap: 8px; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
  .panel { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 6px 8px; }
  .ctrl-row { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 5px; margin-bottom: 6px; }
  .mode-group { display: inline-flex; gap: 3px; background: #141414; padding: 2px; border-radius: 5px; border: 1px solid #2e2e2e; }
  .mode-btn {
    border: none; background: transparent; color: #8b949e; font-size: 9.5px; font-weight: 700;
    padding: 2px 7px; border-radius: 4px; cursor: pointer;
  }
  .mode-btn.active { background: #16261d; color: #3fb950; }
  .cap-box { display: inline-flex; align-items: center; gap: 4px; font-size: 10px; color: #8b949e; }
  .cap-input {
    width: 82px; background: #141414; border: 1px solid #363636; border-radius: 4px;
    color: #f3f3f3; font-size: 10.5px; font-weight: 700; padding: 2px 5px; text-align: right;
    font-family: ui-monospace, Menlo, monospace;
  }
  .w-row { display: flex; align-items: center; gap: 6px; margin: 3.5px 0; font-size: 10.5px; }
  .w-name { width: 145px; color: #c9d1d9; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .w-bar-bg { flex: 1; height: 6px; background: #262626; border-radius: 4px; overflow: hidden; }
  .w-bar { height: 100%; background: #3fb950; border-radius: 4px; }
  .w-bar.mac { background: #39c5cf; }
  .w-bar.safe { background: #e3b341; }
  .w-val { width: 42px; text-align: right; font-family: ui-monospace, Menlo, monospace; font-weight: 700; }
  table { width: 100%; border-collapse: collapse; font-size: 10px; }
  th, td { padding: 2px 5px; border-bottom: 1px solid #2a2a2a; text-align: left; font-variant-numeric: tabular-nums; line-height: 1.32; }
  th { color: #8b949e; font-weight: 600; }
  tr.hl { background: #192620; }
  tr.hl2 { background: #152529; }
  .ok { color: #58a6ff; font-weight: 700; }
  .pos { color: #3fb950; font-weight: 700; }
  .cyan { color: #39c5cf; font-weight: 700; }
  .warn { color: #e3b341; font-weight: 700; }
  .danger { color: #ff7b72; font-weight: 700; }
  .muted { color: #6e7681; }
  .clip { max-width: 190px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: #c9d1d9; }
  .sub-note { margin-top: 4px; font-size: 9.5px; color: #8b949e; line-height: 1.38; }
  .chart-box { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 6px; height: 136px; margin-top: 5px; }
  @media (max-width: 820px) { .grid-order, .grid-2 { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="card">
  <div class="head">
    <h2>Quant Portfolio v1.0 — TAA v2.2 + Macro v1.1 월간 통합 주문 대시보드 (단일계좌 상쇄 · ±5%p 밴드 · 편도 10bps)</h2>
    <div class="meta">OOS 검증: __OOS_PERIOD__ | 기준 종가일: __LIVE_DATE__ | Updated: __NOW_STR__</div>
  </div>

  <div class="top-bar">
    <div class="diag-bar">__DIAG_BADGES__</div>
    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab('tab-live', this)">통합 실전 운용 (합산 비중·주문 계산기)</button>
      <button class="tab-btn" onclick="switchTab('tab-val', this)">통합 검증 (상쇄 시너지·스트레스·연도별)</button>
    </div>
  </div>

  <div id="tab-live" class="tab-pane active">
    <div class="section-title" style="margin-top:2px;">1. 외표본(OOS) 통합 성과 비교 — 월간 통일 · 단일계좌 상쇄(Netting) vs 단독 전략 · 벤치마크</div>
    <table>
      <thead>
        <tr>
          <th>전략 구분</th><th>연복리(CAGR)</th><th>순샤프</th><th>최대낙폭(MDD)</th>
          <th>MDD 최대기간</th><th>칼마</th><th>월간 승률</th><th>연 변동성</th><th>연 회전율</th>
        </tr>
      </thead>
      <tbody>__PERF_ROWS__</tbody>
    </table>

    <div class="chart-box"><canvas id="eqChart"></canvas></div>

    <div class="grid-order" style="margin-top: 6px;">
      <div class="panel">
        <div class="ctrl-row">
          <span style="font-size:11px; font-weight:700;">2. 최종 합산 목표 비중</span>
          <div class="mode-group">
            <button id="btn-50" class="mode-btn active" onclick="setSplit('50')">50:50 (균형·권장)</button>
            <button id="btn-70" class="mode-btn" onclick="setSplit('70')">70:30 (성장)</button>
          </div>
        </div>
        <div id="weightBars"></div>
        <div class="sub-note" id="regimeSummary">__REGIME_SUMMARY__</div>
      </div>

      <div class="panel">
        <div class="ctrl-row">
          <span style="font-size:11px; font-weight:700;">3. 월말 통합 주문표 &amp; 간편 금액 계산기</span>
          <label class="cap-box">
            총 투자금($):
            <input id="capInput" class="cap-input" type="number" value="10000" min="100" step="500" oninput="renderOrders()" />
          </label>
        </div>
        <table>
          <thead>
            <tr><th>티커</th><th>종가($)</th><th>TAA</th><th>Macro</th><th>합산비중</th><th>배정금액($)</th><th>예상주수</th><th>국내 대체 ETF</th></tr>
          </thead>
          <tbody id="orderRows"></tbody>
        </table>
        <div class="sub-note">* 기존 보유 비중과 합산 비중 차이가 <b>±5%p 미만</b>인 종목은 매매를 생략합니다 (CSV: <code>quant_portfolio_orders.csv</code>).</div>
      </div>
    </div>

    <div class="section-title">4. 통합 포트폴리오 실전 봉인 로그 (Unified_50_50 · 최근 4건 · quant_portfolio_signals_log.csv)</div>
    <table>
      <thead>
        <tr><th>리밸런싱일</th><th>모델</th><th>봉인 합산 비중</th><th>평가일</th><th>모델 수익률</th><th>SPY 수익률</th><th>초과수익</th><th>상태</th></tr>
      </thead>
      <tbody>__LOG_ROWS__</tbody>
    </table>
  </div>

  <div id="tab-val" class="tab-pane">
    <div class="grid-2" style="margin-top: 2px;">
      <div class="panel">
        <div style="font-size:11.5px; font-weight:700; margin-bottom:5px;">A. 단일계좌 상쇄(Netting) 및 1·2호 통합 시너지 진단</div>
        <table>
          <thead><tr><th>진단 항목</th><th>측정 수치</th><th>해석</th></tr></thead>
          <tbody>__SYNERGY_ROWS__</tbody>
        </table>
      </div>

      <div class="panel">
        <div style="font-size:11.5px; font-weight:700; margin-bottom:5px;">B. 비용 스트레스 및 밴드·상쇄 민감도 (통합 50:50 기준)</div>
        <table>
          <thead><tr><th>변형 조건</th><th>CAGR</th><th>순샤프</th><th>MDD</th><th>MDD 기간</th><th>연 회전율</th></tr></thead>
          <tbody>__ABLATION_ROWS__</tbody>
        </table>
      </div>
    </div>

    <div class="panel" style="margin-top: 8px;">
      <div style="font-size:11.5px; font-weight:700; margin-bottom:5px;">C. 연도별 OOS 수익률 비교 (월간 통일 통합 포트폴리오 vs 단독 전략)</div>
      <table>
        <thead><tr><th>연도</th><th>통합 50:50</th><th>통합 70:30</th><th>1호 TAA v2.2</th><th>2호 Macro v1.1</th><th>SPY 단순보유</th></tr></thead>
        <tbody>__YEARLY_ROWS__</tbody>
      </table>
      <div class="sub-note">__CONSISTENCY_NOTE__</div>
    </div>
  </div>
</div>

<script>
const chartData = __CHART_JSON__;
const orderData = __ORDER_JSON__;
let activeSplit = '50';

window._eqChart = new Chart(document.getElementById('eqChart'), {
  type: 'line',
  data: {
    labels: chartData.labels,
    datasets: [
      { label: '통합 Core (50:50 · 상쇄)', data: chartData.net50, borderColor: '#3fb950', borderWidth: 2.3, pointRadius: 0 },
      { label: '통합 Growth (70:30 · 상쇄)', data: chartData.net70, borderColor: '#58a6ff', borderWidth: 1.7, pointRadius: 0 },
      { label: '1호 TAA v2.2 (월간)', data: chartData.taa, borderColor: '#e3b341', borderWidth: 1.2, borderDash: [4, 3], pointRadius: 0 },
      { label: '2호 Macro v1.1 (월간)', data: chartData.mac, borderColor: '#39c5cf', borderWidth: 1.4, borderDash: [2, 2], pointRadius: 0 },
      { label: 'SPY 단순보유', data: chartData.spy, borderColor: '#8b949e', borderWidth: 1.1, pointRadius: 0 }
    ]
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    interaction: { mode: 'index', intersect: false },
    plugins: {
      legend: { labels: { color: '#c9d1d9', font: { size: 9.5 }, boxWidth: 11, padding: 6 } },
      tooltip: { callbacks: { label: ctx => `${ctx.dataset.label}: ${ctx.parsed.y.toFixed(1)}` } }
    },
    scales: {
      x: { ticks: { color: '#8b949e', maxTicksLimit: 10, font: { size: 9 } }, grid: { color: '#262626' } },
      y: { ticks: { color: '#8b949e', font: { size: 9 } }, grid: { color: '#262626' }, title: { display: true, text: '기준=100', color: '#8b949e', font: { size: 9 } } }
    }
  }
});

function setSplit(mode) {
  activeSplit = mode;
  document.getElementById('btn-50').classList.toggle('active', mode === '50');
  document.getElementById('btn-70').classList.toggle('active', mode === '70');
  renderOrders();
}

function renderOrders() {
  const cap = Math.max(0, parseFloat(document.getElementById('capInput').value) || 0);
  const key = activeSplit === '50' ? 'w50' : 'w70';
  const sorted = [...orderData].sort((a, b) => b[key] - a[key]);
  const activeItems = sorted.filter(x => x[key] >= 0.1 || x.w_taa >= 0.1 || x.w_mac >= 0.1);

  let barsHtml = '';
  let rowsHtml = '';
  for (const item of activeItems) {
    const w = item[key];
    if (w >= 0.1) {
      const barCls = (item.sym === 'SHY' || item.sym === 'UUP') ? 'w-bar safe' : (item.w_taa < 0.1 ? 'w-bar mac' : 'w-bar');
      barsHtml += `
        <div class="w-row">
          <span class="w-name">${item.sym} · ${item.label}</span>
          <div class="w-bar-bg"><div class="${barCls}" style="width:${Math.min(100, w).toFixed(1)}%"></div></div>
          <span class="w-val">${w.toFixed(1)}%</span>
        </div>`;
    }
    const amt = cap * (w / 100.0);
    const shares = item.price > 0 ? (amt / item.price) : 0;
    const wCls = w >= 5.0 ? 'pos' : (w >= 0.1 ? 'ok' : 'muted');
    rowsHtml += `
      <tr>
        <td><b>${item.sym}</b></td>
        <td>${item.price.toFixed(2)}</td>
        <td class="${item.w_taa > 0 ? '' : 'muted'}">${item.w_taa.toFixed(1)}%</td>
        <td class="${item.w_mac > 0 ? '' : 'muted'}">${item.w_mac.toFixed(1)}%</td>
        <td class="${wCls}">${w.toFixed(1)}%</td>
        <td>$${amt.toLocaleString('en-US', {maximumFractionDigits: 0})}</td>
        <td>${shares.toFixed(1)}주</td>
        <td class="clip" title="${item.kr}">${item.kr}</td>
      </tr>`;
  }
  document.getElementById('weightBars').innerHTML = barsHtml;
  document.getElementById('orderRows').innerHTML = rowsHtml;
}

function switchTab(tabId, btn) {
  document.querySelectorAll('.tab-pane').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
  document.getElementById(tabId).classList.add('active');
  btn.classList.add('active');
  if (tabId === 'tab-live' && window._eqChart) {
    window._eqChart.resize();
  }
}

renderOrders();
</script>
</body>
</html>
"""


def main() -> None:
    px, vix_df = fetch_all_data(period="12y")
    res = run_unified_engine(px, vix_df, cost_bps=COST_BPS, band_threshold=BAND_THRESHOLD)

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

    # 대조군: 분리 계좌 50:50 (상쇄 없음) & 60/40 벤치마크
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

    stats_list = [
        ("통합 Core: TAA 50 + Macro 50 (단일계좌 상쇄)", st_n50, "hl"),
        ("통합 Growth: TAA 70 + Macro 30 (단일계좌 상쇄)", st_n70, "hl2"),
        ("1호 단독: Quant TAA v2.2 (월간 · Ens6)", st_taa, ""),
        ("2호 단독: Quant Macro v1.1 (월간 · Regime4)", st_mac, ""),
        ("60/40 (SPY+TLT)", st_6040, ""),
        ("SPY 단순보유", st_spy, ""),
    ]

    # 무결성 검증 & 시너지·상쇄 진단
    la_check = verify_no_lookahead_unified(px, vix_df, res, cutoff=LOOKAHEAD_CUTOFF)
    corr_all = float(taa_r.corr(mac_r))
    down_mask = taa_r < 0
    corr_down = float(taa_r[down_mask].corr(mac_r[down_mask])) if down_mask.sum() > 20 else 0.0
    k_taa, k_mac = calc_kelly_split(taa_r, mac_r, shy_r)
    to_saved = st_sep50["ann_to"] - st_n50["ann_to"]

    # 라이브 시그널 계산 & 주문표·봉인 로그 저장
    live_idx = len(px) - 1
    w_taa_live = compute_taa_v22_at(px, live_idx)
    w_mac_live, p_states = compute_macro_v11_at(px, res["ind"], live_idx)
    w_50_live = blend_weights(w_taa_live, w_mac_live, 0.50, 0.50)
    w_70_live = blend_weights(w_taa_live, w_mac_live, 0.70, 0.30)

    live_date = px.index[-1].strftime("%Y-%m-%d")
    last_rebal_dt = px.index[res["rebal_indices"][-1]]
    latest_rebal_date = last_rebal_dt.strftime("%Y-%m-%d")
    now_str = datetime.now(TZ_KR).strftime("%Y-%m-%d %H:%M KST")

    log_df = update_portfolio_signal_log(
        log_path=Path("quant_portfolio_signals_log.csv"),
        px=px,
        latest_rebal_date=latest_rebal_date,
        live_date=live_date,
        live_weights=w_50_live,
        rebal_weights=res["net50_by_date"][last_rebal_dt],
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

    # 스트레스 & Ablation (통합 50:50 기준)
    res_c20 = run_unified_engine(px, vix_df, cost_bps=20.0, band_threshold=BAND_THRESHOLD)
    res_nb = run_unified_engine(px, vix_df, cost_bps=COST_BPS, band_threshold=0.0)
    ablation_list = [
        ("기준: 통합 50:50 (단일계좌 상쇄 · ±5%p · 10bps)", st_n50, True),
        ("분리 계좌 50:50 비교 (상쇄 미적용)", st_sep50, False),
        ("- 5%p 비중 밴드 제거 (매월 전액 조정)", calc_metrics(res_nb["net50_r"].iloc[oos_slice], res_nb["net50_to"].iloc[oos_slice]), False),
        ("비용 2배 스트레스 (편도 20bps)", calc_metrics(res_c20["net50_r"].iloc[oos_slice], res_c20["net50_to"].iloc[oos_slice]), False),
    ]

    # 배지 HTML
    vr_now = float(res["ind"]["vix_ratio5"].iloc[-1])
    vr_cls = "ok" if vr_now < 0.95 else ("warn" if vr_now < 1.02 else "danger")
    vr_lbl = "콘탱고" if vr_now < 0.95 else ("경계" if vr_now < 1.02 else "백워데이션")
    la_cls = "ok" if la_check["passed"] else "danger"
    diag_badges = "".join([
        f"<span class='pill {la_cls}'>선행편향 검증: {la_check['detail']}</span>",
        f"<span class='pill cyan'>월간 1·2호 상관계수: {corr_all:+.2f}</span>",
        f"<span class='pill ok'>상쇄(Netting) 회전율 절감: -{max(0.0, to_saved):.0f}%p/년</span>",
        f"<span class='pill {vr_cls}'>VIX/VIX3M(5D): {vr_now:.3f} ({vr_lbl})</span>",
    ])

    # 성과표 HTML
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

    # 현재 레짐 한 줄 요약
    regime_summary = (
        f"* <b>현재 2호 Macro 레짐:</b> 변동성({p_states['P1_Vol']}) · 신용({p_states['P2_Credit']}) · "
        f"경기({p_states['P3_Cycle']}) · 인플레/달러({p_states['P4_Infl']})"
    )

    # 주문 계산기용 JSON
    order_payload = []
    for sym in COMBINED_ASSETS:
        label, kr_ref = ASSET_META[sym]
        order_payload.append({
            "sym": sym,
            "label": label,
            "kr": kr_ref,
            "price": round(float(px[sym].iloc[-1]), 2),
            "w_taa": round(w_taa_live.get(sym, 0.0) * 100.0, 2),
            "w_mac": round(w_mac_live.get(sym, 0.0) * 100.0, 2),
            "w50": round(w_50_live.get(sym, 0.0) * 100.0, 2),
            "w70": round(w_70_live.get(sym, 0.0) * 100.0, 2),
        })

    # 봉인 로그 HTML
    log_rows = []
    for _, r in log_df.head(4).iterrows():
        ex = r["excess_ret_pct"]
        ex_cls = "pos" if str(ex).startswith("+") else ("danger" if str(ex).startswith("-") else "")
        log_rows.append(
            f"<tr><td>{r['rebalance_date']}</td><td>{r['model']}</td>"
            f"<td class='clip' title='{r['target_weights']}'>{r['target_weights']}</td>"
            f"<td>{r['eval_date'] or '대기'}</td><td>{r['port_ret_pct'] or '대기'}</td>"
            f"<td>{r['spy_ret_pct'] or '-'}</td><td class='{ex_cls}'>{ex or '-'}</td><td>{r['status']}</td></tr>"
        )

    # Tab 2-A: 시너지 & 상쇄 진단
    sh_gain = st_n50["sharpe"] - st_taa["sharpe"]
    mdd_gain = st_n50["mdd"] - st_taa["mdd"]
    dur_gain = st_taa["mdd_dur_days"] - st_n50["mdd_dur_days"]
    synergy_rows = "".join([
        f"<tr><td><b>월간 1호(TAA) vs 2호(Macro) 상관계수</b></td><td class='cyan'>{corr_all:+.2f}</td><td>TAA 손실일 조건부 상관계수 {corr_down:+.2f}</td></tr>",
        f"<tr><td>단일계좌 상쇄(Netting) 연 회전율 절감</td><td class='pos'>-{to_saved:.0f}%p/년</td><td>분리계좌 {st_sep50['ann_to']:.0f}% → 통합상쇄 {st_n50['ann_to']:.0f}%</td></tr>",
        f"<tr><td>통합 50:50 vs TAA 단독 (샤프 / MDD)</td><td class='pos'>{sh_gain:+.2f} / {mdd_gain:+.1f}%p</td><td>샤프 {st_taa['sharpe']:.2f}→{st_n50['sharpe']:.2f}, MDD {st_taa['mdd']:.1f}%→{st_n50['mdd']:.1f}%</td></tr>",
        f"<tr><td>MDD 회복기간 변화 (TAA vs 통합 50:50)</td><td class='{'pos' if dur_gain >= 0 else 'warn'}'>{dur_gain:+d}거래일</td><td>TAA {st_taa['mdd_dur_days']}일 → 통합 50:50 {st_n50['mdd_dur_days']}일</td></tr>",
        f"<tr><td>이론 켈리 최적 상대 비중 (F*=C⁻¹M)</td><td class='ok'>TAA {k_taa:.0f}% : Macro {k_mac:.0f}%</td><td>월간 통일 공분산 기반 이론 배분 참고치</td></tr>",
    ])

    # Tab 2-B: 스트레스
    ablation_rows = []
    for label, st, is_base in ablation_list:
        cls = " class='hl'" if is_base else ""
        sh_cls = "pos" if st["sharpe"] >= 1.1 else ("ok" if st["sharpe"] >= 0.9 else "warn")
        ablation_rows.append(
            f"<tr{cls}><td>{label}</td><td>{st['cagr']:+.2f}%</td>"
            f"<td class='{sh_cls}'>{st['sharpe']:.2f}</td><td>{st['mdd']:.1f}%</td>"
            f"<td>{st['mdd_dur_days']}일</td><td>{st['ann_to']:.0f}%</td></tr>"
        )

    # Tab 2-C: 연도별
    yr_df = pd.DataFrame({
        "n50": net50_r,
        "n70": net70_r,
        "taa": taa_r,
        "mac": mac_r,
        "spy": spy_r,
    })
    yr_rets = ((1.0 + yr_df).resample("YE").prod() - 1.0) * 100.0
    yearly_rows = []
    for dt_y, row_y in yr_rets.tail(8).iterrows():
        yr_label = str(dt_y.year) + (" (YTD)" if dt_y.year == px.index[-1].year else "")
        cells = []
        for col in ("n50", "n70", "taa", "mac", "spy"):
            val = float(row_y[col])
            c_cls = "pos" if val > 0 else ("danger" if val < 0 else "")
            cells.append(f"<td class='{c_cls}'>{val:+.1f}%</td>")
        yearly_rows.append(f"<tr><td><b>{yr_label}</b></td>{''.join(cells)}</tr>")

    if len(net50_r) > 756 + 126:
        e50, r50 = net50_r.iloc[:-756], net50_r.iloc[-756:]
        sh_e = float((e50.mean() / e50.std()) * np.sqrt(252)) if e50.std() > 0 else 0.0
        sh_r = float((r50.mean() / r50.std()) * np.sqrt(252)) if r50.std() > 0 else 0.0
        consistency_note = (
            f"* 통합 50:50 기간 일관성: 이전 OOS 샤프 <b>{sh_e:.2f}</b> vs 최근 3년 샤프 <b>{sh_r:.2f}</b> "
            f"(현재 낙폭 지속: {st_n50['cur_dd_days']}거래일 | Macro v1.1 단독 낙폭 지속: {st_mac['cur_dd_days']}거래일)"
        )
    else:
        consistency_note = f"* 통합 50:50 현재 낙폭 지속: {st_n50['cur_dd_days']}거래일"

    # 차트 JSON
    eq_df = pd.DataFrame({
        "net50": st_n50["equity"] * 100.0,
        "net70": st_n70["equity"] * 100.0,
        "taa": st_taa["equity"] * 100.0,
        "mac": st_mac["equity"] * 100.0,
        "spy": st_spy["equity"] * 100.0,
    }).resample("W-FRI").last().dropna()

    chart_payload = {
        "labels": [d.strftime("%Y-%m-%d") for d in eq_df.index],
        "net50": [round(float(x), 2) for x in eq_df["net50"]],
        "net70": [round(float(x), 2) for x in eq_df["net70"]],
        "taa": [round(float(x), 2) for x in eq_df["taa"]],
        "mac": [round(float(x), 2) for x in eq_df["mac"]],
        "spy": [round(float(x), 2) for x in eq_df["spy"]],
    }

    oos_period = f"{px.index[oos_start].strftime('%Y-%m-%d')} ~ {live_date}"
    html = (
        HTML_TEMPLATE
        .replace("__OOS_PERIOD__", oos_period)
        .replace("__LIVE_DATE__", live_date)
        .replace("__NOW_STR__", now_str)
        .replace("__DIAG_BADGES__", diag_badges)
        .replace("__PERF_ROWS__", "".join(perf_rows))
        .replace("__REGIME_SUMMARY__", regime_summary)
        .replace("__LOG_ROWS__", "".join(log_rows))
        .replace("__SYNERGY_ROWS__", synergy_rows)
        .replace("__ABLATION_ROWS__", "".join(ablation_rows))
        .replace("__YEARLY_ROWS__", "".join(yearly_rows))
        .replace("__CONSISTENCY_NOTE__", consistency_note)
        .replace("__CHART_JSON__", json.dumps(chart_payload))
        .replace("__ORDER_JSON__", json.dumps(order_payload, ensure_ascii=False))
    )

    out_path = Path("docs/quant_portfolio_report.html")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(
        f"Generated {out_path} ({MODEL_VERSION}) | LookAhead={la_check['passed']} | "
        f"Unified50 Sharpe={st_n50['sharpe']:.2f} (TO={st_n50['ann_to']:.0f}%, Saved={to_saved:.0f}%p) | "
        f"Live50={weights_to_str(w_50_live)}"
    )


if __name__ == "__main__":
    main()
