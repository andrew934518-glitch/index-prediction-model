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

# 2호 매크로 전략 거래 유니버스 (9종 · 롱온리 멀티애셋)
MACRO_ASSETS = ["SPY", "XLP", "HYG", "IEF", "TLT", "GLD", "DBC", "UUP", "SHY"]
SAFE_ASSET = "SHY"

# 매크로 지표 산출 및 1호(TAA v2.2) 공정비교용 추가 티커
INDICATOR_ONLY = ["XLY", "TIP"]
TAA_RISK_ASSETS = ["SPY", "QQQ", "EWY", "EFA", "GLD", "TLT"]
ALL_ETF_FETCH = list(dict.fromkeys(MACRO_ASSETS + INDICATOR_ONLY + TAA_RISK_ASSETS))

ASSET_LABELS = {
    "SPY": "미국 대형주 (S&P 500)",
    "XLP": "미국 필수소비재 (경기방어)",
    "HYG": "미국 하이일드 채권 (크레딧 캐리)",
    "IEF": "미국 중기국채 (7~10Y)",
    "TLT": "미국 장기국채 (20Y+)",
    "GLD": "금 (인플레·실질금리 헤지)",
    "DBC": "글로벌 원자재 (인플레 헤지)",
    "UUP": "미국 달러 지수 (긴축·유동성 방어)",
    "SHY": "미국 단기국채 (현금 대피)",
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
PRIMARY_MODEL_NAME = "Macro_Regime4"
WARMUP_DAYS = 252       # 1호(TAA v2.2) 동일 OOS 시작점 정렬
COST_BPS = 10.0         # 편도 거래비용 + 슬리피지 10bps
BAND_THRESHOLD = 0.05   # ±5%p 비중 밴드 필터
LOOKAHEAD_CUTOFF = 60   # 선행 편향 절단 테스트 (최근 60거래일)


def is_us_closed() -> tuple[bool, datetime.date]:
    now_us = datetime.now(TZ_US)
    closed = (now_us.hour > 16) or (now_us.hour == 16 and now_us.minute >= 15)
    return closed, now_us.date()


def fetch_macro_data(period: str = "12y") -> tuple[pd.DataFrame, pd.DataFrame]:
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

    # VIX 및 VIX3M 조회 (엄격 인과적 ffill만 허용)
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
        vix_df["VIX_SRC"] = 1.0
    else:
        vix_df["VIX3M"] = vix_df["VIX"].rolling(60).mean()
        vix_df["VIX_SRC"] = 0.0

    return px, vix_df


def compute_macro_indicators(px: pd.DataFrame, vix_df: pd.DataFrame) -> pd.DataFrame:
    """모든 지표는 엄격 유한창(rolling) 인과 계산 — 절단 테스트 100% 불변."""
    ind = pd.DataFrame(index=px.index)
    ind["vix"] = vix_df["VIX"]
    ind["vix3m"] = vix_df["VIX3M"]
    ind["vix_ratio_raw"] = vix_df["VIX"] / vix_df["VIX3M"].replace(0.0, np.nan)
    ind["vix_ratio5"] = ind["vix_ratio_raw"].rolling(5).mean()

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


def _make_w(alloc: dict[str, float]) -> dict[str, float]:
    w = {sym: 0.0 for sym in MACRO_ASSETS}
    for k, v in alloc.items():
        w[k] = float(v)
    tot = sum(w.values())
    if tot > 0:
        w = {k: v / tot for k, v in w.items()}
    return w


def evaluate_pillars_at(px: pd.DataFrame, ind: pd.DataFrame, idx: int) -> tuple[dict[str, dict[str, float]], dict[str, str]]:
    """시점 idx 종가 기준 4대 매크로 필러별 레짐 판정 및 목표 비중 산출."""
    row = ind.iloc[idx]
    p_row = px.iloc[idx]

    vr = float(row["vix_ratio5"]) if np.isfinite(row["vix_ratio5"]) else 1.0
    vrp = float(row["vrp5"]) if np.isfinite(row["vrp5"]) else 0.0

    # Pillar 1: 변동성 기간구조 (VIX/VIX3M) & VRP
    if vr < 0.95 and vrp > 0.0:
        w1 = _make_w({"SPY": 0.45, "GLD": 0.30, "IEF": 0.25})
        s1 = "콘탱고·평온 (Risk-On)"
    elif vr >= 1.02:
        w1 = _make_w({"UUP": 0.30, "GLD": 0.30, "SHY": 0.40})
        s1 = "백워데이션·공포 (방어)"
    else:
        w1 = _make_w({"XLP": 0.25, "GLD": 0.30, "IEF": 0.20, "SHY": 0.25})
        s1 = "중립·경계 (균형 방어)"

    # Pillar 2: 신용 환경 (HYG / IEF)
    cred_ok = bool(row["cred"] > row["cred_ma60"])
    tlt_up = bool(p_row["TLT"] > row["tlt_ma60"])
    if cred_ok:
        w2 = _make_w({"SPY": 0.35, "HYG": 0.35, "GLD": 0.30})
        s2 = "신용 안정 (크레딧 캐리)"
    elif tlt_up:
        w2 = _make_w({"TLT": 0.40, "GLD": 0.30, "UUP": 0.30})
        s2 = "신용 경색·금리하락 (장기채·달러)"
    else:
        w2 = _make_w({"UUP": 0.40, "GLD": 0.20, "SHY": 0.40})
        s2 = "신용 경색·긴축 (달러·현금)"

    # Pillar 3: 경기 사이클 (XLY / XLP)
    cyc_ok = bool(row["cyc"] > row["cyc_ma60"])
    dbc_up = bool(p_row["DBC"] > row["dbc_ma60"])
    if cyc_ok:
        if dbc_up:
            w3 = _make_w({"SPY": 0.50, "DBC": 0.25, "GLD": 0.25})
            s3 = "경기 확장·원자재 강세"
        else:
            w3 = _make_w({"SPY": 0.50, "IEF": 0.25, "GLD": 0.25})
            s3 = "경기 확장·안정 성장"
    else:
        w3 = _make_w({"XLP": 0.35, "GLD": 0.35, "SHY": 0.30})
        s3 = "경기 둔화 (필수소비·금·현금)"

    # Pillar 4: 인플레·금리·달러 4분면 (TIP/IEF, IEF, UUP)
    infl_up = bool(row["infl"] > row["infl_ma60"])
    ief_up = bool(p_row["IEF"] > row["ief_ma60"])
    uup_up = bool(p_row["UUP"] > row["uup_ma60"])
    if infl_up and not uup_up:
        w4 = _make_w({"GLD": 0.45, "DBC": 0.35, "XLP": 0.20})
        s4 = "리플레이션 (금·원자재)"
    elif infl_up and uup_up:
        w4 = _make_w({"UUP": 0.40, "DBC": 0.30, "GLD": 0.30})
        s4 = "긴축 인플레 (달러·원자재·금)"
    elif (not infl_up) and ief_up:
        w4 = _make_w({"TLT": 0.45, "GLD": 0.30, "XLP": 0.25})
        s4 = "디스인플레 (장기채·금)"
    else:
        w4 = _make_w({"UUP": 0.45, "SHY": 0.55})
        s4 = "유동성 축소 (달러·현금)"

    return (
        {"P1_Vol_VRP": w1, "P2_Credit": w2, "P3_Cycle": w3, "P4_Infl_USD": w4},
        {"P1_Vol_VRP": s1, "P2_Credit": s2, "P3_Cycle": s3, "P4_Infl_USD": s4},
    )


def average_weights(weight_list: list[dict[str, float]], cols: list[str]) -> dict[str, float]:
    out = {sym: float(np.mean([w.get(sym, 0.0) for w in weight_list])) for sym in cols}
    tot = sum(out.values())
    if tot > 0:
        out = {k: v / tot for k, v in out.items()}
    return out


def simulate_portfolio(
    daily_ret: pd.DataFrame,
    cols: list[str],
    exec_map: dict[int, dict[str, float]],
    cost_bps: float = COST_BPS,
    band_threshold: float = BAND_THRESHOLD,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """리밸런싱 지정일(exec_map)에만 매매 수행 — 일일 드리프트 불필요 매매 없음."""
    n = len(daily_ret)
    ret_mat = daily_ret[cols].values
    net_rets = np.zeros(n, dtype=float)
    one_way_to = np.zeros(n, dtype=float)
    eq_exp = np.zeros(n, dtype=float)

    w = np.zeros(len(cols), dtype=float)
    w[cols.index(SAFE_ASSET)] = 1.0
    spy_i = cols.index("SPY") if "SPY" in cols else None
    xlp_i = cols.index("XLP") if "XLP" in cols else None

    for t in range(1, n):
        r_t = ret_mat[t]
        gross_r = float(np.dot(w, r_t))
        eq_w = (float(w[spy_i]) if spy_i is not None else 0.0) + (float(w[xlp_i]) if xlp_i is not None else 0.0)
        eq_exp[t] = eq_w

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
        pd.Series(eq_exp, index=daily_ret.index),
    )


def get_rebal_indices(index: pd.DatetimeIndex, freq: str = "weekly") -> list[int]:
    if freq == "monthly":
        return [
            i for i in range(WARMUP_DAYS, len(index) - 2)
            if index[i].month != index[i + 1].month
        ]
    return [
        i for i in range(WARMUP_DAYS, len(index) - 2)
        if index[i].isocalendar()[:2] != index[i + 1].isocalendar()[:2]
    ]


def run_macro_engine(
    px: pd.DataFrame,
    vix_df: pd.DataFrame,
    active_pillars: tuple[str, ...] = ("P1_Vol_VRP", "P2_Credit", "P3_Cycle", "P4_Infl_USD"),
    freq: str = "weekly",
    cost_bps: float = COST_BPS,
    band_threshold: float = BAND_THRESHOLD,
) -> dict:
    daily_ret = px.pct_change().fillna(0.0)
    ind = compute_macro_indicators(px, vix_df)
    rebal_indices = get_rebal_indices(px.index, freq=freq)
    if not rebal_indices:
        raise RuntimeError("Insufficient history for macro rebalance schedule.")

    pillar_names = ("P1_Vol_VRP", "P2_Credit", "P3_Cycle", "P4_Infl_USD")
    pillar_exec = {p: {} for p in pillar_names}
    ens_exec = {}
    ens_w_by_date = {}

    for i in rebal_indices:
        p_ws, _ = evaluate_pillars_at(px, ind, i)
        for p in pillar_names:
            pillar_exec[p][i + 1] = p_ws[p]
        w_ens = average_weights([p_ws[p] for p in active_pillars], MACRO_ASSETS)
        ens_exec[i + 1] = w_ens
        ens_w_by_date[px.index[i]] = w_ens

    ens_r, ens_to, ens_eq = simulate_portfolio(
        daily_ret, MACRO_ASSETS, ens_exec, cost_bps=cost_bps, band_threshold=band_threshold
    )

    pillar_rets = {}
    pillar_to = {}
    for p in pillar_names:
        pr, pto, _ = simulate_portfolio(
            daily_ret, MACRO_ASSETS, pillar_exec[p], cost_bps=cost_bps, band_threshold=band_threshold
        )
        pillar_rets[p] = pr
        pillar_to[p] = pto

    return {
        "ind": ind,
        "daily_ret": daily_ret,
        "rebal_indices": rebal_indices,
        "oos_start": rebal_indices[0] + 2,
        "ens_r": ens_r,
        "ens_to": ens_to,
        "ens_eq": ens_eq,
        "ens_w_by_date": ens_w_by_date,
        "pillar_rets": pillar_rets,
        "pillar_to": pillar_to,
    }


def compute_taa_v22_reference(px: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """1호 전략(Quant TAA v2.2: Ensemble_All6 + 5%p 밴드) 동일 기간 수익률 재현."""
    cols = TAA_RISK_ASSETS + [SAFE_ASSET]
    daily_ret = px[cols].pct_change().fillna(0.0)
    rebal_indices = get_rebal_indices(px.index, freq="monthly")

    exec_map = {}
    for i in rebal_indices:
        px_h = px[cols].iloc[: i + 1]
        cand_ws = []
        for lbs, top_k in TAA_CANDIDATES.values():
            mom = {
                sym: float(np.mean([px_h[sym].iloc[-1] / px_h[sym].iloc[-1 - lb] - 1.0 for lb in lbs]))
                for sym in cols
            }
            ranked = sorted(TAA_RISK_ASSETS, key=lambda x: mom[x], reverse=True)[:top_k]
            passed = [s for s in ranked if mom[s] > mom[SAFE_ASSET]]
            w = {s: 0.0 for s in cols}
            w[SAFE_ASSET] = (top_k - len(passed)) / top_k
            if passed:
                vols = px_h[passed].pct_change().iloc[-60:].std().replace(0, np.nan).fillna(0.01)
                inv_v = 1.0 / vols
                rb = len(passed) / top_k
                for s in passed:
                    w[s] = float(rb * inv_v[s] / inv_v.sum())
            cand_ws.append(w)
        exec_map[i + 1] = average_weights(cand_ws, cols)

    r_s, to_s, _ = simulate_portfolio(
        daily_ret, cols, exec_map, cost_bps=COST_BPS, band_threshold=BAND_THRESHOLD
    )
    return r_s, to_s


def combine_strategies(r_taa: pd.Series, r_mac: pd.Series, w_taa: float, w_mac: float) -> pd.Series:
    idx = r_taa.index
    n = len(idx)
    out = np.zeros(n, dtype=float)
    wt, wm = w_taa, w_mac
    for t in range(n):
        rt, rm = float(r_taa.iloc[t]), float(r_mac.iloc[t])
        out[t] = wt * rt + wm * rm
        nt, nm = wt * (1.0 + rt), wm * (1.0 + rm)
        tot = nt + nm
        if tot > 0:
            wt, wm = nt / tot, nm / tot
        if t + 1 < n and idx[t].month != idx[t + 1].month:
            wt, wm = w_taa, w_mac
    return pd.Series(out, index=idx)


def verify_no_lookahead_macro(px: pd.DataFrame, vix_df: pd.DataFrame, full_res: dict, cutoff: int = LOOKAHEAD_CUTOFF) -> dict:
    if len(px) <= WARMUP_DAYS + cutoff + 30:
        return {"passed": False, "detail": "데이터 부족으로 미실행"}

    px_t = px.iloc[:-cutoff].copy()
    vix_t = vix_df.iloc[:-cutoff].copy()
    trunc_res = run_macro_engine(px_t, vix_t)

    safe_cut = px_t.index[-3]
    common_dates = [d for d in trunc_res["ens_w_by_date"] if d <= safe_cut]
    if not common_dates:
        return {"passed": False, "detail": "공통 리밸런싱 구간 없음"}

    max_w_diff = 0.0
    for d in common_dates:
        wf = full_res["ens_w_by_date"].get(d, {})
        wt = trunc_res["ens_w_by_date"].get(d, {})
        for sym in MACRO_ASSETS:
            max_w_diff = max(max_w_diff, abs(wf.get(sym, 0.0) - wt.get(sym, 0.0)))

    ret_start = px.index[full_res["oos_start"]]
    ret_end = px_t.index[-2]
    s_full = full_res["ens_r"].loc[ret_start:ret_end]
    s_trunc = trunc_res["ens_r"].loc[ret_start:ret_end]
    if len(s_full) != len(s_trunc):
        return {"passed": False, "detail": "수익률 길이 불일치"}
    max_r_diff = float(np.max(np.abs(s_full.values - s_trunc.values)))

    passed = (max_w_diff < 1e-12) and (max_r_diff < 1e-12)
    detail = (
        f"PASS ({cutoff}d 절단 · {len(common_dates)}주 100% 일치)"
        if passed
        else f"FAIL (비중차 {max_w_diff:.2e} · 수익차 {max_r_diff:.2e})"
    )
    return {"passed": passed, "detail": detail}


def check_data_outliers(px: pd.DataFrame, z_thresh: float = 4.0, recent_days: int = 60) -> dict:
    rets = px[MACRO_ASSETS].pct_change().dropna()
    z = (rets - rets.mean()) / rets.std().replace(0, np.nan)
    recent_z = z.iloc[-recent_days:]
    hits = []
    for sym in MACRO_ASSETS:
        s = recent_z[sym].dropna()
        for dt, val in s[s.abs() > z_thresh].items():
            hits.append(f"{sym}({dt.strftime('%m-%d')}:{val:+.1f}σ)")
    return {"clean": len(hits) == 0, "count": len(hits), "hits": hits[:3]}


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


def calc_metrics(r: pd.Series, to: pd.Series | None = None, eq_exp: pd.Series | None = None) -> dict:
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
    avg_eq = float(eq_exp.mean() * 100.0) if (eq_exp is not None and len(eq_exp) > 0) else None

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
        "avg_eq": avg_eq,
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


def update_macro_signal_log(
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
        is_final = len(future) >= 6  # 주간 5거래일 평가
        exit_idx = 5 if is_final else len(future) - 1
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


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Quant Macro v1.0 — 매크로 4대 레짐 2호 전략</title>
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
  .tab-btn.active { background: #14272c; color: #39c5cf; }
  .tab-btn:hover:not(.active) { color: #e6e6e6; }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }
  .section-title { font-size: 11px; font-weight: 700; color: #c9d1d9; margin: 6px 0 3px; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
  .panel { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 6px 8px; }
  .badge { display: inline-block; padding: 1.5px 7px; border-radius: 999px; font-size: 9.5px; font-weight: 700; background: #14272c; color: #39c5cf; border: 1px solid #1f4d57; }
  .w-row { display: flex; align-items: center; gap: 6px; margin: 3px 0; font-size: 10.5px; }
  .w-name { width: 155px; color: #c9d1d9; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .w-bar-bg { flex: 1; height: 6px; background: #262626; border-radius: 4px; overflow: hidden; }
  .w-bar { height: 100%; background: #39c5cf; border-radius: 4px; }
  .w-bar.safe { background: #e3b341; }
  .w-val { width: 42px; text-align: right; font-family: ui-monospace, Menlo, monospace; font-weight: 700; }
  table { width: 100%; border-collapse: collapse; font-size: 10px; }
  th, td { padding: 2px 5px; border-bottom: 1px solid #2a2a2a; text-align: left; font-variant-numeric: tabular-nums; line-height: 1.3; }
  th { color: #8b949e; font-weight: 600; }
  tr.hl { background: #152529; }
  tr.hl2 { background: #192620; }
  .ok { color: #58a6ff; font-weight: 700; }
  .pos { color: #3fb950; font-weight: 700; }
  .cyan { color: #39c5cf; font-weight: 700; }
  .warn { color: #e3b341; font-weight: 700; }
  .danger { color: #ff7b72; font-weight: 700; }
  .clip { max-width: 190px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: #c9d1d9; }
  .sub-note { margin-top: 4px; font-size: 9.5px; color: #8b949e; line-height: 1.38; }
  .chart-box { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 6px; height: 138px; margin-top: 5px; }
  @media (max-width: 780px) { .grid-2 { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="card">
  <div class="head">
    <h2>Quant Macro v1.0 — 매크로 4대 레짐 2호 전략 (Macro_Regime4 · 주간 ±5%p 밴드 · 1일 지연 · 편도 10bps)</h2>
    <div class="meta">OOS 검증: __OOS_PERIOD__ | 기준 종가일: __LIVE_DATE__ | Updated: __NOW_STR__</div>
  </div>

  <div class="top-bar">
    <div class="diag-bar">__DIAG_BADGES__</div>
    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab('tab-live', this)">실전 운용 (레짐·비중·로그)</button>
      <button class="tab-btn" onclick="switchTab('tab-val', this)">합산 시너지 · Ablation · 연도별</button>
    </div>
  </div>

  <div id="tab-live" class="tab-pane active">
    <div class="section-title" style="margin-top:2px;">1. 외표본(OOS) 성과 비교 — 2호(Macro v1.0) 단독 vs 1호(TAA v2.2) vs 1+2호 합산 포트폴리오</div>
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

    <div class="grid-2" style="margin-top: 6px;">
      <div class="panel">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
          <span style="font-size:11px; font-weight:700;">2. 현재 목표 비중 (Macro_Regime4)</span>
          <span class="badge">__REGIME_BADGE__</span>
        </div>
        __WEIGHT_BARS__
        <div class="sub-note">* 4대 매크로 필러의 목표 비중을 동일 가중(1/4) 합산하며, 주간 리밸런싱 시 <b>±5%p 미만</b> 변동은 매매를 생략합니다.</div>
      </div>

      <div class="panel">
        <div style="font-size:11px; font-weight:700; margin-bottom:4px;">3. 4대 매크로 필러별 현재 레짐 판정 (동일 가중 1/4)</div>
        <table>
          <thead><tr><th>필러</th><th>현재 레짐 판정</th><th>OOS 샤프</th><th>제시 비중</th></tr></thead>
          <tbody>__PILLAR_ROWS__</tbody>
        </table>
      </div>
    </div>

    <div class="section-title">4. Macro 페이지 연동 4대 지표 실시간 상태판 (기준일: __LIVE_DATE__)</div>
    <table>
      <thead>
        <tr><th>매크로 축</th><th>연동 지표</th><th>현재 수치</th><th>기준선(60D / 임계)</th><th>현재 상태</th><th>전략 반영 역할</th></tr>
      </thead>
      <tbody>__IND_ROWS__</tbody>
    </table>

    <div class="section-title">5. 실전 봉인 로그 및 주간 사후 검증 (최근 4건 · quant_macro_signals_log.csv)</div>
    <table>
      <thead>
        <tr><th>리밸런싱일</th><th>모델</th><th>봉인 비중</th><th>평가일</th><th>모델 수익률</th><th>SPY 수익률</th><th>초과수익</th><th>상태</th></tr>
      </thead>
      <tbody>__LOG_ROWS__</tbody>
    </table>
  </div>

  <div id="tab-val" class="tab-pane">
    <div class="grid-2" style="margin-top: 2px;">
      <div class="panel">
        <div style="font-size:11.5px; font-weight:700; margin-bottom:5px;">A. 1호(TAA v2.2) + 2호(Macro v1.0) 비상관·합산 시너지 진단</div>
        <table>
          <thead><tr><th>진단 항목</th><th>측정 수치</th><th>해석</th></tr></thead>
          <tbody>__SYNERGY_ROWS__</tbody>
        </table>
      </div>

      <div class="panel">
        <div style="font-size:11.5px; font-weight:700; margin-bottom:5px;">B. 레이어 제거(Ablation) 및 주기·비용 스트레스 (Macro v1.0)</div>
        <table>
          <thead><tr><th>변형 조건</th><th>CAGR</th><th>순샤프</th><th>MDD</th><th>MDD 기간</th><th>연 회전율</th></tr></thead>
          <tbody>__ABLATION_ROWS__</tbody>
        </table>
      </div>
    </div>

    <div class="panel" style="margin-top: 8px;">
      <div style="font-size:11.5px; font-weight:700; margin-bottom:5px;">C. 연도별 OOS 수익률 비교 (추세장 vs 인플레·긴축·변동성 장세 보완 확인)</div>
      <table>
        <thead><tr><th>연도</th><th>Macro v1.0 (2호)</th><th>TAA v2.2 (1호)</th><th>합산 (TAA 70 + Mac 30)</th><th>합산 (TAA 50 + Mac 50)</th><th>SPY 단순보유</th></tr></thead>
        <tbody>__YEARLY_ROWS__</tbody>
      </table>
      <div class="sub-note">__CONSISTENCY_NOTE__</div>
    </div>
  </div>
</div>

<script>
const chartData = __CHART_JSON__;
window._eqChart = new Chart(document.getElementById('eqChart'), {
  type: 'line',
  data: {
    labels: chartData.labels,
    datasets: [
      { label: '합산 (TAA 70 + Macro 30)', data: chartData.blend70, borderColor: '#3fb950', borderWidth: 2.3, pointRadius: 0 },
      { label: '합산 (TAA 50 + Macro 50)', data: chartData.blend50, borderColor: '#58a6ff', borderWidth: 1.8, pointRadius: 0 },
      { label: 'Macro v1.0 (2호 단독)', data: chartData.mac, borderColor: '#39c5cf', borderWidth: 2.1, pointRadius: 0 },
      { label: 'TAA v2.2 (1호 단독)', data: chartData.taa, borderColor: '#e3b341', borderWidth: 1.3, borderDash: [4, 3], pointRadius: 0 },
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

function switchTab(tabId, btn) {
  document.querySelectorAll('.tab-pane').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
  document.getElementById(tabId).classList.add('active');
  btn.classList.add('active');
  if (tabId === 'tab-live' && window._eqChart) {
    window._eqChart.resize();
  }
}
</script>
</body>
</html>
"""


def main() -> None:
    px, vix_df = fetch_macro_data(period="12y")
    mac_res = run_macro_engine(px, vix_df, freq="weekly", cost_bps=COST_BPS, band_threshold=BAND_THRESHOLD)
    taa_r, taa_to = compute_taa_v22_reference(px)

    daily_ret = mac_res["daily_ret"]
    oos_start = mac_res["oos_start"]
    oos_slice = slice(oos_start, None)

    mac_r_oos = mac_res["ens_r"].iloc[oos_slice]
    mac_to_oos = mac_res["ens_to"].iloc[oos_slice]
    mac_eq_oos = mac_res["ens_eq"].iloc[oos_slice]
    taa_r_oos = taa_r.iloc[oos_slice]
    taa_to_oos = taa_to.iloc[oos_slice]
    spy_r_oos = daily_ret["SPY"].iloc[oos_slice]
    shy_r_oos = daily_ret[SAFE_ASSET].iloc[oos_slice]

    # 60/40 벤치마크
    m_rebals = get_rebal_indices(px.index, freq="monthly")
    b6040_w = _make_w({"SPY": 0.60, "TLT": 0.40})
    b6040_r, b6040_to, _ = simulate_portfolio(
        daily_ret, MACRO_ASSETS, {i + 1: b6040_w for i in m_rebals}, cost_bps=COST_BPS, band_threshold=0.0
    )

    blend70_r = combine_strategies(taa_r_oos, mac_r_oos, 0.70, 0.30)
    blend50_r = combine_strategies(taa_r_oos, mac_r_oos, 0.50, 0.50)

    st_mac = calc_metrics(mac_r_oos, mac_to_oos, mac_eq_oos)
    st_taa = calc_metrics(taa_r_oos, taa_to_oos)
    st_b70 = calc_metrics(blend70_r, 0.70 * taa_to_oos + 0.30 * mac_to_oos)
    st_b50 = calc_metrics(blend50_r, 0.50 * taa_to_oos + 0.50 * mac_to_oos)
    st_6040 = calc_metrics(b6040_r.iloc[oos_slice], b6040_to.iloc[oos_slice])
    st_spy = calc_metrics(spy_r_oos)

    stats_list = [
        ("Macro v1.0 Core (2호 · 4대 레짐)", st_mac, "hl"),
        ("합산 A: TAA 70% + Macro 30% (코어-위성)", st_b70, "hl2"),
        ("합산 B: TAA 50% + Macro 50% (균등 분산)", st_b50, ""),
        ("TAA v2.2 Ref (1호 · 월간 모멘텀)", st_taa, ""),
        ("60/40 (SPY+TLT)", st_6040, ""),
        ("SPY 단순보유", st_spy, ""),
    ]

    # 무결성 & 시너지 진단
    la_check = verify_no_lookahead_macro(px, vix_df, mac_res, cutoff=LOOKAHEAD_CUTOFF)
    outlier_check = check_data_outliers(px, z_thresh=4.0, recent_days=60)
    corr_all = float(mac_r_oos.corr(taa_r_oos))
    down_mask = taa_r_oos < 0
    corr_down = float(mac_r_oos[down_mask].corr(taa_r_oos[down_mask])) if down_mask.sum() > 20 else 0.0
    corr_spy = float(mac_r_oos.corr(spy_r_oos))
    k_taa, k_mac = calc_kelly_split(taa_r_oos, mac_r_oos, shy_r_oos)

    # 현재 시점 라이브 레짐 & 목표 비중
    ind = mac_res["ind"]
    live_p_ws, live_p_states = evaluate_pillars_at(px, ind, len(px) - 1)
    live_weights = average_weights(list(live_p_ws.values()), MACRO_ASSETS)
    last_rebal_dt = px.index[mac_res["rebal_indices"][-1]]
    rebal_weights = mac_res["ens_w_by_date"][last_rebal_dt]

    live_date = px.index[-1].strftime("%Y-%m-%d")
    latest_rebal_date = last_rebal_dt.strftime("%Y-%m-%d")
    now_str = datetime.now(TZ_KR).strftime("%Y-%m-%d %H:%M KST")

    log_df = update_macro_signal_log(
        log_path=Path("quant_macro_signals_log.csv"),
        px=px,
        latest_rebal_date=latest_rebal_date,
        live_date=live_date,
        live_weights=live_weights,
        rebal_weights=rebal_weights,
        now_str=now_str,
    )

    # 진단 배지
    vr_now = float(ind["vix_ratio5"].iloc[-1])
    vr_cls = "ok" if vr_now < 0.95 else ("warn" if vr_now < 1.02 else "danger")
    vr_lbl = "콘탱고" if vr_now < 0.95 else ("경계" if vr_now < 1.02 else "백워데이션")
    la_cls = "ok" if la_check["passed"] else "danger"
    corr_cls = "cyan" if corr_all <= 0.45 else "warn"
    out_cls = "ok" if outlier_check["clean"] else "warn"
    out_txt = "데이터 이상치(4σ): 없음" if outlier_check["clean"] else f"이상치(4σ) {outlier_check['count']}건: {', '.join(outlier_check['hits'][:2])}"

    diag_badges = "".join([
        f"<span class='pill {la_cls}'>선행편향 검증: {la_check['detail']}</span>",
        f"<span class='pill {corr_cls}'>1·2호 상관계수: {corr_all:+.2f}</span>",
        f"<span class='pill {vr_cls}'>VIX/VIX3M(5D): {vr_now:.3f} ({vr_lbl})</span>",
        f"<span class='pill {out_cls}'>{out_txt}</span>",
    ])

    # Ablation & 스트레스
    res_c20 = run_macro_engine(px, vix_df, cost_bps=20.0, band_threshold=BAND_THRESHOLD)
    res_nb = run_macro_engine(px, vix_df, cost_bps=COST_BPS, band_threshold=0.0)
    res_mo = run_macro_engine(px, vix_df, freq="monthly", cost_bps=COST_BPS, band_threshold=BAND_THRESHOLD)
    res_no_vol = run_macro_engine(px, vix_df, active_pillars=("P2_Credit", "P3_Cycle", "P4_Infl_USD"))
    res_no_inf = run_macro_engine(px, vix_df, active_pillars=("P1_Vol_VRP", "P2_Credit", "P3_Cycle"))

    ablation_list = [
        ("기준: Macro v1.0 (주간 ±5%p · 10bps)", st_mac, True),
        ("비용 2배 스트레스 (편도 20bps)", calc_metrics(res_c20["ens_r"].iloc[oos_slice], res_c20["ens_to"].iloc[oos_slice]), False),
        ("- 5%p 비중 밴드 제거 (매주 전액 조정)", calc_metrics(res_nb["ens_r"].iloc[oos_slice], res_nb["ens_to"].iloc[oos_slice]), False),
        ("월간 리밸런싱 비교 (1호와 동일 주기)", calc_metrics(res_mo["ens_r"].iloc[oos_slice], res_mo["ens_to"].iloc[oos_slice]), False),
        ("- P1(변동성 VIX/VRP) 필러 제거", calc_metrics(res_no_vol["ens_r"].iloc[oos_slice], res_no_vol["ens_to"].iloc[oos_slice]), False),
        ("- P4(인플레·달러) 필러 제거", calc_metrics(res_no_inf["ens_r"].iloc[oos_slice], res_no_inf["ens_to"].iloc[oos_slice]), False),
    ]

    # 1) 성과표 HTML
    perf_rows = []
    for label, st, row_cls in stats_list:
        cls_attr = f" class='{row_cls}'" if row_cls else ""
        sh_cls = "pos" if st["sharpe"] >= 1.0 else ("ok" if st["sharpe"] >= 0.8 else ("warn" if st["sharpe"] >= 0.5 else "danger"))
        dur_str = f"{st['mdd_dur_days']}일 ({st['mdd_dur_mo']:.1f}m)"
        perf_rows.append(
            f"<tr{cls_attr}><td><b>{label}</b></td><td>{st['cagr']:+.2f}%</td>"
            f"<td class='{sh_cls}'>{st['sharpe']:.2f}</td><td>{st['mdd']:.1f}%</td>"
            f"<td>{dur_str}</td><td>{st['calmar']:.2f}</td><td>{st['win_rate']:.1f}%</td>"
            f"<td>{st['vol']:.1f}%</td><td>{st['ann_to']:.0f}%</td></tr>"
        )

    # 2) 목표 비중 바
    eq_now_pct = (live_weights.get("SPY", 0.0) + live_weights.get("XLP", 0.0)) * 100.0
    regime_badge = f"주식 {eq_now_pct:.0f}% · 대안/채권/달러 {100.0 - eq_now_pct:.0f}%"
    weight_bars = []
    for sym, w_val in sorted(live_weights.items(), key=lambda x: -x[1]):
        if w_val < 0.001:
            continue
        pct = w_val * 100.0
        bar_cls = "w-bar safe" if sym in (SAFE_ASSET, "UUP") else "w-bar"
        weight_bars.append(
            f"<div class='w-row'><span class='w-name'>{sym} · {ASSET_LABELS[sym]}</span>"
            f"<div class='w-bar-bg'><div class='{bar_cls}' style='width:{min(100.0, pct):.1f}%'></div></div>"
            f"<span class='w-val'>{pct:.1f}%</span></div>"
        )

    # 3) 4대 필러 표
    pillar_labels = {
        "P1_Vol_VRP": "P1 변동성(VIX/VRP)",
        "P2_Credit": "P2 신용(HYG/IEF)",
        "P3_Cycle": "P3 경기(XLY/XLP)",
        "P4_Infl_USD": "P4 인플레·달러",
    }
    pillar_rows = []
    for p in ("P1_Vol_VRP", "P2_Credit", "P3_Cycle", "P4_Infl_USD"):
        st_p = calc_metrics(mac_res["pillar_rets"][p].iloc[oos_slice], mac_res["pillar_to"][p].iloc[oos_slice])
        sh_cls = "pos" if st_p["sharpe"] >= 0.9 else ("ok" if st_p["sharpe"] >= 0.6 else "warn")
        w_str = weights_to_str(live_p_ws[p])
        pillar_rows.append(
            f"<tr><td><b>{pillar_labels[p]}</b></td><td>{live_p_states[p]}</td>"
            f"<td class='{sh_cls}'>{st_p['sharpe']:.2f}</td><td class='clip' title='{w_str}'>{w_str}</td></tr>"
        )

    # 4) 매크로 지표 상태판
    last_i = ind.iloc[-1]
    last_p = px.iloc[-1]
    ind_specs = [
        (
            "변동성 기간구조", "VIX / VIX3M (5D)", f"{last_i['vix_ratio5']:.3f}", "< 0.95 평온 / ≥ 1.02 공포",
            "<span class='pos'>콘탱고(평온)</span>" if last_i["vix_ratio5"] < 0.95 else ("<span class='danger'>백워데이션(공포)</span>" if last_i["vix_ratio5"] >= 1.02 else "<span class='warn'>경계</span>"),
            "급락·시스템 위기 시 즉시 현금·달러·금 대피",
        ),
        (
            "변동성 프리미엄", "VRP (VIX - RV20, 5D)", f"{last_i['vrp5']:+.2f}pt", "> 0.0pt 정상",
            "<span class='pos'>양(+) 정상</span>" if last_i["vrp5"] > 0 else "<span class='danger'>음(-) 변동성 역전</span>",
            "실현변동성 폭증 구간 Risk-On 진입 차단",
        ),
        (
            "신용 환경", "HYG / IEF 비율", f"{last_i['cred']:.4f}", f"60D MA {last_i['cred_ma60']:.4f}",
            "<span class='pos'>신용 안정(↑)</span>" if last_i["cred"] > last_i["cred_ma60"] else "<span class='danger'>신용 경색(↓)</span>",
            "크레딧 스프레드 확대 시 선제적 안전자산 전환",
        ),
        (
            "경기 사이클", "XLY / XLP 비율", f"{last_i['cyc']:.4f}", f"60D MA {last_i['cyc_ma60']:.4f}",
            "<span class='pos'>경기 확장(↑)</span>" if last_i["cyc"] > last_i["cyc_ma60"] else "<span class='warn'>경기 방어(↓)</span>",
            "소비 사이클 둔화 시 필수소비·금·현금 이동",
        ),
        (
            "기대 인플레이션", "TIP / IEF 비율", f"{last_i['infl']:.4f}", f"60D MA {last_i['infl_ma60']:.4f}",
            "<span class='warn'>인플레 우위(↑)</span>" if last_i["infl"] > last_i["infl_ma60"] else "<span class='ok'>디스인플레(↓)</span>",
            "인플레 장세에서 채권 대신 원자재·금 배분",
        ),
        (
            "달러 · 국채 추세", "UUP / IEF 종가", f"${last_p['UUP']:.2f} / ${last_p['IEF']:.2f}", f"60D ${last_i['uup_ma60']:.2f} / ${last_i['ief_ma60']:.2f}",
            f"달러 {'강세↑' if last_p['UUP'] > last_i['uup_ma60'] else '약세↓'} · 국채 {'강세↑' if last_p['IEF'] > last_i['ief_ma60'] else '약세↓'}",
            "2022년형 주식·채권 동반하락 시 달러·단기채 방어",
        ),
    ]
    ind_rows = "".join(
        f"<tr><td><b>{a}</b></td><td>{b}</td><td>{c}</td><td>{d}</td><td>{e}</td><td>{f}</td></tr>"
        for a, b, c, d, e, f in ind_specs
    )

    # 5) 봉인 로그 표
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

    # Tab 2-A: 시너지 진단
    sh_gain = st_b70["sharpe"] - st_taa["sharpe"]
    mdd_gain = st_b70["mdd"] - st_taa["mdd"]
    dur_gain = st_taa["mdd_dur_days"] - st_b70["mdd_dur_days"]
    sh_gain_50 = st_b50["sharpe"] - st_taa["sharpe"]
    dur_gain_50 = st_taa["mdd_dur_days"] - st_b50["mdd_dur_days"]
    synergy_rows = "".join([
        f"<tr><td><b>1호(TAA) vs 2호(Macro) 일간 상관계수</b></td><td class='cyan'>{corr_all:+.2f}</td><td>낮을수록 1·2호 분산 시너지 우수</td></tr>",
        f"<tr><td>1호 손실일(TAA&lt;0) 조건부 상관계수</td><td class='ok'>{corr_down:+.2f}</td><td>TAA 하락일 동반 손실 방어력</td></tr>",
        f"<tr><td>2호(Macro) vs SPY 상관계수 · 평균 주식비중</td><td>{corr_spy:+.2f} / {st_mac['avg_eq']:.1f}%</td><td>낮은 주식 베타로 멀티애셋 분산</td></tr>",
        f"<tr><td>합산(70:30) 샤프 · MDD 변화</td><td class='{'pos' if sh_gain >= 0 else 'warn'}'>{sh_gain:+.2f} / {mdd_gain:+.1f}%p</td><td>TAA 단독 대비 위험조정 개선폭</td></tr>",
        f"<tr><td>합산(70:30 / 50:50) MDD 회복기간 단축</td><td class='{'pos' if dur_gain >= 0 else 'warn'}'>{dur_gain:+d}일 / {dur_gain_50:+d}일</td><td>TAA {st_taa['mdd_dur_days']}일 → 70:30 {st_b70['mdd_dur_days']}일 · 50:50 {st_b50['mdd_dur_days']}일</td></tr>",
        f"<tr><td>이론 켈리 최적 상대 비중 (F*=C⁻¹M)</td><td class='pos'>TAA {k_taa:.0f}% : Macro {k_mac:.0f}%</td><td>공분산 행렬 기반 이론 배분 (50:50 샤프 {sh_gain_50:+.2f})</td></tr>",
    ])

    # Tab 2-B: Ablation
    ablation_rows = []
    for label, st, is_base in ablation_list:
        cls = " class='hl'" if is_base else ""
        sh_cls = "pos" if st["sharpe"] >= 1.0 else ("ok" if st["sharpe"] >= 0.7 else "warn")
        ablation_rows.append(
            f"<tr{cls}><td>{label}</td><td>{st['cagr']:+.2f}%</td>"
            f"<td class='{sh_cls}'>{st['sharpe']:.2f}</td><td>{st['mdd']:.1f}%</td>"
            f"<td>{st['mdd_dur_days']}일</td><td>{st['ann_to']:.0f}%</td></tr>"
        )

    # Tab 2-C: 연도별
    yr_df = pd.DataFrame({
        "mac": mac_r_oos,
        "taa": taa_r_oos,
        "b70": blend70_r,
        "b50": blend50_r,
        "spy": spy_r_oos,
    })
    yr_rets = ((1.0 + yr_df).resample("YE").prod() - 1.0) * 100.0
    yearly_rows = []
    for dt_y, row_y in yr_rets.tail(8).iterrows():
        yr_label = str(dt_y.year) + (" (YTD)" if dt_y.year == px.index[-1].year else "")
        cells = []
        for col in ("mac", "taa", "b70", "b50", "spy"):
            val = float(row_y[col])
            c_cls = "pos" if val > 0 else ("danger" if val < 0 else "")
            cells.append(f"<td class='{c_cls}'>{val:+.1f}%</td>")
        yearly_rows.append(f"<tr><td><b>{yr_label}</b></td>{''.join(cells)}</tr>")

    if len(mac_r_oos) > 756 + 126:
        early_m = mac_r_oos.iloc[:-756]
        recent_m = mac_r_oos.iloc[-756:]
        sh_e = float((early_m.mean() / early_m.std()) * np.sqrt(252)) if early_m.std() > 0 else 0.0
        sh_r = float((recent_m.mean() / recent_m.std()) * np.sqrt(252)) if recent_m.std() > 0 else 0.0
        consistency_note = (
            f"* Macro v1.0 기간 일관성: 이전 OOS 샤프 <b>{sh_e:.2f}</b> vs 최근 3년 샤프 <b>{sh_r:.2f}</b> "
            f"(현재 낙폭 지속: {st_mac['cur_dd_days']}거래일 | 합산 50:50 현재 낙폭 지속: {st_b50['cur_dd_days']}거래일)"
        )
    else:
        consistency_note = f"* Macro v1.0 현재 낙폭 지속: {st_mac['cur_dd_days']}거래일"

    # 차트 데이터
    eq_df = pd.DataFrame({
        "blend70": st_b70["equity"] * 100.0,
        "blend50": st_b50["equity"] * 100.0,
        "mac": st_mac["equity"] * 100.0,
        "taa": st_taa["equity"] * 100.0,
        "spy": st_spy["equity"] * 100.0,
    }).resample("W-FRI").last().dropna()

    chart_payload = {
        "labels": [d.strftime("%Y-%m-%d") for d in eq_df.index],
        "blend70": [round(float(x), 2) for x in eq_df["blend70"]],
        "blend50": [round(float(x), 2) for x in eq_df["blend50"]],
        "mac": [round(float(x), 2) for x in eq_df["mac"]],
        "taa": [round(float(x), 2) for x in eq_df["taa"]],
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
        .replace("__REGIME_BADGE__", regime_badge)
        .replace("__WEIGHT_BARS__", "".join(weight_bars))
        .replace("__PILLAR_ROWS__", "".join(pillar_rows))
        .replace("__IND_ROWS__", ind_rows)
        .replace("__LOG_ROWS__", "".join(log_rows))
        .replace("__SYNERGY_ROWS__", synergy_rows)
        .replace("__ABLATION_ROWS__", "".join(ablation_rows))
        .replace("__YEARLY_ROWS__", "".join(yearly_rows))
        .replace("__CONSISTENCY_NOTE__", consistency_note)
        .replace("__CHART_JSON__", json.dumps(chart_payload))
    )

    out_path = Path("docs/quant_macro_report.html")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(
        f"Generated {out_path} ({MODEL_VERSION}) | LookAhead={la_check['passed']} | "
        f"Macro Sharpe={st_mac['sharpe']:.2f} | Corr(TAA,Macro)={corr_all:+.2f} | "
        f"Kelly(TAA:Mac)={k_taa:.0f}:{k_mac:.0f} | Live={weights_to_str(live_weights)}"
    )


if __name__ == "__main__":
    main()
