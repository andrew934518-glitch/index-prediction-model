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

MR_ASSETS = ["SPY", "QQQ", "IWM", "DIA", "XLF", "XLV", "XLI", "XLP"]
TAA_RISK_ASSETS = ["SPY", "QQQ", "EWY", "EFA", "GLD", "TLT"]
SAFE_ASSET = "SHY"
ALL_MR_ASSETS = MR_ASSETS + [SAFE_ASSET]
ALL_FETCH_ASSETS = list(dict.fromkeys(MR_ASSETS + TAA_RISK_ASSETS + [SAFE_ASSET]))

ASSET_LABELS = {
    "SPY": "미국 대형주 (S&P 500)",
    "QQQ": "미국 기술주 (Nasdaq 100)",
    "IWM": "미국 소형주 (Russell 2000)",
    "DIA": "미국 우량주 (Dow 30)",
    "XLF": "미국 금융 섹터",
    "XLV": "미국 헬스케어 섹터",
    "XLI": "미국 산업재 섹터",
    "XLP": "미국 필수소비재 섹터",
    "SHY": "미국 단기국채 (유휴 현금)",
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
PRIMARY_MODEL_NAME = "MR_Ensemble4"
WARMUP_DAYS = 252       # TAA 비교 및 SMA(200) 확보용 워밍업
MAX_SLOTS = 3           # 하위 모델당 최대 동시 보유 종목 수 (미사용 슬롯은 SHY)
COST_BPS = 10.0         # 편도 거래비용 + 슬리피지 10bps
LOOKAHEAD_CUTOFF = 60   # 선행 편향 절단 테스트 기준 (최근 60거래일)
KELLY_WINDOW = 126      # 모델 리스크 모니터 (최근 6개월)


def is_us_closed() -> tuple[bool, datetime.date]:
    now_us = datetime.now(TZ_US)
    closed = (now_us.hour > 16) or (now_us.hour == 16 and now_us.minute >= 15)
    return closed, now_us.date()


def fetch_ohlc_and_vix(period: str = "12y") -> tuple[dict[str, pd.DataFrame], pd.Series | None]:
    closed, today_us = is_us_closed()
    raw = {}
    for sym in ALL_FETCH_ASSETS:
        hist = yf.Ticker(sym).history(period=period, auto_adjust=True)
        if hist.empty:
            raise RuntimeError(f"Failed to fetch {sym}")
        df = hist[["Open", "High", "Low", "Close"]].replace(0, np.nan).dropna()
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        df.index = df.index.normalize()
        df = df[~df.index.duplicated(keep="last")].sort_index()
        if not closed:
            df = df[df.index.date < today_us]
        raw[sym] = df

    common_idx = raw[ALL_FETCH_ASSETS[0]].index
    for sym in ALL_FETCH_ASSETS[1:]:
        common_idx = common_idx.intersection(raw[sym].index)
    common_idx = common_idx.sort_values()

    ohlc = {
        field: pd.DataFrame({sym: raw[sym].loc[common_idx, field] for sym in ALL_FETCH_ASSETS}, index=common_idx)
        for field in ("Open", "High", "Low", "Close")
    }

    # 매크로 VIX 기간구조 (VIX / VIX3M) 선택적 조회
    vix_ratio = None
    try:
        v_map = {}
        for v_sym in ("^VIX", "^VIX3M"):
            vh = yf.Ticker(v_sym).history(period=period)
            if vh.empty:
                raise RuntimeError("Empty VIX")
            vs = vh["Close"].replace(0, np.nan).dropna()
            if vs.index.tz is not None:
                vs.index = vs.index.tz_localize(None)
            vs.index = vs.index.normalize()
            vs = vs[~vs.index.duplicated(keep="last")].sort_index()
            if not closed:
                vs = vs[vs.index.date < today_us]
            v_map[v_sym] = vs
        vdf = pd.DataFrame(v_map).reindex(common_idx).ffill()
        vix_ratio = (vdf["^VIX"] / vdf["^VIX3M"]).replace([np.inf, -np.inf], np.nan)
    except Exception:
        vix_ratio = None

    return ohlc, vix_ratio


def calc_rsi(close_df: pd.DataFrame, window: int) -> pd.DataFrame:
    """엄격 인과적 유한창 RSI (Cutler's RSI)."""
    delta = close_df.diff()
    gain = delta.clip(lower=0.0).rolling(window).mean()
    loss = (-delta.clip(upper=0.0)).rolling(window).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(loss != 0.0, 100.0)
    rsi = rsi.where((gain != 0.0) | (loss != 0.0), 50.0)
    return rsi


def build_mr_indicators(ohlc: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    c = ohlc["Close"][MR_ASSETS]
    h = ohlc["High"][MR_ASSETS]
    l = ohlc["Low"][MR_ASSETS]

    sma5 = c.rolling(5).mean()
    sma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std().replace(0.0, np.nan)
    z20 = (c - sma20) / std20
    sma150 = c.rolling(150).mean()
    sma200 = c.rolling(200).mean()
    rsi2 = calc_rsi(c, 2)
    rsi3 = calc_rsi(c, 3)
    hl_rng = (h - l).replace(0.0, np.nan)
    ibs = ((c - l) / hl_rng).fillna(0.5)
    ret3 = c / c.shift(3) - 1.0
    prev_high = h.shift(1)

    return {
        "close": c,
        "sma5": sma5,
        "sma150": sma150,
        "sma200": sma200,
        "z20": z20,
        "rsi2": rsi2,
        "rsi3": rsi3,
        "ibs": ibs,
        "ret3": ret3,
        "prev_high": prev_high,
    }


def run_mr_submodel(
    ind: dict[str, pd.DataFrame],
    model_name: str,
    use_trend_filter: bool = True,
    vix_ratio: pd.Series | None = None,
    vix_cap: float | None = None,
) -> list[dict[str, float]]:
    """개별 평균회귀 하위 모델의 일별 목표 비중 시퀀스 산출 (t일 종가 기준 → t+1 체결)."""
    c = ind["close"].values
    sma5 = ind["sma5"].values
    sma150 = ind["sma150"].values
    sma200 = ind["sma200"].values
    z20 = ind["z20"].values
    rsi2 = ind["rsi2"].values
    rsi3 = ind["rsi3"].values
    ibs = ind["ibs"].values
    ret3 = ind["ret3"].values
    prev_high = ind["prev_high"].values
    vix_arr = vix_ratio.values if (vix_ratio is not None and vix_cap is not None) else None

    n, m = c.shape
    held: dict[int, int] = {}  # asset_idx -> held_days
    out_weights: list[dict[str, float]] = []

    for t in range(n):
        if t < WARMUP_DAYS:
            out_weights.append({sym: (1.0 if sym == SAFE_ASSET else 0.0) for sym in ALL_MR_ASSETS})
            continue

        # 1) 보유 종목 청산 점검 (평균회귀 도달 또는 최대 보유일 만료, 손절 없음)
        to_remove = []
        for j in list(held.keys()):
            held[j] += 1
            exit_now = False
            if model_name == "MR_RSI2":
                exit_now = (c[t, j] > sma5[t, j]) or (held[j] >= 7)
            elif model_name == "MR_RSI3":
                exit_now = (c[t, j] > sma5[t, j]) or (held[j] >= 7)
            elif model_name == "MR_Z20":
                exit_now = (z20[t, j] > 0.0) or (held[j] >= 10)
            elif model_name == "MR_IBS":
                exit_now = (c[t, j] > prev_high[t, j]) or (held[j] >= 5)
            if exit_now:
                to_remove.append(j)
        for j in to_remove:
            del held[j]

        # 2) 신규 진입 점검 (여유 슬롯 + 매크로 필터 + 장기 추세 필터 + 과매도 조건)
        regime_ok = True
        if vix_arr is not None and np.isfinite(vix_arr[t]):
            regime_ok = bool(vix_arr[t] < vix_cap)

        open_slots = MAX_SLOTS - len(held)
        if open_slots > 0 and regime_ok:
            cands = []
            for j in range(m):
                if j in held:
                    continue
                if model_name == "MR_RSI2":
                    trend_ok = (not use_trend_filter) or (c[t, j] > sma200[t, j])
                    if trend_ok and np.isfinite(rsi2[t, j]) and rsi2[t, j] < 15.0:
                        cands.append((rsi2[t, j], j))
                elif model_name == "MR_RSI3":
                    trend_ok = (not use_trend_filter) or (c[t, j] > sma200[t, j])
                    if trend_ok and np.isfinite(rsi3[t, j]) and rsi3[t, j] < 20.0:
                        cands.append((rsi3[t, j], j))
                elif model_name == "MR_Z20":
                    trend_ok = (not use_trend_filter) or (c[t, j] > sma200[t, j])
                    if trend_ok and np.isfinite(z20[t, j]) and z20[t, j] < -1.75:
                        cands.append((z20[t, j], j))
                elif model_name == "MR_IBS":
                    trend_ok = (not use_trend_filter) or (c[t, j] > sma150[t, j])
                    if trend_ok and np.isfinite(ibs[t, j]) and ibs[t, j] < 0.20 and ret3[t, j] < -0.02:
                        cands.append((ibs[t, j], j))

            cands.sort(key=lambda x: x[0])  # 가장 과매도인 종목 우선
            for _, j in cands[:open_slots]:
                held[j] = 0

        # 3) 목표 비중 구성 (미사용 슬롯은 안전자산 SHY 자동 배분)
        w = {sym: 0.0 for sym in ALL_MR_ASSETS}
        for j in held:
            w[MR_ASSETS[j]] = 1.0 / MAX_SLOTS
        w[SAFE_ASSET] = (MAX_SLOTS - len(held)) / MAX_SLOTS
        out_weights.append(w)

    return out_weights


def average_weights(weight_list: list[dict[str, float]], cols: list[str]) -> dict[str, float]:
    out = {sym: float(np.mean([w.get(sym, 0.0) for w in weight_list])) for sym in cols}
    tot = sum(out.values())
    if tot > 0:
        out = {k: v / tot for k, v in out.items()}
    return out


def simulate_mr_portfolio(
    ohlc: dict[str, pd.DataFrame],
    sig_weights: list[dict[str, float]],
    cost_bps: float = COST_BPS,
    exec_mode: str = "open",
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    t-1 종가 시그널을 t일 개장가(exec_mode='open') 또는 t일 종가(exec_mode='close')에 체결.
    반환: (일간 순수익률, 편도 회전율, 위험자산 노출비중)
    """
    cols = ALL_MR_ASSETS
    o_mat = ohlc["Open"][cols].values
    c_mat = ohlc["Close"][cols].values
    idx = ohlc["Close"].index
    n = len(idx)

    net_rets = np.zeros(n, dtype=float)
    one_way_to = np.zeros(n, dtype=float)
    risk_exp = np.zeros(n, dtype=float)

    w = np.zeros(len(cols), dtype=float)
    safe_i = cols.index(SAFE_ASSET)
    w[safe_i] = 1.0

    for t in range(1, n):
        target = np.array([sig_weights[t - 1][c] for c in cols], dtype=float)

        if exec_mode == "open":
            r_on = o_mat[t] / c_mat[t - 1] - 1.0
            on_port = float(np.dot(w, r_on))
            w_open = w * (1.0 + r_on)
            denom_o = w_open.sum()
            if denom_o > 0:
                w_open = w_open / denom_o

            traded_two_way = float(np.abs(target - w_open).sum())
            cost = traded_two_way * (cost_bps / 10000.0)
            one_way_to[t] = traded_two_way / 2.0

            r_intra = c_mat[t] / o_mat[t] - 1.0
            intra_port = float(np.dot(target, r_intra))
            net_rets[t] = (1.0 + on_port) * (1.0 - cost) * (1.0 + intra_port) - 1.0

            w_close = target * (1.0 + r_intra)
            denom_c = w_close.sum()
            w = (w_close / denom_c) if denom_c > 0 else target.copy()
            risk_exp[t] = 1.0 - float(target[safe_i])
        else:
            r_cc = c_mat[t] / c_mat[t - 1] - 1.0
            gross_r = float(np.dot(w, r_cc))
            risk_exp[t] = 1.0 - float(w[safe_i])

            w_after = w * (1.0 + r_cc)
            denom = w_after.sum()
            if denom > 0:
                w = w_after / denom

            traded_two_way = float(np.abs(target - w).sum())
            cost = traded_two_way * (cost_bps / 10000.0)
            one_way_to[t] = traded_two_way / 2.0
            w = target.copy()
            net_rets[t] = gross_r - cost

    return (
        pd.Series(net_rets, index=idx),
        pd.Series(one_way_to, index=idx),
        pd.Series(risk_exp, index=idx),
    )


def run_mr_engine(
    ohlc: dict[str, pd.DataFrame],
    use_trend_filter: bool = True,
    cost_bps: float = COST_BPS,
    exec_mode: str = "open",
    vix_ratio: pd.Series | None = None,
    vix_cap: float | None = None,
) -> dict:
    ind = build_mr_indicators(ohlc)
    sub_names = ["MR_RSI2", "MR_RSI3", "MR_Z20", "MR_IBS"]
    sub_weights = {}
    sub_rets = {}
    sub_to = {}

    for name in sub_names:
        w_seq = run_mr_submodel(
            ind, name,
            use_trend_filter=use_trend_filter,
            vix_ratio=vix_ratio,
            vix_cap=vix_cap,
        )
        r_s, to_s, _ = simulate_mr_portfolio(ohlc, w_seq, cost_bps=cost_bps, exec_mode=exec_mode)
        sub_weights[name] = w_seq
        sub_rets[name] = r_s
        sub_to[name] = to_s

    n = len(ohlc["Close"])
    ens_weights = [
        average_weights([sub_weights[name][t] for name in sub_names], ALL_MR_ASSETS)
        for t in range(n)
    ]
    ens_r, ens_to, ens_exp = simulate_mr_portfolio(
        ohlc, ens_weights, cost_bps=cost_bps, exec_mode=exec_mode
    )

    return {
        "ind": ind,
        "sub_names": sub_names,
        "sub_weights": sub_weights,
        "sub_rets": sub_rets,
        "sub_to": sub_to,
        "ens_weights": ens_weights,
        "ens_r": ens_r,
        "ens_to": ens_to,
        "ens_exp": ens_exp,
        "oos_start": WARMUP_DAYS + 2,
    }


def compute_taa_v22_reference(close_df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """1호 전략(Quant TAA v2.2: Ensemble_All6 + 5%p 밴드) 동일 기간 수익률 재현."""
    cols = TAA_RISK_ASSETS + [SAFE_ASSET]
    px = close_df[cols]
    daily_ret = px.pct_change().fillna(0.0)
    rebal_indices = [
        i for i in range(WARMUP_DAYS, len(px) - 2)
        if px.index[i].month != px.index[i + 1].month
    ]

    exec_map = {}
    for i in rebal_indices:
        px_h = px.iloc[: i + 1]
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
        if w_after.sum() > 0:
            w = w_after / w_after.sum()
        cost = 0.0
        if t in exec_map:
            target = np.array([exec_map[t][c] for c in cols], dtype=float)
            diff = np.abs(target - w)
            if np.all(diff < 0.05):
                eff_target = w.copy()
            else:
                moved = diff >= 0.05
                eff_target = w.copy()
                avail = 1.0 - float(w[~moved].sum())
                m_sum = float(target[moved].sum())
                if m_sum > 0.0 and avail >= 0.0:
                    eff_target[moved] = target[moved] * (avail / m_sum)
                else:
                    eff_target = target.copy()
            traded = float(np.abs(eff_target - w).sum())
            cost = traded * (COST_BPS / 10000.0)
            one_way_to[t] = traded / 2.0
            w = eff_target
        net_rets[t] = gross_r - cost

    return pd.Series(net_rets, index=px.index), pd.Series(one_way_to, index=px.index)


def combine_strategies(r_taa: pd.Series, r_mr: pd.Series, w_taa: float, w_mr: float) -> pd.Series:
    """월말 리밸런싱 기준 1호(TAA) + 2호(MR) 합산 포트폴리오 수익률 (추가 거래비용 미미)."""
    idx = r_taa.index
    n = len(idx)
    out = np.zeros(n, dtype=float)
    wt, wm = w_taa, w_mr
    for t in range(n):
        rt, rm = float(r_taa.iloc[t]), float(r_mr.iloc[t])
        pr = wt * rt + wm * rm
        out[t] = pr
        nt, nm = wt * (1.0 + rt), wm * (1.0 + rm)
        tot = nt + nm
        if tot > 0:
            wt, wm = nt / tot, nm / tot
        if t + 1 < n and idx[t].month != idx[t + 1].month:
            wt, wm = w_taa, w_mr
    return pd.Series(out, index=idx)


def verify_no_lookahead_mr(ohlc: dict[str, pd.DataFrame], full_res: dict, cutoff: int = LOOKAHEAD_CUTOFF) -> dict:
    """Truncated Data Test: 최근 60거래일 절단 후 비중·수익률 100% 일치 검증."""
    n = len(ohlc["Close"])
    if n <= WARMUP_DAYS + cutoff + 30:
        return {"passed": False, "detail": "데이터 부족으로 미실행"}

    ohlc_trunc = {k: v.iloc[:-cutoff].copy() for k, v in ohlc.items()}
    trunc_res = run_mr_engine(ohlc_trunc)

    check_end = len(ohlc_trunc["Close"]) - 2
    oos_s = full_res["oos_start"]
    max_w_diff = 0.0
    for t in range(WARMUP_DAYS, check_end):
        wf = full_res["ens_weights"][t]
        wt = trunc_res["ens_weights"][t]
        for sym in ALL_MR_ASSETS:
            max_w_diff = max(max_w_diff, abs(wf.get(sym, 0.0) - wt.get(sym, 0.0)))

    s_full = full_res["ens_r"].iloc[oos_s:check_end]
    s_trunc = trunc_res["ens_r"].iloc[oos_s:check_end]
    max_r_diff = float(np.max(np.abs(s_full.values - s_trunc.values)))

    passed = (max_w_diff < 1e-12) and (max_r_diff < 1e-12)
    checked_days = check_end - WARMUP_DAYS
    detail = (
        f"PASS ({cutoff}d 절단 · {checked_days}거래일 100% 일치)"
        if passed
        else f"FAIL (비중차 {max_w_diff:.2e} · 수익차 {max_r_diff:.2e})"
    )
    return {"passed": passed, "detail": detail}


def check_data_outliers(close_df: pd.DataFrame, z_thresh: float = 4.0, recent_days: int = 60) -> dict:
    rets = close_df[ALL_MR_ASSETS].pct_change().dropna()
    z = (rets - rets.mean()) / rets.std().replace(0, np.nan)
    recent_z = z.iloc[-recent_days:]
    hits = []
    for sym in ALL_MR_ASSETS:
        s = recent_z[sym].dropna()
        for dt, val in s[s.abs() > z_thresh].items():
            hits.append(f"{sym}({dt.strftime('%m-%d')}:{val:+.1f}σ)")
    return {"clean": len(hits) == 0, "count": len(hits), "hits": hits[:4]}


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


def calc_metrics(r: pd.Series, to: pd.Series | None = None, exp: pd.Series | None = None) -> dict:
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
    avg_exp = float(exp.mean() * 100.0) if (exp is not None and len(exp) > 0) else 100.0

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
        "avg_exp": avg_exp,
        "equity": eq,
    }


def calc_kelly_split(r_taa: pd.Series, r_mr: pd.Series, r_safe: pd.Series) -> tuple[float, float]:
    """Ernest Chan Ch.6 공분산 켈리 비중 (F* = C^-1 M, 정규화 상대 비율)."""
    ex = pd.DataFrame({"taa": r_taa - r_safe, "mr": r_mr - r_safe}).dropna()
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


def update_mr_signal_log(
    log_path: Path,
    ohlc: dict[str, pd.DataFrame],
    live_date: str,
    live_weights: dict[str, float],
    now_str: str,
) -> pd.DataFrame:
    """비중 변동 시그널 발생 시 자동 봉인 + 익일 개장가(Open) 기준 수익률 사후 검증."""
    cols = [
        "signal_date", "model", "target_weights", "entry_date", "eval_date",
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

    live_w_str = weights_to_str(live_weights)
    if df.empty:
        df = pd.concat([df, pd.DataFrame([{
            "signal_date": live_date,
            "model": PRIMARY_MODEL_NAME,
            "target_weights": live_w_str,
            "entry_date": "",
            "eval_date": "",
            "port_ret_pct": "",
            "spy_ret_pct": "",
            "excess_ret_pct": "",
            "status": "대기",
            "logged_at_kst": now_str,
        }])], ignore_index=True)
    else:
        df = df.sort_values("signal_date", ascending=True).reset_index(drop=True)
        last_date = df.iloc[-1]["signal_date"]
        last_w = df.iloc[-1]["target_weights"]
        if live_date > last_date and live_w_str != last_w:
            df = pd.concat([df, pd.DataFrame([{
                "signal_date": live_date,
                "model": PRIMARY_MODEL_NAME,
                "target_weights": live_w_str,
                "entry_date": "",
                "eval_date": "",
                "port_ret_pct": "",
                "spy_ret_pct": "",
                "excess_ret_pct": "",
                "status": "대기",
                "logged_at_kst": now_str,
            }])], ignore_index=True)

    df = df.sort_values("signal_date", ascending=True).reset_index(drop=True)
    open_df = ohlc["Open"]
    close_df = ohlc["Close"]

    for i in range(len(df)):
        if df.at[i, "status"] == "확정":
            continue
        sig_ts = pd.Timestamp(df.at[i, "signal_date"])
        future_idx = open_df.index[open_df.index > sig_ts]
        if len(future_idx) == 0:
            continue

        entry_ts = future_idx[0]
        entry_px = open_df.loc[entry_ts]
        w_map = parse_weights_str(df.at[i, "target_weights"])

        is_closed = False
        if i + 1 < len(df):
            next_sig_ts = pd.Timestamp(df.at[i + 1, "signal_date"])
            exit_cands = open_df.index[open_df.index > next_sig_ts]
            if len(exit_cands) > 0:
                exit_ts = exit_cands[0]
                exit_px = open_df.loc[exit_ts]
                is_closed = True
            else:
                exit_ts = close_df.index[-1]
                exit_px = close_df.loc[exit_ts]
        else:
            exit_ts = close_df.index[-1]
            exit_px = close_df.loc[exit_ts]

        port_ret = sum(w * (float(exit_px[a]) / float(entry_px[a]) - 1.0) for a, w in w_map.items() if a in close_df.columns)
        spy_ret = float(exit_px["SPY"]) / float(entry_px["SPY"]) - 1.0
        excess = port_ret - spy_ret
        held_d = int((close_df.index >= entry_ts).sum() - (close_df.index > exit_ts).sum())

        df.at[i, "entry_date"] = entry_ts.strftime("%Y-%m-%d")
        df.at[i, "eval_date"] = exit_ts.strftime("%Y-%m-%d")
        df.at[i, "port_ret_pct"] = f"{port_ret * 100.0:+.2f}%"
        df.at[i, "spy_ret_pct"] = f"{spy_ret * 100.0:+.2f}%"
        df.at[i, "excess_ret_pct"] = f"{excess * 100.0:+.2f}%"
        df.at[i, "status"] = "확정" if is_closed else f"보유중({max(1, held_d)}d)"

    df = df[cols].sort_values("signal_date", ascending=False)
    df.to_csv(log_path, index=False, encoding="utf-8-sig")
    return df


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Quant MR v1.0 — 단기 ETF 평균회귀 (2호 비상관 전략)</title>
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
  .pill.warn { border-color: #4c3f1d; background: #262115; color: #e3b341; font-weight: 600; }
  .pill.danger { border-color: #5a2626; background: #2b1818; color: #ff7b72; font-weight: 600; }
  .pill.purple { border-color: #432c61; background: #221933; color: #bc8cff; font-weight: 600; }
  .tabs { display: inline-flex; gap: 4px; background: #161616; padding: 2px; border-radius: 6px; border: 1px solid #2e2e2e; }
  .tab-btn {
    border: none; background: transparent; color: #8b949e; font-size: 10px; font-weight: 700;
    padding: 3px 9px; border-radius: 4px; cursor: pointer; transition: 0.15s;
  }
  .tab-btn.active { background: #221933; color: #bc8cff; }
  .tab-btn:hover:not(.active) { color: #e6e6e6; }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }
  .section-title { font-size: 11px; font-weight: 700; color: #c9d1d9; margin: 6px 0 3px; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
  .panel { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 6px 8px; }
  .badge { display: inline-block; padding: 1.5px 7px; border-radius: 999px; font-size: 9.5px; font-weight: 700; background: #221933; color: #bc8cff; border: 1px solid #432c61; }
  .w-row { display: flex; align-items: center; gap: 6px; margin: 3.5px 0; font-size: 10.5px; }
  .w-name { width: 150px; color: #c9d1d9; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .w-bar-bg { flex: 1; height: 6px; background: #262626; border-radius: 4px; overflow: hidden; }
  .w-bar { height: 100%; background: #bc8cff; border-radius: 4px; }
  .w-bar.safe { background: #e3b341; }
  .w-val { width: 42px; text-align: right; font-family: ui-monospace, Menlo, monospace; font-weight: 700; }
  table { width: 100%; border-collapse: collapse; font-size: 10px; }
  th, td { padding: 2px 5px; border-bottom: 1px solid #2a2a2a; text-align: left; font-variant-numeric: tabular-nums; line-height: 1.3; }
  th { color: #8b949e; font-weight: 600; }
  tr.hl { background: #211a2e; }
  tr.hl2 { background: #192620; }
  .ok { color: #58a6ff; font-weight: 700; }
  .pos { color: #3fb950; font-weight: 700; }
  .purp { color: #bc8cff; font-weight: 700; }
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
    <h2>Quant MR v1.0 — 단기 ETF 평균회귀 2호 전략 (MR_Ensemble4 · 롱온리 · 익일 개장가 체결 · 편도 10bps)</h2>
    <div class="meta">OOS 검증: __OOS_PERIOD__ | 기준 종가일: __LIVE_DATE__ | Updated: __NOW_STR__</div>
  </div>

  <div class="top-bar">
    <div class="diag-bar">__DIAG_BADGES__</div>
    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab('tab-live', this)">실전 운용 (시그널·스캐너·로그)</button>
      <button class="tab-btn" onclick="switchTab('tab-val', this)">합산 시너지 · Ablation · 연도별</button>
    </div>
  </div>

  <div id="tab-live" class="tab-pane active">
    <div class="section-title" style="margin-top:2px;">1. 외표본(OOS) 성과 비교 — 2호(MR v1.0) 단독 vs 1호(TAA v2.2) vs 1+2호 합산 포트폴리오</div>
    <table>
      <thead>
        <tr>
          <th>전략 구분</th><th>연복리(CAGR)</th><th>순샤프</th><th>최대낙폭(MDD)</th>
          <th>MDD 최대기간</th><th>칼마</th><th>월간 승률</th><th>평균 주식노출</th><th>연 회전율</th>
        </tr>
      </thead>
      <tbody>__PERF_ROWS__</tbody>
    </table>

    <div class="chart-box"><canvas id="eqChart"></canvas></div>

    <div class="grid-2" style="margin-top: 6px;">
      <div class="panel">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
          <span style="font-size:11px; font-weight:700;">2. 익일 개장 목표 비중 (MR_Ensemble4)</span>
          <span class="badge">__SIGNAL_STATE__</span>
        </div>
        __WEIGHT_BARS__
        <div class="sub-note">* 단기 과매도 발생 시에만 진입(최대 3슬롯)하고, 평소에는 <b>SHY(단기채)</b>로 자동 대기합니다.</div>
      </div>

      <div class="panel">
        <div style="font-size:11px; font-weight:700; margin-bottom:4px;">3. 4개 평균회귀 하위 모델 시그널 (동일 가중 1/4 합산)</div>
        <table>
          <thead><tr><th>하위 모델</th><th>진입·청산 규칙</th><th>OOS 샤프</th><th>현재 제시 비중</th></tr></thead>
          <tbody>__SUB_ROWS__</tbody>
        </table>
      </div>
    </div>

    <div class="section-title">4. 유니버스 8종 단기 과매도 스캐너 (기준일: __LIVE_DATE__)</div>
    <table>
      <thead>
        <tr><th>티커</th><th>자산군</th><th>종가($)</th><th>RSI(2)</th><th>RSI(3)</th><th>Z-score(20)</th><th>IBS</th><th>3일 수익률</th><th>200일 추세</th><th>MR 목표비중</th></tr>
      </thead>
      <tbody>__SCAN_ROWS__</tbody>
    </table>

    <div class="section-title">5. 실전 봉인 로그 및 사후 자동 검증 (최근 4건 · quant_mr_signals_log.csv)</div>
    <table>
      <thead>
        <tr><th>시그널일</th><th>모델</th><th>봉인 비중</th><th>진입일(Open)</th><th>평가일</th><th>모델 수익률</th><th>SPY 수익률</th><th>초과수익</th><th>상태</th></tr>
      </thead>
      <tbody>__LOG_ROWS__</tbody>
    </table>
  </div>

  <div id="tab-val" class="tab-pane">
    <div class="grid-2" style="margin-top: 2px;">
      <div class="panel">
        <div style="font-size:11.5px; font-weight:700; margin-bottom:5px;">A. 1호(TAA v2.2) + 2호(MR v1.0) 비상관·합산 시너지 진단</div>
        <table>
          <thead><tr><th>진단 항목</th><th>측정 수치</th><th>해석</th></tr></thead>
          <tbody>__SYNERGY_ROWS__</tbody>
        </table>
      </div>

      <div class="panel">
        <div style="font-size:11.5px; font-weight:700; margin-bottom:5px;">B. 레이어 제거(Ablation) 및 체결·비용 스트레스 (MR v1.0)</div>
        <table>
          <thead><tr><th>변형 조건</th><th>CAGR</th><th>순샤프</th><th>MDD</th><th>MDD 기간</th><th>연 회전율</th></tr></thead>
          <tbody>__ABLATION_ROWS__</tbody>
        </table>
      </div>
    </div>

    <div class="panel" style="margin-top: 8px;">
      <div style="font-size:11.5px; font-weight:700; margin-bottom:5px;">C. 연도별 OOS 수익률 비교 (추세장 vs 횡보·급락장 보완 확인)</div>
      <table>
        <thead><tr><th>연도</th><th>MR v1.0 (2호)</th><th>TAA v2.2 (1호)</th><th>합산 (TAA 70 + MR 30)</th><th>합산 (TAA 50 + MR 50)</th><th>SPY 단순보유</th></tr></thead>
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
      { label: '합산 (TAA 70 + MR 30)', data: chartData.blend70, borderColor: '#3fb950', borderWidth: 2.3, pointRadius: 0 },
      { label: '합산 (TAA 50 + MR 50)', data: chartData.blend50, borderColor: '#58a6ff', borderWidth: 1.8, pointRadius: 0 },
      { label: 'MR v1.0 (2호 단독)', data: chartData.mr, borderColor: '#bc8cff', borderWidth: 2.0, pointRadius: 0 },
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
    ohlc, vix_ratio = fetch_ohlc_and_vix(period="12y")
    close_df = ohlc["Close"]
    daily_ret = close_df.pct_change().fillna(0.0)

    # 1) 2호(MR v1.0) 공식 엔진 및 1호(TAA v2.2) 동일 기간 재현
    mr_res = run_mr_engine(ohlc, use_trend_filter=True, cost_bps=COST_BPS, exec_mode="open")
    taa_r, taa_to = compute_taa_v22_reference(close_df)

    oos_start = mr_res["oos_start"]
    oos_slice = slice(oos_start, None)

    mr_r_oos = mr_res["ens_r"].iloc[oos_slice]
    mr_to_oos = mr_res["ens_to"].iloc[oos_slice]
    mr_exp_oos = mr_res["ens_exp"].iloc[oos_slice]
    taa_r_oos = taa_r.iloc[oos_slice]
    taa_to_oos = taa_to.iloc[oos_slice]
    spy_r_oos = daily_ret["SPY"].iloc[oos_slice]
    shy_r_oos = daily_ret[SAFE_ASSET].iloc[oos_slice]

    # 2) 1호 + 2호 합산 포트폴리오 시뮬레이션
    blend70_r = combine_strategies(taa_r_oos, mr_r_oos, 0.70, 0.30)
    blend50_r = combine_strategies(taa_r_oos, mr_r_oos, 0.50, 0.50)

    st_mr = calc_metrics(mr_r_oos, mr_to_oos, mr_exp_oos)
    st_taa = calc_metrics(taa_r_oos, taa_to_oos, None)
    st_b70 = calc_metrics(blend70_r, 0.70 * taa_to_oos + 0.30 * mr_to_oos, None)
    st_b50 = calc_metrics(blend50_r, 0.50 * taa_to_oos + 0.50 * mr_to_oos, None)
    st_spy = calc_metrics(spy_r_oos, None, None)

    stats_list = [
        ("MR v1.0 Core (2호 · 단기 평균회귀)", st_mr, "hl"),
        ("합산 A: TAA 70% + MR 30% (코어-위성)", st_b70, "hl2"),
        ("합산 B: TAA 50% + MR 50% (균등 분산)", st_b50, ""),
        ("TAA v2.2 Ref (1호 · 월간 모멘텀)", st_taa, ""),
        ("SPY 단순보유 (벤치마크)", st_spy, ""),
    ]

    # 3) 무결성 검증 & 매크로 VIX 레짐 배지
    la_check = verify_no_lookahead_mr(ohlc, mr_res, cutoff=LOOKAHEAD_CUTOFF)
    outlier_check = check_data_outliers(close_df, z_thresh=4.0, recent_days=60)
    corr_all = float(mr_r_oos.corr(taa_r_oos))
    down_mask = taa_r_oos < 0
    corr_down = float(mr_r_oos[down_mask].corr(taa_r_oos[down_mask])) if down_mask.sum() > 20 else 0.0
    corr_spy = float(mr_r_oos.corr(spy_r_oos))
    k_taa, k_mr = calc_kelly_split(taa_r_oos, mr_r_oos, shy_r_oos)

    if vix_ratio is not None and np.isfinite(vix_ratio.iloc[-1]):
        vr_val = float(vix_ratio.iloc[-1])
        vr_cls = "ok" if vr_val < 0.95 else ("warn" if vr_val < 1.05 else "danger")
        vr_state = "콘탱고(평온)" if vr_val < 0.95 else ("경계" if vr_val < 1.05 else "백워데이션(공포)")
        vix_pill = f"<span class='pill {vr_cls}'>VIX/VIX3M: {vr_val:.3f} ({vr_state})</span>"
    else:
        vix_pill = "<span class='pill'>VIX/VIX3M: 조회 생략</span>"

    la_cls = "ok" if la_check["passed"] else "danger"
    out_cls = "ok" if outlier_check["clean"] else "warn"
    out_txt = (
        "데이터 이상치(4σ): 없음"
        if outlier_check["clean"]
        else f"데이터 이상치(4σ) {outlier_check['count']}건: {', '.join(outlier_check['hits'][:2])}"
    )
    corr_cls = "purple" if corr_all < 0.35 else "warn"
    diag_badges = "".join([
        f"<span class='pill {la_cls}'>선행편향 검증: {la_check['detail']}</span>",
        f"<span class='pill {corr_cls}'>1·2호 상관계수: {corr_all:+.2f}</span>",
        vix_pill,
        f"<span class='pill {out_cls}'>{out_txt}</span>",
    ])

    # 4) Ablation 및 스트레스 테스트
    mr_cost20 = run_mr_engine(ohlc, use_trend_filter=True, cost_bps=20.0, exec_mode="open")
    mr_notrend = run_mr_engine(ohlc, use_trend_filter=False, cost_bps=COST_BPS, exec_mode="open")
    mr_close_exec = run_mr_engine(ohlc, use_trend_filter=True, cost_bps=COST_BPS, exec_mode="close")

    ablation_list = [
        ("기준: MR v1.0 (t+1 Open · 10bps)", st_mr, True),
        ("비용 2배 스트레스 (편도 20bps)", calc_metrics(mr_cost20["ens_r"].iloc[oos_slice], mr_cost20["ens_to"].iloc[oos_slice]), False),
        ("- 200일 추세필터 제거 (하락장 진입 허용)", calc_metrics(mr_notrend["ens_r"].iloc[oos_slice], mr_notrend["ens_to"].iloc[oos_slice]), False),
        ("체결 지연 스트레스 (t+1 종가 체결)", calc_metrics(mr_close_exec["ens_r"].iloc[oos_slice], mr_close_exec["ens_to"].iloc[oos_slice]), False),
    ]
    if vix_ratio is not None:
        mr_vix = run_mr_engine(ohlc, use_trend_filter=True, cost_bps=COST_BPS, exec_mode="open", vix_ratio=vix_ratio, vix_cap=1.05)
        ablation_list.insert(
            3,
            ("+ VIX/VIX3M < 1.05 매크로 필터", calc_metrics(mr_vix["ens_r"].iloc[oos_slice], mr_vix["ens_to"].iloc[oos_slice]), False),
        )

    # 5) 라이브 시그널 및 봉인 로그 업데이트
    live_weights = mr_res["ens_weights"][-1]
    live_date = close_df.index[-1].strftime("%Y-%m-%d")
    now_str = datetime.now(TZ_KR).strftime("%Y-%m-%d %H:%M KST")
    risk_alloc_pct = (1.0 - live_weights.get(SAFE_ASSET, 1.0)) * 100.0
    signal_state = f"매수 활성 (위험자산 {risk_alloc_pct:.1f}%)" if risk_alloc_pct >= 1.0 else "전액 대기 (SHY 100%)"

    log_df = update_mr_signal_log(
        log_path=Path("quant_mr_signals_log.csv"),
        ohlc=ohlc,
        live_date=live_date,
        live_weights=live_weights,
        now_str=now_str,
    )

    # 6) OOS 성과표 HTML
    perf_rows = []
    for label, st, row_cls in stats_list:
        cls_attr = f" class='{row_cls}'" if row_cls else ""
        sh_cls = "pos" if st["sharpe"] >= 1.1 else ("ok" if st["sharpe"] >= 0.8 else ("warn" if st["sharpe"] >= 0.5 else "danger"))
        dur_str = f"{st['mdd_dur_days']}일 ({st['mdd_dur_mo']:.1f}m)"
        exp_str = f"{st['avg_exp']:.1f}%" if "MR v1.0" in label else "-"
        perf_rows.append(
            f"<tr{cls_attr}><td><b>{label}</b></td><td>{st['cagr']:+.2f}%</td>"
            f"<td class='{sh_cls}'>{st['sharpe']:.2f}</td><td>{st['mdd']:.1f}%</td>"
            f"<td>{dur_str}</td><td>{st['calmar']:.2f}</td><td>{st['win_rate']:.1f}%</td>"
            f"<td>{exp_str}</td><td>{st['ann_to']:.0f}%</td></tr>"
        )

    # 7) 목표 비중 바
    weight_bars = []
    for sym, w_val in sorted(live_weights.items(), key=lambda x: -x[1]):
        if w_val < 0.001:
            continue
        pct = w_val * 100.0
        bar_cls = "w-bar safe" if sym == SAFE_ASSET else "w-bar"
        weight_bars.append(
            f"<div class='w-row'><span class='w-name'>{sym} · {ASSET_LABELS[sym]}</span>"
            f"<div class='w-bar-bg'><div class='{bar_cls}' style='width:{min(100.0, pct):.1f}%'></div></div>"
            f"<span class='w-val'>{pct:.1f}%</span></div>"
        )

    # 8) 4개 하위 모델 표
    sub_desc = {
        "MR_RSI2": "RSI(2)<15 & SMA200↑ → SMA5↑/7d",
        "MR_RSI3": "RSI(3)<20 & SMA200↑ → SMA5↑/7d",
        "MR_Z20": "Z20<-1.75 & SMA200↑ → Z20>0/10d",
        "MR_IBS": "IBS<0.2 & 3d<-2% & SMA150↑ → 전고/5d",
    }
    sub_rows = []
    for name in mr_res["sub_names"]:
        st_s = calc_metrics(mr_res["sub_rets"][name].iloc[oos_slice], mr_res["sub_to"][name].iloc[oos_slice])
        w_str = weights_to_str(mr_res["sub_weights"][name][-1])
        sh_cls = "pos" if st_s["sharpe"] >= 1.0 else ("ok" if st_s["sharpe"] >= 0.7 else "warn")
        sub_rows.append(
            f"<tr><td><b>{name}</b></td><td>{sub_desc[name]}</td>"
            f"<td class='{sh_cls}'>{st_s['sharpe']:.2f}</td><td class='clip' title='{w_str}'>{w_str}</td></tr>"
        )

    # 9) 유니버스 8종 단기 과매도 스캐너
    ind = mr_res["ind"]
    scan_rows = []
    for sym in MR_ASSETS:
        px_v = float(ind["close"][sym].iloc[-1])
        r2 = float(ind["rsi2"][sym].iloc[-1])
        r3 = float(ind["rsi3"][sym].iloc[-1])
        z20_v = float(ind["z20"][sym].iloc[-1])
        ibs_v = float(ind["ibs"][sym].iloc[-1])
        ret3_v = float(ind["ret3"][sym].iloc[-1] * 100.0)
        sma200_v = float(ind["sma200"][sym].iloc[-1])
        up_trend = px_v > sma200_v
        tr_html = "<span class='pos'>상승(200↑)</span>" if up_trend else "<span class='danger'>하락(200↓)</span>"
        wt = live_weights.get(sym, 0.0) * 100.0
        r2_cls = "purp" if r2 < 15.0 else ""
        r3_cls = "purp" if r3 < 20.0 else ""
        z_cls = "purp" if z20_v < -1.75 else ""
        ibs_cls = "purp" if (ibs_v < 0.20 and ret3_v < -2.0) else ""
        scan_rows.append(
            f"<tr><td><b>{sym}</b></td><td>{ASSET_LABELS[sym]}</td><td>{px_v:.2f}</td>"
            f"<td class='{r2_cls}'>{r2:.1f}</td><td class='{r3_cls}'>{r3:.1f}</td>"
            f"<td class='{z_cls}'>{z20_v:+.2f}</td><td class='{ibs_cls}'>{ibs_v:.2f}</td>"
            f"<td>{ret3_v:+.1f}%</td><td>{tr_html}</td>"
            f"<td class='{'purp' if wt > 0 else ''}'>{wt:.1f}%</td></tr>"
        )

    # 10) 실전 봉인 로그 표
    log_rows = []
    for _, r in log_df.head(4).iterrows():
        ex = r["excess_ret_pct"]
        ex_cls = "pos" if str(ex).startswith("+") else ("danger" if str(ex).startswith("-") else "")
        log_rows.append(
            f"<tr><td>{r['signal_date']}</td><td>{r['model']}</td>"
            f"<td class='clip' title='{r['target_weights']}'>{r['target_weights']}</td>"
            f"<td>{r['entry_date'] or '대기'}</td><td>{r['eval_date'] or '대기'}</td>"
            f"<td>{r['port_ret_pct'] or '대기'}</td><td>{r['spy_ret_pct'] or '-'}</td>"
            f"<td class='{ex_cls}'>{ex or '-'}</td><td>{r['status']}</td></tr>"
        )

    # 11) 시너지 진단 표 (Tab 2 - A)
    sh_gain = st_b70["sharpe"] - st_taa["sharpe"]
    mdd_gain = st_b70["mdd"] - st_taa["mdd"]
    dur_gain = st_taa["mdd_dur_days"] - st_b70["mdd_dur_days"]
    synergy_rows = "".join([
        f"<tr><td><b>1호(TAA) vs 2호(MR) 일간 상관계수</b></td><td class='purp'>{corr_all:+.2f}</td><td>0.30 이하일수록 분산 시너지 우수</td></tr>",
        f"<tr><td>1호 손실일(TAA&lt;0) 조건부 상관계수</td><td class='ok'>{corr_down:+.2f}</td><td>하락장 동조화 여부 점검</td></tr>",
        f"<tr><td>2호(MR) vs SPY 상관계수 · 평균 노출</td><td>{corr_spy:+.2f} / {st_mr['avg_exp']:.1f}%</td><td>낮은 시장 베타 + 유휴자금 SHY 수취</td></tr>",
        f"<tr><td>합산(70:30) 샤프 · MDD 변화</td><td class='pos'>{sh_gain:+.2f} / {mdd_gain:+.1f}%p</td><td>TAA 단독 대비 위험조정 개선폭</td></tr>",
        f"<tr><td>합산(70:30) MDD 회복기간 단축</td><td class='pos'>{dur_gain:+d}거래일</td><td>TAA {st_taa['mdd_dur_days']}일 → 합산 {st_b70['mdd_dur_days']}일</td></tr>",
        f"<tr><td>이론 켈리 최적 상대 비중 (F*=C⁻¹M)</td><td class='ok'>TAA {k_taa:.0f}% : MR {k_mr:.0f}%</td><td>공분산 기반 이론 배분 참고치</td></tr>",
    ])

    # 12) Ablation 표 (Tab 2 - B)
    ablation_rows = []
    for label, st, is_base in ablation_list:
        cls = " class='hl'" if is_base else ""
        sh_cls = "pos" if st["sharpe"] >= 1.0 else ("ok" if st["sharpe"] >= 0.7 else "warn")
        ablation_rows.append(
            f"<tr{cls}><td>{label}</td><td>{st['cagr']:+.2f}%</td>"
            f"<td class='{sh_cls}'>{st['sharpe']:.2f}</td><td>{st['mdd']:.1f}%</td>"
            f"<td>{st['mdd_dur_days']}일</td><td>{st['ann_to']:.0f}%</td></tr>"
        )

    # 13) 연도별 수익률 표 (Tab 2 - C)
    yr_df = pd.DataFrame({
        "mr": mr_r_oos,
        "taa": taa_r_oos,
        "b70": blend70_r,
        "b50": blend50_r,
        "spy": spy_r_oos,
    })
    yr_rets = ((1.0 + yr_df).resample("YE").prod() - 1.0) * 100.0
    yearly_rows = []
    for dt_y, row_y in yr_rets.tail(8).iterrows():
        yr_label = str(dt_y.year) + (" (YTD)" if dt_y.year == close_df.index[-1].year else "")
        cells = []
        for col in ("mr", "taa", "b70", "b50", "spy"):
            val = float(row_y[col])
            c_cls = "pos" if val > 0 else ("danger" if val < 0 else "")
            cells.append(f"<td class='{c_cls}'>{val:+.1f}%</td>")
        yearly_rows.append(f"<tr><td><b>{yr_label}</b></td>{''.join(cells)}</tr>")

    if len(mr_r_oos) > 756 + 126:
        early_mr = mr_r_oos.iloc[:-756]
        recent_mr = mr_r_oos.iloc[-756:]
        sh_e = float((early_mr.mean() / early_mr.std()) * np.sqrt(252)) if early_mr.std() > 0 else 0.0
        sh_r = float((recent_mr.mean() / recent_mr.std()) * np.sqrt(252)) if recent_mr.std() > 0 else 0.0
        consistency_note = (
            f"* MR v1.0 기간 일관성: 이전 OOS 샤프 <b>{sh_e:.2f}</b> vs 최근 3년 샤프 <b>{sh_r:.2f}</b> "
            f"(현재 낙폭 지속: {st_mr['cur_dd_days']}거래일 | 합산 70:30 현재 낙폭 지속: {st_b70['cur_dd_days']}거래일)"
        )
    else:
        consistency_note = f"* MR v1.0 현재 낙폭 지속: {st_mr['cur_dd_days']}거래일"

    # 14) 차트 페이로드
    eq_df = pd.DataFrame({
        "blend70": st_b70["equity"] * 100.0,
        "blend50": st_b50["equity"] * 100.0,
        "mr": st_mr["equity"] * 100.0,
        "taa": st_taa["equity"] * 100.0,
        "spy": st_spy["equity"] * 100.0,
    }).resample("W-FRI").last().dropna()

    chart_payload = {
        "labels": [d.strftime("%Y-%m-%d") for d in eq_df.index],
        "blend70": [round(float(x), 2) for x in eq_df["blend70"]],
        "blend50": [round(float(x), 2) for x in eq_df["blend50"]],
        "mr": [round(float(x), 2) for x in eq_df["mr"]],
        "taa": [round(float(x), 2) for x in eq_df["taa"]],
        "spy": [round(float(x), 2) for x in eq_df["spy"]],
    }

    oos_period = f"{close_df.index[oos_start].strftime('%Y-%m-%d')} ~ {live_date}"
    html = (
        HTML_TEMPLATE
        .replace("__OOS_PERIOD__", oos_period)
        .replace("__LIVE_DATE__", live_date)
        .replace("__NOW_STR__", now_str)
        .replace("__DIAG_BADGES__", diag_badges)
        .replace("__PERF_ROWS__", "".join(perf_rows))
        .replace("__SIGNAL_STATE__", signal_state)
        .replace("__WEIGHT_BARS__", "".join(weight_bars))
        .replace("__SUB_ROWS__", "".join(sub_rows))
        .replace("__SCAN_ROWS__", "".join(scan_rows))
        .replace("__LOG_ROWS__", "".join(log_rows))
        .replace("__SYNERGY_ROWS__", synergy_rows)
        .replace("__ABLATION_ROWS__", "".join(ablation_rows))
        .replace("__YEARLY_ROWS__", "".join(yearly_rows))
        .replace("__CONSISTENCY_NOTE__", consistency_note)
        .replace("__CHART_JSON__", json.dumps(chart_payload))
    )

    out_path = Path("docs/quant_mr_report.html")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(
        f"Generated {out_path} ({MODEL_VERSION}) | LookAhead={la_check['passed']} | "
        f"MR Sharpe={st_mr['sharpe']:.2f} | Corr(TAA,MR)={corr_all:+.2f} | "
        f"Blend70/30 Sharpe={st_b70['sharpe']:.2f} | Live={weights_to_str(live_weights)}"
    )


if __name__ == "__main__":
    main()
