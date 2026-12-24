from __future__ import annotations

import html
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import yfinance as yf

# =============================================================================
# Kostolany Quant Portfolio Pipeline v1.0
# - Pure yfinance / pandas / numpy (GitHub Actions zero-cost standalone)
# - Causal timing: signal at day i close -> execute at i+1 close -> return from i+2
# - Outputs:
#     1) docs/quant_kostolany_report.html (2-tab Notion-ready dashboard)
#     2) quant_kostolany_signals_log.csv  (immutable sealed quarterly signal log)
# =============================================================================

REPORT_PATH = "docs/quant_kostolany_report.html"
SEALED_LOG_PATH = "quant_kostolany_signals_log.csv"
START_DATE = "2007-01-01"

EQUITY_TICKERS = ["SPY", "QQQ", "XLP", "EFA"]
BOND_TICKERS = ["TLT", "IEF"]
BUFFER_TICKERS = ["SHY", "GLD"]
PORTFOLIO_TICKERS = EQUITY_TICKERS + BOND_TICKERS + BUFFER_TICKERS
EXTRA_MACRO_TICKERS = ["HYG", "^TNX"]
ALL_DOWNLOAD_TICKERS = PORTFOLIO_TICKERS + EXTRA_MACRO_TICKERS

REBAL_MONTHS = (1, 4, 7, 10)  # 분기 초 첫 영업일 (인과성 100% 보장)
BAND_THRESHOLD = 0.05         # ±5%p 비중 밴드 필터
BASE_COST_BPS = 10.0          # 편도 10bps 거래비용

ASSET_META = {
    "SPY": ("미국 대형주 (S&P 500)", "주식·코어", "TIGER 미국S&P500 (360750) / VOO"),
    "QQQ": ("미국 혁신성장 (Nasdaq 100)", "주식·고공비행자", "TIGER 미국나스닥100 (133690)"),
    "XLP": ("미국 필수소비재 (경기방어)", "주식·수면제 우량주", "KODEX 미국S&P500필수소비재 (453630)"),
    "EFA": ("미국 제외 선진국", "주식·역발상 분산", "KODEX MSCI선진국 (251350) / EFA"),
    "TLT": ("미국 장기국채 (20Y+)", "채권·금리하락", "ACE 미국30년국채액티브 (476760)"),
    "IEF": ("미국 중기국채 (7-10Y)", "채권·중립", "ACE 미국10년국채액티브 (0085P0)"),
    "GLD": ("금 (실물·인플레 헤지)", "버퍼·실물", "SOL 국제금 (0066W0)"),
    "SHY": ("미국 단기국채 (현금 대피)", "버퍼·현금", "TIGER 미국초단기국채 (0046A0)"),
}

EGG_ALLOC = {
    "A1": {"label": "A1 상승 조정", "action": "적극 매수", "eq": 0.85, "bd": 0.10, "bf": 0.05, "desc": "거래량 위축·저점 반등·유동성 우호 (소신파 매집)"},
    "A2": {"label": "A2 상승 동행", "action": "보유(대기)", "eq": 0.75, "bd": 0.15, "bf": 0.10, "desc": "건전한 상승 추세·유동성 유지 (수면제 보유)"},
    "A3": {"label": "A3 상승 과장", "action": "단계적 매도", "eq": 0.45, "bd": 0.20, "bf": 0.35, "desc": "이격 과열·거래량 급증 또는 긴축 전환 (부화뇌동파 유입)"},
    "B1": {"label": "B1 하강 조정", "action": "현금·채권 방어", "eq": 0.30, "bd": 0.30, "bf": 0.40, "desc": "추세 이탈·거래량 감소·유동성 악화 (추가 하락 경계)"},
    "B2": {"label": "B2 하강 동행", "action": "관망(대기)", "eq": 0.40, "bd": 0.30, "bf": 0.30, "desc": "하락 추세 진행·변동성 확대 (4G 인내 구간)"},
    "B3": {"label": "B3 하강 과장", "action": "역발상 분할매수", "eq": 0.70, "bd": 0.20, "bf": 0.10, "desc": "급락 + 거래량 투매 폭증 (부화뇌동파 물량 소신파 이전)"},
}


def fetch_market_data(start_date: str = START_DATE) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    closes = {}
    spy_vol = None

    for tk in ALL_DOWNLOAD_TICKERS:
        auto_adj = False if tk == "^TNX" else True
        df = yf.download(tk, start=start_date, auto_adjust=auto_adj, progress=False)
        if df is None or df.empty:
            raise RuntimeError(f"Failed to download ticker: {tk}")

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        col_close = "Close" if "Close" in df.columns else df.columns[0]
        s_close = df[col_close]
        if isinstance(s_close, pd.DataFrame):
            s_close = s_close.iloc[:, 0]
        closes[tk] = s_close.astype(float)

        if tk == "SPY":
            s_vol = df["Volume"]
            if isinstance(s_vol, pd.DataFrame):
                s_vol = s_vol.iloc[:, 0]
            spy_vol = s_vol.astype(float)

    all_df = pd.DataFrame(closes).sort_index()
    all_df = all_df.ffill().dropna()

    prices = all_df[PORTFOLIO_TICKERS + ["HYG"]].copy()
    tnx = all_df["^TNX"].copy()
    spy_vol = spy_vol.reindex(prices.index).ffill().fillna(0.0)
    return prices, spy_vol, tnx


def classify_kostolany_state(
    idx: int,
    prices: pd.DataFrame,
    spy_vol: pd.Series,
    tnx: pd.Series,
    indicators: dict,
    use_macro: bool = True,
    use_egg: bool = True,
) -> dict:
    """Strictly causal state & target weights computed using data up to idx (inclusive)."""
    spy_now = float(prices["SPY"].iloc[idx])
    spy_sma200 = float(indicators["spy_sma200"].iloc[idx])
    spy_ret126 = float(indicators["spy_ret126"].iloc[idx])
    spy_dist = (spy_now / spy_sma200 - 1.0) if spy_sma200 > 0 else 0.0

    vol_z = float(indicators["vol_z"].iloc[idx])
    if np.isnan(vol_z):
        vol_z = 0.0

    tnx_now = float(tnx.iloc[idx])
    tnx_s126 = float(indicators["tnx_sma126"].iloc[idx])
    tnx_s252 = float(indicators["tnx_sma252"].iloc[idx])

    if tnx_now < tnx_s126 and tnx_now < tnx_s252:
        rate_score = 1.0
    elif tnx_now > tnx_s126 and tnx_now > tnx_s252:
        rate_score = -1.0
    else:
        rate_score = 0.0

    hyg_ief_now = float(indicators["hyg_ief"].iloc[idx])
    hyg_ief_s126 = float(indicators["hyg_ief_sma126"].iloc[idx])
    credit_score = 1.0 if hyg_ief_now >= hyg_ief_s126 else -1.0

    macro_score = 0.5 * rate_score + 0.5 * credit_score if use_macro else 0.0

    # Egg Regime Classification (A1~B3)
    if not use_egg:
        # Ablation: Egg disabled -> Macro-only 3-tier allocation
        if macro_score >= 0.5:
            regime = "A1"
        elif macro_score <= -0.5:
            regime = "B1"
        else:
            regime = "A2"
    else:
        if (spy_dist > 0.10 or spy_ret126 > 0.16) and (vol_z > 0.8 or macro_score < 0.0):
            regime = "A3"
        elif (spy_dist < -0.08 or spy_ret126 < -0.10) and (vol_z > 1.0):
            regime = "B3"
        elif spy_dist < 0.0 and vol_z <= 0.0 and macro_score <= 0.0:
            regime = "B1"
        elif spy_dist < 0.0:
            regime = "B2"
        elif (-0.03 <= spy_dist <= 0.08) and (vol_z <= 0.3) and (macro_score >= 0.0):
            regime = "A1"
        else:
            regime = "A2"

    alloc = EGG_ALLOC[regime]
    eq_budget = alloc["eq"]
    bd_budget = alloc["bd"]
    bf_budget = alloc["bf"]

    # Macro tilt when Egg is active (small +/-5%p confirmation nudge, bounded)
    if use_macro and use_egg:
        if macro_score >= 0.75 and regime in ("A2", "B2", "B3"):
            eq_budget = min(0.85, eq_budget + 0.05)
            bf_budget = max(0.05, bf_budget - 0.05)
        elif macro_score <= -0.75 and regime in ("A2", "A3"):
            eq_budget = max(0.30, eq_budget - 0.05)
            bf_budget = min(0.45, bf_budget + 0.05)

    # 3rd Layer: Equity Sleeve ("Owner & Dog" anti-overheat + inverse-volatility quality)
    eq_raw = {}
    for tk in EQUITY_TICKERS:
        vol60 = float(indicators["vol60"][tk].iloc[idx])
        if np.isnan(vol60) or vol60 <= 1e-6:
            vol60 = 0.015
        inv_v = 1.0 / vol60

        tk_dist = float(prices[tk].iloc[idx] / indicators["eq_sma200"][tk].iloc[idx] - 1.0)
        if np.isnan(tk_dist):
            tk_dist = 0.0

        # Penalize overheated "dog" running >15% ahead of 200d trend; reward calm/contrarian pullback
        if tk_dist > 0.15:
            dog_tilt = 0.70
        elif tk_dist < -0.05:
            dog_tilt = 1.15
        else:
            dog_tilt = 1.00

        eq_raw[tk] = inv_v * dog_tilt

    eq_sum = sum(eq_raw.values())
    weights = {tk: 0.0 for tk in PORTFOLIO_TICKERS}
    for tk in EQUITY_TICKERS:
        weights[tk] = eq_budget * (eq_raw[tk] / eq_sum)

    # Bond Sleeve: Duration adapts to rate cycle (avoid duration shock in rate-hike regimes)
    if rate_score >= 0.0:
        weights["TLT"] += bd_budget * 0.50
        weights["IEF"] += bd_budget * 0.50
    else:
        weights["IEF"] += bd_budget * 0.30
        weights["SHY"] += bd_budget * 0.70

    # Cash & Gold Buffer
    weights["SHY"] += bf_budget * 0.70
    weights["GLD"] += bf_budget * 0.30

    # Normalize to exact 1.0
    total_w = sum(weights.values())
    weights = {tk: weights[tk] / total_w for tk in PORTFOLIO_TICKERS}

    return {
        "date": prices.index[idx].strftime("%Y-%m-%d"),
        "regime": regime,
        "regime_label": alloc["label"],
        "action": alloc["action"],
        "desc": alloc["desc"],
        "macro_score": macro_score,
        "rate_score": rate_score,
        "credit_score": credit_score,
        "tnx_now": tnx_now,
        "tnx_s126": tnx_s126,
        "tnx_s252": tnx_s252,
        "spy_dist": spy_dist,
        "spy_ret126": spy_ret126,
        "vol_z": vol_z,
        "eq_budget": eq_budget,
        "bd_budget": bd_budget,
        "bf_budget": bf_budget,
        "weights": weights,
    }


def precompute_causal_indicators(prices: pd.DataFrame, spy_vol: pd.Series, tnx: pd.Series) -> dict:
    spy_c = prices["SPY"]
    vol_s20 = spy_vol.rolling(20).mean()
    vol_s252 = spy_vol.rolling(252).mean()
    vol_std252 = spy_vol.rolling(252).std().replace(0.0, np.nan)
    vol_z = (vol_s20 - vol_s252) / vol_std252

    hyg_ief = prices["HYG"] / prices["IEF"]
    return {
        "spy_sma200": spy_c.rolling(200).mean(),
        "spy_ret126": spy_c.pct_change(126),
        "vol_z": vol_z,
        "tnx_sma126": tnx.rolling(126).mean(),
        "tnx_sma252": tnx.rolling(252).mean(),
        "hyg_ief": hyg_ief,
        "hyg_ief_sma126": hyg_ief.rolling(126).mean(),
        "vol60": prices[EQUITY_TICKERS].pct_change().rolling(60).std(),
        "eq_sma200": prices[EQUITY_TICKERS].rolling(200).mean(),
    }


def run_strategy_engine(
    prices: pd.DataFrame,
    spy_vol: pd.Series,
    tnx: pd.Series,
    use_macro: bool = True,
    use_egg: bool = True,
    use_band: bool = True,
    cost_bps: float = BASE_COST_BPS,
    rebal_months: tuple[int, ...] = REBAL_MONTHS,
) -> dict:
    indicators = precompute_causal_indicators(prices, spy_vol, tnx)
    dates = prices.index
    n_days = len(dates)
    start_idx = 260

    # Strictly causal schedule: first trading day of target months (depends only on i and i-1)
    rebal_sig_indices = [
        i for i in range(start_idx, n_days)
        if dates[i].month in rebal_months and dates[i].month != dates[i - 1].month
    ]
    if len(rebal_sig_indices) < 2:
        raise RuntimeError("Insufficient history for quarterly rebalancing.")

    first_sig = rebal_sig_indices[0]
    first_exec = first_sig + 1
    oos_start = first_sig + 2
    if oos_start >= n_days:
        raise RuntimeError("Insufficient history after first rebalance.")

    asset_rets = prices[PORTFOLIO_TICKERS].pct_change().fillna(0.0)
    exec_map = {sig + 1: sig for sig in rebal_sig_indices if sig + 1 < n_days}

    # Initialize portfolio at first_exec using first_sig signal
    init_diag = classify_kostolany_state(first_sig, prices, spy_vol, tnx, indicators, use_macro, use_egg)
    w = np.array([init_diag["weights"][tk] for tk in PORTFOLIO_TICKERS], dtype=float)

    rebal_records = [
        {
            "signal_date": dates[first_sig].strftime("%Y-%m-%d"),
            "exec_date": dates[first_exec].strftime("%Y-%m-%d"),
            "regime": init_diag["regime"],
            "macro_score": init_diag["macro_score"],
            "vol_z": init_diag["vol_z"],
            "traded": True,
            "turnover": 1.0,
            "weights": init_diag["weights"].copy(),
        }
    ]

    daily_ret_vals = []
    daily_ret_dates = []
    total_one_way_to = 0.0

    for i in range(oos_start, n_days):
        r_vec = asset_rets.iloc[i].values
        r_i = float(np.dot(w, r_vec))

        # Drift weights to day i close
        w_next = w * (1.0 + r_vec)
        s = float(w_next.sum())
        w = w_next / s if s > 0 else w

        # Rebalance at day i close if i is a scheduled execution date (signal from i-1 close)
        if i in exec_map:
            sig_idx = exec_map[i]
            diag = classify_kostolany_state(sig_idx, prices, spy_vol, tnx, indicators, use_macro, use_egg)
            target_w = np.array([diag["weights"][tk] for tk in PORTFOLIO_TICKERS], dtype=float)
            max_diff = float(np.max(np.abs(target_w - w)))

            if (not use_band) or (max_diff >= BAND_THRESHOLD):
                gross_trade = float(np.sum(np.abs(target_w - w)))
                one_way_to = 0.5 * gross_trade
                # cost_bps is one-way per trade side -> total cost = gross_trade * (cost_bps / 10000)
                cost = gross_trade * (cost_bps / 10000.0)
                r_i = (1.0 + r_i) * (1.0 - cost) - 1.0
                w = target_w.copy()
                traded = True
                total_one_way_to += one_way_to
            else:
                one_way_to = 0.0
                traded = False

            rebal_records.append(
                {
                    "signal_date": dates[sig_idx].strftime("%Y-%m-%d"),
                    "exec_date": dates[i].strftime("%Y-%m-%d"),
                    "regime": diag["regime"],
                    "macro_score": diag["macro_score"],
                    "vol_z": diag["vol_z"],
                    "traded": traded,
                    "turnover": one_way_to,
                    "weights": {tk: float(w[k]) for k, tk in enumerate(PORTFOLIO_TICKERS)},
                }
            )

        daily_ret_vals.append(r_i)
        daily_ret_dates.append(dates[i])

    daily_ret = pd.Series(daily_ret_vals, index=pd.DatetimeIndex(daily_ret_dates), name="Kostolany")
    equity = (1.0 + daily_ret).cumprod()
    years = len(daily_ret) / 252.0
    annual_turnover = (total_one_way_to / years) if years > 0 else 0.0

    # Live current-day diagnosis (for dashboard monitoring)
    latest_diag = classify_kostolany_state(n_days - 1, prices, spy_vol, tnx, indicators, use_macro, use_egg)
    latest_diag["live_held_weights"] = {tk: float(w[k]) for k, tk in enumerate(PORTFOLIO_TICKERS)}

    return {
        "daily_ret": daily_ret,
        "equity": equity,
        "rebal_records": rebal_records,
        "annual_turnover": annual_turnover,
        "latest_diag": latest_diag,
    }


def calc_metrics(daily_ret: pd.Series, rf_ret: pd.Series, annual_turnover: float = 0.0) -> dict:
    equity = (1.0 + daily_ret).cumprod()
    n = len(daily_ret)
    years = n / 252.0
    cagr = float(equity.iloc[-1] ** (1.0 / years) - 1.0) if years > 0 else 0.0
    vol = float(daily_ret.std() * np.sqrt(252.0))

    rf_aligned = rf_ret.reindex(daily_ret.index).fillna(0.0)
    excess = daily_ret - rf_aligned
    ex_vol = float(excess.std() * np.sqrt(252.0))
    sharpe = float((excess.mean() * 252.0) / ex_vol) if ex_vol > 1e-12 else 0.0

    down = daily_ret[daily_ret < 0.0]
    down_vol = float(down.std() * np.sqrt(252.0)) if len(down) > 1 else 0.0
    sortino = float((excess.mean() * 252.0) / down_vol) if down_vol > 1e-12 else 0.0

    hwm = equity.cummax()
    dd = equity / hwm - 1.0
    mdd = float(dd.min())
    calmar = float(cagr / abs(mdd)) if mdd < -1e-12 else 0.0

    # Max drawdown recovery duration (in trading days & months)
    max_dur = 0
    cur_dur = 0
    for is_under in (dd < 0.0).values:
        if is_under:
            cur_dur += 1
            if cur_dur > max_dur:
                max_dur = cur_dur
        else:
            cur_dur = 0

    return {
        "total_ret": float(equity.iloc[-1] - 1.0),
        "cagr": cagr,
        "vol": vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "mdd": mdd,
        "mdd_days": max_dur,
        "mdd_months": max_dur / 21.0,
        "calmar": calmar,
        "turnover": annual_turnover,
        "equity": equity,
        "dd": dd,
    }


def run_lookahead_truncation_test(prices: pd.DataFrame, spy_vol: pd.Series, tnx: pd.Series, full_res: dict) -> dict:
    cut_bars = 60
    p_tr = prices.iloc[:-cut_bars].copy()
    v_tr = spy_vol.iloc[:-cut_bars].copy()
    t_tr = tnx.iloc[:-cut_bars].copy()

    trunc_res = run_strategy_engine(p_tr, v_tr, t_tr)
    cut_date = p_tr.index[-1].strftime("%Y-%m-%d")

    r_full = full_res["daily_ret"].reindex(trunc_res["daily_ret"].index)
    r_tr = trunc_res["daily_ret"]
    ret_match = bool(np.allclose(r_full.values, r_tr.values, atol=1e-10, rtol=0.0))

    full_rebals = [r for r in full_res["rebal_records"] if r["exec_date"] <= cut_date]
    trunc_rebals = trunc_res["rebal_records"]
    rebal_match = len(full_rebals) == len(trunc_rebals)
    if rebal_match:
        for a, b in zip(full_rebals, trunc_rebals):
            if a["signal_date"] != b["signal_date"] or a["regime"] != b["regime"]:
                rebal_match = False
                break
            wa = np.array([a["weights"][tk] for tk in PORTFOLIO_TICKERS])
            wb = np.array([b["weights"][tk] for tk in PORTFOLIO_TICKERS])
            if not np.allclose(wa, wb, atol=1e-10, rtol=0.0):
                rebal_match = False
                break

    passed = ret_match and rebal_match
    return {
        "passed": passed,
        "cut_date": cut_date,
        "checked_days": len(r_tr),
        "checked_rebals": len(trunc_rebals),
        "ret_match": ret_match,
        "rebal_match": rebal_match,
    }


def screen_4sigma_outliers(prices: pd.DataFrame, lookback: int = 60) -> list[dict]:
    rets = prices[PORTFOLIO_TICKERS + ["HYG"]].pct_change().dropna()
    recent = rets.iloc[-lookback:]
    outliers = []
    for tk in recent.columns:
        mu = float(rets[tk].mean())
        sd = float(rets[tk].std())
        if sd <= 1e-9:
            continue
        z = (recent[tk] - mu) / sd
        hits = z[z.abs() > 4.0]
        for dt, z_val in hits.items():
            outliers.append(
                {
                    "date": dt.strftime("%Y-%m-%d"),
                    "ticker": tk,
                    "ret_pct": float(recent.loc[dt, tk] * 100.0),
                    "z_score": float(z_val),
                }
            )
    outliers.sort(key=lambda x: x["date"], reverse=True)
    return outliers


def calc_half_kelly(daily_ret: pd.Series, rf_ret: pd.Series, window: int = 126) -> dict:
    r = daily_ret.iloc[-window:]
    rf = rf_ret.reindex(r.index).fillna(0.0)
    ex = r - rf
    mean_ann = float(ex.mean() * 252.0)
    var_ann = float(ex.var() * 252.0)
    if var_ann <= 1e-12:
        hk = 0.0
    else:
        hk = 0.5 * (mean_ann / var_ann)
    hk_clamped = float(np.clip(hk, 0.0, 1.0))
    return {
        "raw_half_kelly": hk,
        "recommended_pct": hk_clamped * 100.0,
        "ex_ret_ann": mean_ann * 100.0,
    }


def update_sealed_log(rebal_records: list[dict], log_path: str = SEALED_LOG_PATH) -> pd.DataFrame:
    cols = ["signal_date", "exec_date", "regime", "macro_score", "vol_z", "traded", "turnover_pct"] + [
        f"w_{tk}" for tk in PORTFOLIO_TICKERS
    ]
    if os.path.exists(log_path):
        existing = pd.read_csv(log_path)
        existing_dates = set(existing["signal_date"].astype(str).tolist())
    else:
        existing = pd.DataFrame(columns=cols)
        existing_dates = set()

    # Seal recent 12 quarterly records on first run, then strictly append new signal dates only
    candidates = rebal_records[-12:] if len(existing) == 0 else rebal_records[-4:]
    new_rows = []
    for rec in candidates:
        if rec["signal_date"] not in existing_dates:
            row = {
                "signal_date": rec["signal_date"],
                "exec_date": rec["exec_date"],
                "regime": rec["regime"],
                "macro_score": round(rec["macro_score"], 2),
                "vol_z": round(rec["vol_z"], 2),
                "traded": "YES" if rec["traded"] else "BAND_HOLD",
                "turnover_pct": round(rec["turnover"] * 100.0, 2),
            }
            for tk in PORTFOLIO_TICKERS:
                row[f"w_{tk}"] = round(rec["weights"][tk] * 100.0, 2)
            new_rows.append(row)
            existing_dates.add(rec["signal_date"])

    if new_rows:
        updated = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
        updated = updated.sort_values("signal_date").reset_index(drop=True)
        updated.to_csv(log_path, index=False, encoding="utf-8-sig")
        return updated
    return existing


def build_egg_svg(active_regime: str) -> str:
    nodes = [
        ("A1", 105, 145, "A1 상승조정", "매수"),
        ("A2", 105, 78, "A2 상승동행", "보유"),
        ("A3", 210, 34, "A3 상승과장", "매도"),
        ("B1", 315, 78, "B1 하강조정", "방어"),
        ("B2", 315, 145, "B2 하강동행", "관망"),
        ("B3", 210, 188, "B3 하강과장", "역발상매수"),
    ]
    circles = []
    for code, cx, cy, title, sub in nodes:
        is_act = code == active_regime
        fill = "#1d4ed8" if is_act else "#f8fafc"
        stroke = "#1e3a8a" if is_act else "#cbd5e1"
        tcol = "#ffffff" if is_act else "#0f172a"
        scol = "#dbeafe" if is_act else "#64748b"
        sw = "2.5" if is_act else "1.4"
        circles.append(
            f'<g>'
            f'<rect x="{cx - 58}" y="{cy - 20}" width="116" height="40" rx="10" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
            f'<text x="{cx}" y="{cy - 2}" text-anchor="middle" font-size="11.5" font-weight="700" fill="{tcol}">{title}</text>'
            f'<text x="{cx}" y="{cy + 13}" text-anchor="middle" font-size="10" fill="{scol}">{sub}</text>'
            f'</g>'
        )
    return f"""
    <svg viewBox="0 0 420 222" width="100%" height="222" style="display:block;max-width:460px;margin:0 auto;">
      <ellipse cx="210" cy="111" rx="115" ry="77" fill="none" stroke="#94a3b8" stroke-width="2" stroke-dasharray="5,5"/>
      <text x="210" y="106" text-anchor="middle" font-size="12" font-weight="700" fill="#334155">코스톨라니의 달걀</text>
      <text x="210" y="124" text-anchor="middle" font-size="10.5" fill="#64748b">현재 국면: {active_regime}</text>
      {''.join(circles)}
    </svg>
    """


def build_equity_svg(eq_k: pd.Series, eq_spy: pd.Series, eq_6040: pd.Series) -> str:
    # Downsample to ~220 points for crisp lightweight inline SVG
    step = max(1, len(eq_k) // 220)
    idx = eq_k.index[::step]
    if eq_k.index[-1] not in idx:
        idx = idx.append(pd.DatetimeIndex([eq_k.index[-1]]))

    s1 = eq_k.reindex(idx).values
    s2 = eq_spy.reindex(idx).values
    s3 = eq_6040.reindex(idx).values

    W, H = 760, 240
    pl, pr, pt, pb = 54, 18, 18, 28
    pw, ph = W - pl - pr, H - pt - pb

    all_vals = np.concatenate([s1, s2, s3])
    y_min = max(0.4, float(np.min(all_vals)) * 0.92)
    y_max = float(np.max(all_vals)) * 1.05
    n = len(idx)

    def to_points(arr):
        pts = []
        for k, v in enumerate(arr):
            x = pl + (pw * k / max(1, n - 1))
            y = pt + ph * (1.0 - (v - y_min) / max(1e-9, y_max - y_min))
            pts.append(f"{x:.1f},{y:.1f}")
        return " ".join(pts)

    grid_lines = []
    for j in range(5):
        val = y_min + (y_max - y_min) * (j / 4.0)
        y = pt + ph * (1.0 - j / 4.0)
        grid_lines.append(
            f'<line x1="{pl}" y1="{y:.1f}" x2="{W - pr}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
            f'<text x="{pl - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="10" fill="#64748b">{val:.1f}x</text>'
        )

    x_labels = []
    for k in np.linspace(0, n - 1, 6, dtype=int):
        x = pl + (pw * k / max(1, n - 1))
        lbl = idx[k].strftime("%Y-%m")
        x_labels.append(f'<text x="{x:.1f}" y="{H - 8}" text-anchor="middle" font-size="10" fill="#64748b">{lbl}</text>')

    return f"""
    <svg viewBox="0 0 {W} {H}" width="100%" style="display:block;height:auto;">
      {''.join(grid_lines)}
      {''.join(x_labels)}
      <polyline fill="none" stroke="#94a3b8" stroke-width="1.6" stroke-dasharray="4,3" points="{to_points(s3)}"/>
      <polyline fill="none" stroke="#f59e0b" stroke-width="1.8" points="{to_points(s2)}"/>
      <polyline fill="none" stroke="#1d4ed8" stroke-width="2.5" points="{to_points(s1)}"/>
    </svg>
    """


def render_html_report(
    base_res: dict,
    m_base: dict,
    m_spy: dict,
    m_6040: dict,
    ablation_rows: list[tuple[str, dict]],
    yearly_df: pd.DataFrame,
    lookahead: dict,
    outliers: list[dict],
    half_kelly: dict,
    sealed_df: pd.DataFrame,
) -> str:
    kst = timezone(timedelta(hours=9))
    updated_at = datetime.now(kst).strftime("%Y-%m-%d %H:%M KST")
    diag = base_res["latest_diag"]
    last_rebal = base_res["rebal_records"][-1]

    # Target vs Live Held Weights Table
    wt_rows = []
    for tk in PORTFOLIO_TICKERS:
        name, role, kr_etf = ASSET_META[tk]
        tgt_pct = diag["weights"][tk] * 100.0
        held_pct = diag["live_held_weights"][tk] * 100.0
        diff_pp = tgt_pct - held_pct
        diff_cls = "pos" if diff_pp > 0.5 else ("neg" if diff_pp < -0.5 else "muted")
        wt_rows.append(
            f"<tr>"
            f"<td><b>{tk}</b><div class='sub'>{html.escape(name)}</div></td>"
            f"<td><span class='pill'>{html.escape(role)}</span></td>"
            f"<td class='num'><b>{held_pct:.1f}%</b></td>"
            f"<td class='num'>{tgt_pct:.1f}%</td>"
            f"<td class='num {diff_cls}'>{diff_pp:+.1f}%p</td>"
            f"<td class='clip'>{html.escape(kr_etf)}</td>"
            f"</tr>"
        )

    # Sealed Log Table (most recent 8)
    sealed_rows = []
    for _, r in sealed_df.tail(8).iloc[::-1].iterrows():
        top_w = ", ".join(
            f"{tk} {float(r[f'w_{tk}']):.0f}%"
            for tk in PORTFOLIO_TICKERS
            if float(r[f"w_{tk}"]) >= 5.0
        )
        sealed_rows.append(
            f"<tr>"
            f"<td>{r['signal_date']}</td>"
            f"<td>{r['exec_date']}</td>"
            f"<td><b>{r['regime']}</b></td>"
            f"<td class='num'>{float(r['macro_score']):+.2f}</td>"
            f"<td class='num'>{float(r['vol_z']):+.2f}</td>"
            f"<td>{r['traded']}</td>"
            f"<td class='sub'>{html.escape(top_w)}</td>"
            f"</tr>"
        )

    # Metrics Table Helper
    def fmt_m_row(label: str, m: dict, bold: bool = False) -> str:
        w1 = "<b>" if bold else ""
        w2 = "</b>" if bold else ""
        return (
            f"<tr>"
            f"<td>{w1}{html.escape(label)}{w2}</td>"
            f"<td class='num'>{w1}{m['cagr']*100:.2f}%{w2}</td>"
            f"<td class='num'>{m['vol']*100:.2f}%</td>"
            f"<td class='num'>{w1}{m['sharpe']:.2f}{w2}</td>"
            f"<td class='num'>{m['sortino']:.2f}</td>"
            f"<td class='num neg'>{m['mdd']*100:.2f}%</td>"
            f"<td class='num'>{m['mdd_days']}일 ({m['mdd_months']:.1f}m)</td>"
            f"<td class='num'>{m['calmar']:.2f}</td>"
            f"<td class='num'>{m['turnover']*100:.1f}%</td>"
            f"</tr>"
        )

    perf_rows = [
        fmt_m_row("Kostolany v1.0 (분기 · ±5%p · 10bps)", m_base, bold=True),
        fmt_m_row("Benchmark: SPY Buy & Hold", m_spy),
        fmt_m_row("Benchmark: 60/40 (SPY/IEF 분기)", m_6040),
    ]

    ablation_html = [fmt_m_row(lbl, m, bold=(i == 0)) for i, (lbl, m) in enumerate(ablation_rows)]

    yearly_html = []
    for yr, r in yearly_df.iloc[::-1].iterrows():
        k_cls = "pos" if r["Kostolany"] >= 0 else "neg"
        a_cls = "pos" if r["Alpha_vs_6040"] >= 0 else "neg"
        yearly_html.append(
            f"<tr>"
            f"<td><b>{yr}</b></td>"
            f"<td class='num {k_cls}'><b>{r['Kostolany']*100:+.1f}%</b></td>"
            f"<td class='num'>{r['SPY']*100:+.1f}%</td>"
            f"<td class='num'>{r['BM6040']*100:+.1f}%</td>"
            f"<td class='num {a_cls}'>{r['Alpha_vs_6040']*100:+.1f}%p</td>"
            f"</tr>"
        )

    if outliers:
        outlier_html = "".join(
            f"<tr><td>{o['date']}</td><td><b>{o['ticker']}</b></td>"
            f"<td class='num'>{o['ret_pct']:+.2f}%</td><td class='num neg'>{o['z_score']:+.2f}σ</td></tr>"
            for o in outliers[:8]
        )
    else:
        outlier_html = "<tr><td colspan='4' class='muted'>최근 60거래일 내 4σ 초과 데이터 이상치 없음 (정상)</td></tr>"

    la_badge_cls = "badge-ok" if lookahead["passed"] else "badge-err"
    la_text = "PASS" if lookahead["passed"] else "FAIL"
    out_badge_cls = "badge-ok" if not outliers else "badge-warn"
    out_text = "정상 (0건)" if not outliers else f"점검 필요 ({len(outliers)}건)"
    oos_start_str = base_res["daily_ret"].index[0].strftime("%Y-%m-%d")
    oos_end_str = base_res["daily_ret"].index[-1].strftime("%Y-%m-%d")

    egg_svg = build_egg_svg(diag["regime"])
    eq_svg = build_equity_svg(m_base["equity"], m_spy["equity"], m_6040["equity"])

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Kostolany Quant Portfolio v1.0</title>
<style>
  :root {{
    --bg:#f8fafc; --card:#ffffff; --line:#e2e8f0; --text:#0f172a; --muted:#64748b;
    --accent:#1d4ed8; --ok:#059669; --err:#dc2626; --warn:#d97706;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:16px; background:var(--bg); color:var(--text); font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,'Noto Sans KR',sans-serif; font-size:13px; }}
  .wrap {{ max-width:1120px; margin:0 auto; }}
  .topbar {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:14px; }}
  .title h1 {{ margin:0; font-size:18px; letter-spacing:-0.02em; }}
  .title .meta {{ color:var(--muted); font-size:11.5px; margin-top:3px; }}
  .tabs {{ display:flex; gap:6px; background:#e2e8f0; padding:4px; border-radius:10px; }}
  .tab-btn {{ border:none; background:transparent; padding:7px 14px; border-radius:7px; font-weight:700; font-size:12.5px; color:#475569; cursor:pointer; }}
  .tab-btn.active {{ background:#ffffff; color:var(--accent); box-shadow:0 1px 2px rgba(0,0,0,.08); }}
  .badges {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:14px; }}
  .badge {{ padding:5px 10px; border-radius:999px; font-size:11.5px; font-weight:700; border:1px solid var(--line); background:#fff; }}
  .badge-ok {{ background:#ecfdf5; color:#047857; border-color:#a7f3d0; }}
  .badge-err {{ background:#fef2f2; color:#b91c1c; border-color:#fecaca; }}
  .badge-warn {{ background:#fffbeb; color:#b45309; border-color:#fde68a; }}
  .badge-info {{ background:#eff6ff; color:#1d4ed8; border-color:#bfdbfe; }}
  .grid-4 {{ display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin-bottom:14px; }}
  .grid-2 {{ display:grid; grid-template-columns:0.88fr 1.12fr; gap:12px; margin-bottom:14px; }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px; margin-bottom:12px; }}
  .card h2 {{ margin:0 0 10px 0; font-size:14px; display:flex; justify-content:space-between; align-items:center; }}
  .kpi-lbl {{ font-size:11.5px; color:var(--muted); margin-bottom:4px; }}
  .kpi-val {{ font-size:20px; font-weight:800; letter-spacing:-0.02em; }}
  .kpi-sub {{ font-size:11px; color:var(--muted); margin-top:3px; }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; }}
  th, td {{ padding:8px 8px; border-bottom:1px solid #f1f5f9; text-align:left; vertical-align:middle; }}
  th {{ color:#475569; font-weight:700; background:#f8fafc; font-size:11.5px; }}
  .num {{ text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }}
  .pos {{ color:var(--ok); }}
  .neg {{ color:var(--err); }}
  .muted {{ color:var(--muted); }}
  .sub {{ font-size:11px; color:var(--muted); margin-top:2px; }}
  .pill {{ display:inline-block; padding:2px 7px; border-radius:6px; background:#f1f5f9; color:#334155; font-size:11px; font-weight:600; }}
  .clip {{ max-width:250px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
  .legend {{ display:flex; gap:14px; font-size:11.5px; color:#475569; margin-bottom:6px; }}
  .dot {{ display:inline-block; width:10px; height:3px; vertical-align:middle; margin-right:5px; }}
  .tab-pane {{ display:none; }}
  .tab-pane.active {{ display:block; }}
  @media (max-width: 860px) {{
    .grid-4 {{ grid-template-columns:repeat(2,1fr); }}
    .grid-2 {{ grid-template-columns:1fr; }}
  }}
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="title">
      <h1>🥚 Kostolany Quant Portfolio v1.0</h1>
      <div class="meta">기준일: {diag['date']} · OOS 백테스트: {oos_start_str} – {oos_end_str} · 갱신: {updated_at}</div>
    </div>
    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab('live', this)">실전 운용</button>
      <button class="tab-btn" onclick="switchTab('verify', this)">백테스트 · 검증</button>
    </div>
  </div>

  <div class="badges">
    <span class="badge {la_badge_cls}">선행편향 절단 테스트: {la_text}</span>
    <span class="badge badge-info">현재 달걀 국면: {diag['regime_label']} ({diag['action']})</span>
    <span class="badge {out_badge_cls}">4σ 데이터 점검: {out_text}</span>
    <span class="badge">6M Half-Kelly 모니터: {half_kelly['recommended_pct']:.0f}%</span>
    <span class="badge">직전 분기 체결: {last_rebal['exec_date']} ({'리밸런싱' if last_rebal['traded'] else '±5%p 밴드 유지'})</span>
  </div>

  <!-- TAB 1: LIVE OPERATIONS -->
  <div id="pane-live" class="tab-pane active">
    <div class="grid-4">
      <div class="card" style="margin-bottom:0;">
        <div class="kpi-lbl">거시 유동성 점수 (돈)</div>
        <div class="kpi-val">{diag['macro_score']:+.2f}</div>
        <div class="kpi-sub">10Y금리 {diag['tnx_now']:.2f}% (점수 {diag['rate_score']:+.0f}) · 신용 {diag['credit_score']:+.0f}</div>
      </div>
      <div class="card" style="margin-bottom:0;">
        <div class="kpi-lbl">달걀 · 수급 진단 (심리)</div>
        <div class="kpi-val">{diag['regime']} · {diag['action']}</div>
        <div class="kpi-sub">SPY 200일 괴리 {diag['spy_dist']*100:+.1f}% · 거래량 Z {diag['vol_z']:+.2f}</div>
      </div>
      <div class="card" style="margin-bottom:0;">
        <div class="kpi-lbl">목표 자산군 배분</div>
        <div class="kpi-val">주식 {diag['eq_budget']*100:.0f}%</div>
        <div class="kpi-sub">채권 {diag['bd_budget']*100:.0f}% · 현금/금 {diag['bf_budget']*100:.0f}%</div>
      </div>
      <div class="card" style="margin-bottom:0;">
        <div class="kpi-lbl">OOS 성과 요약 (10bps)</div>
        <div class="kpi-val">CAGR {m_base['cagr']*100:.1f}%</div>
        <div class="kpi-sub">Sharpe {m_base['sharpe']:.2f} · MDD {m_base['mdd']*100:.1f}%</div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card" style="margin-bottom:0;">
        <h2>1. 코스톨라니의 달걀 현재 위치</h2>
        {egg_svg}
        <div class="sub" style="margin-top:8px;line-height:1.5;">
          <b>진단 코멘트:</b> {html.escape(diag['desc'])}<br>
          <b>4G 원칙:</b> 무레버리지(1.0x) · 분기 초 리밸런싱(±5%p 밴드) · 기계적 손절매 금지
        </div>
      </div>
      <div class="card" style="margin-bottom:0;">
        <h2>2. 포트폴리오 비중 &amp; 국내 ISA 대체 ETF <span class="sub">현재 보유(드리프트) vs 오늘 기준 목표</span></h2>
        <div style="overflow-x:auto;">
          <table>
            <thead>
              <tr>
                <th>자산</th><th>역할</th><th class="num">현재 보유</th><th class="num">오늘 목표</th><th class="num">괴리</th><th>국내 대체 ETF (환노출)</th>
              </tr>
            </thead>
            <tbody>{''.join(wt_rows)}</tbody>
          </table>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>3. 분기 실전 봉인 로그 (quant_kostolany_signals_log.csv)</h2>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr><th>시그널일</th><th>체결일</th><th>국면</th><th class="num">유동성</th><th class="num">거래량Z</th><th>실행</th><th>주요 비중 (5% 이상)</th></tr>
          </thead>
          <tbody>{''.join(sealed_rows)}</tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- TAB 2: BACKTEST & VALIDATION -->
  <div id="pane-verify" class="tab-pane">
    <div class="card">
      <h2>1. 누적 수익 곡선 (OOS: {oos_start_str} – {oos_end_str}, 편도 10bps 반영)</h2>
      <div class="legend">
        <span><span class="dot" style="background:#1d4ed8;"></span><b>Kostolany v1.0</b></span>
        <span><span class="dot" style="background:#f59e0b;"></span>SPY Buy &amp; Hold</span>
        <span><span class="dot" style="background:#94a3b8;"></span>60/40 (SPY/IEF)</span>
      </div>
      {eq_svg}
    </div>

    <div class="card">
      <h2>2. 벤치마크 대비 OOS 핵심 성과표</h2>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr><th>전략</th><th class="num">CAGR</th><th class="num">변동성</th><th class="num">Sharpe</th><th class="num">Sortino</th><th class="num">MDD</th><th class="num">MDD 회복기간</th><th class="num">Calmar</th><th class="num">연 회전율</th></tr>
          </thead>
          <tbody>{''.join(perf_rows)}</tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <h2>3. 레이어 제거(Ablation) · 비용 스트레스 진단표</h2>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr><th>실험 케이스</th><th class="num">CAGR</th><th class="num">변동성</th><th class="num">Sharpe</th><th class="num">Sortino</th><th class="num">MDD</th><th class="num">MDD 회복기간</th><th class="num">Calmar</th><th class="num">연 회전율</th></tr>
          </thead>
          <tbody>{''.join(ablation_html)}</tbody>
        </table>
      </div>
    </div>

    <div class="grid-2">
      <div class="card" style="margin-bottom:0;">
        <h2>4. 연도별 수익률 비교</h2>
        <div style="max-height:260px;overflow-y:auto;">
          <table>
            <thead><tr><th>연도</th><th class="num">Kostolany</th><th class="num">SPY</th><th class="num">60/40</th><th class="num">vs 60/40</th></tr></thead>
            <tbody>{''.join(yearly_html)}</tbody>
          </table>
        </div>
      </div>
      <div class="card" style="margin-bottom:0;">
        <h2>5. 무결성 감사 (선행편향 · 4σ 이상치)</h2>
        <div class="sub" style="margin-bottom:10px;line-height:1.6;">
          • <b>선행편향 절단 테스트:</b> {lookahead['cut_date']} 기준 60거래일 절단 검증 ({lookahead['checked_days']}일 / {lookahead['checked_rebals']}회 리밸런싱 100% 일치 여부 → <b>{la_text}</b>)<br>
          • <b>실행 타이밍:</b> i일 종가 시그널 → i+1일 종가 체결(10bps) → i+2일 수익률 반영
        </div>
        <table>
          <thead><tr><th>날짜</th><th>종목</th><th class="num">일간 수익률</th><th class="num">Z-Score</th></tr></thead>
          <tbody>{outlier_html}</tbody>
        </table>
      </div>
    </div>
  </div>
</div>
<script>
function switchTab(id, btn) {{
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('pane-' + id).classList.add('active');
  btn.classList.add('active');
}}
</script>
</body>
</html>
"""


def main() -> None:
    print("[KOSTOLANY] Downloading market data...")
    prices, spy_vol, tnx = fetch_market_data()
    rf_ret = prices["SHY"].pct_change().fillna(0.0)

    print("[KOSTOLANY] Running baseline strategy engine...")
    base_res = run_strategy_engine(prices, spy_vol, tnx, use_macro=True, use_egg=True, use_band=True, cost_bps=BASE_COST_BPS)
    m_base = calc_metrics(base_res["daily_ret"], rf_ret, base_res["annual_turnover"])

    # Benchmarks on identical OOS index
    oos_idx = base_res["daily_ret"].index
    spy_ret = prices["SPY"].pct_change().reindex(oos_idx).fillna(0.0)
    ief_ret = prices["IEF"].pct_change().reindex(oos_idx).fillna(0.0)
    bm6040_ret = 0.60 * spy_ret + 0.40 * ief_ret

    m_spy = calc_metrics(spy_ret, rf_ret, annual_turnover=0.0)
    m_6040 = calc_metrics(bm6040_ret, rf_ret, annual_turnover=0.05)

    # Ablation & Stress Tests
    print("[KOSTOLANY] Running ablation & stress tests...")
    res_20bps = run_strategy_engine(prices, spy_vol, tnx, cost_bps=20.0)
    res_noband = run_strategy_engine(prices, spy_vol, tnx, use_band=False)
    res_nomacro = run_strategy_engine(prices, spy_vol, tnx, use_macro=False)
    res_noegg = run_strategy_engine(prices, spy_vol, tnx, use_egg=False)
    res_semi = run_strategy_engine(prices, spy_vol, tnx, rebal_months=(1, 7))

    ablation_rows = [
        ("Baseline: Kostolany Full (10bps · ±5%p 밴드)", m_base),
        ("Stress: 편도 20bps 거래비용 스트레스", calc_metrics(res_20bps["daily_ret"], rf_ret, res_20bps["annual_turnover"])),
        ("Ablation: ±5%p 비중 밴드 제거", calc_metrics(res_noband["daily_ret"], rf_ret, res_noband["annual_turnover"])),
        ("Ablation: 거시 유동성(금리·신용) 레이어 제거", calc_metrics(res_nomacro["daily_ret"], rf_ret, res_nomacro["annual_turnover"])),
        ("Ablation: 달걀(주가×거래량) 레이어 제거", calc_metrics(res_noegg["daily_ret"], rf_ret, res_noegg["annual_turnover"])),
        ("Variant: 수면제 장기형 (반기 1·7월 리밸런싱)", calc_metrics(res_semi["daily_ret"], rf_ret, res_semi["annual_turnover"])),
    ]

    # Year-by-year returns
    yr_df = pd.DataFrame(
        {
            "Kostolany": base_res["daily_ret"],
            "SPY": spy_ret,
            "BM6040": bm6040_ret,
        }
    )
    yearly_df = yr_df.groupby(yr_df.index.year).apply(lambda x: (1.0 + x).prod() - 1.0)
    yearly_df["Alpha_vs_6040"] = yearly_df["Kostolany"] - yearly_df["BM6040"]

    # Integrity checks
    print("[KOSTOLANY] Running lookahead truncation test & 4-sigma outlier screening...")
    lookahead = run_lookahead_truncation_test(prices, spy_vol, tnx, base_res)
    outliers = screen_4sigma_outliers(prices)
    half_kelly = calc_half_kelly(base_res["daily_ret"], rf_ret)
    sealed_df = update_sealed_log(base_res["rebal_records"])

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    html_doc = render_html_report(
        base_res=base_res,
        m_base=m_base,
        m_spy=m_spy,
        m_6040=m_6040,
        ablation_rows=ablation_rows,
        yearly_df=yearly_df,
        lookahead=lookahead,
        outliers=outliers,
        half_kelly=half_kelly,
        sealed_df=sealed_df,
    )
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(html_doc)

    print(
        f"[KOSTOLANY] Done | Regime={base_res['latest_diag']['regime']} | "
        f"CAGR={m_base['cagr']*100:.2f}% | Sharpe={m_base['sharpe']:.2f} | "
        f"MDD={m_base['mdd']*100:.2f}% | Lookahead={'PASS' if lookahead['passed'] else 'FAIL'}"
    )


if __name__ == "__main__":
    main()
