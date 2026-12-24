from __future__ import annotations

import html
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import yfinance as yf

# =============================================================================
# Kostolany Quant Portfolio Pipeline v2.0
# - Improved based on v1.0 Ablation & Kostolany's original texts:
#   1) Removed non-compounding GLD, lagging EFA, and high-duration crash TLT
#   2) Concentrated on US compounding core (SPY, QQQ, XLP) + Defense (IEF, SHY)
#   3) Fixed A3 bull-market premature exit & rate-shock macro filter
#   4) Monthly state-triggered rebalancing (low turnover in bulls, fast defense in bears)
#   5) Notion dark mode (#191919) + scroll-free 2-tab HTML dashboard
# =============================================================================

REPORT_PATH = "docs/quant_kostolany_report.html"
SEALED_LOG_PATH = "quant_kostolany_signals_log.csv"
START_DATE = "2007-01-01"

PORTFOLIO_TICKERS = ["SPY", "QQQ", "XLP", "IEF", "SHY"]
EXTRA_MACRO_TICKERS = ["HYG", "^TNX"]
ALL_DOWNLOAD_TICKERS = PORTFOLIO_TICKERS + EXTRA_MACRO_TICKERS

BASE_COST_BPS = 10.0  # 편도 10bps 거래비용

ASSET_META = {
    "SPY": ("미국 대형주 (S&P 500)", "주식·코어", "TIGER 미국S&P500 (360750) / VOO"),
    "QQQ": ("미국 혁신성장 (Nasdaq 100)", "주식·성장엔진", "TIGER 미국나스닥100 (133690)"),
    "XLP": ("미국 필수소비재 (경기방어)", "주식·수면제방어", "KODEX 미국S&P500필수소비재 (453630)"),
    "IEF": ("미국 중기국채 (7–10Y)", "방어·금리안정", "ACE 미국10년국채액티브 (0085P0)"),
    "SHY": ("미국 단기국채 (현금 대피)", "방어·현금", "TIGER 미국초단기국채 (0046A0)"),
}

EGG_META = {
    "A1": {"label": "A1 상승 조정", "action": "적극 매수", "eq": 1.00, "desc": "200일선 위 · 거래량 차분 · 유동성 우호 (소신파 강세장 진입)"},
    "A2": {"label": "A2 상승 동행", "action": "수면제 보유", "eq": 0.90, "desc": "강세 추세 지속 · 유동성 안정 (성장·코어 장기 보유)"},
    "A3": {"label": "A3 상승 과장", "action": "과열 경계", "eq": 0.65, "desc": "극단적 이격(+18%↑) + 거래량/긴축 동시 과열 (방어주·현금 확대)"},
    "B1": {"label": "B1 하강 조정", "action": "현금·채권 방어", "eq": 0.20, "desc": "200일선 이탈 + 신용경색/금리충격 동반 (약세장 자본 보전)"},
    "B2": {"label": "B2 하강 동행", "action": "균형 관망", "eq": 0.50, "desc": "추세 조정 중이나 거시 유동성 생존 (방어주·채권 균형 인내)"},
    "B3": {"label": "B3 하강 과장", "action": "역발상 매수", "eq": 0.85, "desc": "급락(-10%↓) + 거래량 투매 폭증 (부화뇌동파 물량 소신파 매집)"},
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

    all_df = pd.DataFrame(closes).sort_index().ffill().dropna()
    prices = all_df[PORTFOLIO_TICKERS + ["HYG"]].copy()
    tnx = all_df["^TNX"].copy()
    spy_vol = spy_vol.reindex(prices.index).ffill().fillna(0.0)
    return prices, spy_vol, tnx


def precompute_causal_indicators(prices: pd.DataFrame, spy_vol: pd.Series, tnx: pd.Series) -> dict:
    spy_c = prices["SPY"]
    vol_s20 = spy_vol.rolling(20).mean()
    vol_s252 = spy_vol.rolling(252).mean()
    vol_std252 = spy_vol.rolling(252).std().replace(0.0, np.nan)
    vol_z = (vol_s20 - vol_s252) / vol_std252

    hyg_ief = prices["HYG"] / prices["IEF"]
    qqq_spy = prices["QQQ"] / prices["SPY"]

    return {
        "spy_sma200": spy_c.rolling(200).mean(),
        "spy_ret126": spy_c.pct_change(126),
        "vol_z": vol_z,
        "tnx_sma126": tnx.rolling(126).mean(),
        "tnx_chg252": tnx - tnx.shift(252),
        "hyg_ief": hyg_ief,
        "hyg_ief_sma126": hyg_ief.rolling(126).mean(),
        "qqq_spy": qqq_spy,
        "qqq_spy_sma126": qqq_spy.rolling(126).mean(),
    }


def classify_kostolany_state(
    idx: int,
    prices: pd.DataFrame,
    tnx: pd.Series,
    indicators: dict,
    use_macro: bool = True,
    use_egg: bool = True,
) -> dict:
    """Strictly causal Kostolany v2.0 state & target weights computed using data <= idx."""
    spy_now = float(prices["SPY"].iloc[idx])
    spy_sma200 = float(indicators["spy_sma200"].iloc[idx])
    spy_ret126 = float(indicators["spy_ret126"].iloc[idx])
    spy_dist = (spy_now / spy_sma200 - 1.0) if spy_sma200 > 0 else 0.0

    vol_z = float(indicators["vol_z"].iloc[idx])
    if np.isnan(vol_z):
        vol_z = 0.0

    tnx_now = float(tnx.iloc[idx])
    tnx_s126 = float(indicators["tnx_sma126"].iloc[idx])
    tnx_chg252 = float(indicators["tnx_chg252"].iloc[idx])
    if np.isnan(tnx_chg252):
        tnx_chg252 = 0.0

    # Rate shock: only flag sharp central-bank braking (+1.0%p YoY jump & above 6M trend)
    rate_rising = bool(tnx_now > tnx_s126)
    rate_shock = bool((tnx_chg252 >= 1.0) and rate_rising)

    hyg_ief_now = float(indicators["hyg_ief"].iloc[idx])
    hyg_ief_s126 = float(indicators["hyg_ief_sma126"].iloc[idx])
    credit_ok = bool(hyg_ief_now >= hyg_ief_s126)

    if use_macro:
        macro_score = (0.5 if credit_ok else -0.5) + (-0.5 if rate_shock else 0.5)
    else:
        macro_score = 0.5

    # Growth leadership tilt ("Owner": QQQ vs SPY trend)
    qqq_lead = bool(float(indicators["qqq_spy"].iloc[idx]) >= float(indicators["qqq_spy_sma126"].iloc[idx]))

    # Egg Regime Classification (A1~B3)
    if not use_egg:
        if spy_dist >= 0.0 and macro_score >= 0.0:
            regime = "A1"
        elif spy_dist < 0.0 and macro_score < 0.0:
            regime = "B1"
        else:
            regime = "A2" if spy_dist >= 0.0 else "B2"
    else:
        if spy_dist < -0.10 and vol_z > 1.2:
            # Capitulation bottom: panic selling transferring stocks to strong hands
            regime = "B3"
        elif spy_dist < 0.0 and macro_score < 0.0:
            # Downtrend + liquidity crunch -> full defensive shield
            regime = "B1"
        elif spy_dist < 0.0:
            # Pullback below 200d but liquidity intact
            regime = "B2"
        elif spy_dist > 0.18 and (vol_z > 1.5 or macro_score < 0.0):
            # True euphoria overheat + volume surge or liquidity tightening
            regime = "A3"
        elif spy_dist <= 0.12 and vol_z <= 0.5 and macro_score >= 0.0:
            # Calm accumulation / healthy early-mid uptrend
            regime = "A1"
        else:
            # Normal bull continuation -> take sleeping pills & hold
            regime = "A2"

    weights = {tk: 0.0 for tk in PORTFOLIO_TICKERS}

    if regime == "A1":
        eq_budget = 1.00
        weights["QQQ"] = 0.55 if qqq_lead else 0.40
        weights["SPY"] = 1.00 - weights["QQQ"]
    elif regime == "A2":
        eq_budget = 0.90
        weights["QQQ"] = 0.45 if qqq_lead else 0.35
        weights["SPY"] = eq_budget - weights["QQQ"]
    elif regime == "A3":
        eq_budget = 0.65
        weights["SPY"] = 0.30
        weights["XLP"] = 0.25
        weights["QQQ"] = 0.10
    elif regime == "B3":
        eq_budget = 0.85
        weights["SPY"] = 0.45
        weights["QQQ"] = 0.40
    elif regime == "B2":
        eq_budget = 0.50
        weights["SPY"] = 0.25
        weights["XLP"] = 0.25
    else:  # B1
        eq_budget = 0.20
        weights["XLP"] = 0.20

    def_budget = max(0.0, 1.0 - eq_budget)
    if def_budget > 0.0:
        if rate_rising:
            # Rising yields: park 100% in SHY to avoid bond duration drawdown (e.g. 2022)
            weights["SHY"] += def_budget
        else:
            # Falling/stable yields: benefit from bond duration rally (e.g. 2008, 2020)
            weights["IEF"] += def_budget * 0.70
            weights["SHY"] += def_budget * 0.30

    meta = EGG_META[regime]
    return {
        "date": prices.index[idx].strftime("%Y-%m-%d"),
        "regime": regime,
        "regime_label": meta["label"],
        "action": meta["action"],
        "desc": meta["desc"],
        "macro_score": macro_score,
        "credit_ok": credit_ok,
        "rate_shock": rate_shock,
        "rate_rising": rate_rising,
        "tnx_now": tnx_now,
        "tnx_chg252": tnx_chg252,
        "spy_dist": spy_dist,
        "spy_ret126": spy_ret126,
        "vol_z": vol_z,
        "eq_budget": eq_budget,
        "def_budget": def_budget,
        "weights": weights,
    }


def run_strategy_engine(
    prices: pd.DataFrame,
    spy_vol: pd.Series,
    tnx: pd.Series,
    use_macro: bool = True,
    use_egg: bool = True,
    state_triggered: bool = True,
    cost_bps: float = BASE_COST_BPS,
    check_months: tuple[int, ...] = tuple(range(1, 13)),
) -> dict:
    indicators = precompute_causal_indicators(prices, spy_vol, tnx)
    dates = prices.index
    n_days = len(dates)
    start_idx = 260

    # Strictly causal schedule: first trading day of check months
    sig_indices = [
        i for i in range(start_idx, n_days)
        if dates[i].month in check_months and dates[i].month != dates[i - 1].month
    ]
    if len(sig_indices) < 2:
        raise RuntimeError("Insufficient history for rebalancing.")

    first_sig = sig_indices[0]
    first_exec = first_sig + 1
    oos_start = first_sig + 2
    if oos_start >= n_days:
        raise RuntimeError("Insufficient history after first execution.")

    asset_rets = prices[PORTFOLIO_TICKERS].pct_change().fillna(0.0)
    exec_map = {sig + 1: sig for sig in sig_indices if sig + 1 < n_days}

    init_diag = classify_kostolany_state(first_sig, prices, tnx, indicators, use_macro, use_egg)
    w = np.array([init_diag["weights"][tk] for tk in PORTFOLIO_TICKERS], dtype=float)
    active_regime = init_diag["regime"]
    active_rate_rising = init_diag["rate_rising"]

    rebal_records = [
        {
            "signal_date": dates[first_sig].strftime("%Y-%m-%d"),
            "exec_date": dates[first_exec].strftime("%Y-%m-%d"),
            "regime": active_regime,
            "macro_score": init_diag["macro_score"],
            "vol_z": init_diag["vol_z"],
            "traded": True,
            "reason": "INIT",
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

        if i in exec_map:
            sig_idx = exec_map[i]
            diag = classify_kostolany_state(sig_idx, prices, tnx, indicators, use_macro, use_egg)
            target_w = np.array([diag["weights"][tk] for tk in PORTFOLIO_TICKERS], dtype=float)
            max_diff = float(np.max(np.abs(target_w - w)))

            regime_changed = diag["regime"] != active_regime
            def_rate_changed = (diag["def_budget"] > 0.0) and (diag["rate_rising"] != active_rate_rising)
            drift_trigger = max_diff >= 0.12

            if (not state_triggered) or regime_changed or def_rate_changed or drift_trigger:
                gross_trade = float(np.sum(np.abs(target_w - w)))
                one_way_to = 0.5 * gross_trade
                cost = gross_trade * (cost_bps / 10000.0)
                r_i = (1.0 + r_i) * (1.0 - cost) - 1.0
                w = target_w.copy()
                active_regime = diag["regime"]
                active_rate_rising = diag["rate_rising"]
                traded = True
                reason = "REGIME" if regime_changed else ("RATE" if def_rate_changed else ("DRIFT" if state_triggered else "SCHED"))
                total_one_way_to += one_way_to
            else:
                one_way_to = 0.0
                traded = False
                reason = "HOLD"

            rebal_records.append(
                {
                    "signal_date": dates[sig_idx].strftime("%Y-%m-%d"),
                    "exec_date": dates[i].strftime("%Y-%m-%d"),
                    "regime": diag["regime"],
                    "macro_score": diag["macro_score"],
                    "vol_z": diag["vol_z"],
                    "traded": traded,
                    "reason": reason,
                    "turnover": one_way_to,
                    "weights": {tk: float(w[k]) for k, tk in enumerate(PORTFOLIO_TICKERS)},
                }
            )

        daily_ret_vals.append(r_i)
        daily_ret_dates.append(dates[i])

    daily_ret = pd.Series(daily_ret_vals, index=pd.DatetimeIndex(daily_ret_dates), name="Kostolany_v2")
    equity = (1.0 + daily_ret).cumprod()
    years = len(daily_ret) / 252.0
    annual_turnover = (total_one_way_to / years) if years > 0 else 0.0

    latest_diag = classify_kostolany_state(n_days - 1, prices, tnx, indicators, use_macro, use_egg)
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
    years = len(daily_ret) / 252.0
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

    return {
        "passed": ret_match and rebal_match,
        "cut_date": cut_date,
        "checked_days": len(r_tr),
        "checked_rebals": len(trunc_rebals),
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
    hk = 0.5 * (mean_ann / var_ann) if var_ann > 1e-12 else 0.0
    return {"recommended_pct": float(np.clip(hk, 0.0, 1.0)) * 100.0}


def update_sealed_log(rebal_records: list[dict], log_path: str = SEALED_LOG_PATH) -> pd.DataFrame:
    cols = ["signal_date", "exec_date", "regime", "macro_score", "vol_z", "reason", "turnover_pct"] + [
        f"w_{tk}" for tk in PORTFOLIO_TICKERS
    ]
    if os.path.exists(log_path):
        existing = pd.read_csv(log_path)
        if list(existing.columns) != cols:
            existing = pd.DataFrame(columns=cols)
            existing_dates = set()
        else:
            existing_dates = set(existing["signal_date"].astype(str).tolist())
    else:
        existing = pd.DataFrame(columns=cols)
        existing_dates = set()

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
                "reason": rec["reason"],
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
        ("A1", 104, 124, "A1 상승조정", "100% 매수"),
        ("A2", 104, 66, "A2 상승동행", "90% 보유"),
        ("A3", 210, 26, "A3 상승과장", "65% 경계"),
        ("B1", 316, 66, "B1 하강조정", "20% 방어"),
        ("B2", 316, 124, "B2 하강동행", "50% 관망"),
        ("B3", 210, 162, "B3 하강과장", "85% 역발상"),
    ]
    boxes = []
    for code, cx, cy, title, sub in nodes:
        is_act = code == active_regime
        fill = "#1f354d" if is_act else "#202020"
        stroke = "#58a6ff" if is_act else "#333a45"
        tcol = "#58a6ff" if is_act else "#c9d1d9"
        scol = "#e6e6e6" if is_act else "#8b949e"
        sw = "2" if is_act else "1.2"
        boxes.append(
            f'<g>'
            f'<rect x="{cx - 56}" y="{cy - 16}" width="112" height="32" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
            f'<text x="{cx}" y="{cy - 1}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{tcol}">{title}</text>'
            f'<text x="{cx}" y="{cy + 11}" text-anchor="middle" font-size="9" fill="{scol}">{sub}</text>'
            f'</g>'
        )
    return f"""
    <svg viewBox="0 0 420 188" width="100%" height="168" style="display:block;max-width:410px;margin:0 auto;">
      <ellipse cx="210" cy="94" rx="114" ry="66" fill="none" stroke="#3b434f" stroke-width="1.6" stroke-dasharray="4,4"/>
      <text x="210" y="90" text-anchor="middle" font-size="11" font-weight="700" fill="#c9d1d9">코스톨라니의 달걀</text>
      <text x="210" y="106" text-anchor="middle" font-size="9.5" fill="#8b949e">현재 국면: {active_regime}</text>
      {''.join(boxes)}
    </svg>
    """


def build_equity_svg(eq_k: pd.Series, eq_spy: pd.Series, eq_6040: pd.Series) -> str:
    step = max(1, len(eq_k) // 220)
    idx = eq_k.index[::step]
    if eq_k.index[-1] not in idx:
        idx = idx.append(pd.DatetimeIndex([eq_k.index[-1]]))

    s1 = eq_k.reindex(idx).values
    s2 = eq_spy.reindex(idx).values
    s3 = eq_6040.reindex(idx).values

    W, H = 760, 146
    pl, pr, pt, pb = 46, 14, 10, 20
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
            f'<line x1="{pl}" y1="{y:.1f}" x2="{W - pr}" y2="{y:.1f}" stroke="#262626" stroke-width="1"/>'
            f'<text x="{pl - 6}" y="{y + 3:.1f}" text-anchor="end" font-size="9.5" fill="#8b949e">{val:.1f}x</text>'
        )

    x_labels = []
    for k in np.linspace(0, n - 1, 6, dtype=int):
        x = pl + (pw * k / max(1, n - 1))
        lbl = idx[k].strftime("%Y-%m")
        x_labels.append(f'<text x="{x:.1f}" y="{H - 5}" text-anchor="middle" font-size="9.5" fill="#8b949e">{lbl}</text>')

    return f"""
    <svg viewBox="0 0 {W} {H}" width="100%" style="display:block;height:auto;">
      {''.join(grid_lines)}
      {''.join(x_labels)}
      <polyline fill="none" stroke="#8b949e" stroke-width="1.4" stroke-dasharray="4,3" points="{to_points(s3)}"/>
      <polyline fill="none" stroke="#e3b341" stroke-width="1.6" points="{to_points(s2)}"/>
      <polyline fill="none" stroke="#58a6ff" stroke-width="2.2" points="{to_points(s1)}"/>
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

    wt_rows = []
    for tk in PORTFOLIO_TICKERS:
        name, role, kr_etf = ASSET_META[tk]
        short_name = name.split("(")[0].strip()
        short_role = role.split("·")[-1].strip()
        tgt_pct = diag["weights"][tk] * 100.0
        held_pct = diag["live_held_weights"][tk] * 100.0
        diff_pp = tgt_pct - held_pct
        diff_cls = "pos" if diff_pp > 0.5 else ("neg" if diff_pp < -0.5 else "muted")
        wt_rows.append(
            f"<tr>"
            f"<td class='nowrap'><b>{tk}</b> <span class='muted'>{html.escape(short_name)}</span></td>"
            f"<td class='nowrap'><span class='role-tag'>{html.escape(short_role)}</span></td>"
            f"<td class='num'><b>{held_pct:.1f}%</b></td>"
            f"<td class='num'>{tgt_pct:.1f}%</td>"
            f"<td class='num {diff_cls}'>{diff_pp:+.1f}%p</td>"
            f"<td class='clip'>{html.escape(kr_etf)}</td>"
            f"</tr>"
        )

    sealed_rows = []
    for _, r in sealed_df.tail(4).iloc[::-1].iterrows():
        top_w = ", ".join(
            f"{tk} {float(r[f'w_{tk}']):.0f}%"
            for tk in PORTFOLIO_TICKERS
            if float(r[f"w_{tk}"]) >= 5.0
        )
        sealed_rows.append(
            f"<tr>"
            f"<td class='nowrap'>{r['signal_date']}</td>"
            f"<td class='nowrap'>{r['exec_date']}</td>"
            f"<td class='nowrap'><b class='ok'>{r['regime']}</b></td>"
            f"<td class='num'>{float(r['macro_score']):+.2f}</td>"
            f"<td class='num'>{float(r['vol_z']):+.2f}</td>"
            f"<td class='nowrap'>{r['reason']}</td>"
            f"<td class='clip muted'>{html.escape(top_w)}</td>"
            f"</tr>"
        )

    def fmt_m_row(label: str, m: dict, hl: bool = False) -> str:
        tr_cls = " class='hl'" if hl else ""
        return (
            f"<tr{tr_cls}>"
            f"<td class='nowrap'>{html.escape(label)}</td>"
            f"<td class='num'><b>{m['cagr']*100:.2f}%</b></td>"
            f"<td class='num'>{m['vol']*100:.2f}%</td>"
            f"<td class='num ok'>{m['sharpe']:.2f}</td>"
            f"<td class='num'>{m['sortino']:.2f}</td>"
            f"<td class='num neg'>{m['mdd']*100:.2f}%</td>"
            f"<td class='num'>{m['mdd_days']}일 ({m['mdd_months']:.1f}m)</td>"
            f"<td class='num'>{m['calmar']:.2f}</td>"
            f"<td class='num'>{m['turnover']*100:.1f}%</td>"
            f"</tr>"
        )

    perf_rows = [
        fmt_m_row("Kostolany v2.0 (월 국면전환 · 10bps)", m_base, hl=True),
        fmt_m_row("Benchmark: SPY Buy & Hold", m_spy),
        fmt_m_row("Benchmark: 60/40 (SPY/IEF)", m_6040),
    ]
    ablation_html = [fmt_m_row(lbl, m) for lbl, m in ablation_rows[1:]]

    yearly_html = []
    for yr, r in yearly_df.tail(8).iloc[::-1].iterrows():
        k_cls = "pos" if r["Kostolany"] >= 0 else "neg"
        a_cls = "pos" if r["Alpha_vs_SPY"] >= 0 else "neg"
        yearly_html.append(
            f"<tr>"
            f"<td><b>{yr}</b></td>"
            f"<td class='num {k_cls}'>{r['Kostolany']*100:+.1f}%</td>"
            f"<td class='num'>{r['SPY']*100:+.1f}%</td>"
            f"<td class='num'>{r['BM6040']*100:+.1f}%</td>"
            f"<td class='num {a_cls}'>{r['Alpha_vs_SPY']*100:+.1f}%p</td>"
            f"</tr>"
        )

    if outliers:
        outlier_html = "".join(
            f"<tr><td>{o['date']}</td><td><b>{o['ticker']}</b></td>"
            f"<td class='num'>{o['ret_pct']:+.2f}%</td><td class='num neg'>{o['z_score']:+.2f}σ</td></tr>"
            for o in outliers[:5]
        )
    else:
        outlier_html = "<tr><td colspan='4' class='muted'>최근 60거래일 내 4σ 초과 이상치 없음 (정상)</td></tr>"

    la_cls = "pill ok" if lookahead["passed"] else "pill danger"
    la_text = "PASS" if lookahead["passed"] else "FAIL"
    out_cls = "pill ok" if not outliers else "pill warn"
    out_text = "정상 (0건)" if not outliers else f"점검 필요 ({len(outliers)}건)"
    hk_cls = "pill danger" if half_kelly["recommended_pct"] <= 5.0 else "pill"

    credit_txt = "확장" if diag["credit_ok"] else "경색"
    rate_txt = "급등충격" if diag["rate_shock"] else ("상승" if diag["rate_rising"] else "안정")

    oos_start_str = base_res["daily_ret"].index[0].strftime("%Y-%m-%d")
    oos_end_str = base_res["daily_ret"].index[-1].strftime("%Y-%m-%d")
    egg_svg = build_egg_svg(diag["regime"])
    eq_svg = build_equity_svg(m_base["equity"], m_spy["equity"], m_6040["equity"])

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Kostolany Quant Portfolio v2.0</title>
<style>
  :root {{ color-scheme: dark; }}
  * {{ box-sizing:border-box; margin:0; padding:0; }}
  html, body {{
    background:#191919; color:#e6e6e6;
    font-family:-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans KR',sans-serif;
    font-size:11px; padding:3px; overflow-x:hidden;
    scrollbar-width:thin; scrollbar-color:#2e2e2e #191919;
  }}
  ::-webkit-scrollbar {{ width:5px; height:5px; }}
  ::-webkit-scrollbar-track {{ background:#191919; }}
  ::-webkit-scrollbar-thumb {{ background:#2e2e2e; border-radius:3px; }}
  .shell {{ background:#202020; border:1px solid #2e2e2e; border-radius:10px; padding:8px 10px; }}
  .head {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:4px; margin-bottom:5px; }}
  .head h1 {{ font-size:13.5px; font-weight:700; color:#f3f3f3; letter-spacing:-0.01em; }}
  .meta {{ font-size:10px; color:#8b949e; }}
  .top-bar {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px; margin-bottom:7px; }}
  .diag-bar {{ display:flex; flex-wrap:wrap; gap:5px; }}
  .pill {{ font-size:9.5px; padding:2px 7px; border-radius:5px; background:#191919; border:1px solid #2e2e2e; color:#c9d1d9; white-space:nowrap; }}
  .pill.ok {{ border-color:#244a34; background:#16261d; color:#3fb950; font-weight:600; }}
  .pill.info {{ border-color:#23466d; background:#1f354d; color:#58a6ff; font-weight:600; }}
  .pill.warn {{ border-color:#4c3f1d; background:#262115; color:#e3b341; font-weight:600; }}
  .pill.danger {{ border-color:#5a2626; background:#2b1818; color:#ff7b72; font-weight:600; }}
  .tabs {{ display:inline-flex; gap:4px; background:#161616; padding:2px; border-radius:6px; border:1px solid #2e2e2e; }}
  .tab-btn {{
    border:none; background:transparent; color:#8b949e; font-size:10px; font-weight:700;
    padding:3px 10px; border-radius:4px; cursor:pointer;
  }}
  .tab-btn.active {{ background:#1f354d; color:#58a6ff; }}
  .tab-btn:hover:not(.active) {{ color:#e6e6e6; }}
  .tab-pane {{ display:none; }}
  .tab-pane.active {{ display:block; }}
  .grid-4 {{ display:grid; grid-template-columns:repeat(4, minmax(0, 1fr)); gap:6px; margin-bottom:7px; }}
  .grid-2 {{ display:grid; grid-template-columns:0.84fr 1.16fr; gap:7px; margin-bottom:7px; }}
  .grid-2-eq {{ display:grid; grid-template-columns:1fr 1fr; gap:7px; }}
  .panel {{ background:#191919; border:1px solid #2c2c2c; border-radius:8px; padding:6px 8px; }}
  .panel h2 {{ font-size:11px; font-weight:700; color:#c9d1d9; margin-bottom:5px; display:flex; justify-content:space-between; align-items:center; }}
  .kpi-lbl {{ font-size:9.5px; color:#8b949e; margin-bottom:2px; }}
  .kpi-val {{ font-size:15px; font-weight:800; color:#f3f3f3; letter-spacing:-0.02em; }}
  .kpi-sub {{ font-size:9.5px; color:#8b949e; margin-top:2px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
  table {{ width:100%; border-collapse:collapse; font-size:10px; }}
  th, td {{ padding:3.5px 5px; border-bottom:1px solid #262626; text-align:left; font-variant-numeric:tabular-nums; line-height:1.25; }}
  th {{ color:#8b949e; font-weight:600; background:#1d1d1d; font-size:9.5px; white-space:nowrap; }}
  tr.hl {{ background:#1b2838; }}
  .num {{ text-align:right; white-space:nowrap; }}
  .nowrap {{ white-space:nowrap; }}
  .ok {{ color:#58a6ff; font-weight:700; }}
  .pos {{ color:#3fb950; font-weight:700; }}
  .neg {{ color:#ff7b72; font-weight:700; }}
  .muted {{ color:#8b949e; }}
  .role-tag {{ display:inline-block; padding:1px 5px; border-radius:4px; background:#252525; color:#c9d1d9; font-size:9.5px; white-space:nowrap; }}
  .clip {{ max-width:210px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
  .sub-note {{ margin-top:5px; font-size:9.5px; color:#8b949e; line-height:1.4; }}
  .legend {{ display:flex; gap:12px; font-size:9.5px; color:#c9d1d9; }}
  .dot {{ display:inline-block; width:10px; height:2.5px; vertical-align:middle; margin-right:4px; }}
  @media (max-width: 780px) {{
    .grid-4 {{ grid-template-columns:repeat(2, 1fr); }}
    .grid-2, .grid-2-eq {{ grid-template-columns:1fr; }}
  }}
</style>
</head>
<body>
<div class="shell">
  <div class="head">
    <h1>🥚 Kostolany Quant Portfolio v2.0 (미국 복리 집중 · 달걀 6국면 · 국면전환 매매 · 10bps)</h1>
    <div class="meta">기준일: {diag['date']} | OOS: {oos_start_str} – {oos_end_str} | Updated: {updated_at}</div>
  </div>

  <div class="top-bar">
    <div class="diag-bar">
      <span class="{la_cls}">선행편향: {la_text}</span>
      <span class="pill info">달걀: {diag['regime_label']} ({diag['action']})</span>
      <span class="{out_cls}">4σ 점검: {out_text}</span>
      <span class="{hk_cls}">6M Half-Kelly: {half_kelly['recommended_pct']:.0f}%</span>
      <span class="pill">직전 점검: {last_rebal['exec_date']} ({last_rebal['reason']})</span>
    </div>
    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab('live', this)">실전 운용</button>
      <button class="tab-btn" onclick="switchTab('verify', this)">백테스트 · 검증</button>
    </div>
  </div>

  <!-- TAB 1: LIVE OPERATIONS -->
  <div id="pane-live" class="tab-pane active">
    <div class="grid-4">
      <div class="panel">
        <div class="kpi-lbl">거시 유동성 (돈)</div>
        <div class="kpi-val">{diag['macro_score']:+.2f}</div>
        <div class="kpi-sub">신용 {credit_txt} · 10Y {diag['tnx_now']:.2f}% ({rate_txt}, YoY {diag['tnx_chg252']:+.2f}%p)</div>
      </div>
      <div class="panel">
        <div class="kpi-lbl">달걀 · 수급 진단 (심리)</div>
        <div class="kpi-val">{diag['regime']} · {diag['action']}</div>
        <div class="kpi-sub">SPY 200D {diag['spy_dist']*100:+.1f}% · 거래량Z {diag['vol_z']:+.2f}</div>
      </div>
      <div class="panel">
        <div class="kpi-lbl">목표 자산군 배분</div>
        <div class="kpi-val">주식 {diag['eq_budget']*100:.0f}%</div>
        <div class="kpi-sub">방어(채권·현금) {diag['def_budget']*100:.0f}%</div>
      </div>
      <div class="panel">
        <div class="kpi-lbl">OOS 성과 (10bps)</div>
        <div class="kpi-val">CAGR {m_base['cagr']*100:.1f}%</div>
        <div class="kpi-sub">Sharpe {m_base['sharpe']:.2f} · MDD {m_base['mdd']*100:.1f}%</div>
      </div>
    </div>

    <div class="grid-2">
      <div class="panel">
        <h2>1. 코스톨라니의 달걀 현재 위치</h2>
        {egg_svg}
        <div class="sub-note">
          <b>진단:</b> {html.escape(diag['desc'])}<br>
          <b>4G 원칙:</b> 무레버리지(1.0x) · 국면 전환 시에만 매매 · 손절매 금지
        </div>
      </div>
      <div class="panel">
        <h2>2. 포트폴리오 비중 &amp; 국내 ISA 대체 ETF <span class="meta">현재 보유 vs 오늘 목표</span></h2>
        <table>
          <thead>
            <tr>
              <th>자산</th><th>역할</th><th class="num">보유</th><th class="num">목표</th><th class="num">괴리</th><th>국내 대체 ETF (환노출)</th>
            </tr>
          </thead>
          <tbody>{''.join(wt_rows)}</tbody>
        </table>
      </div>
    </div>

    <div class="panel">
      <h2>3. 월간 실전 봉인 로그 (최근 4건 · quant_kostolany_signals_log.csv)</h2>
      <table>
        <thead>
          <tr><th>시그널일</th><th>체결일</th><th>국면</th><th class="num">유동성</th><th class="num">거래량Z</th><th>트리거</th><th>주요 비중 (5% 이상)</th></tr>
        </thead>
        <tbody>{''.join(sealed_rows)}</tbody>
      </table>
    </div>
  </div>

  <!-- TAB 2: BACKTEST & VALIDATION -->
  <div id="pane-verify" class="tab-pane">
    <div class="panel" style="margin-bottom:7px;">
      <h2>
        <span>1. 누적 수익 곡선 (OOS: {oos_start_str} – {oos_end_str})</span>
        <span class="legend">
          <span><span class="dot" style="background:#58a6ff;"></span><b>Kostolany v2.0</b></span>
          <span><span class="dot" style="background:#e3b341;"></span>SPY</span>
          <span><span class="dot" style="background:#8b949e;"></span>60/40</span>
        </span>
      </h2>
      {eq_svg}
    </div>

    <div class="panel" style="margin-bottom:7px;">
      <h2>2. 벤치마크 &amp; 레이어 제거(Ablation) · 비용 스트레스 OOS 성과</h2>
      <table>
        <thead>
          <tr><th>전략 / 실험 케이스</th><th class="num">CAGR</th><th class="num">변동성</th><th class="num">Sharpe</th><th class="num">Sortino</th><th class="num">MDD</th><th class="num">MDD 회복</th><th class="num">Calmar</th><th class="num">회전율</th></tr>
        </thead>
        <tbody>{''.join(perf_rows + ablation_html)}</tbody>
      </table>
    </div>

    <div class="grid-2-eq">
      <div class="panel">
        <h2>3. 연도별 수익률 비교 (최근 8개년)</h2>
        <table>
          <thead><tr><th>연도</th><th class="num">Kostolany</th><th class="num">SPY</th><th class="num">60/40</th><th class="num">vs SPY</th></tr></thead>
          <tbody>{''.join(yearly_html)}</tbody>
        </table>
      </div>
      <div class="panel">
        <h2>4. 무결성 감사 (선행편향 · 4σ 이상치)</h2>
        <div class="sub-note" style="margin-top:0;margin-bottom:5px;">
          • <b>절단 테스트:</b> {lookahead['cut_date']} 기준 60일 절단 ({lookahead['checked_days']}일 / {lookahead['checked_rebals']}회 → <b class="{'pos' if lookahead['passed'] else 'neg'}">{la_text}</b>)<br>
          • <b>체결 규칙:</b> i일 종가 시그널 → i+1일 체결(10bps) → i+2일 반영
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
    print("[KOSTOLANY v2.0] Downloading market data...")
    prices, spy_vol, tnx = fetch_market_data()
    rf_ret = prices["SHY"].pct_change().fillna(0.0)

    print("[KOSTOLANY v2.0] Running baseline engine...")
    base_res = run_strategy_engine(
        prices, spy_vol, tnx, use_macro=True, use_egg=True, state_triggered=True, cost_bps=BASE_COST_BPS
    )
    m_base = calc_metrics(base_res["daily_ret"], rf_ret, base_res["annual_turnover"])

    oos_idx = base_res["daily_ret"].index
    spy_ret = prices["SPY"].pct_change().reindex(oos_idx).fillna(0.0)
    ief_ret = prices["IEF"].pct_change().reindex(oos_idx).fillna(0.0)
    bm6040_ret = 0.60 * spy_ret + 0.40 * ief_ret

    m_spy = calc_metrics(spy_ret, rf_ret, annual_turnover=0.0)
    m_6040 = calc_metrics(bm6040_ret, rf_ret, annual_turnover=0.05)

    print("[KOSTOLANY v2.0] Running ablation & stress tests...")
    res_20bps = run_strategy_engine(prices, spy_vol, tnx, cost_bps=20.0)
    res_always = run_strategy_engine(prices, spy_vol, tnx, state_triggered=False)
    res_nomacro = run_strategy_engine(prices, spy_vol, tnx, use_macro=False)
    res_noegg = run_strategy_engine(prices, spy_vol, tnx, use_egg=False)
    res_qtr = run_strategy_engine(prices, spy_vol, tnx, check_months=(1, 4, 7, 10))

    ablation_rows = [
        ("Baseline: Kostolany v2.0", m_base),
        ("Stress: 편도 20bps 거래비용 스트레스", calc_metrics(res_20bps["daily_ret"], rf_ret, res_20bps["annual_turnover"])),
        ("Ablation: 매월 무조건 리밸런싱", calc_metrics(res_always["daily_ret"], rf_ret, res_always["annual_turnover"])),
        ("Ablation: 거시 유동성(돈) 레이어 제거", calc_metrics(res_nomacro["daily_ret"], rf_ret, res_nomacro["annual_turnover"])),
        ("Ablation: 달걀(주가×거래량) 레이어 제거", calc_metrics(res_noegg["daily_ret"], rf_ret, res_noegg["annual_turnover"])),
        ("Variant: 분기(1·4·7·10월) 국면 점검", calc_metrics(res_qtr["daily_ret"], rf_ret, res_qtr["annual_turnover"])),
    ]

    yr_df = pd.DataFrame(
        {
            "Kostolany": base_res["daily_ret"],
            "SPY": spy_ret,
            "BM6040": bm6040_ret,
        }
    )
    yearly_df = yr_df.groupby(yr_df.index.year).apply(lambda x: (1.0 + x).prod() - 1.0)
    yearly_df["Alpha_vs_SPY"] = yearly_df["Kostolany"] - yearly_df["SPY"]

    print("[KOSTOLANY v2.0] Running lookahead truncation test & 4-sigma screening...")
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
        f"[KOSTOLANY v2.0] Done | Regime={base_res['latest_diag']['regime']} | "
        f"CAGR={m_base['cagr']*100:.2f}% | Sharpe={m_base['sharpe']:.2f} | "
        f"MDD={m_base['mdd']*100:.2f}% | Lookahead={'PASS' if lookahead['passed'] else 'FAIL'}"
    )


if __name__ == "__main__":
    main()
