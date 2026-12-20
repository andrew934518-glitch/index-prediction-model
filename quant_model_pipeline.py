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

RISK_ASSETS = ["SPY", "QQQ", "EWY", "EFA", "GLD", "TLT"]
SAFE_ASSET = "SHY"
ALL_ASSETS = RISK_ASSETS + [SAFE_ASSET]

ASSET_LABELS = {
    "SPY": "미국 대형주 (S&P 500)",
    "QQQ": "미국 기술주 (Nasdaq 100)",
    "EWY": "한국 주식 (MSCI Korea)",
    "EFA": "선진국 (미국 제외)",
    "GLD": "금 (인플레·지정학 헤지)",
    "TLT": "미국 장기국채 (20Y+)",
    "SHY": "미국 단기국채 (현금 대피)",
}

# 과적합 방지를 위해 경제적 근거가 명확한 6개 저차원 후보만 탐색
CANDIDATES = {
    "Fast_Top2": ((21, 63, 126), 2),
    "Fast_Top3": ((21, 63, 126), 3),
    "Bal_Top2": ((63, 126, 189), 2),
    "Bal_Top3": ((63, 126, 189), 3),
    "Slow_Top2": ((63, 126, 252), 2),
    "Slow_Top3": ((63, 126, 252), 3),
}

# 실전 로그 및 목표 비중 기준 모드 ("Adaptive" | "Ensemble_Top3" | "Ensemble_All6")
# v2.1 OOS 검증 결과를 확인한 뒤 전환할 때 이 1줄만 변경하세요.
PRIMARY_MODE = "Adaptive"

WARMUP_DAYS = 252       # 최대 룩백 12개월 확보
INNER_DAYS = 756        # 자동 선택용 롤링 백테스트 창 (3년)
COST_BPS = 10.0         # 편도 거래비용 + 슬리피지 10bps (매수·매도 양측 각각 차감)
LOOKAHEAD_CUTOFF = 60   # 선행 편향 절단 테스트 기준일 수 (최근 60거래일)
KELLY_WINDOW = 126      # 모델 리스크 모니터용 트레일링 6개월 (126거래일)


def is_us_closed() -> tuple[bool, datetime.date]:
    now_us = datetime.now(TZ_US)
    closed = (now_us.hour > 16) or (now_us.hour == 16 and now_us.minute >= 15)
    return closed, now_us.date()


def fetch_prices(period: str = "12y") -> pd.DataFrame:
    closed, today_us = is_us_closed()
    series_map = {}
    for sym in ALL_ASSETS:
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
        series_map[sym] = s
    px = pd.DataFrame(series_map).dropna().sort_index()
    return px


def compute_target_weights(
    px_hist: pd.DataFrame,
    lookbacks: tuple[int, ...],
    top_k: int,
    use_inv_vol: bool = True,
    use_abs_mom: bool = True,
) -> dict[str, float]:
    mom = {}
    for sym in ALL_ASSETS:
        s = px_hist[sym]
        mom[sym] = float(np.mean([s.iloc[-1] / s.iloc[-1 - lb] - 1.0 for lb in lookbacks]))

    safe_mom = mom[SAFE_ASSET]
    ranked = sorted(RISK_ASSETS, key=lambda x: mom[x], reverse=True)
    selected = ranked[:top_k]
    passed = [sym for sym in selected if (not use_abs_mom or mom[sym] > safe_mom)]
    failed_cnt = top_k - len(passed)

    weights = {sym: 0.0 for sym in ALL_ASSETS}
    weights[SAFE_ASSET] = failed_cnt / top_k

    if passed:
        risk_budget = len(passed) / top_k
        if use_inv_vol:
            rets60 = px_hist[passed].pct_change().iloc[-60:]
            vols = rets60.std().replace(0, np.nan).fillna(0.01)
            inv_v = 1.0 / vols
            for sym in passed:
                weights[sym] = float(risk_budget * inv_v[sym] / inv_v.sum())
        else:
            eq_w = risk_budget / len(passed)
            for sym in passed:
                weights[sym] = float(eq_w)

    total = sum(weights.values())
    if total > 0:
        weights = {k: v / total for k, v in weights.items()}
    return weights


def average_weights(weight_list: list[dict[str, float]]) -> dict[str, float]:
    if not weight_list:
        return {sym: (1.0 if sym == SAFE_ASSET else 0.0) for sym in ALL_ASSETS}
    out = {sym: float(np.mean([w.get(sym, 0.0) for w in weight_list])) for sym in ALL_ASSETS}
    total = sum(out.values())
    if total > 0:
        out = {k: v / total for k, v in out.items()}
    return out


def simulate_portfolio(
    daily_ret: pd.DataFrame,
    exec_map: dict[int, dict[str, float]],
    cost_bps: float = COST_BPS,
    band_threshold: float = 0.0,
) -> tuple[pd.Series, pd.Series]:
    n = len(daily_ret)
    cols = ALL_ASSETS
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
                    moved_target_sum = float(target[moved].sum())
                    if moved_target_sum > 0.0 and avail >= 0.0:
                        eff_target[moved] = target[moved] * (avail / moved_target_sum)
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


def score_inner_window(r: pd.Series) -> float:
    if len(r) < 120 or r.std() == 0:
        return -99.0
    sharpe = float((r.mean() / r.std()) * np.sqrt(252))
    eq = (1.0 + r).cumprod()
    cagr = float(eq.iloc[-1] ** (252 / len(r)) - 1.0)
    mdd = abs(float((eq / eq.cummax() - 1.0).min()))
    calmar = float(np.clip(cagr / max(mdd, 0.03), -3.0, 4.0))
    return sharpe + 0.25 * calmar


def calc_mdd_duration(eq: pd.Series) -> tuple[int, int]:
    """전고점(High Watermark) 회복까지 걸린 최대 거래일 수와 현재 낙폭 지속 일수를 반환."""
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
        "drawdown": (eq / eq.cummax() - 1.0) * 100.0,
    }


def run_strategy_engine(
    px: pd.DataFrame,
    use_inv_vol: bool = True,
    use_abs_mom: bool = True,
    cost_bps: float = COST_BPS,
    band_threshold: float = 0.0,
) -> dict:
    daily_ret = px.pct_change().fillna(0.0)
    rebal_indices = [
        i for i in range(WARMUP_DAYS, len(px) - 2)
        if px.index[i].month != px.index[i + 1].month
    ]

    cand_rets = {}
    cand_to = {}
    cand_wmaps = {}
    for name, (lbs, top_k) in CANDIDATES.items():
        wmap = {}
        exec_map = {}
        for i in rebal_indices:
            w = compute_target_weights(
                px.iloc[: i + 1], lbs, top_k,
                use_inv_vol=use_inv_vol,
                use_abs_mom=use_abs_mom,
            )
            wmap[i] = w
            exec_map[i + 1] = w
        r_s, to_s = simulate_portfolio(
            daily_ret, exec_map, cost_bps=cost_bps, band_threshold=band_threshold
        )
        cand_rets[name] = r_s
        cand_to[name] = to_s
        cand_wmaps[name] = wmap

    nested_rebals = [i for i in rebal_indices if i >= WARMUP_DAYS + INNER_DAYS]
    if not nested_rebals:
        raise RuntimeError("Insufficient history for nested walk-forward window.")

    adaptive_exec = {}
    ens_all6_exec = {}
    ens_top3_exec = {}

    adaptive_models_by_date = {}
    adaptive_w_by_date = {}
    ens_all6_w_by_date = {}
    ens_top3_w_by_date = {}

    for i in nested_rebals:
        d = px.index[i]
        scores = {
            name: score_inner_window(cand_rets[name].iloc[i - INNER_DAYS + 1 : i + 1])
            for name in CANDIDATES
        }
        ranked_names = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        best_name = ranked_names[0]
        top3_names = ranked_names[:3]

        w_adap = cand_wmaps[best_name][i]
        w_ens6 = average_weights([cand_wmaps[n][i] for n in CANDIDATES])
        w_ens3 = average_weights([cand_wmaps[n][i] for n in top3_names])

        adaptive_exec[i + 1] = w_adap
        ens_all6_exec[i + 1] = w_ens6
        ens_top3_exec[i + 1] = w_ens3

        adaptive_models_by_date[d] = best_name
        adaptive_w_by_date[d] = w_adap
        ens_all6_w_by_date[d] = w_ens6
        ens_top3_w_by_date[d] = w_ens3

    adap_r, adap_to = simulate_portfolio(
        daily_ret, adaptive_exec, cost_bps=cost_bps, band_threshold=band_threshold
    )
    ens6_r, ens6_to = simulate_portfolio(
        daily_ret, ens_all6_exec, cost_bps=cost_bps, band_threshold=band_threshold
    )
    ens3_r, ens3_to = simulate_portfolio(
        daily_ret, ens_top3_exec, cost_bps=cost_bps, band_threshold=band_threshold
    )

    return {
        "daily_ret": daily_ret,
        "rebal_indices": rebal_indices,
        "nested_rebals": nested_rebals,
        "oos_start": nested_rebals[0] + 2,
        "cand_rets": cand_rets,
        "cand_to": cand_to,
        "cand_wmaps": cand_wmaps,
        "adap_r": adap_r,
        "adap_to": adap_to,
        "ens6_r": ens6_r,
        "ens6_to": ens6_to,
        "ens3_r": ens3_r,
        "ens3_to": ens3_to,
        "adaptive_models_by_date": adaptive_models_by_date,
        "adaptive_w_by_date": adaptive_w_by_date,
        "ens_all6_w_by_date": ens_all6_w_by_date,
        "ens_top3_w_by_date": ens_top3_w_by_date,
    }


def verify_no_lookahead(px: pd.DataFrame, full_res: dict, cutoff: int = LOOKAHEAD_CUTOFF) -> dict:
    """Truncated Data Test: 최근 N일 절단 후 포지션·수익률 100% 일치 검증."""
    if len(px) <= WARMUP_DAYS + INNER_DAYS + cutoff + 30:
        return {"passed": False, "detail": "데이터 부족으로 미실행"}

    px_trunc = px.iloc[:-cutoff].copy()
    trunc_res = run_strategy_engine(px_trunc)

    safe_cut_date = px_trunc.index[-3]
    common_dates = [d for d in trunc_res["adaptive_models_by_date"] if d <= safe_cut_date]
    if not common_dates:
        return {"passed": False, "detail": "공통 리밸런싱 구간 없음"}

    model_mismatch = 0
    max_w_diff = 0.0
    for d in common_dates:
        if full_res["adaptive_models_by_date"].get(d) != trunc_res["adaptive_models_by_date"].get(d):
            model_mismatch += 1
        for key in ("adaptive_w_by_date", "ens_all6_w_by_date", "ens_top3_w_by_date"):
            wf = full_res[key].get(d, {})
            wt = trunc_res[key].get(d, {})
            for sym in ALL_ASSETS:
                max_w_diff = max(max_w_diff, abs(wf.get(sym, 0.0) - wt.get(sym, 0.0)))

    ret_end = px_trunc.index[-2]
    oos_dt = px.index[full_res["oos_start"]]
    max_r_diff = 0.0
    for r_key in ("adap_r", "ens6_r", "ens3_r"):
        s_full = full_res[r_key].loc[oos_dt:ret_end]
        s_trunc = trunc_res[r_key].loc[oos_dt:ret_end]
        if len(s_full) != len(s_trunc):
            return {"passed": False, "detail": f"{r_key} 길이 불일치"}
        max_r_diff = max(max_r_diff, float(np.max(np.abs(s_full.values - s_trunc.values))))

    passed = (model_mismatch == 0) and (max_w_diff < 1e-12) and (max_r_diff < 1e-12)
    detail = (
        f"PASS ({cutoff}d 절단 · {len(common_dates)}회 리밸런싱 100% 일치)"
        if passed
        else f"FAIL (모델불일치 {model_mismatch}건 · 비중차 {max_w_diff:.2e} · 수익차 {max_r_diff:.2e})"
    )
    return {"passed": passed, "detail": detail}


def check_data_outliers(px: pd.DataFrame, z_thresh: float = 4.0, recent_days: int = 60) -> dict:
    """최근 구간 내 4σ 초과 일간 급변동 탐지."""
    rets = px.pct_change().dropna()
    mean = rets.mean()
    std = rets.std().replace(0, np.nan)
    z = (rets - mean) / std
    recent_z = z.iloc[-recent_days:]
    hits = []
    for sym in ALL_ASSETS:
        s = recent_z[sym].dropna()
        extreme = s[s.abs() > z_thresh]
        for dt, val in extreme.items():
            hits.append(f"{sym}({dt.strftime('%m-%d')}:{val:+.1f}σ)")
    return {"clean": len(hits) == 0, "count": len(hits), "hits": hits[:4]}


def calc_trailing_half_kelly(strat_r: pd.Series, safe_r: pd.Series, window: int = KELLY_WINDOW) -> dict:
    """모델 리스크 모니터: 최근 6개월 초과수익 기반 Half-Kelly (0~100% 캡)."""
    ex = (strat_r - safe_r).iloc[-window:]
    sd = float(ex.std())
    if len(ex) < 30 or sd < 1e-6:
        return {"label": "방어/현금 구간 (변동성 0)", "rec_pct": None, "sharpe_6m": 0.0, "cls": "warn"}
    ann_m = float(ex.mean() * 252.0)
    ann_var = float((sd ** 2) * 252.0)
    sharpe_6m = float((ex.mean() / sd) * np.sqrt(252.0))
    half_k = 0.5 * (ann_m / ann_var)
    rec_pct = float(np.clip(half_k, 0.0, 1.0) * 100.0)
    cls = "ok" if rec_pct >= 80.0 else ("warn" if rec_pct >= 30.0 else "danger")
    return {
        "label": f"권장투입 {rec_pct:.0f}% (6M 초과샤프 {sharpe_6m:+.2f})",
        "rec_pct": rec_pct,
        "sharpe_6m": sharpe_6m,
        "cls": cls,
    }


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


def update_signal_log(
    log_path: Path,
    px: pd.DataFrame,
    latest_rebal_date: str,
    live_date: str,
    live_model: str,
    live_weights: dict[str, float],
    rebal_model: str,
    rebal_weights: dict[str, float],
    now_str: str,
) -> pd.DataFrame:
    cols = [
        "rebalance_date", "selected_model", "target_weights", "eval_date",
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
            "selected_model": live_model,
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
                "selected_model": rebal_model,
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


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>중첩 워크포워드 멀티애셋 퀀트 모델 v2.1</title>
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
  .tabs { display: inline-flex; gap: 4px; background: #161616; padding: 2px; border-radius: 6px; border: 1px solid #2e2e2e; }
  .tab-btn {
    border: none; background: transparent; color: #8b949e; font-size: 10px; font-weight: 700;
    padding: 3px 9px; border-radius: 4px; cursor: pointer; transition: 0.15s;
  }
  .tab-btn.active { background: #1f354d; color: #58a6ff; }
  .tab-btn:hover:not(.active) { color: #e6e6e6; }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }
  .section-title { font-size: 11px; font-weight: 700; color: #c9d1d9; margin: 6px 0 3px; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
  .panel { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 6px 8px; }
  .badge { display: inline-block; padding: 1.5px 6px; border-radius: 999px; font-size: 9.5px; font-weight: 700; background: #1f354d; color: #58a6ff; }
  .w-row { display: flex; align-items: center; gap: 6px; margin: 3px 0; font-size: 10.5px; }
  .w-name { width: 145px; color: #c9d1d9; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .w-bar-bg { flex: 1; height: 6px; background: #262626; border-radius: 4px; overflow: hidden; }
  .w-bar { height: 100%; background: #58a6ff; border-radius: 4px; }
  .w-bar.safe { background: #e3b341; }
  .w-val { width: 42px; text-align: right; font-family: ui-monospace, Menlo, monospace; font-weight: 700; }
  table { width: 100%; border-collapse: collapse; font-size: 10px; }
  th, td { padding: 2px 5px; border-bottom: 1px solid #2a2a2a; text-align: left; font-variant-numeric: tabular-nums; line-height: 1.3; }
  th { color: #8b949e; font-weight: 600; }
  tr.hl { background: #1b2838; }
  tr.hl2 { background: #192620; }
  .ok { color: #58a6ff; font-weight: 700; }
  .pos { color: #3fb950; font-weight: 700; }
  .warn { color: #e3b341; font-weight: 700; }
  .danger { color: #ff7b72; font-weight: 700; }
  .sub-note { margin-top: 4px; font-size: 9.5px; color: #8b949e; line-height: 1.35; }
  .chart-box { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 6px; height: 145px; margin-top: 5px; }
  @media (max-width: 780px) { .grid-2 { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="card">
  <div class="head">
    <h2>멀티애셋 퀀트 TAA v2.1 (승자독식 vs 모델평균화 · 무결성 자동검증 · 1일 지연 · 편도 10bps)</h2>
    <div class="meta">OOS 검증: __OOS_PERIOD__ | 기준 종가일: __LIVE_DATE__ | Updated: __NOW_STR__</div>
  </div>

  <div class="top-bar">
    <div class="diag-bar">__DIAG_BADGES__</div>
    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab('tab-live', this)">실전 운용 (요약·비중·로그)</button>
      <button class="tab-btn" onclick="switchTab('tab-val', this)">v2.1 검증 (Ablation·연도별)</button>
    </div>
  </div>

  <div id="tab-live" class="tab-pane active">
    <div class="section-title" style="margin-top:2px;">1. 외표본(Nested OOS) 성과 비교 — 승자독식(Adaptive) vs 모델평균화(Ensemble) vs 고정·벤치마크</div>
    <table>
      <thead>
        <tr>
          <th>전략 구분</th><th>연복리(CAGR)</th><th>순샤프</th><th>최대낙폭(MDD)</th>
          <th>MDD 최대기간</th><th>칼마</th><th>월간 승률</th><th>손익비(PF)</th><th>연 회전율</th>
        </tr>
      </thead>
      <tbody>__PERF_ROWS__</tbody>
    </table>

    <div class="chart-box"><canvas id="eqChart"></canvas></div>

    <div class="grid-2" style="margin-top: 6px;">
      <div class="panel">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
          <span style="font-size:11px; font-weight:700;">2. 현재 목표 비중 (활성 모드: __PRIMARY_MODE__)</span>
          <span class="badge">기준: __LIVE_MODEL__</span>
        </div>
        __WEIGHT_BARS__
        <div class="sub-note">__ENS_COMPARE_TEXT__</div>
      </div>

      <div class="panel">
        <div style="font-size:11px; font-weight:700; margin-bottom:4px;">3. 최근 3년(Inner) 6개 후보 자동 채점 순위</div>
        <table>
          <thead><tr><th>후보 모델</th><th>룩백(일)</th><th>집중도</th><th>복합점수</th><th>3Y 샤프</th></tr></thead>
          <tbody>__CAND_ROWS__</tbody>
        </table>
      </div>
    </div>

    <div class="section-title">4. 유니버스 자산별 모멘텀·변동성 현황 (기준일: __LIVE_DATE__)</div>
    <table>
      <thead>
        <tr><th>티커</th><th>자산군</th><th>종가($)</th><th>1M 수익률</th><th>3M 수익률</th><th>6M 수익률</th><th>12M 수익률</th><th>60D 변동성</th><th>목표비중</th><th>Ens6 비중</th></tr>
      </thead>
      <tbody>__ASSET_ROWS__</tbody>
    </table>

    <div class="section-title">5. 실전 봉인 로그 및 사후 자동 검증 (최근 4건 · quant_signals_log.csv)</div>
    <table>
      <thead>
        <tr><th>기준일</th><th>선택 모델</th><th>봉인 비중</th><th>평가일</th><th>모델 수익률</th><th>SPY 수익률</th><th>초과수익</th><th>상태</th></tr>
      </thead>
      <tbody>__LOG_ROWS__</tbody>
    </table>
  </div>

  <div id="tab-val" class="tab-pane">
    <div class="grid-2" style="margin-top: 2px;">
      <div class="panel">
        <div style="font-size:11.5px; font-weight:700; margin-bottom:6px;">A. 레이어 제거(Ablation) 및 민감도 진단 (Ensemble_All6 기준 OOS)</div>
        <table>
          <thead><tr><th>변형 조건</th><th>CAGR</th><th>순샤프</th><th>MDD</th><th>MDD 기간</th><th>연 회전율</th></tr></thead>
          <tbody>__ABLATION_ROWS__</tbody>
        </table>
        <div class="sub-note">* 특정 레이어를 꺼도 OOS 순샤프가 유지되면 과적합 방지를 위해 단순화를 검토하세요.</div>
      </div>

      <div class="panel">
        <div style="font-size:11.5px; font-weight:700; margin-bottom:6px;">B. 연도별 OOS 수익률 및 기간 일관성 점검</div>
        <table>
          <thead><tr><th>연도</th><th>Adaptive</th><th>Ens_All6</th><th>Ens_Top3</th><th>Fixed</th><th>SPY</th></tr></thead>
          <tbody>__YEARLY_ROWS__</tbody>
        </table>
        <div class="sub-note">__CONSISTENCY_NOTE__</div>
      </div>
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
      { label: 'Adaptive (1위 승자독식)', data: chartData.adaptive, borderColor: '#58a6ff', borderWidth: 2, pointRadius: 0 },
      { label: 'Ensemble_All6 (6후보 평균)', data: chartData.ens6, borderColor: '#3fb950', borderWidth: 2.2, pointRadius: 0 },
      { label: 'Ensemble_Top3 (상위3 평균)', data: chartData.ens3, borderColor: '#bc8cff', borderWidth: 1.5, borderDash: [5, 3], pointRadius: 0 },
      { label: 'Fixed (고정 균형 Top3)', data: chartData.fixed, borderColor: '#79c0ff', borderWidth: 1.1, borderDash: [2, 3], pointRadius: 0 },
      { label: '60/40 (SPY+TLT)', data: chartData.b6040, borderColor: '#e3b341', borderWidth: 1.1, pointRadius: 0 },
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
    px = fetch_prices(period="12y")
    res = run_strategy_engine(px)
    daily_ret = res["daily_ret"]
    rebal_indices = res["rebal_indices"]
    nested_rebals = res["nested_rebals"]
    oos_start = res["oos_start"]
    oos_slice = slice(oos_start, None)

    # 1) 무결성 자동 검증: 선행 편향 절단 테스트 + 4σ 데이터 이상치 점검
    la_check = verify_no_lookahead(px, res, cutoff=LOOKAHEAD_CUTOFF)
    outlier_check = check_data_outliers(px, z_thresh=4.0, recent_days=60)

    # 2) 벤치마크 시뮬레이션
    b6040_w = {sym: (0.6 if sym == "SPY" else (0.4 if sym == "TLT" else 0.0)) for sym in ALL_ASSETS}
    b6040_exec = {i + 1: b6040_w for i in rebal_indices}
    b6040_r, b6040_to = simulate_portfolio(daily_ret, b6040_exec)

    # 3) 핵심 전략 OOS 지표 집계
    stats_list = [
        ("Adaptive (1위 승자독식 OOS)", calc_metrics(res["adap_r"].iloc[oos_slice], res["adap_to"].iloc[oos_slice]), "hl"),
        ("Ensemble_All6 (6개 후보 평균)", calc_metrics(res["ens6_r"].iloc[oos_slice], res["ens6_to"].iloc[oos_slice]), "hl2"),
        ("Ensemble_Top3 (상위 3개 평균)", calc_metrics(res["ens3_r"].iloc[oos_slice], res["ens3_to"].iloc[oos_slice]), ""),
        ("Fixed (고정 균형 Top3)", calc_metrics(res["cand_rets"]["Bal_Top3"].iloc[oos_slice], res["cand_to"]["Bal_Top3"].iloc[oos_slice]), ""),
        ("60/40 (SPY+TLT)", calc_metrics(b6040_r.iloc[oos_slice], b6040_to.iloc[oos_slice]), ""),
        ("SPY 단순보유", calc_metrics(daily_ret["SPY"].iloc[oos_slice], None), ""),
    ]

    # 4) 모델 리스크 모니터 (Trailing 6M Half-Kelly)
    active_r = (
        res["ens6_r"] if PRIMARY_MODE == "Ensemble_All6"
        else (res["ens3_r"] if PRIMARY_MODE == "Ensemble_Top3" else res["adap_r"])
    )
    kelly_info = calc_trailing_half_kelly(active_r, daily_ret[SAFE_ASSET], window=KELLY_WINDOW)

    # 5) 레이어 제거(Ablation) 및 민감도 분석 (Ensemble_All6 기준)
    res_band5 = run_strategy_engine(px, band_threshold=0.05)
    res_no_iv = run_strategy_engine(px, use_inv_vol=False)
    res_no_abs = run_strategy_engine(px, use_abs_mom=False)
    res_cost20 = run_strategy_engine(px, cost_bps=20.0)

    ablation_list = [
        ("기준: Ensemble_All6 (10bps)", stats_list[1][1], True),
        ("+ 5%p 비중 밴드 필터 적용", calc_metrics(res_band5["ens6_r"].iloc[oos_slice], res_band5["ens6_to"].iloc[oos_slice]), False),
        ("- 60일 역변동성 제거 (동일비중)", calc_metrics(res_no_iv["ens6_r"].iloc[oos_slice], res_no_iv["ens6_to"].iloc[oos_slice]), False),
        ("- 절대모멘텀 제거 (SHY 대피 X)", calc_metrics(res_no_abs["ens6_r"].iloc[oos_slice], res_no_abs["ens6_to"].iloc[oos_slice]), False),
        ("비용 2배 스트레스 (편도 20bps)", calc_metrics(res_cost20["ens6_r"].iloc[oos_slice], res_cost20["ens6_to"].iloc[oos_slice]), False),
    ]

    # 6) 최근 3년 후보 순위 및 현재 목표 비중 계산
    live_ranking = []
    cand_live_weights = {}
    for name, (lbs, top_k) in CANDIDATES.items():
        win = res["cand_rets"][name].iloc[-INNER_DAYS:]
        sc = score_inner_window(win)
        sh = float((win.mean() / win.std()) * np.sqrt(252)) if win.std() > 0 else 0.0
        live_ranking.append((name, lbs, top_k, sc, sh))
        cand_live_weights[name] = compute_target_weights(px, lbs, top_k)
    live_ranking.sort(key=lambda x: x[3], reverse=True)

    live_adap_model = live_ranking[0][0]
    live_adap_w = cand_live_weights[live_adap_model]
    live_ens6_w = average_weights(list(cand_live_weights.values()))
    live_ens3_w = average_weights([cand_live_weights[x[0]] for x in live_ranking[:3]])

    last_rebal_dt = px.index[nested_rebals[-1]]
    if PRIMARY_MODE == "Ensemble_All6":
        live_model = "Ensemble_All6"
        live_weights = live_ens6_w
        rebal_model = "Ensemble_All6"
        rebal_weights = res["ens_all6_w_by_date"][last_rebal_dt]
    elif PRIMARY_MODE == "Ensemble_Top3":
        live_model = "Ensemble_Top3"
        live_weights = live_ens3_w
        rebal_model = "Ensemble_Top3"
        rebal_weights = res["ens_top3_w_by_date"][last_rebal_dt]
    else:
        live_model = live_adap_model
        live_weights = live_adap_w
        rebal_model = res["adaptive_models_by_date"][last_rebal_dt]
        rebal_weights = res["adaptive_w_by_date"][last_rebal_dt]

    live_date = px.index[-1].strftime("%Y-%m-%d")
    latest_rebal_date = last_rebal_dt.strftime("%Y-%m-%d")
    now_str = datetime.now(TZ_KR).strftime("%Y-%m-%d %H:%M KST")

    log_df = update_signal_log(
        log_path=Path("quant_signals_log.csv"),
        px=px,
        latest_rebal_date=latest_rebal_date,
        live_date=live_date,
        live_model=live_model,
        live_weights=live_weights,
        rebal_model=rebal_model,
        rebal_weights=rebal_weights,
        now_str=now_str,
    )

    # 7) 진단 배지 렌더링
    la_cls = "ok" if la_check["passed"] else "danger"
    out_cls = "ok" if outlier_check["clean"] else "warn"
    out_txt = (
        "데이터 이상치(4σ): 없음 (최근 60d 정상)"
        if outlier_check["clean"]
        else f"데이터 이상치(4σ) {outlier_check['count']}건: {', '.join(outlier_check['hits'])}"
    )
    diag_badges = "".join([
        f"<span class='pill {la_cls}'>선행편향 검증: {la_check['detail']}</span>",
        f"<span class='pill {out_cls}'>{out_txt}</span>",
        f"<span class='pill {kelly_info['cls']}'>모델 리스크(6M Half-Kelly · {PRIMARY_MODE}): {kelly_info['label']}</span>",
    ])

    # 8) OOS 성과표 렌더링
    perf_rows = []
    for label, st, row_cls in stats_list:
        cls_attr = f" class='{row_cls}'" if row_cls else ""
        sh_cls = "ok" if st["sharpe"] >= 0.8 else ("warn" if st["sharpe"] >= 0.5 else "danger")
        dur_str = f"{st['mdd_dur_days']}일 ({st['mdd_dur_mo']:.1f}m)"
        perf_rows.append(
            f"<tr{cls_attr}><td><b>{label}</b></td><td>{st['cagr']:+.2f}%</td>"
            f"<td class='{sh_cls}'>{st['sharpe']:.2f}</td><td>{st['mdd']:.1f}%</td>"
            f"<td>{dur_str}</td><td>{st['calmar']:.2f}</td><td>{st['win_rate']:.1f}%</td>"
            f"<td>{st['pf']:.2f}</td><td>{st['ann_to']:.0f}%</td></tr>"
        )

    # 9) 목표 비중 바 및 앙상블 비교 텍스트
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

    ens_compare_text = (
        f"• <b>Ensemble_All6:</b> {weights_to_str(live_ens6_w)}<br/>"
        f"• <b>Ensemble_Top3:</b> {weights_to_str(live_ens3_w)}"
    )

    # 10) 후보 순위 표
    cand_rows = []
    for rank_i, (name, lbs, top_k, sc, sh) in enumerate(live_ranking):
        cls = " class='hl'" if rank_i == 0 else ""
        cand_rows.append(
            f"<tr{cls}><td>{name}</td><td>{'/'.join(map(str, lbs))}</td>"
            f"<td>Top {top_k}</td><td class='ok'>{sc:.2f}</td><td>{sh:.2f}</td></tr>"
        )

    # 11) 레이어 제거(Ablation) 표
    ablation_rows = []
    for label, st, is_base in ablation_list:
        cls = " class='hl2'" if is_base else ""
        sh_cls = "ok" if st["sharpe"] >= 0.8 else ("warn" if st["sharpe"] >= 0.5 else "danger")
        ablation_rows.append(
            f"<tr{cls}><td>{label}</td><td>{st['cagr']:+.2f}%</td>"
            f"<td class='{sh_cls}'>{st['sharpe']:.2f}</td><td>{st['mdd']:.1f}%</td>"
            f"<td>{st['mdd_dur_days']}일</td><td>{st['ann_to']:.0f}%</td></tr>"
        )

    # 12) 연도별 수익률 및 전반/최근 3년 샤프 일관성 표
    yr_df = pd.DataFrame({
        "adap": res["adap_r"].iloc[oos_slice],
        "ens6": res["ens6_r"].iloc[oos_slice],
        "ens3": res["ens3_r"].iloc[oos_slice],
        "fixed": res["cand_rets"]["Bal_Top3"].iloc[oos_slice],
        "spy": daily_ret["SPY"].iloc[oos_slice],
    })
    yr_rets = ((1.0 + yr_df).resample("YE").prod() - 1.0) * 100.0
    yearly_rows = []
    for dt_y, row_y in yr_rets.tail(8).iterrows():
        yr_label = str(dt_y.year)
        if dt_y.year == px.index[-1].year:
            yr_label += " (YTD)"
        cells = []
        for col in ("adap", "ens6", "ens3", "fixed", "spy"):
            val = float(row_y[col])
            c_cls = "pos" if val > 0 else ("danger" if val < 0 else "")
            cells.append(f"<td class='{c_cls}'>{val:+.1f}%</td>")
        yearly_rows.append(f"<tr><td><b>{yr_label}</b></td>{''.join(cells)}</tr>")

    oos_len = len(yr_df)
    if oos_len > 756 + 126:
        early_ens6 = yr_df["ens6"].iloc[:-756]
        recent_ens6 = yr_df["ens6"].iloc[-756:]
        sh_early = float((early_ens6.mean() / early_ens6.std()) * np.sqrt(252)) if early_ens6.std() > 0 else 0.0
        sh_recent = float((recent_ens6.mean() / recent_ens6.std()) * np.sqrt(252)) if recent_ens6.std() > 0 else 0.0
        consistency_note = (
            f"* Ensemble_All6 기간 일관성: 이전 OOS 샤프 <b>{sh_early:.2f}</b> vs 최근 3년 샤프 <b>{sh_recent:.2f}</b> "
            f"(현재 낙폭 지속: {stats_list[1][1]['cur_dd_days']}거래일)"
        )
    else:
        consistency_note = f"* Ensemble_All6 현재 낙폭 지속: {stats_list[1][1]['cur_dd_days']}거래일"

    # 13) 유니버스 현황 표
    asset_rows = []
    for sym in ALL_ASSETS:
        s = px[sym]
        r1 = (s.iloc[-1] / s.iloc[-22] - 1.0) * 100.0
        r3 = (s.iloc[-1] / s.iloc[-64] - 1.0) * 100.0
        r6 = (s.iloc[-1] / s.iloc[-127] - 1.0) * 100.0
        r12 = (s.iloc[-1] / s.iloc[-253] - 1.0) * 100.0
        v60 = float(s.pct_change().iloc[-60:].std() * np.sqrt(252) * 100.0)
        wt = live_weights.get(sym, 0.0) * 100.0
        w_e6 = live_ens6_w.get(sym, 0.0) * 100.0
        asset_rows.append(
            f"<tr><td><b>{sym}</b></td><td>{ASSET_LABELS[sym]}</td><td>{s.iloc[-1]:.2f}</td>"
            f"<td>{r1:+.1f}%</td><td>{r3:+.1f}%</td><td>{r6:+.1f}%</td><td>{r12:+.1f}%</td>"
            f"<td>{v60:.1f}%</td><td class='{'ok' if wt > 0 else ''}'>{wt:.1f}%</td>"
            f"<td class='{'pos' if w_e6 > 0 else ''}'>{w_e6:.1f}%</td></tr>"
        )

    # 14) 실전 봉인 로그 표
    log_rows = []
    for _, r in log_df.head(4).iterrows():
        ex = r["excess_ret_pct"]
        ex_cls = "ok" if str(ex).startswith("+") else ("danger" if str(ex).startswith("-") else "")
        log_rows.append(
            f"<tr><td>{r['rebalance_date']}</td><td>{r['selected_model']}</td>"
            f"<td>{r['target_weights']}</td><td>{r['eval_date'] or '대기'}</td>"
            f"<td>{r['port_ret_pct'] or '대기'}</td><td>{r['spy_ret_pct'] or '-'}</td>"
            f"<td class='{ex_cls}'>{ex or '-'}</td><td>{r['status']}</td></tr>"
        )

    # 15) 차트 페이로드
    eq_df = pd.DataFrame({
        "adaptive": stats_list[0][1]["equity"] * 100.0,
        "ens6": stats_list[1][1]["equity"] * 100.0,
        "ens3": stats_list[2][1]["equity"] * 100.0,
        "fixed": stats_list[3][1]["equity"] * 100.0,
        "b6040": stats_list[4][1]["equity"] * 100.0,
        "spy": stats_list[5][1]["equity"] * 100.0,
    }).resample("W-FRI").last().dropna()

    chart_payload = {
        "labels": [d.strftime("%Y-%m-%d") for d in eq_df.index],
        "adaptive": [round(float(x), 2) for x in eq_df["adaptive"]],
        "ens6": [round(float(x), 2) for x in eq_df["ens6"]],
        "ens3": [round(float(x), 2) for x in eq_df["ens3"]],
        "fixed": [round(float(x), 2) for x in eq_df["fixed"]],
        "b6040": [round(float(x), 2) for x in eq_df["b6040"]],
        "spy": [round(float(x), 2) for x in eq_df["spy"]],
    }

    oos_period = f"{px.index[oos_start].strftime('%Y-%m-%d')} ~ {live_date}"
    html = (
        HTML_TEMPLATE
        .replace("__OOS_PERIOD__", oos_period)
        .replace("__LIVE_DATE__", live_date)
        .replace("__NOW_STR__", now_str)
        .replace("__PRIMARY_MODE__", PRIMARY_MODE)
        .replace("__DIAG_BADGES__", diag_badges)
        .replace("__PERF_ROWS__", "".join(perf_rows))
        .replace("__LIVE_MODEL__", live_model)
        .replace("__WEIGHT_BARS__", "".join(weight_bars))
        .replace("__ENS_COMPARE_TEXT__", ens_compare_text)
        .replace("__CAND_ROWS__", "".join(cand_rows))
        .replace("__ABLATION_ROWS__", "".join(ablation_rows))
        .replace("__YEARLY_ROWS__", "".join(yearly_rows))
        .replace("__CONSISTENCY_NOTE__", consistency_note)
        .replace("__ASSET_ROWS__", "".join(asset_rows))
        .replace("__LOG_ROWS__", "".join(log_rows))
        .replace("__CHART_JSON__", json.dumps(chart_payload))
    )

    out_path = Path("docs/quant_model_report.html")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(
        f"Generated {out_path} | LookAhead={la_check['passed']} | "
        f"Adaptive Sharpe={stats_list[0][1]['sharpe']:.2f} | "
        f"Ens6 Sharpe={stats_list[1][1]['sharpe']:.2f} | Live={live_model}"
    )


if __name__ == "__main__":
    main()
