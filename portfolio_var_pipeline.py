"""
Quant Portfolio v1.1 — 실시간 포트폴리오 VaR · CVaR · 위험기여도 리스크 대시보드
- quant_portfolio_orders.csv 자동 연동 (Core 80% + DBMF 10% + CTA 10%)
- docs/var_cap.enc.json (AES-256-GCM 암호화) 자동 복호화로 총 평가금 자동 연동
- USD 기준 & 원화(KRW 환노출) 기준 동시 계산 (모수적 / 역사적 / Cornish-Fisher / CVaR)
- 출력: docs/portfolio_var_dashboard.html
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

ORDERS_CSV = Path("quant_portfolio_orders.csv")
OUT_HTML = Path("docs/portfolio_var_dashboard.html")

CORE_WEIGHT = 0.80
MF_WEIGHT = 0.20
SAMPLE_START = "2022-03-01"
HORIZONS = [1, 5, 21, 63, 252]

FALLBACK_CORE_WEIGHTS = {
    "SHY": 0.3229,
    "SPY": 0.2342,
    "GLD": 0.1438,
    "TLT": 0.1063,
    "XLP": 0.0625,
    "IEF": 0.0563,
    "UUP": 0.0375,
    "EWY": 0.0365,
}

ASSET_LABEL = {
    "SPY": "미국 대형주 (S&P 500)",
    "QQQ": "미국 기술주 (Nasdaq 100)",
    "EWY": "한국 주식 (KODEX 200)",
    "EFA": "미국 제외 선진국",
    "XLP": "미국 필수소비재",
    "HYG": "미국 하이일드 채권",
    "IEF": "미국 중기국채 (10Y)",
    "TLT": "미국 장기국채 (30Y)",
    "GLD": "국제 금 현물",
    "DBC": "글로벌 원자재",
    "UUP": "미국 달러 지수",
    "SHY": "미국 초단기국채 (현금)",
    "DBMF": "멀티애셋 추세추종 CTA",
    "CTA": "비주식 선물 추세추종 CTA",
}


def is_us_closed() -> tuple[bool, datetime.date]:
    now_us = datetime.now(TZ_US)
    closed = (now_us.hour > 16) or (now_us.hour == 16 and now_us.minute >= 15)
    return closed, now_us.date()


def load_v11_weights() -> tuple[dict[str, float], dict[str, float], str]:
    core_w: dict[str, float] = {}
    as_of = ""
    if ORDERS_CSV.exists():
        try:
            df = pd.read_csv(ORDERS_CSV)
            if "as_of_date" in df.columns and len(df) > 0:
                as_of = str(df["as_of_date"].iloc[0])
            for _, row in df.iterrows():
                sym = str(row["ticker"]).strip()
                pct = float(row.get("unified_50_50_pct", 0.0))
                if pct >= 0.05:
                    core_w[sym] = pct / 100.0
        except Exception as e:
            print(f"[WARN] CSV 읽기 실패, 기본 비중 사용: {e}")

    if not core_w or sum(core_w.values()) <= 0:
        core_w = dict(FALLBACK_CORE_WEIGHTS)

    tot_core = sum(core_w.values())
    core_w = {k: v / tot_core for k, v in core_w.items()}

    v11_w = {k: v * CORE_WEIGHT for k, v in core_w.items()}
    v11_w["DBMF"] = MF_WEIGHT * 0.50
    v11_w["CTA"] = MF_WEIGHT * 0.50
    tot_v11 = sum(v11_w.values())
    v11_w = {k: v / tot_v11 for k, v in v11_w.items()}
    return core_w, v11_w, as_of


def fetch_series(sym: str, start: str, cut_intraday: bool = True) -> pd.Series:
    closed, today_us = is_us_closed()
    last_err = None
    for attempt in range(3):
        try:
            hist = yf.Ticker(sym).history(start=start, auto_adjust=True)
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
    raise RuntimeError(f"데이터 조회 실패: {sym} ({last_err})")


def calc_var_metrics(rets: pd.Series, horizon: int) -> dict:
    r = rets.dropna()
    sigma_d = float(r.std(ddof=1)) if len(r) > 1 else 0.0
    skew_d = float(r.skew()) if len(r) > 2 else 0.0
    kurt_d = float(r.kurt()) if len(r) > 3 else 0.0

    s_h = skew_d / math.sqrt(horizon)
    k_h = kurt_d / float(horizon)

    if horizon == 1:
        h_rets = r
    else:
        h_rets = (1.0 + r).rolling(horizon).apply(np.prod, raw=True) - 1.0
        h_rets = h_rets.dropna()

    out = {}
    for alpha_key, alpha, z, es_m in [
        ("95", 0.95, 1.6448536, 2.0627128),
        ("99", 0.99, 2.3263479, 2.6652142),
    ]:
        p_var = z * sigma_d * math.sqrt(horizon)
        p_cvar = es_m * sigma_d * math.sqrt(horizon)

        z_cf = (
            z
            + (z**2 - 1.0) * s_h / 6.0
            + (z**3 - 3.0 * z) * k_h / 24.0
            - (2.0 * z**3 - 5.0 * z) * (s_h**2) / 36.0
        )
        z_cf = max(z * 0.5, z_cf)
        cf_var = z_cf * sigma_d * math.sqrt(horizon)

        if len(h_rets) >= 10:
            q = float(np.quantile(h_rets, 1.0 - alpha))
            h_var = max(0.0, -q)
            tail = h_rets[h_rets <= q]
            h_cvar = max(0.0, -float(tail.mean())) if len(tail) > 0 else h_var
        else:
            h_var, h_cvar = p_var, p_cvar

        out[alpha_key] = {
            "param_var": round(p_var * 100.0, 2),
            "hist_var": round(h_var * 100.0, 2),
            "cf_var": round(cf_var * 100.0, 2),
            "hist_cvar": round(h_cvar * 100.0, 2),
            "param_cvar": round(p_cvar * 100.0, 2),
        }

    return out


def build_histogram(rets: pd.Series, bins: int = 34) -> dict:
    arr = rets.dropna().to_numpy(dtype=float) * 100.0
    lo = float(np.quantile(arr, 0.002))
    hi = float(np.quantile(arr, 0.998))
    lo = min(lo, -2.2)
    hi = max(hi, 2.2)
    counts, edges = np.histogram(np.clip(arr, lo, hi), bins=bins, range=(lo, hi))
    centers = [(float(edges[i]) + float(edges[i + 1])) / 2.0 for i in range(len(counts))]
    return {
        "labels": [f"{c:+.2f}%" for c in centers],
        "centers": [round(c, 3) for c in centers],
        "counts": [int(x) for x in counts],
    }


def extract_stress_episodes(
    v11_r: pd.Series, core_r: pd.Series, spy_r: pd.Series, top_n: int = 5
) -> list[dict]:
    roll_v11 = (1.0 + v11_r).rolling(21).apply(np.prod, raw=True) - 1.0
    roll_core = (1.0 + core_r).rolling(21).apply(np.prod, raw=True) - 1.0
    roll_spy = (1.0 + spy_r).rolling(21).apply(np.prod, raw=True) - 1.0

    cand_dates = list(roll_v11.dropna().sort_values().index[:40]) + list(roll_spy.dropna().sort_values().index[:40])
    cand_dates = sorted(set(cand_dates), key=lambda d: float(roll_v11.loc[d]))

    picked = []
    idx_list = list(v11_r.index)
    pos_map = {d: i for i, d in enumerate(idx_list)}
    picked_pos: list[int] = []

    for dt in cand_dates:
        p = pos_map[dt]
        if any(abs(p - prev_p) < 25 for prev_p in picked_pos):
            continue
        start_dt = idx_list[max(0, p - 20)]
        v_ret = float(roll_v11.loc[dt]) * 100.0
        c_ret = float(roll_core.loc[dt]) * 100.0
        s_ret = float(roll_spy.loc[dt]) * 100.0
        picked.append({
            "period": f"{start_dt.strftime('%Y-%m-%d')} ~ {dt.strftime('%Y-%m-%d')}",
            "v11": round(v_ret, 2),
            "core": round(c_ret, 2),
            "spy": round(s_ret, 2),
            "diff_spy": round(v_ret - s_ret, 2),
        })
        picked_pos.append(p)
        if len(picked) >= top_n:
            break

    return picked


def compute_currency_bundle(
    rets_df: pd.DataFrame,
    v11_w: dict[str, float],
    core_w: dict[str, float],
) -> dict:
    tickers = list(v11_w.keys())
    w_v11 = np.array([v11_w[t] for t in tickers], dtype=float)
    w_core = np.array([core_w.get(t, 0.0) for t in tickers], dtype=float)

    sub_df = rets_df[tickers]
    port_v11 = pd.Series(sub_df.to_numpy(dtype=float) @ w_v11, index=sub_df.index)
    port_core = pd.Series(sub_df.to_numpy(dtype=float) @ w_core, index=sub_df.index)
    spy_s = rets_df["SPY"]

    matrix = {"v11": {}, "core": {}, "spy": {}}
    for h in HORIZONS:
        matrix["v11"][str(h)] = calc_var_metrics(port_v11, h)
        matrix["core"][str(h)] = calc_var_metrics(port_core, h)
        matrix["spy"][str(h)] = calc_var_metrics(spy_s, h)

    cov = sub_df.cov().to_numpy(dtype=float)
    port_var_d = float(w_v11 @ cov @ w_v11)
    port_vol_d = math.sqrt(max(1e-12, port_var_d))
    mrc = (cov @ w_v11) / port_vol_d
    cvar_share = (w_v11 * mrc) / port_vol_d * 100.0

    ind_vol_d = np.sqrt(np.maximum(1e-12, np.diag(cov)))
    sum_standalone_vol = float(np.sum(w_v11 * ind_vol_d))
    div_benefit_pct = (1.0 - port_vol_d / max(1e-12, sum_standalone_vol)) * 100.0

    components = []
    for i, sym in enumerate(tickers):
        corr_p = float(sub_df[sym].corr(port_v11))
        components.append({
            "ticker": sym,
            "label": ASSET_LABEL.get(sym, sym),
            "venue": "메리츠 직투" if sym in ("DBMF", "CTA") else "한투 ISA",
            "weight_pct": round(float(w_v11[i] * 100.0), 2),
            "ann_vol_pct": round(float(ind_vol_d[i] * math.sqrt(252.0) * 100.0), 2),
            "corr_port": round(corr_p if np.isfinite(corr_p) else 0.0, 2),
            "risk_share_pct": round(float(cvar_share[i]), 2),
        })
    components.sort(key=lambda x: -x["risk_share_pct"])

    z95_21 = 1.6448536 * math.sqrt(21.0) * 100.0
    roll_df = pd.DataFrame({
        "v11": port_v11.rolling(60).std(ddof=1) * z95_21,
        "core": port_core.rolling(60).std(ddof=1) * z95_21,
        "spy": spy_s.rolling(60).std(ddof=1) * z95_21,
    }).dropna().resample("W-FRI").last().dropna()

    return {
        "ann_vol": {
            "v11": round(float(port_v11.std(ddof=1) * math.sqrt(252.0) * 100.0), 2),
            "core": round(float(port_core.std(ddof=1) * math.sqrt(252.0) * 100.0), 2),
            "spy": round(float(spy_s.std(ddof=1) * math.sqrt(252.0) * 100.0), 2),
        },
        "skew": round(float(port_v11.skew()), 2),
        "kurt": round(float(port_v11.kurt()), 2),
        "worst_1d": round(float(port_v11.min() * 100.0), 2),
        "worst_1d_date": port_v11.idxmin().strftime("%Y-%m-%d"),
        "div_benefit_pct": round(div_benefit_pct, 1),
        "matrix": matrix,
        "components": components,
        "hist": build_histogram(port_v11),
        "rolling": {
            "labels": [d.strftime("%Y-%m-%d") for d in roll_df.index],
            "v11": [round(float(x), 2) for x in roll_df["v11"]],
            "core": [round(float(x), 2) for x in roll_df["core"]],
            "spy": [round(float(x), 2) for x in roll_df["spy"]],
        },
        "stress": extract_stress_episodes(port_v11, port_core, spy_s, top_n=5),
    }


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Quant Portfolio v1.1 — VaR · CVaR 리스크 모니터</title>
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
  .card { width: 100%; background: #202020; border: 1px solid #2e2e2e; border-radius: 10px; padding: 10px 12px; }
  .head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px; margin-bottom: 6px; }
  .head h2 { font-size: 13.5px; font-weight: 700; color: #f3f3f3; }
  .meta { font-size: 9.8px; color: #8b949e; }
  .top-bar { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }
  .ctrl-bar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px;
    background: #181d24; border: 1px solid #283c52; border-radius: 8px; padding: 7px 10px; margin-bottom: 8px;
  }
  .ctrl-group { display: inline-flex; align-items: center; gap: 5px; flex-wrap: wrap; }
  .ctrl-lbl { font-size: 9.5px; color: #8b949e; font-weight: 600; }
  .seg { display: inline-flex; gap: 3px; background: #12151a; padding: 2px; border-radius: 5px; border: 1px solid #2e3640; }
  .seg-btn {
    border: none; background: transparent; color: #8b949e; font-size: 9.6px; font-weight: 700;
    padding: 3px 8px; border-radius: 4px; cursor: pointer;
  }
  .seg-btn.active { background: #1f354d; color: #79c0ff; }
  .seg-btn.krw.active { background: #16261d; color: #3fb950; }
  .cap-input {
    width: 112px; background: #12151a; border: 1px solid #354150; border-radius: 5px;
    color: #f3f3f3; font-size: 11px; font-weight: 700; padding: 3.5px 7px; text-align: right;
    font-family: ui-monospace, Menlo, monospace;
  }
  .key-input {
    width: 118px; background: #12151a; border: 1px solid #354150; border-radius: 5px;
    color: #f3f3f3; font-size: 10px; padding: 3.5px 6px;
  }
  .cap-input:focus, .key-input:focus { outline: none; border-color: #58a6ff; }
  .act-btn {
    border: 1px solid #2f5b41; background: #16261d; color: #3fb950;
    font-size: 9.5px; font-weight: 700; padding: 3.5px 8px; border-radius: 5px; cursor: pointer;
  }
  .act-btn:hover { background: #1d3527; }
  .sync-pill {
    font-size: 9.2px; padding: 2.5px 7px; border-radius: 5px; cursor: pointer;
    border: 1px solid #363e4a; background: #14181f; color: #8b949e; font-weight: 600;
  }
  .sync-pill.ok { border-color: #244a34; background: #16261d; color: #3fb950; }
  .sync-pill.warn { border-color: #4c3f1d; background: #262115; color: #e3b341; }
  .sync-pill.err { border-color: #5a2626; background: #2b1818; color: #ff7b72; }
  .tabs { display: inline-flex; gap: 4px; background: #161616; padding: 2px; border-radius: 6px; border: 1px solid #2e2e2e; }
  .tab-btn {
    border: none; background: transparent; color: #8b949e; font-size: 10px; font-weight: 700;
    padding: 4px 10px; border-radius: 4px; cursor: pointer; white-space: nowrap;
  }
  .tab-btn.active { background: #16261d; color: #3fb950; }
  .tab-btn.t2.active { background: #231932; color: #bc8cff; }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }
  .kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 7px; margin-bottom: 8px; }
  .kpi { background: #181818; border: 1px solid #2c2c2c; border-radius: 8px; padding: 7px 9px; }
  .kpi-lbl { font-size: 9.2px; color: #8b949e; margin-bottom: 2px; }
  .kpi-val { font-size: 14px; font-weight: 700; font-variant-numeric: tabular-nums; }
  .kpi-sub { font-size: 9px; color: #8b949e; margin-top: 2px; }
  .sec-title { font-size: 10.6px; font-weight: 700; color: #c9d1d9; margin: 7px 0 4px; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
  .panel { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 7px 9px; overflow-x: auto; }
  .chart-box { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 7px; height: 195px; }
  table { width: 100%; border-collapse: collapse; font-size: 9.7px; }
  th, td { padding: 3px 5px; border-bottom: 1px solid #272727; text-align: left; font-variant-numeric: tabular-nums; white-space: nowrap; }
  th { color: #8b949e; font-weight: 600; background: #1a1a1a; }
  tr.hl { background: #16261d; }
  tr.mf { background: #1b1726; }
  .pos { color: #3fb950; font-weight: 700; }
  .ok { color: #58a6ff; font-weight: 700; }
  .pur { color: #bc8cff; font-weight: 700; }
  .warn { color: #e3b341; font-weight: 700; }
  .danger { color: #ff7b72; font-weight: 700; }
  .sub { color: #8b949e; font-size: 8.9px; }
  .pill { font-size: 9.2px; padding: 2px 7px; border-radius: 5px; background: #191919; border: 1px solid #2e2e2e; color: #c9d1d9; }
  .pill.ok { border-color: #244a34; background: #16261d; color: #3fb950; font-weight: 600; }
  .pill.pur { border-color: #49326b; background: #231932; color: #bc8cff; font-weight: 600; }
  .pill.cyan { border-color: #1f4d57; background: #14272c; color: #39c5cf; font-weight: 600; }
  .bd { display: inline-block; font-size: 8.2px; padding: 1px 4.5px; border-radius: 3px; font-weight: 700; }
  .bd-isa { background: #132030; color: #58a6ff; border: 1px solid #1f4266; }
  .bd-meritz { background: #231932; color: #bc8cff; border: 1px solid #49326b; }
  .note { margin-top: 7px; font-size: 9.2px; color: #8b949e; line-height: 1.44; background: #181818; border: 1px solid #2b2b2b; border-radius: 6px; padding: 6px 8px; }
  @media (max-width: 860px) { .kpi-grid, .grid-2 { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="card">
  <div class="head">
    <h2>Quant Portfolio v1.1 — 실계좌 리스크 · VaR / CVaR 모니터</h2>
    <div class="meta">표본 구간: __SAMPLE_RANGE__ (__N_DAYS__거래일) | 비중 기준일: __ORDERS_DATE__ | 환율: ₩__USDKRW__/USD | Updated: __UPDATED__</div>
  </div>

  <div class="top-bar">
    <div style="display:flex; flex-wrap:wrap; gap:5px;" id="diagBadges"></div>
    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab('tab-var', this)">1. VaR · CVaR 리스크 모니터</button>
      <button class="tab-btn t2" onclick="switchTab('tab-comp', this)">2. 종목별 위험기여도 · 실제 스트레스</button>
    </div>
  </div>

  <div class="ctrl-bar">
    <div class="ctrl-group">
      <span class="ctrl-lbl">측정 기준:</span>
      <div class="seg">
        <button id="cur-krw" class="seg-btn krw active" onclick="setCcy('krw')">원화 (KRW · 환노출)</button>
        <button id="cur-usd" class="seg-btn" onclick="setCcy('usd')">달러 (USD)</button>
      </div>
    </div>
    <div class="ctrl-group">
      <span class="ctrl-lbl">보유 기간:</span>
      <div class="seg">
        <button class="seg-btn h-btn" data-h="1" onclick="setHorizon('1')">1일</button>
        <button class="seg-btn h-btn" data-h="5" onclick="setHorizon('5')">1주</button>
        <button class="seg-btn h-btn active" data-h="21" onclick="setHorizon('21')">1개월</button>
        <button class="seg-btn h-btn" data-h="63" onclick="setHorizon('63')">1분기</button>
        <button class="seg-btn h-btn" data-h="252" onclick="setHorizon('252')">1년</button>
      </div>
    </div>
    <div class="ctrl-group">
      <span class="ctrl-lbl">총 평가금(원):</span>
      <input id="capInput" class="cap-input" type="number" step="100000" value="20000000" oninput="onCapChange()" />
      <span id="keyBox" style="display:inline-flex; align-items:center; gap:4px;">
        <input id="keyInput" class="key-input" type="password" placeholder="자동연동 비밀번호" onkeydown="if(event.key==='Enter') unlockAutoCap()" />
        <button class="act-btn" onclick="unlockAutoCap()">연동</button>
      </span>
      <span id="syncBadge" class="sync-pill" onclick="toggleKeyBox()" title="클릭해 비밀번호 변경 또는 실계좌 금액 재동기화">🔒 자동연동 대기</span>
    </div>
  </div>

  <!-- TAB 1: VaR / CVaR 모니터 -->
  <div id="tab-var" class="tab-pane active">
    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-lbl" id="lbl-var95">1개월 95% 역사적 VaR</div>
        <div class="kpi-val warn" id="kpi-var95">-</div>
        <div class="kpi-sub" id="sub-var95">-</div>
      </div>
      <div class="kpi">
        <div class="kpi-lbl" id="lbl-var99">1개월 99% 역사적 VaR</div>
        <div class="kpi-val danger" id="kpi-var99">-</div>
        <div class="kpi-sub" id="sub-var99">-</div>
      </div>
      <div class="kpi">
        <div class="kpi-lbl" id="lbl-cvar95">1개월 95% CVaR (꼬리 평균 손실)</div>
        <div class="kpi-val danger" id="kpi-cvar95">-</div>
        <div class="kpi-sub" id="sub-cvar95">-</div>
      </div>
      <div class="kpi">
        <div class="kpi-lbl">SPY 대비 리스크 절감 (현재 비중 변동성)</div>
        <div class="kpi-val pos" id="kpi-reduce">-</div>
        <div class="kpi-sub" id="sub-reduce">-</div>
      </div>
    </div>

    <div class="panel" style="margin-bottom:8px;">
      <div class="sec-title" style="margin-top:0;">1. 보유기간별 VaR · CVaR 정밀 비교 (v1.1 현재 비중 vs v1.0 코어 단독 vs SPY)</div>
      <table>
        <thead>
          <tr>
            <th>보유 기간</th>
            <th>v1.1 모수 95%</th>
            <th>v1.1 역사적 95% (금액)</th>
            <th>v1.1 CF 95%</th>
            <th>v1.1 역사적 CVaR 95% (금액)</th>
            <th>v1.1 역사적 99% (금액)</th>
            <th>v1.0 코어 95%</th>
            <th>SPY 단독 95%</th>
          </tr>
        </thead>
        <tbody id="varTableBody"></tbody>
      </table>
    </div>

    <div class="grid-2">
      <div class="chart-box"><canvas id="histChart"></canvas></div>
      <div class="chart-box"><canvas id="rollChart"></canvas></div>
    </div>

    <div class="note">
      <b>[VaR · CVaR &amp; 암호화 자동연동 가이드]</b>
      ① <b>95% VaR</b>는 95% 확률로 넘지 않는 최대 예상 손실 한계이며, <b>CVaR</b>는 그 5% 꼬리를 뚫었을 때의 평균 손실입니다.
      ② <b>암호화 자동연동:</b> 노션 실계좌 총 평가금은 AES-256-GCM 암호문(<code>var_cap.enc.json</code>)으로만 저장되며, 최초 1회 비밀번호 입력 후 브라우저에서 로컬 복호화되어 매일 자동 갱신됩니다. (직접 숫자를 바꿔 가상 시뮬레이션도 가능하며, 초록 배지를 다시 누르면 실계좌 금액을 복원하거나 비밀번호를 변경할 수 있습니다.)
    </div>
  </div>

  <!-- TAB 2: 종목별 위험기여도 · 분산효과 · 스트레스 -->
  <div id="tab-comp" class="tab-pane">
    <div class="grid-2" style="margin-bottom:8px;">
      <div class="panel">
        <div class="sec-title" style="margin-top:0;">1. 종목별 VaR 위험기여도 (Component VaR · 합계 100%)</div>
        <table>
          <thead>
            <tr>
              <th>계좌</th><th>티커</th><th>비중(%)</th><th>단독 변동성</th><th>포트 상관</th><th>위험기여도(%)</th><th>1개월 95% 기여액</th>
            </tr>
          </thead>
          <tbody id="compTableBody"></tbody>
        </table>
      </div>
      <div class="chart-box" style="height:260px;"><canvas id="compChart"></canvas></div>
    </div>

    <div class="panel">
      <div class="sec-title" style="margin-top:0;">2. 실제 과거 최악 21거래일(1개월) 스트레스 구간 TOP 5 (현재 비중 고정 기준)</div>
      <table>
        <thead>
          <tr>
            <th>구간 (21거래일)</th><th>v1.1 손실률</th><th>v1.1 예상 손실액</th><th>v1.0 코어 단독</th><th>SPY 단독</th><th>SPY 대비 방어폭</th>
          </tr>
        </thead>
        <tbody id="stressTableBody"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
const DATA = __DATA_JSON__;
const H_LABELS = { '1': '1일', '5': '1주(5일)', '21': '1개월(21일)', '63': '1분기(63일)', '252': '1년(252일)' };

let ccy = localStorage.getItem('qv11_var_ccy') || 'krw';
let horizon = localStorage.getItem('qv11_var_h') || '21';
let cap = parseFloat(localStorage.getItem('qv11_var_cap')) || 20000000;
let encCache = null;
let syncedCap = null;
let syncedAt = '';

let histChart = null;
let rollChart = null;
let compChart = null;

function fmtKRW(v) {
  return '₩' + Math.round(Math.abs(v)).toLocaleString('ko-KR');
}
function fmtMan(v) {
  const man = Math.abs(v) / 10000;
  return man >= 100 ? (man.toFixed(0) + '만') : (man.toFixed(1) + '만');
}

function b64ToBytes(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}

async function decryptCapPayload(encObj, passphrase) {
  if (!window.crypto || !window.crypto.subtle) {
    throw new Error('HTTPS 환경에서만 복호화가 지원됩니다.');
  }
  const enc = new TextEncoder();
  const keyMaterial = await crypto.subtle.importKey(
    'raw', enc.encode(passphrase), 'PBKDF2', false, ['deriveKey']
  );
  const aesKey = await crypto.subtle.deriveKey(
    {
      name: 'PBKDF2',
      salt: b64ToBytes(encObj.salt),
      iterations: encObj.iter || 200000,
      hash: 'SHA-256'
    },
    keyMaterial,
    { name: 'AES-GCM', length: 256 },
    false,
    ['decrypt']
  );
  const plainBuf = await crypto.subtle.decrypt(
    { name: 'AES-GCM', iv: b64ToBytes(encObj.iv) },
    aesKey,
    b64ToBytes(encObj.ct)
  );
  return JSON.parse(new TextDecoder().decode(plainBuf));
}

function setSyncBadge(cls, text) {
  const el = document.getElementById('syncBadge');
  el.className = 'sync-pill' + (cls ? (' ' + cls) : '');
  el.textContent = text;
}

function toggleKeyBox() {
  const kb = document.getElementById('keyBox');
  if (syncedCap !== null && Math.abs(cap - syncedCap) > 1) {
    cap = syncedCap;
    document.getElementById('capInput').value = cap;
    localStorage.setItem('qv11_var_cap', cap);
    setSyncBadge('ok', `🔓 자동연동됨 (${syncedAt})`);
    renderAll();
    return;
  }
  const isHidden = kb.style.display === 'none';
  kb.style.display = isHidden ? 'inline-flex' : 'none';
  if (isHidden) document.getElementById('keyInput').focus();
}

async function fetchEncryptedCap() {
  try {
    const resp = await fetch(`./var_cap.enc.json?t=${Date.now()}`, { cache: 'no-store' });
    if (!resp.ok) return null;
    return await resp.json();
  } catch (e) {
    return null;
  }
}

async function tryAutoUnlock() {
  encCache = await fetchEncryptedCap();
  if (!encCache) {
    setSyncBadge('warn', '🔒 암호화 파일 대기 (수동)');
    return;
  }
  const savedKey = localStorage.getItem('qv11_var_key') || '';
  if (!savedKey) {
    setSyncBadge('warn', '🔒 비밀번호 입력 필요');
    return;
  }
  try {
    const decoded = await decryptCapPayload(encCache, savedKey);
    if (decoded && typeof decoded.total_krw === 'number' && decoded.total_krw > 0) {
      syncedCap = Math.round(decoded.total_krw);
      syncedAt = (decoded.updated_kst || '').replace(' KST', '');
      cap = syncedCap;
      document.getElementById('capInput').value = cap;
      localStorage.setItem('qv11_var_cap', cap);
      document.getElementById('keyBox').style.display = 'none';
      setSyncBadge('ok', `🔓 자동연동됨 (${syncedAt})`);
      renderAll();
    }
  } catch (e) {
    setSyncBadge('err', '❌ 저장된 비밀번호 오류');
    document.getElementById('keyBox').style.display = 'inline-flex';
  }
}

async function unlockAutoCap() {
  const pass = (document.getElementById('keyInput').value || '').trim();
  if (!pass) {
    localStorage.removeItem('qv11_var_key');
    syncedCap = null;
    setSyncBadge('warn', '🔒 연동 해제 (수동 입력)');
    return;
  }
  if (!encCache) encCache = await fetchEncryptedCap();
  if (!encCache) {
    setSyncBadge('warn', '⚠️ var_cap.enc.json 아직 없음');
    return;
  }
  try {
    const decoded = await decryptCapPayload(encCache, pass);
    if (decoded && typeof decoded.total_krw === 'number' && decoded.total_krw > 0) {
      localStorage.setItem('qv11_var_key', pass);
      syncedCap = Math.round(decoded.total_krw);
      syncedAt = (decoded.updated_kst || '').replace(' KST', '');
      cap = syncedCap;
      document.getElementById('capInput').value = cap;
      document.getElementById('keyInput').value = '';
      localStorage.setItem('qv11_var_cap', cap);
      document.getElementById('keyBox').style.display = 'none';
      setSyncBadge('ok', `🔓 자동연동됨 (${syncedAt})`);
      renderAll();
    } else {
      setSyncBadge('err', '❌ 데이터 형식 오류');
    }
  } catch (e) {
    setSyncBadge('err', '❌ 비밀번호 불일치');
  }
}

function setCcy(next) {
  ccy = next;
  localStorage.setItem('qv11_var_ccy', ccy);
  document.getElementById('cur-krw').classList.toggle('active', ccy === 'krw');
  document.getElementById('cur-usd').classList.toggle('active', ccy === 'usd');
  renderAll();
}

function setHorizon(next) {
  horizon = next;
  localStorage.setItem('qv11_var_h', horizon);
  document.querySelectorAll('.h-btn').forEach(b => b.classList.toggle('active', b.dataset.h === horizon));
  renderAll();
}

function onCapChange() {
  cap = Math.max(0, parseFloat(document.getElementById('capInput').value) || 0);
  localStorage.setItem('qv11_var_cap', cap);
  if (syncedCap !== null && Math.abs(cap - syncedCap) > 1) {
    setSyncBadge('warn', '✏️ 가상 입력 중 (클릭 시 실계좌 복원)');
  }
  renderAll();
}

function renderAll() {
  const B = DATA[ccy];
  const hLbl = H_LABELS[horizon];
  const m95 = B.matrix.v11[horizon]['95'];
  const m99 = B.matrix.v11[horizon]['99'];
  const s95 = B.matrix.spy[horizon]['95'];
  const c95 = B.matrix.core[horizon]['95'];

  document.getElementById('diagBadges').innerHTML = [
    `<span class="pill ok">분산효과(위험 절감): -${B.div_benefit_pct.toFixed(1)}%</span>`,
    `<span class="pill cyan">현재 비중 연 변동성: ${B.ann_vol.v11.toFixed(2)}% (코어 ${B.ann_vol.core.toFixed(2)}% · SPY ${B.ann_vol.spy.toFixed(2)}%)</span>`,
    `<span class="pill pur">왜도 ${B.skew >= 0 ? '+' : ''}${B.skew.toFixed(2)} · 초과첨도 ${B.kurt.toFixed(2)} · 일간최악 ${B.worst_1d.toFixed(2)}% (${B.worst_1d_date})</span>`
  ].join('');

  document.getElementById('lbl-var95').textContent = `${hLbl} 95% 역사적 VaR`;
  document.getElementById('kpi-var95').textContent = `-${m95.hist_var.toFixed(2)}% (${fmtKRW(cap * m95.hist_var / 100)})`;
  document.getElementById('sub-var95').textContent = `모수 -${m95.param_var.toFixed(2)}% · CF -${m95.cf_var.toFixed(2)}% | v1.0 코어 -${c95.hist_var.toFixed(2)}%`;

  document.getElementById('lbl-var99').textContent = `${hLbl} 99% 역사적 VaR`;
  document.getElementById('kpi-var99').textContent = `-${m99.hist_var.toFixed(2)}% (${fmtKRW(cap * m99.hist_var / 100)})`;
  document.getElementById('sub-var99').textContent = `모수 -${m99.param_var.toFixed(2)}% · CF -${m99.cf_var.toFixed(2)}% | 100회 중 1회 수준`;

  document.getElementById('lbl-cvar95').textContent = `${hLbl} 95% CVaR (꼬리 평균 손실)`;
  document.getElementById('kpi-cvar95').textContent = `-${m95.hist_cvar.toFixed(2)}% (${fmtKRW(cap * m95.hist_cvar / 100)})`;
  document.getElementById('sub-cvar95').textContent = `99% CVaR -${m99.hist_cvar.toFixed(2)}% (${fmtMan(cap * m99.hist_cvar / 100)}원)`;

  const redPct = s95.hist_var > 0 ? ((1 - m95.hist_var / s95.hist_var) * 100) : 0;
  document.getElementById('kpi-reduce').textContent = `-${redPct.toFixed(1)}% 위험 축소`;
  document.getElementById('sub-reduce').textContent = `동일 금액 SPY ${hLbl} 95% VaR: -${s95.hist_var.toFixed(2)}% (${fmtMan(cap * s95.hist_var / 100)}원)`;

  let tHtml = '';
  for (const h of ['1', '5', '21', '63', '252']) {
    const v95 = B.matrix.v11[h]['95'];
    const v99 = B.matrix.v11[h]['99'];
    const co95 = B.matrix.core[h]['95'];
    const sp95 = B.matrix.spy[h]['95'];
    const cls = h === horizon ? ' class="hl"' : '';
    tHtml += `<tr${cls}>
      <td><b>${H_LABELS[h]}</b></td>
      <td class="sub">-${v95.param_var.toFixed(2)}%</td>
      <td class="warn">-${v95.hist_var.toFixed(2)}% <span class="sub">(${fmtMan(cap * v95.hist_var / 100)})</span></td>
      <td class="sub">-${v95.cf_var.toFixed(2)}%</td>
      <td class="danger">-${v95.hist_cvar.toFixed(2)}% <span class="sub">(${fmtMan(cap * v95.hist_cvar / 100)})</span></td>
      <td class="danger">-${v99.hist_var.toFixed(2)}% <span class="sub">(${fmtMan(cap * v99.hist_var / 100)})</span></td>
      <td class="ok">-${co95.hist_var.toFixed(2)}%</td>
      <td class="sub">-${sp95.hist_var.toFixed(2)}%</td>
    </tr>`;
  }
  document.getElementById('varTableBody').innerHTML = tHtml;

  const total1mVarKrw = cap * (B.matrix.v11['21']['95'].param_var / 100);
  let cHtml = '';
  for (const c of B.components) {
    const isM = c.venue === '메리츠 직투';
    const bCls = isM ? 'bd-meritz' : 'bd-isa';
    const rCls = c.risk_share_pct >= 25 ? 'danger' : (c.risk_share_pct <= 5 ? 'pos' : 'ok');
    const contribKrw = total1mVarKrw * (c.risk_share_pct / 100);
    cHtml += `<tr${isM ? ' class="mf"' : ''}>
      <td><span class="bd ${bCls}">${c.venue}</span></td>
      <td><b>${c.ticker}</b> <span class="sub">${c.label}</span></td>
      <td>${c.weight_pct.toFixed(1)}%</td>
      <td class="sub">${c.ann_vol_pct.toFixed(1)}%</td>
      <td class="${c.corr_port < 0.2 ? 'pos' : 'sub'}">${c.corr_port >= 0 ? '+' : ''}${c.corr_port.toFixed(2)}</td>
      <td class="${rCls}">${c.risk_share_pct.toFixed(1)}%</td>
      <td>${contribKrw >= 0 ? '-' : '+'}${fmtMan(contribKrw)}원</td>
    </tr>`;
  }
  document.getElementById('compTableBody').innerHTML = cHtml;

  let sHtml = '';
  for (const s of B.stress) {
    const dCls = s.diff_spy >= 0 ? 'pos' : 'danger';
    sHtml += `<tr>
      <td><b>${s.period}</b></td>
      <td class="danger">${s.v11.toFixed(2)}%</td>
      <td class="warn">${fmtKRW(cap * s.v11 / 100)}</td>
      <td class="sub">${s.core.toFixed(2)}%</td>
      <td class="sub">${s.spy.toFixed(2)}%</td>
      <td class="${dCls}">${s.diff_spy >= 0 ? '+' : ''}${s.diff_spy.toFixed(2)}%p</td>
    </tr>`;
  }
  document.getElementById('stressTableBody').innerHTML = sHtml;

  renderCharts(B);
}

function renderCharts(B) {
  const var1d95 = B.matrix.v11['1']['95'].hist_var;
  const var1d99 = B.matrix.v11['1']['99'].hist_var;
  const bgColors = B.hist.centers.map(c =>
    c <= -var1d99 ? '#da3633' : (c <= -var1d95 ? '#ff7b72' : (c >= 0 ? '#2ea043' : '#3b6ea5'))
  );

  if (histChart) histChart.destroy();
  histChart = new Chart(document.getElementById('histChart'), {
    type: 'bar',
    data: {
      labels: B.hist.labels,
      datasets: [{ label: '거래일 수', data: B.hist.counts, backgroundColor: bgColors, borderRadius: 2 }]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        title: {
          display: true,
          text: `일간 수익률 분포 (${ccy.toUpperCase()} · 빨강=95% VaR -${var1d95.toFixed(2)}% / 진빨강=99% -${var1d99.toFixed(2)}% 꼬리)`,
          color: '#c9d1d9', font: { size: 9.8 }
        }
      },
      scales: {
        x: { ticks: { color: '#8b949e', maxTicksLimit: 9, font: { size: 8.5 } }, grid: { display: false } },
        y: { ticks: { color: '#8b949e', font: { size: 8.5 } }, grid: { color: '#262626' } }
      }
    }
  });

  if (rollChart) rollChart.destroy();
  rollChart = new Chart(document.getElementById('rollChart'), {
    type: 'line',
    data: {
      labels: B.rolling.labels,
      datasets: [
        { label: 'v1.1 현재 비중 (80:10:10)', data: B.rolling.v11, borderColor: '#3fb950', borderWidth: 2.1, pointRadius: 0 },
        { label: 'v1.0 코어 단독 (100%)', data: B.rolling.core, borderColor: '#58a6ff', borderWidth: 1.4, borderDash: [4, 2], pointRadius: 0 },
        { label: 'SPY 단독', data: B.rolling.spy, borderColor: '#ff7b72', borderWidth: 1.2, pointRadius: 0 }
      ]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        title: { display: true, text: `60일 롤링 1개월(21D) 95% VaR 추이 (${ccy.toUpperCase()} · 손실폭 %)`, color: '#c9d1d9', font: { size: 9.8 } },
        legend: { labels: { color: '#c9d1d9', font: { size: 8.6 }, boxWidth: 9, padding: 5 } }
      },
      scales: {
        x: { ticks: { color: '#8b949e', maxTicksLimit: 7, font: { size: 8.5 } }, grid: { color: '#262626' } },
        y: { ticks: { color: '#8b949e', font: { size: 8.5 }, callback: v => v + '%' }, grid: { color: '#262626' } }
      }
    }
  });

  if (compChart) compChart.destroy();
  compChart = new Chart(document.getElementById('compChart'), {
    type: 'bar',
    data: {
      labels: B.components.map(c => c.ticker),
      datasets: [
        { label: '자본 비중 (%)', data: B.components.map(c => c.weight_pct), backgroundColor: '#3b6ea5', borderRadius: 2 },
        { label: '위험기여도 (Component VaR %)', data: B.components.map(c => c.risk_share_pct), backgroundColor: '#bc8cff', borderRadius: 2 }
      ]
    },
    options: {
      indexAxis: 'y',
      responsive: true, maintainAspectRatio: false,
      plugins: {
        title: { display: true, text: '종목별 자본 비중 vs 실제 위험기여도 (%)', color: '#c9d1d9', font: { size: 10 } },
        legend: { labels: { color: '#c9d1d9', font: { size: 8.8 }, boxWidth: 10 } }
      },
      scales: {
        x: { ticks: { color: '#8b949e', font: { size: 8.6 }, callback: v => v + '%' }, grid: { color: '#262626' } },
        y: { ticks: { color: '#e6e6e6', font: { size: 9.2, weight: 'bold' } }, grid: { display: false } }
      }
    }
  });
}

function switchTab(id, btn) {
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
  requestAnimationFrame(() => {
    if (histChart) histChart.resize();
    if (rollChart) rollChart.resize();
    if (compChart) compChart.resize();
  });
}

document.getElementById('capInput').value = cap;
document.getElementById('cur-krw').classList.toggle('active', ccy === 'krw');
document.getElementById('cur-usd').classList.toggle('active', ccy === 'usd');
document.querySelectorAll('.h-btn').forEach(b => b.classList.toggle('active', b.dataset.h === horizon));
renderAll();
tryAutoUnlock();
</script>
</body>
</html>
"""


def main() -> None:
    core_w, v11_w, orders_date = load_v11_weights()
    tickers = list(dict.fromkeys(list(v11_w.keys()) + ["SPY"]))

    px_map = {}
    for sym in tickers:
        px_map[sym] = fetch_series(sym, start=SAMPLE_START, cut_intraday=True)

    px_usd = pd.DataFrame(px_map).ffill(limit=5).dropna().sort_index()
    if len(px_usd) < 120:
        raise RuntimeError(f"공통 거래일 부족: {len(px_usd)}일")

    fx_s = fetch_series("KRW=X", start=SAMPLE_START, cut_intraday=False)
    fx_aligned = fx_s.reindex(px_usd.index).ffill().bfill()
    usdkrw_now = float(fx_s.iloc[-1])

    rets_usd = px_usd.pct_change().dropna()
    fx_ret = fx_aligned.pct_change().reindex(rets_usd.index).fillna(0.0)
    rets_krw = (1.0 + rets_usd).mul(1.0 + fx_ret, axis=0) - 1.0

    bundle_usd = compute_currency_bundle(rets_usd, v11_w, core_w)
    bundle_krw = compute_currency_bundle(rets_krw, v11_w, core_w)

    now_str = datetime.now(TZ_KR).strftime("%Y-%m-%d %H:%M KST")
    sample_range = f"{rets_usd.index[0].strftime('%Y-%m-%d')} – {rets_usd.index[-1].strftime('%Y-%m-%d')}"
    as_of_lbl = orders_date or rets_usd.index[-1].strftime("%Y-%m-%d")

    payload = {"krw": bundle_krw, "usd": bundle_usd}
    html = (
        HTML_TEMPLATE
        .replace("__SAMPLE_RANGE__", sample_range)
        .replace("__N_DAYS__", f"{len(rets_usd):,}")
        .replace("__ORDERS_DATE__", as_of_lbl)
        .replace("__USDKRW__", f"{usdkrw_now:,.1f}")
        .replace("__UPDATED__", now_str)
        .replace("__DATA_JSON__", json.dumps(payload, ensure_ascii=False))
    )

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(
        f"Generated {OUT_HTML} | KRW 1M 95% Hist VaR=-{bundle_krw['matrix']['v11']['21']['95']['hist_var']:.2f}% | "
        f"USD 1M 95% Hist VaR=-{bundle_usd['matrix']['v11']['21']['95']['hist_var']:.2f}% | "
        f"DivBenefit(KRW)=-{bundle_krw['div_benefit_pct']:.1f}%"
    )


if __name__ == "__main__":
    main()
