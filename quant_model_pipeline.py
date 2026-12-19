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

WARMUP_DAYS = 252       # 최대 룩백 12개월 확보
INNER_DAYS = 756        # 자동 선택용 롤링 백테스트 창 (3년)
COST_BPS = 10.0         # 편도 거래비용 + 슬리피지 10bps (매수·매도 양측 각각 차감)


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
) -> dict[str, float]:
    mom = {}
    for sym in ALL_ASSETS:
        s = px_hist[sym]
        mom[sym] = float(np.mean([s.iloc[-1] / s.iloc[-1 - lb] - 1.0 for lb in lookbacks]))

    safe_mom = mom[SAFE_ASSET]
    ranked = sorted(RISK_ASSETS, key=lambda x: mom[x], reverse=True)
    selected = ranked[:top_k]
    passed = [sym for sym in selected if mom[sym] > safe_mom]
    failed_cnt = top_k - len(passed)

    weights = {sym: 0.0 for sym in ALL_ASSETS}
    weights[SAFE_ASSET] = failed_cnt / top_k

    if passed:
        rets60 = px_hist[passed].pct_change().iloc[-60:]
        vols = rets60.std().replace(0, np.nan).fillna(0.01)
        inv_v = 1.0 / vols
        risk_budget = len(passed) / top_k
        for sym in passed:
            weights[sym] = float(risk_budget * inv_v[sym] / inv_v.sum())

    total = sum(weights.values())
    if total > 0:
        weights = {k: v / total for k, v in weights.items()}
    return weights


def simulate_portfolio(
    daily_ret: pd.DataFrame,
    exec_map: dict[int, dict[str, float]],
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
            traded_two_way = float(np.abs(target - w).sum())
            cost = traded_two_way * (COST_BPS / 10000.0)
            one_way_to[t] = traded_two_way / 2.0
            w = target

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


def calc_metrics(r: pd.Series, to: pd.Series | None = None) -> dict:
    eq = (1.0 + r).cumprod()
    years = len(r) / 252.0
    cagr = float(eq.iloc[-1] ** (1.0 / years) - 1.0) if years > 0 else 0.0
    vol = float(r.std() * np.sqrt(252)) if len(r) > 1 else 0.0
    sharpe = float((r.mean() / r.std()) * np.sqrt(252)) if r.std() > 0 else 0.0
    mdd = float((eq / eq.cummax() - 1.0).min()) if len(eq) else 0.0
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
        "calmar": calmar,
        "win_rate": win_rate * 100.0,
        "pf": pf,
        "ann_to": ann_to,
        "equity": eq,
        "drawdown": (eq / eq.cummax() - 1.0) * 100.0,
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

    # 최초 실행이면 오늘 기준 스냅샷을 1건 봉인, 이후에는 새 월말 리밸런싱일만 추가 봉인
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

    # 사후 검증 (1거래일 지연 체결: rebalance_date 다음 거래일 종가 진입 -> 21거래일 뒤 종가 확정)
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
<title>중첩 워크포워드 멀티애셋 퀀트 모델</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: #191919; color: #e6e6e6; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans KR", sans-serif; padding: 12px; }
  .card { background: #202020; border: 1px solid #2e2e2e; border-radius: 10px; padding: 16px; }
  .head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
  .head h2 { font-size: 15px; font-weight: 700; color: #f3f3f3; }
  .meta { font-size: 11px; color: #8b949e; }
  .section-title { font-size: 12px; font-weight: 700; color: #c9d1d9; margin: 14px 0 8px; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
  .panel { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 12px 14px; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; background: #1f354d; color: #58a6ff; }
  .w-row { display: flex; align-items: center; gap: 8px; margin: 6px 0; font-size: 11.5px; }
  .w-name { width: 155px; color: #c9d1d9; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .w-bar-bg { flex: 1; height: 8px; background: #262626; border-radius: 4px; overflow: hidden; }
  .w-bar { height: 100%; background: #58a6ff; border-radius: 4px; }
  .w-bar.safe { background: #e3b341; }
  .w-val { width: 46px; text-align: right; font-family: ui-monospace, Menlo, monospace; font-weight: 700; }
  table { width: 100%; border-collapse: collapse; font-size: 11px; }
  th, td { padding: 6px 8px; border-bottom: 1px solid #2a2a2a; text-align: left; font-variant-numeric: tabular-nums; }
  th { color: #8b949e; font-weight: 600; }
  tr.hl { background: #1b2838; }
  .ok { color: #58a6ff; font-weight: 700; }
  .warn { color: #e3b341; font-weight: 700; }
  .danger { color: #ff7b72; font-weight: 700; }
  .chart-box { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 12px; height: 270px; margin-top: 10px; }
  @media (max-width: 780px) { .grid-2 { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="card">
  <div class="head">
    <h2>멀티애셋 중첩 워크포워드 퀀트 모델 (자동 3년 백테스트 선택 · 1일 지연 체결 · 편도 10bps)</h2>
    <div class="meta">OOS 검증: __OOS_PERIOD__ | 기준 종가일: __LIVE_DATE__ | Updated: __NOW_STR__</div>
  </div>

  <div class="section-title">1. 외표본(Nested OOS) 성과 비교 — 자동 선택이 고정 규칙·벤치마크를 이기는가</div>
  <table>
    <thead>
      <tr>
        <th>전략 구분</th><th>연복리(CAGR)</th><th>순샤프(비용차감)</th><th>최대낙폭(MDD)</th>
        <th>칼마(Calmar)</th><th>월간 승률</th><th>월간 손익비(PF)</th><th>연 회전율</th>
      </tr>
    </thead>
    <tbody>__PERF_ROWS__</tbody>
  </table>

  <div class="chart-box"><canvas id="eqChart"></canvas></div>

  <div class="grid-2" style="margin-top: 12px;">
    <div class="panel">
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
        <span style="font-size:12.5px; font-weight:700;">2. 현재 목표 포트폴리오 비중</span>
        <span class="badge">자동 선택: __LIVE_MODEL__</span>
      </div>
      __WEIGHT_BARS__
      <div style="margin-top:8px; font-size:10.5px; color:#8b949e;">* 절대 모멘텀이 단기채(SHY)보다 낮은 슬롯은 자동으로 SHY로 대피합니다.</div>
    </div>

    <div class="panel">
      <div style="font-size:12.5px; font-weight:700; margin-bottom:8px;">3. 최근 3년(Inner) 6개 후보 자동 채점 순위</div>
      <table>
        <thead><tr><th>후보 모델</th><th>룩백(일)</th><th>집중도</th><th>복합점수</th><th>3Y 샤프</th></tr></thead>
        <tbody>__CAND_ROWS__</tbody>
      </table>
    </div>
  </div>

  <div class="section-title">4. 유니버스 자산별 모멘텀·변동성 현황 (기준일: __LIVE_DATE__)</div>
  <table>
    <thead>
      <tr><th>티커</th><th>자산군</th><th>종가($)</th><th>1M 수익률</th><th>3M 수익률</th><th>6M 수익률</th><th>12M 수익률</th><th>60D 변동성</th><th>목표비중</th></tr>
    </thead>
    <tbody>__ASSET_ROWS__</tbody>
  </table>

  <div class="section-title">5. 실전 봉인 로그 및 사후 자동 검증 (quant_signals_log.csv)</div>
  <table>
    <thead>
      <tr><th>기준일</th><th>선택 모델</th><th>봉인 비중</th><th>평가일</th><th>모델 수익률</th><th>SPY 수익률</th><th>초과수익</th><th>상태</th></tr>
    </thead>
    <tbody>__LOG_ROWS__</tbody>
  </table>
</div>

<script>
const chartData = __CHART_JSON__;
new Chart(document.getElementById('eqChart'), {
  type: 'line',
  data: {
    labels: chartData.labels,
    datasets: [
      { label: 'Adaptive (자동선택 OOS)', data: chartData.adaptive, borderColor: '#58a6ff', borderWidth: 2, pointRadius: 0 },
      { label: 'Fixed (고정 균형 Top3)', data: chartData.fixed, borderColor: '#3fb950', borderWidth: 1.5, borderDash: [4, 3], pointRadius: 0 },
      { label: '60/40 (SPY+TLT)', data: chartData.b6040, borderColor: '#e3b341', borderWidth: 1.2, pointRadius: 0 },
      { label: 'SPY 단순보유', data: chartData.spy, borderColor: '#8b949e', borderWidth: 1.2, pointRadius: 0 }
    ]
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    interaction: { mode: 'index', intersect: false },
    plugins: {
      legend: { labels: { color: '#c9d1d9', font: { size: 11 } } },
      tooltip: { callbacks: { label: ctx => `${ctx.dataset.label}: ${ctx.parsed.y.toFixed(1)}` } }
    },
    scales: {
      x: { ticks: { color: '#8b949e', maxTicksLimit: 10, font: { size: 10 } }, grid: { color: '#262626' } },
      y: { ticks: { color: '#8b949e', font: { size: 10 } }, grid: { color: '#262626' }, title: { display: true, text: '기준=100 (복리)', color: '#8b949e', font: { size: 10 } } }
    }
  }
});
</script>
</body>
</html>
"""


def main() -> None:
    px = fetch_prices(period="12y")
    daily_ret = px.pct_change().fillna(0.0)

    # 완료된 월말 거래일 인덱스 추출 (1일 지연 체결을 위해 최소 2거래일 여유 확보)
    rebal_indices = [
        i for i in range(WARMUP_DAYS, len(px) - 2)
        if px.index[i].month != px.index[i + 1].month
    ]

    # 1. 6개 후보 전략의 엄격한 인과적(Causal) 일별 수익률 사전 계산
    cand_rets = {}
    cand_to = {}
    cand_wmaps = {}
    for name, (lbs, top_k) in CANDIDATES.items():
        wmap = {}
        exec_map = {}
        for i in rebal_indices:
            w = compute_target_weights(px.iloc[:i + 1], lbs, top_k)
            wmap[i] = w
            exec_map[i + 1] = w
        r_s, to_s = simulate_portfolio(daily_ret, exec_map)
        cand_rets[name] = r_s
        cand_to[name] = to_s
        cand_wmaps[name] = wmap

    # 2. 중첩 워크포워드(Nested Walk-Forward) 자동 선택기 실행
    nested_rebals = [i for i in rebal_indices if i >= WARMUP_DAYS + INNER_DAYS]
    if not nested_rebals:
        raise RuntimeError("Insufficient history for nested walk-forward window.")

    adaptive_exec = {}
    last_rebal_model = "Bal_Top3"
    last_rebal_weights = {}
    for i in nested_rebals:
        scores = {
            name: score_inner_window(cand_rets[name].iloc[i - INNER_DAYS + 1 : i + 1])
            for name in CANDIDATES
        }
        best_name = max(scores, key=scores.get)
        adaptive_exec[i + 1] = cand_wmaps[best_name][i]
        last_rebal_model = best_name
        last_rebal_weights = cand_wmaps[best_name][i]

    adap_r, adap_to = simulate_portfolio(daily_ret, adaptive_exec)

    # 60/40 벤치마크 (월말 리밸런싱, 동일 10bps 비용 적용)
    b6040_w = {sym: (0.6 if sym == "SPY" else (0.4 if sym == "TLT" else 0.0)) for sym in ALL_ASSETS}
    b6040_exec = {i + 1: b6040_w for i in rebal_indices}
    b6040_r, b6040_to = simulate_portfolio(daily_ret, b6040_exec)

    # 동일한 순수 Nested OOS 구간으로 4개 전략 정렬 비교
    oos_start = nested_rebals[0] + 2
    oos_slice = slice(oos_start, None)

    stats_list = [
        ("Adaptive (자동선택 OOS)", calc_metrics(adap_r.iloc[oos_slice], adap_to.iloc[oos_slice]), True),
        ("Fixed (고정 균형 Top3)", calc_metrics(cand_rets["Bal_Top3"].iloc[oos_slice], cand_to["Bal_Top3"].iloc[oos_slice]), False),
        ("60/40 (SPY+TLT)", calc_metrics(b6040_r.iloc[oos_slice], b6040_to.iloc[oos_slice]), False),
        ("SPY 단순보유", calc_metrics(daily_ret["SPY"].iloc[oos_slice], None), False),
    ]

    # 3. 오늘(최신 종가일) 기준 6개 후보 최근 3년 자동 채점 및 목표 비중 산출
    live_ranking = []
    for name, (lbs, top_k) in CANDIDATES.items():
        win = cand_rets[name].iloc[-INNER_DAYS:]
        sc = score_inner_window(win)
        sh = float((win.mean() / win.std()) * np.sqrt(252)) if win.std() > 0 else 0.0
        live_ranking.append((name, lbs, top_k, sc, sh))
    live_ranking.sort(key=lambda x: x[3], reverse=True)

    live_model = live_ranking[0][0]
    live_weights = compute_target_weights(px, *CANDIDATES[live_model])
    live_date = px.index[-1].strftime("%Y-%m-%d")
    latest_rebal_date = px.index[nested_rebals[-1]].strftime("%Y-%m-%d")
    now_str = datetime.now(TZ_KR).strftime("%Y-%m-%d %H:%M KST")

    # 4. 실전 봉인 로그 갱신 및 사후 자동 채점
    log_df = update_signal_log(
        log_path=Path("quant_signals_log.csv"),
        px=px,
        latest_rebal_date=latest_rebal_date,
        live_date=live_date,
        live_model=live_model,
        live_weights=live_weights,
        rebal_model=last_rebal_model,
        rebal_weights=last_rebal_weights,
        now_str=now_str,
    )

    # 5. HTML 리포트 생성
    perf_rows = []
    for label, st, is_hl in stats_list:
        cls = " class='hl'" if is_hl else ""
        sh_cls = "ok" if st["sharpe"] >= 0.8 else ("warn" if st["sharpe"] >= 0.5 else "danger")
        perf_rows.append(
            f"<tr{cls}><td><b>{label}</b></td><td>{st['cagr']:+.2f}%</td>"
            f"<td class='{sh_cls}'>{st['sharpe']:.2f}</td><td>{st['mdd']:.1f}%</td>"
            f"<td>{st['calmar']:.2f}</td><td>{st['win_rate']:.1f}%</td>"
            f"<td>{st['pf']:.2f}</td><td>{st['ann_to']:.0f}%</td></tr>"
        )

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

    cand_rows = []
    for rank_i, (name, lbs, top_k, sc, sh) in enumerate(live_ranking):
        cls = " class='hl'" if rank_i == 0 else ""
        cand_rows.append(
            f"<tr{cls}><td>{name}</td><td>{'/'.join(map(str, lbs))}</td>"
            f"<td>Top {top_k}</td><td class='ok'>{sc:.2f}</td><td>{sh:.2f}</td></tr>"
        )

    asset_rows = []
    for sym in ALL_ASSETS:
        s = px[sym]
        r1 = (s.iloc[-1] / s.iloc[-22] - 1.0) * 100.0
        r3 = (s.iloc[-1] / s.iloc[-64] - 1.0) * 100.0
        r6 = (s.iloc[-1] / s.iloc[-127] - 1.0) * 100.0
        r12 = (s.iloc[-1] / s.iloc[-253] - 1.0) * 100.0
        v60 = float(s.pct_change().iloc[-60:].std() * np.sqrt(252) * 100.0)
        wt = live_weights.get(sym, 0.0) * 100.0
        asset_rows.append(
            f"<tr><td><b>{sym}</b></td><td>{ASSET_LABELS[sym]}</td><td>{s.iloc[-1]:.2f}</td>"
            f"<td>{r1:+.1f}%</td><td>{r3:+.1f}%</td><td>{r6:+.1f}%</td><td>{r12:+.1f}%</td>"
            f"<td>{v60:.1f}%</td><td class='{'ok' if wt > 0 else ''}'>{wt:.1f}%</td></tr>"
        )

    log_rows = []
    for _, r in log_df.head(8).iterrows():
        ex = r["excess_ret_pct"]
        ex_cls = "ok" if str(ex).startswith("+") else ("danger" if str(ex).startswith("-") else "")
        log_rows.append(
            f"<tr><td>{r['rebalance_date']}</td><td>{r['selected_model']}</td>"
            f"<td>{r['target_weights']}</td><td>{r['eval_date'] or '대기'}</td>"
            f"<td>{r['port_ret_pct'] or '대기'}</td><td>{r['spy_ret_pct'] or '-'}</td>"
            f"<td class='{ex_cls}'>{ex or '-'}</td><td>{r['status']}</td></tr>"
        )

    # 차트 데이터는 주간(매주 금요일) 샘플링으로 가볍게 직렬화
    eq_df = pd.DataFrame({
        "adaptive": stats_list[0][1]["equity"] * 100.0,
        "fixed": stats_list[1][1]["equity"] * 100.0,
        "b6040": stats_list[2][1]["equity"] * 100.0,
        "spy": stats_list[3][1]["equity"] * 100.0,
    }).resample("W-FRI").last().dropna()

    chart_payload = {
        "labels": [d.strftime("%Y-%m-%d") for d in eq_df.index],
        "adaptive": [round(float(x), 2) for x in eq_df["adaptive"]],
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
        .replace("__PERF_ROWS__", "".join(perf_rows))
        .replace("__LIVE_MODEL__", live_model)
        .replace("__WEIGHT_BARS__", "".join(weight_bars))
        .replace("__CAND_ROWS__", "".join(cand_rows))
        .replace("__ASSET_ROWS__", "".join(asset_rows))
        .replace("__LOG_ROWS__", "".join(log_rows))
        .replace("__CHART_JSON__", json.dumps(chart_payload))
    )

    out_path = Path("docs/quant_model_report.html")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(f"Generated {out_path} | Adaptive OOS Sharpe={stats_list[0][1]['sharpe']:.2f} | Live={live_model}")


if __name__ == "__main__":
    main()
