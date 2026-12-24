"""
Core 80% + 2종 CTA (DBMF 10% + CTA 10%) vs 기존 3종 바스켓 (DBMF+KMLM+CTA) 정면 비교 리포트
- 실행: python compare_cta_2etf_vs_3etf.py
- 출력: docs/cta_2etf_vs_3etf_report.html (웹 대시보드) + 콘솔 요약표
"""

import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_core_cta_satellite import (
    BAND_THRESHOLD,
    COST_BPS,
    LOOKAHEAD_CUTOFF,
    TZ_KR,
    build_causal_cta_basket,
    calc_corr_profile,
    calc_metrics,
    fetch_price_panel,
    simulate_blend,
    simulate_core_engine,
)

OUT_HTML = Path("docs/cta_2etf_vs_3etf_report.html")


def fmt(v: float, f: str = "+.2f", suffix: str = "") -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "-"
    return f"{v:{f}}{suffix}"


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Core 80% + CTA 2종(DBMF+CTA) vs 3종(DBMF+KMLM+CTA) 비교</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { background: #191919; color: #e6e6e6; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans KR", sans-serif; padding: 8px; }
  .card { max-width: 1240px; margin: 0 auto; background: #202020; border: 1px solid #2e2e2e; border-radius: 10px; padding: 14px 16px; }
  .head { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }
  .head h2 { font-size: 15px; font-weight: 700; color: #f3f3f3; }
  .meta { font-size: 10.5px; color: #8b949e; }
  .diag-bar { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
  .pill { font-size: 10px; padding: 3px 8px; border-radius: 5px; background: #191919; border: 1px solid #2e2e2e; color: #c9d1d9; }
  .pill.ok { border-color: #244a34; background: #16261d; color: #3fb950; font-weight: 600; }
  .pill.blue { border-color: #1f4266; background: #132030; color: #58a6ff; font-weight: 600; }
  .pill.danger { border-color: #5a2626; background: #2b1818; color: #ff7b72; font-weight: 600; }
  .verdict { background: #18212b; border: 1px solid #26425f; border-radius: 8px; padding: 10px 12px; margin-bottom: 12px; font-size: 11.2px; line-height: 1.65; }
  .section-title { font-size: 12px; font-weight: 700; color: #c9d1d9; margin: 14px 0 6px; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; margin-top: 8px; }
  .chart-box { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 8px; height: 245px; }
  table { width: 100%; border-collapse: collapse; font-size: 10.7px; }
  th, td { padding: 5px 6px; border-bottom: 1px solid #2a2a2a; text-align: left; font-variant-numeric: tabular-nums; }
  th { color: #8b949e; font-weight: 600; background: #1a1a1a; }
  tr.hl { background: #16261d; }
  tr.hl2 { background: #152230; }
  .pos { color: #3fb950; font-weight: 700; }
  .ok { color: #58a6ff; font-weight: 700; }
  .warn { color: #e3b341; font-weight: 700; }
  .danger { color: #ff7b72; font-weight: 700; }
  .sub { color: #8b949e; font-size: 9.5px; }
  @media (max-width: 960px) { .grid-2 { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="card">
  <div class="head">
    <h2>Core 80% + 2종 CTA (DBMF 10% + CTA 10%) vs 기존 3종 바스켓 정면 비교</h2>
    <div class="meta">Updated: __NOW_STR__ | 조건: 월말 시그널 → t+1 체결 · 편도 10bps · ±5%p 밴드</div>
  </div>
  <div class="diag-bar">__BADGES__</div>
  <div class="verdict">__VERDICT__</div>

  <div class="grid-2">
    <div class="chart-box"><canvas id="eqChart"></canvas></div>
    <div class="chart-box"><canvas id="ddChart"></canvas></div>
  </div>

  <div class="section-title">1. 순수 동시 대결 구간 (__SYNC_PERIOD__) — DBMF 10% + CTA 10% vs 3종 균등 vs 단독</div>
  <table>
    <thead>
      <tr>
        <th>포트폴리오 구성</th><th>CAGR</th><th>연변동성</th><th>순샤프</th><th>MDD</th>
        <th>최장 회복기간</th><th>고통지수(UI)</th><th>칼마</th><th>밴드 이동</th>
      </tr>
    </thead>
    <tbody>__SYNC_ROWS__</tbody>
  </table>

  <div class="section-title">2. 전체 메인 구간 (__MAIN_PERIOD__) — 인과 편입 기준 비교 (상장 전 역보간 0%)</div>
  <table>
    <thead>
      <tr>
        <th>포트폴리오 구성</th><th>CAGR</th><th>연변동성</th><th>순샤프</th><th>MDD</th>
        <th>최장 회복기간</th><th>고통지수(UI)</th><th>칼마</th><th>2022년</th><th>밴드 이동</th>
      </tr>
    </thead>
    <tbody>__MAIN_ROWS__</tbody>
  </table>

  <div class="section-title">3. 상관관계 및 코어 하락장 방어력 비교 (순수 동시 구간 기준)</div>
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
</div>

<script>
const eqData = __EQ_JSON__;
const ddData = __DD_JSON__;

new Chart(document.getElementById('eqChart'), {
  type: 'line',
  data: {
    labels: eqData.labels,
    datasets: [
      { label: 'Core 80% + 2종(DBMF 10+CTA 10)', data: eqData.b2, borderColor: '#3fb950', borderWidth: 2.3, pointRadius: 0 },
      { label: 'Core 80% + 3종(DBMF+KMLM+CTA)', data: eqData.b3, borderColor: '#58a6ff', borderWidth: 1.7, pointRadius: 0 },
      { label: 'Core 100% 단독', data: eqData.core, borderColor: '#ffa657', borderWidth: 1.6, borderDash: [4, 2], pointRadius: 0 }
    ]
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    interaction: { mode: 'index', intersect: false },
    plugins: {
      title: { display: true, text: '순수 동시 구간 누적 수익 곡선 (기준=100)', color: '#c9d1d9', font: { size: 11 } },
      legend: { labels: { color: '#c9d1d9', font: { size: 9.2 }, boxWidth: 10 } }
    },
    scales: {
      x: { ticks: { color: '#8b949e', maxTicksLimit: 8, font: { size: 9 } }, grid: { color: '#262626' } },
      y: { ticks: { color: '#8b949e', font: { size: 9 } }, grid: { color: '#262626' } }
    }
  }
});

new Chart(document.getElementById('ddChart'), {
  type: 'line',
  data: {
    labels: ddData.labels,
    datasets: [
      { label: 'Core 80% + 2종(DBMF 10+CTA 10)', data: ddData.b2, borderColor: '#3fb950', backgroundColor: '#3fb95022', fill: true, borderWidth: 2.0, pointRadius: 0 },
      { label: 'Core 80% + 3종 바스켓', data: ddData.b3, borderColor: '#58a6ff', borderWidth: 1.5, pointRadius: 0 },
      { label: 'Core 100% 단독', data: ddData.core, borderColor: '#ff7b72', borderWidth: 1.4, borderDash: [3, 2], pointRadius: 0 }
    ]
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    interaction: { mode: 'index', intersect: false },
    plugins: {
      title: { display: true, text: '순수 동시 구간 전고점 대비 낙폭(Drawdown %)', color: '#c9d1d9', font: { size: 11 } },
      legend: { labels: { color: '#c9d1d9', font: { size: 9.2 }, boxWidth: 10 } }
    },
    scales: {
      x: { ticks: { color: '#8b949e', maxTicksLimit: 8, font: { size: 9 } }, grid: { color: '#262626' } },
      y: { ticks: { color: '#8b949e', font: { size: 9 }, callback: v => v + '%' }, grid: { color: '#262626' } }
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
    core_r = core_res["core_r"].iloc[core_res["oos_start"] :]
    core_to = core_res["core_to"].iloc[core_res["oos_start"] :]
    spy_r = daily_ret["SPY"].reindex(core_r.index).fillna(0.0)

    bask_2 = build_causal_cta_basket(close_df, ["DBMF", "CTA"], cost_bps=COST_BPS)
    bask_3 = build_causal_cta_basket(close_df, ["DBMF", "KMLM", "CTA"], cost_bps=COST_BPS)
    dbmf_r = daily_ret["DBMF"].dropna()
    cta_r = daily_ret["CTA"].dropna()
    kmlm_r = daily_ret["KMLM"].dropna()

    # 60거래일 절단 선행편향 검증
    trunc_df = close_df.iloc[:-LOOKAHEAD_CUTOFF].copy()
    trunc_core = simulate_core_engine(trunc_df, band_threshold=BAND_THRESHOLD, cost_bps=COST_BPS)
    trunc_b2 = build_causal_cta_basket(trunc_df, ["DBMF", "CTA"], cost_bps=COST_BPS)
    full_2, _, _ = simulate_blend(core_r, bask_2, 0.20, BAND_THRESHOLD, COST_BPS, core_to)
    tr_2, _, _ = simulate_blend(trunc_core["core_r"], trunc_b2, 0.20, BAND_THRESHOLD, COST_BPS)
    chk_idx = tr_2.index[:-2].intersection(full_2.index)
    max_diff = float(np.max(np.abs(full_2.loc[chk_idx].values - tr_2.loc[chk_idx].values)))
    la_pass = max_diff < 1e-12
    la_str = f"PASS (60d 절단 · {len(chk_idx)}일 오차 {max_diff:.1e})" if la_pass else f"FAIL ({max_diff:.2e})"
    print(f"[LOOKAHEAD] {la_str}")

    # A) 순수 동시 대결 구간 (2022-04-04 이후: 50:50 vs 33:33:33 정확 비교)
    idx_main = core_r.index.intersection(bask_2.dropna().index).intersection(bask_3.dropna().index)
    idx_sync = idx_main.intersection(cta_r.index).intersection(dbmf_r.index).intersection(kmlm_r.index)
    idx_sync = idx_sync[idx_sync >= pd.Timestamp("2022-04-04")]

    def eval_block(idx: pd.DatetimeIndex, include_singles: bool = False) -> tuple[list[tuple], dict]:
        c, c_to, sp = core_r.reindex(idx), core_to.reindex(idx), spy_r.reindex(idx)
        b2, b3 = bask_2.reindex(idx), bask_3.reindex(idx)

        r2, to2, h2 = simulate_blend(c, b2, 0.20, BAND_THRESHOLD, COST_BPS, c_to)
        r3, to3, h3 = simulate_blend(c, b3, 0.20, BAND_THRESHOLD, COST_BPS, c_to)
        r2_20, to2_20, h2_20 = simulate_blend(c, b2, 0.20, BAND_THRESHOLD, 20.0, c_to)

        items = [
            ("Core 80% + 2종(DBMF 10% + CTA 10%) · 주력", calc_metrics(r2, to2), h2, "hl"),
            ("Core 80% + 3종(DBMF+KMLM+CTA) · 기존", calc_metrics(r3, to3), h3, "hl2"),
            ("Core 80% + 2종 (비용 2배 20bps 스트레스)", calc_metrics(r2_20, to2_20), h2_20, ""),
        ]
        if include_singles:
            rd, tod, hd = simulate_blend(c, dbmf_r.reindex(idx), 0.20, BAND_THRESHOLD, COST_BPS, c_to)
            rc, toc, hc = simulate_blend(c, cta_r.reindex(idx), 0.20, BAND_THRESHOLD, COST_BPS, c_to)
            rk, tok, hk = simulate_blend(c, kmlm_r.reindex(idx), 0.20, BAND_THRESHOLD, COST_BPS, c_to)
            items.extend([
                ("Core 80% + DBMF 20% 단독", calc_metrics(rd, tod), hd, ""),
                ("Core 80% + CTA(Simplify) 20% 단독", calc_metrics(rc, toc), hc, ""),
                ("Core 80% + KMLM 20% 단독 (제외 후보)", calc_metrics(rk, tok), hk, ""),
            ])
        items.append(("Core 100% 단독 (기준선)", calc_metrics(c, c_to), 0, ""))

        extra = {
            "m_b2": items[0][1], "m_b3": items[1][1], "m_core": items[-1][1],
            "h_b2": h2, "h_b3": h3,
            "cp_b2": calc_corr_profile(c, b2, sp),
            "cp_b3": calc_corr_profile(c, b3, sp),
            "cp_dbmf": calc_corr_profile(c, dbmf_r.reindex(idx), sp),
            "cp_cta": calc_corr_profile(c, cta_r.reindex(idx), sp),
        }
        return items, extra

    sync_items, sync_ex = eval_block(idx_sync, include_singles=True)
    main_items, main_ex = eval_block(idx_main, include_singles=False)

    # 콘솔 출력
    for title, items in [("순수 동시 대결 구간 (2022-04 이후)", sync_items), ("전체 메인 구간 (2019-06 이후)", main_items)]:
        print(f"\n=== {title} ===")
        for lbl, m, h, _ in items:
            print(f"  {lbl:<42} | CAGR {m['cagr']:+6.2f}% | 샤프 {m['sharpe']:4.2f} | MDD {m['mdd']:5.1f}% | 회복 {m['mdd_dur_days']:3d}d({m['mdd_dur_mo']:4.1f}m) | UI {m['ulcer']:4.2f} | 이동 {h}회")

    # HTML 표 생성
    sync_rows_html = "".join(
        f"<tr{f' class={chr(39)}{cls}{chr(39)}' if cls else ''}>"
        f"<td><b>{lbl}</b></td><td>{m['cagr']:+.2f}%</td><td>{m['vol']:.1f}%</td>"
        f"<td class='{'pos' if m['sharpe']>=1.05 else ('ok' if m['sharpe']>=1.0 else 'warn')}'>{m['sharpe']:.2f}</td>"
        f"<td>{m['mdd']:.1f}%</td><td>{m['mdd_dur_days']}일 ({m['mdd_dur_mo']:.1f}m)</td>"
        f"<td>{m['ulcer']:.2f}</td><td>{m['calmar']:.2f}</td><td>{h}회</td></tr>"
        for lbl, m, h, cls in sync_items
    )

    main_rows_html = "".join(
        f"<tr{f' class={chr(39)}{cls}{chr(39)}' if cls else ''}>"
        f"<td><b>{lbl}</b></td><td>{m['cagr']:+.2f}%</td><td>{m['vol']:.1f}%</td>"
        f"<td class='{'pos' if m['sharpe']>=1.20 else 'ok'}'>{m['sharpe']:.2f}</td>"
        f"<td>{m['mdd']:.1f}%</td><td>{m['mdd_dur_days']}일 ({m['mdd_dur_mo']:.1f}m)</td>"
        f"<td>{m['ulcer']:.2f}</td><td>{m['calmar']:.2f}</td>"
        f"<td>{fmt(m['ret_2022'], '+.1f', '%')}</td><td>{h}회</td></tr>"
        for lbl, m, h, cls in main_items
    )

    corr_rows_html = ""
    for lbl, cp in [
        ("2종 조합 (DBMF 50% + CTA 50%)", sync_ex["cp_b2"]),
        ("3종 바스켓 (DBMF + KMLM + CTA)", sync_ex["cp_b3"]),
        ("DBMF 단독", sync_ex["cp_dbmf"]),
        ("CTA(Simplify) 단독", sync_ex["cp_cta"]),
    ]:
        s_cls = "pos" if (not math.isnan(cp["sat_avg_crash"]) and cp["sat_avg_crash"] > 0) else "danger"
        corr_rows_html += (
            f"<tr><td><b>{lbl}</b></td>"
            f"<td class='{'pos' if cp['corr_all']<=0.10 else 'ok'}'>{cp['corr_all']:+.2f}</td>"
            f"<td>{cp['corr_spy']:+.2f}</td><td>{fmt(cp['corr_dn_day'], '+.2f')}</td>"
            f"<td>{fmt(cp['core_avg_crash'], '+.2f', '%')} / <span class='{s_cls}'>{fmt(cp['sat_avg_crash'], '+.2f', '%')}</span></td>"
            f"<td>{fmt(cp['corr_m_all'], '+.2f')} / {fmt(cp['corr_m_dn'], '+.2f')}</td>"
            f"<td><b>{fmt(cp['sat_pos_rate_dn_m'], '.1f', '%')}</b></td></tr>"
        )

    s2, s3, sc = sync_ex["m_b2"], sync_ex["m_b3"], sync_ex["m_core"]
    m2, m3 = main_ex["m_b2"], main_ex["m_b3"]
    verdict_html = (
        f"<b>[핵심 판정 — 순수 동시 대결 구간({idx_sync[0].strftime('%Y-%m-%d')} – {idx_sync[-1].strftime('%Y-%m-%d')})]</b><br />"
        f"• <b>2종(DBMF 10+CTA 10) vs 3종 바스켓:</b> CAGR <b>{s2['cagr']:+.2f}%</b> vs {s3['cagr']:+.2f}% ({s2['cagr']-s3['cagr']:+.2f}%p), "
        f"순샤프 <b>{s2['sharpe']:.2f}</b> vs {s3['sharpe']:.2f} ({s2['sharpe']-s3['sharpe']:+.2f}), "
        f"MDD <b>{s2['mdd']:.1f}%</b> vs {s3['mdd']:.1f}%, 최장 회복기간 <b>{s2['mdd_dur_days']}일({s2['mdd_dur_mo']:.1f}m)</b> vs {s3['mdd_dur_days']}일({s3['mdd_dur_mo']:.1f}m), "
        f"고통지수(UI) <b>{s2['ulcer']:.2f}</b> vs {s3['ulcer']:.2f}.<br />"
        f"• <b>Core 100% 단독 대비 개선 (동시 구간):</b> 순샤프 {sc['sharpe']:.2f} → <b>{s2['sharpe']:.2f}</b>, "
        f"최장 회복기간 {sc['mdd_dur_days']}일({sc['mdd_dur_mo']:.1f}m) → <b>{s2['mdd_dur_days']}일({s2['mdd_dur_mo']:.1f}m)</b>, "
        f"고통지수 {sc['ulcer']:.2f} → <b>{s2['ulcer']:.2f}</b>.<br />"
        f"• <b>전체 메인 구간(2019-06 인과 편입):</b> 2종 CAGR <b>{m2['cagr']:+.2f}%</b> · 샤프 <b>{m2['sharpe']:.2f}</b> · 회복 {m2['mdd_dur_mo']:.1f}m "
        f"(vs 3종 {m3['cagr']:+.2f}% · 샤프 {m3['sharpe']:.2f} · 회복 {m3['mdd_dur_mo']:.1f}m)."
    )

    eq_df = pd.DataFrame({
        "b2": s2["equity"] * 100.0,
        "b3": s3["equity"] * 100.0,
        "core": sc["equity"] * 100.0,
    }).resample("W-FRI").last().dropna()
    dd_df = pd.DataFrame({
        "b2": s2["dd"],
        "b3": s3["dd"],
        "core": sc["dd"],
    }).resample("W-FRI").min().dropna()

    eq_json = {
        "labels": [d.strftime("%Y-%m-%d") for d in eq_df.index],
        "b2": [round(float(x), 2) for x in eq_df["b2"]],
        "b3": [round(float(x), 2) for x in eq_df["b3"]],
        "core": [round(float(x), 2) for x in eq_df["core"]],
    }
    dd_json = {
        "labels": [d.strftime("%Y-%m-%d") for d in dd_df.index],
        "b2": [round(float(x), 2) for x in dd_df["b2"]],
        "b3": [round(float(x), 2) for x in dd_df["b3"]],
        "core": [round(float(x), 2) for x in dd_df["core"]],
    }

    badges = "".join([
        f"<span class='pill {'ok' if la_pass else 'danger'}'>선행편향: {la_str}</span>",
        "<span class='pill blue'>2종 조합: DBMF 10% + CTA(Simplify) 10% (KMLM 제외)</span>",
        "<span class='pill'>상장 전 역보간(bfill): 0%</span>",
    ])

    html = (
        HTML_TEMPLATE
        .replace("__NOW_STR__", datetime.now(TZ_KR).strftime("%Y-%m-%d %H:%M KST"))
        .replace("__BADGES__", badges)
        .replace("__VERDICT__", verdict_html)
        .replace("__SYNC_PERIOD__", f"{idx_sync[0].strftime('%Y-%m-%d')} – {idx_sync[-1].strftime('%Y-%m-%d')}")
        .replace("__MAIN_PERIOD__", f"{idx_main[0].strftime('%Y-%m-%d')} – {idx_main[-1].strftime('%Y-%m-%d')}")
        .replace("__SYNC_ROWS__", sync_rows_html)
        .replace("__MAIN_ROWS__", main_rows_html)
        .replace("__CORR_ROWS__", corr_rows_html)
        .replace("__EQ_JSON__", json.dumps(eq_json))
        .replace("__DD_JSON__", json.dumps(dd_json))
    )
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"[HTML] 저장 완료: {OUT_HTML.resolve()}")


if __name__ == "__main__":
    main()
