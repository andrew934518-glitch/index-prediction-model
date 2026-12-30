import calendar
import datetime as dt
import json
import math
import os
from io import StringIO

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# 2026년 하반기 ~ 2028년 초 FOMC 금리 결정일 (2026-11 연준 개정 일정 반영)
# ※ 2027-10-27은 통화정책 전략회의로 금리 결정 없음 / 2027년 12월 회의 없음
FOMC_MEETINGS = [
    {"date": "2026-09-16", "label": "26.09.16", "sep": True},
    {"date": "2026-10-28", "label": "26.10.28", "sep": False},
    {"date": "2026-12-09", "label": "26.12.09", "sep": True},
    {"date": "2027-01-27", "label": "27.01.27", "sep": False},
    {"date": "2027-03-17", "label": "27.03.17", "sep": True},
    {"date": "2027-04-28", "label": "27.04.28", "sep": False},
    {"date": "2027-06-09", "label": "27.06.09", "sep": True},
    {"date": "2027-07-28", "label": "27.07.28", "sep": False},
    {"date": "2027-09-15", "label": "27.09.15", "sep": True},
    {"date": "2027-11-17", "label": "27.11.17", "sep": True},
    {"date": "2028-01-26", "label": "28.01.26", "sep": False},
]

MONTH_CODES = {
    1: "F", 2: "G", 3: "H", 4: "J", 5: "K", 6: "M",
    7: "N", 8: "Q", 9: "U", 10: "V", 11: "X", 12: "Z",
}


def zq_ticker(year: int, month: int) -> str:
    return f"ZQ{MONTH_CODES[month]}{str(year)[-2:]}.CBT"


def next_ym(year: int, month: int):
    return (year + 1, 1) if month == 12 else (year, month + 1)


def fetch_fred_series(series_id: str, fallback_val: float) -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    try:
        r = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        df = pd.read_csv(StringIO(r.text))
        date_col, val_col = df.columns[0], df.columns[1]
        df[date_col] = pd.to_datetime(df[date_col])
        df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
        s = df.set_index(date_col)[val_col].dropna()
        if not s.empty:
            return s.tail(180)
    except Exception as e:
        print(f"[WARN] FRED {series_id} fetch failed: {e}")
    idx = pd.date_range(end=pd.Timestamp.utcnow().tz_localize(None), periods=30, freq="D")
    return pd.Series(fallback_val, index=idx)


def fetch_zq_history(tickers: list[str]) -> pd.DataFrame:
    raw = yf.download(
        tickers=tickers,
        period="60d",
        interval="1d",
        auto_adjust=False,
        progress=False,
        threads=True,
    )
    if raw.empty:
        raise RuntimeError("Failed to download ZQ futures data from yfinance.")

    if isinstance(raw.columns, pd.MultiIndex):
        closes = raw["Close"].copy()
    else:
        closes = raw[["Close"]].rename(columns={"Close": tickers[0]})

    closes.index = pd.to_datetime(closes.index).tz_localize(None)
    closes = closes.sort_index().ffill()
    return closes


def get_value_asof(series: pd.Series, target_dt: pd.Timestamp, default_val: float) -> float:
    sub = series.loc[series.index <= target_dt]
    if not sub.empty:
        return float(sub.iloc[-1])
    return float(series.iloc[-1]) if not series.empty else default_val


def fmt_range(lower_bps: int) -> str:
    return f"{lower_bps / 100:.2f}–{(lower_bps + 25) / 100:.2f}%"


def compute_fedwatch_snapshot(
    zq_row: pd.Series,
    asof_date: dt.date,
    lower_rate: float,
    effr: float,
    meeting_ym_set: set[tuple[int, int]],
):
    upcoming = [m for m in FOMC_MEETINGS if dt.date.fromisoformat(m["date"]) >= asof_date]
    base_lower_bps = int(round(lower_rate * 100))
    dist = {base_lower_bps: 1.0}
    r_start = effr
    results = []

    for m in upcoming:
        m_dt = dt.date.fromisoformat(m["date"])
        ny, nm = next_ym(m_dt.year, m_dt.month)
        curr_tk = zq_ticker(m_dt.year, m_dt.month)
        next_tk = zq_ticker(ny, nm)

        next_has_meeting = (ny, nm) in meeting_ym_set
        curr_px = zq_row.get(curr_tk, np.nan)
        next_px = zq_row.get(next_tk, np.nan)

        # CME 공식 산식: 익월에 FOMC가 없으면 익월 선물을 직접 사후 금리로 사용 (월말 회의 노이즈 제거)
        if (not next_has_meeting) and pd.notna(next_px):
            r_end = 100.0 - float(next_px)
            src_tk = next_tk
        elif pd.notna(curr_px):
            days_in_month = calendar.monthrange(m_dt.year, m_dt.month)[1]
            n_before = m_dt.day
            m_after = days_in_month - n_before
            a_t = 100.0 - float(curr_px)
            if m_after > 0:
                r_end = (days_in_month * a_t - n_before * r_start) / m_after
            else:
                r_end = a_t
            src_tk = curr_tk
        else:
            break

        delta_pct = r_end - r_start
        steps = delta_pct / 0.25
        k_low = math.floor(steps)
        k_high = k_low + 1
        p_high = max(0.0, min(1.0, steps - k_low))
        p_low = 1.0 - p_high

        new_dist = {}
        for bps, prob in dist.items():
            if prob < 1e-9:
                continue
            b_lo = bps + k_low * 25
            b_hi = bps + k_high * 25
            new_dist[b_lo] = new_dist.get(b_lo, 0.0) + prob * p_low
            new_dist[b_hi] = new_dist.get(b_hi, 0.0) + prob * p_high

        dist = {k: v for k, v in new_dist.items() if v >= 0.0005}
        tot = sum(dist.values())
        dist = {k: v / tot for k, v in dist.items()}

        mode_bps = max(dist, key=dist.get)
        expected_upper = sum(((bps + 25) / 100.0) * p for bps, p in dist.items())
        expected_mid = sum(((bps + 12.5) / 100.0) * p for bps, p in dist.items())

        results.append({
            "date": m["date"],
            "label": m["label"],
            "sep": m["sep"],
            "source_ticker": src_tk,
            "step_bp": round(delta_pct * 100.0, 1),
            "implied_upper": round(expected_upper, 2),
            "implied_mid": round(expected_mid, 2),
            "mode_bps": mode_bps,
            "mode_range": fmt_range(mode_bps),
            "mode_prob": round(dist[mode_bps] * 100.0, 1),
            "probs": {str(k): round(v * 100.0, 1) for k, v in sorted(dist.items())},
        })
        r_start = r_end

    return results


def build_html(payload: dict) -> str:
    data_json = json.dumps(payload, ensure_ascii=False)
    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>CME FedWatch · FOMC 금리 전망</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
<style>
  :root {{
    --bg: #191919;
    --card: #202020;
    --border: #2e2e2e;
    --text: #e5e7eb;
    --muted: #9ca3af;
    --cyan: #38bdf8;
    --amber: #f59e0b;
    --green: #10b981;
    --red: #f43f5e;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Pretendard", "Segoe UI", Roboto, sans-serif;
    padding: 8px 10px 10px 10px;
    font-size: 13px;
  }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px 12px 16px;
  }}
  .header {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 12px;
  }}
  .title-wrap {{
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }}
  .title {{
    font-size: 13.5px;
    font-weight: 600;
    color: #f3f4f6;
  }}
  .tabs {{
    display: inline-flex;
    background: #171717;
    border: 1px solid #303030;
    border-radius: 6px;
    padding: 2px;
    gap: 2px;
  }}
  .tab-btn {{
    background: transparent;
    color: var(--muted);
    border: none;
    border-radius: 4px;
    padding: 3px 9px;
    font-size: 11.5px;
    cursor: pointer;
    font-weight: 500;
  }}
  .tab-btn.active {{
    background: #2c2c2c;
    color: #ffffff;
  }}
  .summary-stat {{
    font-size: 12px;
    font-weight: 600;
    color: var(--cyan);
  }}
  .subbar {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 10px;
    font-size: 11.5px;
    color: var(--muted);
  }}
  .meeting-pills {{
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
  }}
  .pill {{
    background: #171717;
    color: var(--muted);
    border: 1px solid #303030;
    border-radius: 5px;
    padding: 3px 8px;
    font-size: 11px;
    cursor: pointer;
  }}
  .pill.active {{
    background: rgba(56, 189, 248, 0.14);
    border-color: var(--cyan);
    color: var(--cyan);
    font-weight: 600;
  }}
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 8px;
    margin-bottom: 12px;
  }}
  .kpi {{
    background: #181818;
    border: 1px solid #2b2b2b;
    border-radius: 7px;
    padding: 8px 10px;
  }}
  .kpi-label {{
    font-size: 11px;
    color: var(--muted);
    margin-bottom: 3px;
  }}
  .kpi-val {{
    font-size: 14px;
    font-weight: 700;
    color: #f9fafb;
  }}
  .kpi-sub {{
    font-size: 10.5px;
    color: var(--muted);
    margin-top: 2px;
  }}
  .panel {{ display: none; }}
  .panel.active {{ display: block; }}
  .chart-box {{
    position: relative;
    height: 215px;
    width: 100%;
  }}
  .table-wrap {{
    overflow-x: auto;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 11.5px;
    text-align: center;
  }}
  th, td {{
    padding: 6px 7px;
    border-bottom: 1px solid #2a2a2a;
    white-space: nowrap;
  }}
  th {{
    color: var(--muted);
    font-weight: 600;
    background: #1a1a1a;
  }}
  td:first-child, th:first-child {{
    text-align: left;
    padding-left: 8px;
  }}
  .sep-badge {{
    display: inline-block;
    font-size: 9.5px;
    padding: 1px 4px;
    border-radius: 3px;
    background: rgba(245, 158, 11, 0.16);
    color: var(--amber);
    margin-left: 4px;
  }}
  .footer {{
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 10px;
    padding-top: 8px;
    border-top: 1px solid #2a2a2a;
    font-size: 11px;
    color: #7c8594;
  }}
  @media (max-width: 640px) {{
    .kpi-row {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  }}
</style>
</head>
<body>
  <div class="card">
    <div class="header">
      <div class="title-wrap">
        <span class="title">6. CME FedWatch · FOMC 금리 전망 (30D FF 선물 역산)</span>
        <div class="tabs">
          <button class="tab-btn active" onclick="switchTab('dist', this)">회의별 확률</button>
          <button class="tab-btn" onclick="switchTab('matrix', this)">전체 매트릭스</button>
          <button class="tab-btn" onclick="switchTab('path', this)">내재금리 경로</button>
        </div>
      </div>
      <div class="summary-stat" id="topSummary"></div>
    </div>

    <div class="kpi-row" id="kpiRow"></div>

    <!-- 탭 1: 회의별 확률 분포 -->
    <div id="panel-dist" class="panel active">
      <div class="subbar">
        <div class="meeting-pills" id="meetingPills"></div>
        <span id="meetingMeta"></span>
      </div>
      <div class="chart-box"><canvas id="distChart"></canvas></div>
    </div>

    <!-- 탭 2: 전체 회의 확률 매트릭스 -->
    <div id="panel-matrix" class="panel">
      <div class="table-wrap"><table id="matrixTable"></table></div>
    </div>

    <!-- 탭 3: 내재 기준금리(상단) 경로 -->
    <div id="panel-path" class="panel">
      <div class="chart-box"><canvas id="pathChart"></canvas></div>
    </div>

    <div class="footer">
      <span>데이터: Yahoo Finance ZQ 선물 + FRED(DFEDTARL/U·EFFR) · 2027-10-27 전략회의(금리결정 없음) 및 12월 미개최 반영</span>
      <span id="updatedAt"></span>
    </div>
  </div>

<script>
const DATA = {data_json};
let selectedIdx = 0;
let distChart = null;
let pathChart = null;

function fmtRange(bps) {{
  const lo = (bps / 100).toFixed(2);
  const hi = ((bps + 25) / 100).toFixed(2);
  return lo + '–' + hi + '%';
}}

function switchTab(tab, btn) {{
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.getElementById('panel-' + tab).classList.add('active');
  if (tab === 'path' && !pathChart) renderPathChart();
}}

function renderHeaderAndKpis() {{
  const cur = DATA.current_meetings;
  const first = cur[0];
  const last2027 = cur.filter(m => m.date.startsWith('2027')).slice(-1)[0] || cur[cur.length - 1];
  const curUpper = DATA.current_upper;
  const curLower = DATA.current_lower;

  const actionTag = first.mode_bps > Math.round(curLower * 100)
    ? '인상'
    : (first.mode_bps < Math.round(curLower * 100) ? '인하' : '동결');

  document.getElementById('topSummary').textContent =
    `${{first.label}} ${{actionTag}}(${{first.mode_range}}) ${{first.mode_prob.toFixed(1)}}% | 연말 내재 상단 ${{last2027.implied_upper.toFixed(2)}}%`;

  document.getElementById('updatedAt').textContent =
    `Updated: ${{DATA.updated_kst}} (시장종가 ${{DATA.asof_date}})`;

  const w1 = DATA.week_ago_map[first.date];
  const w1ModeProb = w1 && w1.probs[String(first.mode_bps)] !== undefined ? w1.probs[String(first.mode_bps)] : null;
  const probDiff = w1ModeProb !== null ? (first.mode_prob - w1ModeProb) : null;
  const diffStr = probDiff !== null ? `1주 전 대비 ${{probDiff >= 0 ? '+' : ''}}${{probDiff.toFixed(1)}}%p` : '1주 전 데이터 없음';

  const netChangeBp = Math.round((last2027.implied_upper - curUpper) * 100);
  const netStr = `${{netChangeBp >= 0 ? '+' : ''}}${{netChangeBp}}bp (${{(netChangeBp / 25).toFixed(1)}}회)`;

  document.getElementById('kpiRow').innerHTML = `
    <div class="kpi">
      <div class="kpi-label">현재 연준 기준금리</div>
      <div class="kpi-val">${{curLower.toFixed(2)}}–${{curUpper.toFixed(2)}}%</div>
      <div class="kpi-sub">EFFR ${{DATA.effr.toFixed(2)}}%</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">차기 FOMC (${{first.label}})</div>
      <div class="kpi-val" style="color:${{actionTag === '인상' ? '#f59e0b' : (actionTag === '인하' ? '#10b981' : '#38bdf8')}}">${{actionTag}} ${{first.mode_prob.toFixed(1)}}%</div>
      <div class="kpi-sub">${{diffStr}}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">차기 회의 최빈 구간</div>
      <div class="kpi-val">${{first.mode_range}}</div>
      <div class="kpi-sub">기대 변화 ${{first.step_bp >= 0 ? '+' : ''}}${{first.step_bp}}bp</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">연말 내재금리 (${{last2027.label}})</div>
      <div class="kpi-val">${{last2027.implied_upper.toFixed(2)}}% <span style="font-size:11px;color:#9ca3af;font-weight:500;">(상단)</span></div>
      <div class="kpi-sub">현재 대비 ${{netStr}}</div>
    </div>
  `;
}}

function renderMeetingPills() {{
  const wrap = document.getElementById('meetingPills');
  wrap.innerHTML = '';
  DATA.current_meetings.forEach((m, idx) => {{
    const btn = document.createElement('button');
    btn.className = 'pill' + (idx === selectedIdx ? ' active' : '');
    btn.textContent = m.label + (m.sep ? ' ★' : '');
    btn.onclick = () => {{
      selectedIdx = idx;
      renderMeetingPills();
      renderDistChart();
    }};
    wrap.appendChild(btn);
  }});
}}

function renderDistChart() {{
  const m = DATA.current_meetings[selectedIdx];
  const prev = DATA.week_ago_map[m.date] || {{ probs: {{}} }};
  document.getElementById('meetingMeta').textContent =
    `산출 기준 선물: ${{m.source_ticker}}${{m.sep ? ' · 점도표(SEP) 발표' : ''}}`;

  const keysSet = new Set([
    ...Object.keys(m.probs).map(Number),
    ...Object.keys(prev.probs).map(Number),
  ]);
  const sortedKeys = Array.from(keysSet).sort((a, b) => a - b);
  const labels = sortedKeys.map(fmtRange);
  const curVals = sortedKeys.map(k => m.probs[String(k)] || 0);
  const prevVals = sortedKeys.map(k => prev.probs[String(k)] || 0);

  const ctx = document.getElementById('distChart').getContext('2d');
  if (distChart) distChart.destroy();
  distChart = new Chart(ctx, {{
    type: 'bar',
    data: {{
      labels,
      datasets: [
        {{
          label: '현재 확률 (%)',
          data: curVals,
          backgroundColor: 'rgba(56, 189, 248, 0.78)',
          borderColor: '#38bdf8',
          borderWidth: 1,
          borderRadius: 4,
        }},
        {{
          label: '1주 전 (%)',
          data: prevVals,
          backgroundColor: 'rgba(245, 158, 11, 0.35)',
          borderColor: '#f59e0b',
          borderWidth: 1,
          borderRadius: 4,
        }},
      ],
    }},
    options: {{
      responsive: true,
      maintainAspectRatio: false,
      plugins: {{
        legend: {{
          labels: {{ color: '#9ca3af', boxWidth: 11, font: {{ size: 11 }} }}
        }},
        tooltip: {{
          callbacks: {{
            label: (c) => `${{c.dataset.label}}: ${{c.parsed.y.toFixed(1)}}%`
          }}
        }}
      }},
      scales: {{
        x: {{
          ticks: {{ color: '#cbd5e1', font: {{ size: 11 }} }},
          grid: {{ display: false }}
        }},
        y: {{
          min: 0,
          max: 100,
          ticks: {{ color: '#9ca3af', font: {{ size: 11 }}, callback: v => v + '%' }},
          grid: {{ color: 'rgba(255,255,255,0.06)' }}
        }}
      }}
    }}
  }});
}}

function renderMatrixTable() {{
  const allBps = new Set();
  DATA.current_meetings.forEach(m => {{
    Object.entries(m.probs).forEach(([k, v]) => {{
      if (v >= 0.5) allBps.add(Number(k));
    }});
  }});
  const cols = Array.from(allBps).sort((a, b) => a - b);

  let html = '<thead><tr><th>FOMC 회의일</th>';
  cols.forEach(c => {{ html += `<th>${{fmtRange(c)}}</th>`; }});
  html += '<th>내재 상단</th></tr></thead><tbody>';

  DATA.current_meetings.forEach(m => {{
    html += `<tr><td>${{m.date}}${{m.sep ? '<span class="sep-badge">SEP</span>' : ''}}</td>`;
    cols.forEach(c => {{
      const v = m.probs[String(c)] || 0;
      const isMode = c === m.mode_bps;
      const alpha = Math.min(0.45, v / 180);
      const bg = v > 0 ? `rgba(56, 189, 248, ${{alpha.toFixed(2)}})` : 'transparent';
      const weight = isMode ? '700' : '400';
      const color = isMode ? '#ffffff' : (v >= 10 ? '#e5e7eb' : '#6b7280');
      html += `<td style="background:${{bg}};font-weight:${{weight}};color:${{color}}">${{v >= 0.1 ? v.toFixed(1) + '%' : '–'}}</td>`;
    }});
    html += `<td style="color:#f59e0b;font-weight:600;">${{m.implied_upper.toFixed(2)}}%</td></tr>`;
  }});
  html += '</tbody>';
  document.getElementById('matrixTable').innerHTML = html;
}}

function renderPathChart() {{
  const cur = DATA.current_meetings;
  const labels = ['현재', ...cur.map(m => m.label)];
  const curPath = [DATA.current_upper, ...cur.map(m => m.implied_upper)];
  const w1Path = [
    DATA.week_ago_upper,
    ...cur.map(m => DATA.week_ago_map[m.date] ? DATA.week_ago_map[m.date].implied_upper : null),
  ];

  const ctx = document.getElementById('pathChart').getContext('2d');
  pathChart = new Chart(ctx, {{
    type: 'line',
    data: {{
      labels,
      datasets: [
        {{
          label: '현재 시장 내재금리 (상단, %)',
          data: curPath,
          borderColor: '#38bdf8',
          backgroundColor: 'rgba(56, 189, 248, 0.12)',
          borderWidth: 2,
          pointRadius: 3.5,
          tension: 0.15,
          fill: true,
        }},
        {{
          label: '1주 전 내재금리 (상단, %)',
          data: w1Path,
          borderColor: '#f59e0b',
          borderDash: [5, 4],
          borderWidth: 1.6,
          pointRadius: 2.5,
          tension: 0.15,
          fill: false,
        }},
      ],
    }},
    options: {{
      responsive: true,
      maintainAspectRatio: false,
      plugins: {{
        legend: {{ labels: {{ color: '#9ca3af', boxWidth: 12, font: {{ size: 11 }} }} }}
      }},
      scales: {{
        x: {{
          ticks: {{ color: '#cbd5e1', font: {{ size: 11 }} }},
          grid: {{ color: 'rgba(255,255,255,0.04)' }}
        }},
        y: {{
          ticks: {{ color: '#9ca3af', font: {{ size: 11 }}, callback: v => v.toFixed(2) + '%' }},
          grid: {{ color: 'rgba(255,255,255,0.06)' }}
        }}
      }}
    }}
  }});
}}

renderHeaderAndKpis();
renderMeetingPills();
renderDistChart();
renderMatrixTable();
</script>
</body>
</html>
"""


def main():
    os.makedirs("docs", exist_ok=True)

    s_lower = fetch_fred_series("DFEDTARL", 4.00)
    s_upper = fetch_fred_series("DFEDTARU", 4.25)
    s_effr = fetch_fred_series("EFFR", 4.08)

    meeting_ym_set = {
        (dt.date.fromisoformat(m["date"]).year, dt.date.fromisoformat(m["date"]).month)
        for m in FOMC_MEETINGS
    }

    tickers = set()
    for m in FOMC_MEETINGS:
        d = dt.date.fromisoformat(m["date"])
        tickers.add(zq_ticker(d.year, d.month))
        ny, nm = next_ym(d.year, d.month)
        tickers.add(zq_ticker(ny, nm))

    closes = fetch_zq_history(sorted(tickers))
    latest_ts = closes.index[-1]
    week_ago_idx = max(0, len(closes) - 6)
    week_ago_ts = closes.index[week_ago_idx]

    cur_lower = get_value_asof(s_lower, latest_ts, 4.00)
    cur_upper = get_value_asof(s_upper, latest_ts, 4.25)
    cur_effr = get_value_asof(s_effr, latest_ts, cur_lower + 0.08)

    w1_lower = get_value_asof(s_lower, week_ago_ts, cur_lower)
    w1_upper = get_value_asof(s_upper, week_ago_ts, cur_upper)
    w1_effr = get_value_asof(s_effr, week_ago_ts, cur_effr)

    cur_meetings = compute_fedwatch_snapshot(
        closes.loc[latest_ts], latest_ts.date(), cur_lower, cur_effr, meeting_ym_set
    )
    w1_meetings = compute_fedwatch_snapshot(
        closes.loc[week_ago_ts], week_ago_ts.date(), w1_lower, w1_effr, meeting_ym_set
    )
    w1_map = {m["date"]: m for m in w1_meetings}

    kst_now = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=9)).strftime("%Y-%m-%d %H:%M KST")

    payload = {
        "updated_kst": kst_now,
        "asof_date": latest_ts.strftime("%Y-%m-%d"),
        "current_lower": round(cur_lower, 2),
        "current_upper": round(cur_upper, 2),
        "effr": round(cur_effr, 2),
        "week_ago_upper": round(w1_upper, 2),
        "current_meetings": cur_meetings[:8],
        "week_ago_map": w1_map,
    }

    with open("docs/fedwatch_widget.html", "w", encoding="utf-8") as f:
        f.write(build_html(payload))
    with open("fedwatch_latest.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"[OK] Generated docs/fedwatch_widget.html | asof={payload['asof_date']} | meetings={len(cur_meetings)}")


if __name__ == "__main__":
    main()
