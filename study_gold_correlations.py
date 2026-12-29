import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from scipy import stats

try:
    TZ_KR = ZoneInfo("Asia/Seoul")
except Exception:
    TZ_KR = timezone(timedelta(hours=9))

START_DATE = "2008-01-01"
OLD_REGIME_START = "2010-01-01"
OLD_REGIME_END = "2021-12-31"
NEW_REGIME_START = "2022-01-01"

OUT_HTML = Path("docs/gold_corr_study.html")
OUT_CSV = Path("gold_corr_metrics.csv")

HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}

YF_TICKERS = {
    "GLD": "GLD",
    "DXY": "DX-Y.NYB",
    "UUP": "UUP",
    "USDCNY": "CNY=X",
    "USDJPY": "JPY=X",
    "USDKRW": "KRW=X",
    "VIX": "^VIX",
    "VIX3M": "^VIX3M",
    "SPY": "SPY",
    "TLT": "TLT",
    "SLV": "SLV",
    "COPPER": "HG=F",
    "WTI": "CL=F",
    "GDX": "GDX",
}

FRED_SERIES = {
    "TIPS10": "DFII10",       # 미국 10년물 실질금리 (%)
    "US10Y": "DGS10",         # 미국 10년물 명목금리 (%)
    "BEI10": "T10YIE",        # 미국 10년 기대인플레이션 (%)
    "SPREAD_10Y2Y": "T10Y2Y", # 미 국채 10Y-2Y 스프레드 (%p)
    "HY_OAS": "BAMLH0A0HYM2", # 미국 하이일드 스프레드 (%)
    "NFCI": "NFCI",           # 시카고 연은 금융여건지수
    "WALCL": "WALCL",         # 연준 총자산 (Millions USD)
    "TGA": "WTREGEN",         # 재무부 일반계정 TGA (Millions USD)
    "RRP": "RRPONTSYD",       # 역레포 잔액 (Billions USD)
}

# (컬럼키, 한글명, 그룹, 변환방식: 'logret' | 'diff', 이론방향)
FACTOR_SPECS = [
    ("TIPS10", "미국 10Y 실질금리 (TIPS)", "금리·물가", "diff", "음(-)"),
    ("US10Y", "미국 10Y 명목금리", "금리·물가", "diff", "음(-)"),
    ("BEI10", "미국 10Y 기대물가 (BEI)", "금리·물가", "diff", "양(+)"),
    ("DXY", "달러 인덱스 (DXY)", "통화·환율", "logret", "음(-)"),
    ("USDJPY", "달러/엔 환율 (USD/JPY)", "통화·환율", "logret", "음(-)"),
    ("USDCNY", "달러/위안 환율 (USD/CNY)", "통화·환율", "logret", "혼조"),
    ("USDKRW", "원/달러 환율 (USD/KRW)", "통화·환율", "logret", "음(-)"),
    ("NET_LIQ", "연준 순유동성 ($T)", "유동성·커브", "logret", "양(+)"),
    ("SPREAD_10Y2Y", "장단기 금리차 (10Y-2Y)", "유동성·커브", "diff", "양(+)"),
    ("HY_OAS", "하이일드 스프레드 (HY)", "신용·변동성", "diff", "혼조"),
    ("NFCI", "금융여건지수 (NFCI)", "신용·변동성", "diff", "혼조"),
    ("VIX", "변동성 지수 (VIX)", "신용·변동성", "diff", "혼조"),
    ("TLT", "미국 장기국채 ETF (TLT)", "교차자산", "logret", "양(+)"),
    ("SPY", "S&P 500 ETF (SPY)", "교차자산", "logret", "저상관"),
    ("SLV", "은 현물 ETF (SLV)", "원자재·귀금속", "logret", "강한 양(+)"),
    ("GDX", "금광 기업 ETF (GDX)", "원자재·귀금속", "logret", "강한 양(+)"),
    ("COPPER", "구리 선물 (Copper)", "원자재·귀금속", "logret", "양(+)"),
    ("WTI", "WTI 원유 선물", "원자재·귀금속", "logret", "양(+)"),
]


def fetch_yf_series(symbol: str, start: str = START_DATE) -> pd.Series | None:
    try:
        hist = yf.Ticker(symbol).history(start=start, auto_adjust=True)
        if hist is None or hist.empty or "Close" not in hist.columns:
            return None
        s = hist["Close"].replace(0, np.nan).dropna()
        if s.index.tz is not None:
            s.index = s.index.tz_localize(None)
        s.index = s.index.normalize()
        s = s[~s.index.duplicated(keep="last")].sort_index()
        return s
    except Exception as e:
        print(f"[WARN] yfinance {symbol} 조회 실패: {e}")
        return None


def fetch_fred_series(series_id: str, start: str = START_DATE) -> pd.Series | None:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    for attempt in range(2):
        try:
            res = requests.get(url, headers=HTTP_HEADERS, timeout=20)
            res.raise_for_status()
            df = pd.read_csv(io.StringIO(res.text), na_values=[".", "", "NaN"])
            if df.shape[1] < 2:
                return None
            dt_col, val_col = df.columns[0], df.columns[1]
            df[dt_col] = pd.to_datetime(df[dt_col], errors="coerce")
            df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
            df = df.dropna(subset=[dt_col, val_col]).sort_values(dt_col)
            s = df.set_index(dt_col)[val_col]
            s = s[s.index >= pd.Timestamp(start)]
            s = s[~s.index.duplicated(keep="last")]
            return s
        except Exception as e:
            if attempt == 1:
                print(f"[WARN] FRED {series_id} 조회 실패: {e}")
    return None


def collect_raw_data() -> pd.DataFrame:
    print("[1/4] yfinance & FRED 데이터 수집 중...")
    series_map: dict[str, pd.Series] = {}

    for key, sym in YF_TICKERS.items():
        s = fetch_yf_series(sym)
        if s is not None and len(s) > 100:
            series_map[key] = s

    if "GLD" not in series_map:
        raise RuntimeError("핵심 타깃 GLD 데이터를 가져오지 못했습니다.")

    # DXY가 비어있거나 짧으면 UUP로 자동 폴백
    if "DXY" not in series_map or len(series_map["DXY"]) < 500:
        if "UUP" in series_map:
            print("[INFO] DXY 대신 UUP를 달러 프록시로 사용합니다.")
            series_map["DXY"] = series_map["UUP"]

    for key, fid in FRED_SERIES.items():
        s = fetch_fred_series(fid)
        if s is not None and len(s) > 50:
            series_map[key] = s

    # 원화 환산 금 (한투 ISA SOL 국제금 프록시 = GLD * USD/KRW)
    if "USDKRW" in series_map:
        aligned_krw = series_map["USDKRW"].reindex(series_map["GLD"].index).ffill(limit=5)
        series_map["GLD_KRW"] = series_map["GLD"] * aligned_krw

    # 연준 순유동성 ($T) = WALCL(M)/1e6 - TGA(M)/1e6 - RRP(B)/1e3
    if "WALCL" in series_map and "TGA" in series_map:
        liq_idx = series_map["WALCL"].index
        walcl_t = series_map["WALCL"] / 1_000_000.0
        tga_t = series_map["TGA"].reindex(liq_idx).ffill(limit=2) / 1_000_000.0
        if "RRP" in series_map:
            rrp_t = series_map["RRP"].reindex(liq_idx, method="ffill").fillna(0.0) / 1_000.0
        else:
            rrp_t = pd.Series(0.0, index=liq_idx)
        net_liq = (walcl_t - tga_t - rrp_t).dropna()
        net_liq = net_liq[net_liq > 0]
        series_map["NET_LIQ"] = net_liq

    # GLD 거래일 기준 일간 병합 (주간 FRED 지표는 최대 10영업일 forward-fill)
    base_idx = series_map["GLD"].index
    daily_df = pd.DataFrame(index=base_idx)
    for k, s in series_map.items():
        combined_idx = base_idx.union(s.index).sort_values()
        s_filled = s.reindex(combined_idx).ffill(limit=10)
        daily_df[k] = s_filled.reindex(base_idx)

    print(f"    -> 수집 완료: {len(daily_df)}거래일 · {len(daily_df.columns)}개 시리즈 ({base_idx[0].date()} ~ {base_idx[-1].date()})")
    return daily_df


def build_change_frames(daily_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """일간 변화량, 주간(W-FRI) 수준, 주간 변화량 데이터프레임 생성."""
    weekly_lvl = daily_df.resample("W-FRI").last().dropna(subset=["GLD"])

    logret_cols = {"GLD", "GLD_KRW", "DXY", "UUP", "USDCNY", "USDJPY", "USDKRW", "NET_LIQ", "SPY", "TLT", "SLV", "COPPER", "WTI", "GDX"}
    diff_cols = {"TIPS10", "US10Y", "BEI10", "SPREAD_10Y2Y", "HY_OAS", "NFCI", "VIX", "VIX3M"}

    daily_chg = pd.DataFrame(index=daily_df.index)
    weekly_chg = pd.DataFrame(index=weekly_lvl.index)

    for col in daily_df.columns:
        if col in logret_cols:
            s_d = daily_df[col].where(daily_df[col] > 0)
            s_w = weekly_lvl[col].where(weekly_lvl[col] > 0)
            daily_chg[col] = np.log(s_d / s_d.shift(1))
            weekly_chg[col] = np.log(s_w / s_w.shift(1))
        elif col in diff_cols:
            daily_chg[col] = daily_df[col].diff()
            weekly_chg[col] = weekly_lvl[col].diff()

    return daily_chg, weekly_lvl, weekly_chg


def safe_pearson(x: pd.Series, y: pd.Series) -> tuple[float | None, float | None, int]:
    df = pd.DataFrame({"x": x, "y": y}).replace([np.inf, -np.inf], np.nan).dropna()
    n = len(df)
    if n < 12 or df["x"].std() < 1e-12 or df["y"].std() < 1e-12:
        return None, None, n
    r, p = stats.pearsonr(df["x"].values, df["y"].values)
    if not np.isfinite(r):
        return None, None, n
    return float(r), float(p), n


def fmt_corr_cell(r: float | None, p: float | None) -> str:
    if r is None:
        return "<td class='muted'>-</td>"
    stars = "**" if (p is not None and p < 0.01) else ("*" if (p is not None and p < 0.05) else "")
    cls = "pos" if r >= 0.30 else ("danger" if r <= -0.30 else ("ok" if abs(r) >= 0.15 else "muted"))
    return f"<td class='{cls}'>{r:+.2f}{stars}</td>"


def run_standardized_ols(
    df_chg: pd.DataFrame,
    target_col: str,
    factor_cols: list[str],
    start: str | None = None,
    end: str | None = None,
) -> dict | None:
    sub = df_chg[[target_col] + [c for c in factor_cols if c in df_chg.columns]].copy()
    if start:
        sub = sub[sub.index >= pd.Timestamp(start)]
    if end:
        sub = sub[sub.index <= pd.Timestamp(end)]
    sub = sub.replace([np.inf, -np.inf], np.nan).dropna()
    used_cols = [c for c in factor_cols if c in sub.columns]
    n = len(sub)
    k = len(used_cols)
    if n < max(30, k + 10) or k == 0:
        return None

    y = sub[target_col].values * 100.0  # 주간 수익률 (%)
    X_raw = sub[used_cols].values
    means = X_raw.mean(axis=0)
    stds = X_raw.std(axis=0, ddof=1)
    stds = np.where(stds < 1e-12, 1.0, stds)
    X_std = (X_raw - means) / stds
    X_design = np.column_stack([np.ones(n), X_std])

    beta, _, _, _ = np.linalg.lstsq(X_design, y, rcond=None)
    y_hat = X_design @ beta
    resid = y - y_hat

    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / max(1, n - k - 1)

    dof = max(1, n - k - 1)
    sigma2 = ss_res / dof
    try:
        cov_b = sigma2 * np.linalg.pinv(X_design.T @ X_design)
        se = np.sqrt(np.clip(np.diag(cov_b), 1e-15, None))
    except Exception:
        se = np.ones(k + 1)

    t_vals = beta / se
    p_vals = 2.0 * stats.t.sf(np.abs(t_vals), df=dof)

    coef_map = {}
    for idx, col in enumerate(used_cols, start=1):
        coef_map[col] = {
            "beta": float(beta[idx]),
            "t": float(t_vals[idx]),
            "p": float(p_vals[idx]),
        }

    return {
        "n": n,
        "r2": r2,
        "adj_r2": adj_r2,
        "alpha": float(beta[0]),
        "coefs": coef_map,
    }


def build_macro_fair_value_gap(weekly_chg: pd.DataFrame) -> dict:
    """2010~2021 전통 거시모형으로 2022~현재 GLD 예측 궤적과 실제 GLD 괴리(구조적 프리미엄) 산출."""
    core_cols = [c for c in ["TIPS10", "DXY", "BEI10", "HY_OAS"] if c in weekly_chg.columns]
    sub = weekly_chg[["GLD"] + core_cols].replace([np.inf, -np.inf], np.nan).dropna()
    train = sub[(sub.index >= pd.Timestamp(OLD_REGIME_START)) & (sub.index <= pd.Timestamp(OLD_REGIME_END))]
    test = sub[sub.index >= pd.Timestamp(NEW_REGIME_START)]

    if len(train) < 100 or len(test) < 20:
        return {"labels": [], "actual": [], "pred": [], "gap_pct": 0.0, "train_r2": 0.0}

    X_tr = np.column_stack([np.ones(len(train)), train[core_cols].values])
    y_tr = train["GLD"].values
    beta, _, _, _ = np.linalg.lstsq(X_tr, y_tr, rcond=None)
    y_tr_hat = X_tr @ beta
    train_r2 = 1.0 - float(np.sum((y_tr - y_tr_hat) ** 2)) / max(1e-12, float(np.sum((y_tr - y_tr.mean()) ** 2)))

    X_te = np.column_stack([np.ones(len(test)), test[core_cols].values])
    y_te_pred = X_te @ beta

    actual_idx = 100.0 * np.exp(np.cumsum(test["GLD"].values))
    pred_idx = 100.0 * np.exp(np.cumsum(y_te_pred))
    gap_pct = (actual_idx[-1] / pred_idx[-1] - 1.0) * 100.0 if pred_idx[-1] > 0 else 0.0

    return {
        "labels": [d.strftime("%Y-%m-%d") for d in test.index],
        "actual": [round(float(v), 2) for v in actual_idx],
        "pred": [round(float(v), 2) for v in pred_idx],
        "gap_pct": round(float(gap_pct), 1),
        "train_r2": round(float(train_r2 * 100.0), 1),
    }


def json_safe_list(s: pd.Series) -> list:
    return [None if (pd.isna(v) or not np.isfinite(v)) else round(float(v), 3) for v in s]


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>GLD 거시 변수 상관관계 자동 분석 랩</title>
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
  .card { background: #202020; border: 1px solid #2e2e2e; border-radius: 10px; padding: 10px 12px; }
  .head { display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 6px; margin-bottom: 6px; }
  .head h2 { font-size: 13.5px; font-weight: 700; color: #f3f3f3; }
  .meta { font-size: 10px; color: #8b949e; margin-top: 2px; }
  .top-bar { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }
  .pills { display: flex; flex-wrap: wrap; gap: 5px; }
  .pill { font-size: 9.8px; padding: 2.5px 7.5px; border-radius: 5px; background: #191919; border: 1px solid #2e2e2e; color: #c9d1d9; font-variant-numeric: tabular-nums; }
  .pill.ok { border-color: #244a34; background: #16261d; color: #3fb950; font-weight: 700; }
  .pill.warn { border-color: #55421b; background: #292112; color: #e3b341; font-weight: 700; }
  .pill.danger { border-color: #5a2626; background: #2b1818; color: #ff7b72; font-weight: 700; }
  .pill.blue { border-color: #1f4266; background: #132030; color: #58a6ff; font-weight: 700; }
  .pill.gold { border-color: #5c4918; background: #2b2310; color: #f2cc60; font-weight: 700; }
  .tabs { display: inline-flex; flex-wrap: wrap; gap: 4px; background: #161616; padding: 3px; border-radius: 6px; border: 1px solid #2e2e2e; }
  .tab-btn {
    border: none; background: transparent; color: #8b949e; font-size: 10px; font-weight: 700;
    padding: 4px 9px; border-radius: 4px; cursor: pointer; transition: 0.15s;
  }
  .tab-btn.active { background: #2b2310; color: #f2cc60; }
  .tab-btn:hover:not(.active) { color: #e6e6e6; }
  .sub-tabs { display: inline-flex; gap: 4px; margin-bottom: 6px; }
  .sub-btn {
    border: 1px solid #303030; background: #191919; color: #8b949e; font-size: 9.8px; font-weight: 600;
    padding: 3px 8px; border-radius: 5px; cursor: pointer;
  }
  .sub-btn.active { border-color: #5c4918; background: #2b2310; color: #f2cc60; }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }
  .section-title { font-size: 11px; font-weight: 700; color: #d8dee4; margin: 7px 0 4px; display: flex; justify-content: space-between; align-items: center; gap: 6px; flex-wrap: wrap; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
  .panel { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 8px 10px; }
  table { width: 100%; border-collapse: collapse; font-size: 10px; }
  th, td { padding: 3.5px 5px; border-bottom: 1px solid #272727; text-align: left; font-variant-numeric: tabular-nums; line-height: 1.3; }
  th { color: #8b949e; font-weight: 600; background: #1a1a1a; }
  tr:hover { background: #252525; }
  tr.hl { background: #241f13; }
  .pos { color: #3fb950; font-weight: 700; }
  .danger { color: #ff7b72; font-weight: 700; }
  .ok { color: #58a6ff; font-weight: 700; }
  .warn { color: #e3b341; font-weight: 700; }
  .gold { color: #f2cc60; font-weight: 700; }
  .muted { color: #8b949e; }
  .tag { font-size: 9px; padding: 1px 5px; border-radius: 4px; background: #262626; color: #c9d1d9; }
  .chart-box { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 8px; height: 240px; }
  .chart-box-sm { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 8px; height: 200px; }
  .note { margin-top: 6px; font-size: 9.5px; color: #8b949e; line-height: 1.45; }
  @media (max-width: 820px) { .grid-2 { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="card">
  <div class="head">
    <div>
      <h2>GLD (국제 금 현물) 핵심 거시 변수 상관관계 · 레짐 시프트 자동 분석</h2>
      <div class="meta">표본: __SAMPLE_SPAN__ (가격=로그수익률, 금리·스프레드=변화폭 Δ · 주간 W-FRI 기준) | 기준일: __LAST_DATE__ | Updated: __NOW_STR__</div>
    </div>
  </div>

  <div class="top-bar">
    <div class="pills">__TOP_PILLS__</div>
    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab('tab-score', this)">1. 상관 스코어카드</button>
      <button class="tab-btn" onclick="switchTab('tab-roll', this)">2. 롤링 상관 추이</button>
      <button class="tab-btn" onclick="switchTab('tab-ols', this)">3. 다중회귀·시차</button>
      <button class="tab-btn" onclick="switchTab('tab-isa', this)">4. 위기장·한투 ISA</button>
    </div>
  </div>

  <!-- TAB 1 -->
  <div id="tab-score" class="tab-pane active">
    <div class="section-title" style="margin-top:2px;">
      <span>핵심 거시·교차자산 vs 국제 금(GLD) 변화량 상관계수 (* p&lt;0.05, ** p&lt;0.01)</span>
      <span class="muted" style="font-weight:400;">구 레짐(2010~2021) vs 신 레짐(2022~현재) 비교</span>
    </div>
    <table>
      <thead>
        <tr>
          <th>변수명</th><th>그룹</th><th>변환</th><th>이론방향</th>
          <th>최근 60d (일간)</th><th>최근 1Y (주간)</th>
          <th>구 레짐 (10~21)</th><th>신 레짐 (22~현재)</th><th>레짐 변화 (Δr)</th><th>현재 상태 진단</th>
        </tr>
      </thead>
      <tbody>__SCORE_ROWS__</tbody>
    </table>
    <div class="note">
      * <b>허구적 상관 방지:</b> 가격 절대값이 아니라 주간 로그수익률(Δln P) 및 금리·스프레드 변화폭(Δr)으로 산출했습니다.
      <b>Δr</b>은 신 레짐(2022~) 상관계수에서 구 레짐(2010~2021) 상관계수를 뺀 값으로, TIPS·DXY에서 양(+)의 Δr이 커질수록 전통 역상관이 약해졌음(탈동조화)을 뜻합니다.
    </div>
  </div>

  <!-- TAB 2 -->
  <div id="tab-roll" class="tab-pane">
    <div class="section-title" style="margin-top:2px;">
      <span>GLD vs 5대 핵심 변수 롤링 상관계수 추이 (상관 부호 반전 변곡점 추적)</span>
      <div class="sub-tabs" style="margin:0;">
        <button class="sub-btn active" onclick="setRollWindow('52w', this)">52주 (중기 1년)</button>
        <button class="sub-btn" onclick="setRollWindow('26w', this)">26주 (단기 6개월)</button>
      </div>
    </div>
    <div class="chart-box"><canvas id="rollChart"></canvas></div>
    <div class="note">
      * <b>판독 포인트:</b> 파란선(TIPS)과 노란선(DXY)이 0선 위로 올라오는 구간은 전통 기회비용 공식이 깨지고 <b>중앙은행 매입·재정 신뢰·지정학·투기 수급</b>이 금 가격을 지배하는 레짐입니다. 초록선(SPY)이 0 근처를 유지할수록 주식 포트폴리오 분산 효과가 유효합니다.
    </div>
  </div>

  <!-- TAB 3 -->
  <div id="tab-ols" class="tab-pane">
    <div class="grid-2">
      <div class="panel">
        <div class="section-title" style="margin-top:0;">A. 다중회귀 요인 분해 (표준화 β: 변수 +1σ 시 GLD 주간 반응 %p)</div>
        <table>
          <thead>
            <tr><th>독립 변수 (주간 변화)</th><th>구 레짐 (10~21)</th><th>신 레짐 (22~현재)</th><th>최근 2년 (104w)</th></tr>
          </thead>
          <tbody>__OLS_ROWS__</tbody>
        </table>
        <div class="note">__OLS_NOTE__</div>
      </div>

      <div class="panel">
        <div class="section-title" style="margin-top:0;">
          <span>B. 전통 모형(10~21) 예측 vs 실제 GLD (2022.01=100)</span>
          <span class="gold">구조적 괴리: __GAP_PCT__</span>
        </div>
        <div class="chart-box-sm"><canvas id="gapChart"></canvas></div>
        <div class="note">
          * 2010~2021년 TIPS·DXY·BEI·HY만으로 학습한 모형(R²=__TRAIN_R2__%)에 2022년 이후 실제 거시 데이터를 대입한 예측 궤적과 실제 GLD의 차이입니다. 두 선의 간격이 <b>전통 금융 변수로 설명되지 않는 구조적 프리미엄</b>입니다.
        </div>
      </div>
    </div>

    <div class="panel" style="margin-top:8px;">
      <div class="section-title" style="margin-top:0;">C. 선행·동행 시차(Lead-Lag) 교차상관 (신 레짐 2022~현재 · 주간 기준)</div>
      <table>
        <thead>
          <tr>
            <th>거시 변수</th><th>변수 4주 선행 (-4w)</th><th>2주 선행 (-2w)</th><th>1주 선행 (-1w)</th>
            <th>동행 (0w)</th><th>1주 후행 (+1w)</th><th>2주 후행 (+2w)</th><th>최강 시차</th>
          </tr>
        </thead>
        <tbody>__LAG_ROWS__</tbody>
      </table>
    </div>
  </div>

  <!-- TAB 4 -->
  <div id="tab-isa" class="tab-pane">
    <div class="grid-2">
      <div class="panel">
        <div class="section-title" style="margin-top:0;">A. 위기장 조건부 성과 · 상관 (2010~현재 · 주간 기준)</div>
        <table>
          <thead>
            <tr><th>시장 국면 (주간 표본수)</th><th>GLD(USD) 평균</th><th>GLD(KRW) 평균</th><th>TLT 평균</th><th>GLD-SPY 상관</th></tr>
          </thead>
          <tbody>__STRESS_ROWS__</tbody>
        </table>
        <div class="note">* 급락 초입(VIX≥25)에는 단기 유동성 매도가 섞일 수 있으나, 원화 환산(SOL 국제금 프록시)은 리스크오프 시 환율 상승이 완충 작용을 합니다.</div>
      </div>

      <div class="panel">
        <div class="section-title" style="margin-top:0;">B. 국제 금(USD) vs 한투 ISA 원화 금(GLD×KRW) 민감도</div>
        <table>
          <thead>
            <tr><th>거시 변수</th><th>GLD(USD) 1Y</th><th>ISA 원화 1Y</th><th>GLD(USD) 22~</th><th>ISA 원화 22~</th></tr>
          </thead>
          <tbody>__ISA_ROWS__</tbody>
        </table>
        <div class="note">__KRW_NOTE__</div>
      </div>
    </div>
  </div>
</div>

<script>
const rollPayload = __ROLL_JSON__;
const gapPayload = __GAP_JSON__;

let rollChart = null;
let gapChart = null;

function buildRollChart(winKey) {
  const d = rollPayload[winKey];
  const ctx = document.getElementById('rollChart');
  if (rollChart) rollChart.destroy();
  rollChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels: d.labels,
      datasets: [
        { label: 'vs 10Y TIPS (실질금리)', data: d.TIPS10, borderColor: '#58a6ff', borderWidth: 2.0, pointRadius: 0, spanGaps: true },
        { label: 'vs DXY (달러)', data: d.DXY, borderColor: '#f2cc60', borderWidth: 2.0, pointRadius: 0, spanGaps: true },
        { label: 'vs SPY (주식)', data: d.SPY, borderColor: '#3fb950', borderWidth: 1.5, pointRadius: 0, spanGaps: true },
        { label: 'vs TLT (장기채)', data: d.TLT, borderColor: '#bc8cff', borderWidth: 1.4, borderDash: [4, 3], pointRadius: 0, spanGaps: true },
        { label: 'vs HY 스프레드', data: d.HY_OAS, borderColor: '#ff7b72', borderWidth: 1.2, pointRadius: 0, spanGaps: true },
        { label: '0 기준선', data: d.labels.map(() => 0), borderColor: '#484f58', borderWidth: 1, borderDash: [2, 2], pointRadius: 0 }
      ]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: { labels: { color: '#c9d1d9', font: { size: 9.8 }, boxWidth: 12, padding: 8, filter: item => item.text !== '0 기준선' } },
        tooltip: { callbacks: { label: c => c.dataset.label === '0 기준선' ? null : `${c.dataset.label}: ${c.parsed.y !== null ? c.parsed.y.toFixed(2) : '-'}` } }
      },
      scales: {
        x: { ticks: { color: '#8b949e', maxTicksLimit: 12, font: { size: 9 } }, grid: { color: '#242424' } },
        y: { min: -1, max: 1, ticks: { color: '#8b949e', stepSize: 0.25, font: { size: 9 } }, grid: { color: '#262626' } }
      }
    }
  });
}

function buildGapChart() {
  if (gapChart || !gapPayload.labels.length) return;
  const ctx = document.getElementById('gapChart');
  gapChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels: gapPayload.labels,
      datasets: [
        { label: '실제 GLD (2022.01=100)', data: gapPayload.actual, borderColor: '#f2cc60', borderWidth: 2.2, pointRadius: 0 },
        { label: '전통 거시모형 예측 (TIPS·DXY·BEI·HY)', data: gapPayload.pred, borderColor: '#58a6ff', borderWidth: 1.7, borderDash: [4, 3], pointRadius: 0 }
      ]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: { labels: { color: '#c9d1d9', font: { size: 9.5 }, boxWidth: 11, padding: 6 } },
        tooltip: { callbacks: { label: c => `${c.dataset.label}: ${c.parsed.y.toFixed(1)}` } }
      },
      scales: {
        x: { ticks: { color: '#8b949e', maxTicksLimit: 8, font: { size: 9 } }, grid: { color: '#242424' } },
        y: { ticks: { color: '#8b949e', font: { size: 9 } }, grid: { color: '#262626' } }
      }
    }
  });
}

function setRollWindow(winKey, btn) {
  document.querySelectorAll('.sub-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  buildRollChart(winKey);
}

function switchTab(tabId, btn) {
  document.querySelectorAll('.tab-pane').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
  document.getElementById(tabId).classList.add('active');
  btn.classList.add('active');
  if (tabId === 'tab-roll') {
    if (!rollChart) buildRollChart('52w');
    else rollChart.resize();
  }
  if (tabId === 'tab-ols') {
    if (!gapChart) buildGapChart();
    else gapChart.resize();
  }
}
</script>
</body>
</html>
"""


def main() -> None:
    daily_df = collect_raw_data()
    daily_chg, weekly_lvl, weekly_chg = build_change_frames(daily_df)

    print("[2/4] 상관 스코어카드 & 레짐 시프트 분석 중...")
    w_old = weekly_chg[(weekly_chg.index >= pd.Timestamp(OLD_REGIME_START)) & (weekly_chg.index <= pd.Timestamp(OLD_REGIME_END))]
    w_new = weekly_chg[weekly_chg.index >= pd.Timestamp(NEW_REGIME_START)]
    w_1y = weekly_chg.iloc[-52:]
    d_60 = daily_chg.iloc[-60:]

    score_rows_html = []
    csv_records = []

    for col, label, grp, transform, theory in FACTOR_SPECS:
        if col not in weekly_chg.columns:
            continue
        r60, p60, _ = safe_pearson(d_60["GLD"], d_60[col])
        r1y, p1y, _ = safe_pearson(w_1y["GLD"], w_1y[col])
        rold, pold, _ = safe_pearson(w_old["GLD"], w_old[col])
        rnew, pnew, _ = safe_pearson(w_new["GLD"], w_new[col])
        delta_r = (rnew - rold) if (rnew is not None and rold is not None) else None

        if col in ("TIPS10", "US10Y", "DXY"):
            if r1y is not None and r1y <= -0.35:
                diag = "<span class='ok'>전통 역상관 강함</span>"
            elif r1y is not None and r1y > -0.10:
                diag = "<span class='gold'>탈동조화 진행</span>"
            else:
                diag = "<span class='muted'>약한 역상관</span>"
        elif col == "SPY":
            diag = "<span class='pos'>분산 효과 양호</span>" if (r1y is not None and abs(r1y) < 0.25) else "<span class='warn'>주식 동조화 주의</span>"
        else:
            if delta_r is not None and abs(delta_r) >= 0.20:
                diag = "<span class='warn'>레짐 변화 큼</span>"
            else:
                diag = "<span class='muted'>안정적</span>"

        dr_html = (
            f"<td class='{'warn' if abs(delta_r) >= 0.20 else 'muted'}'>{delta_r:+.2f}</td>"
            if delta_r is not None
            else "<td class='muted'>-</td>"
        )
        t_txt = "Δln(수익률)" if transform == "logret" else "Δ(변화폭)"
        hl = " class='hl'" if col in ("TIPS10", "DXY", "BEI10") else ""
        score_rows_html.append(
            f"<tr{hl}><td><b>{label}</b></td><td><span class='tag'>{grp}</span></td><td>{t_txt}</td><td>{theory}</td>"
            f"{fmt_corr_cell(r60, p60)}{fmt_corr_cell(r1y, p1y)}{fmt_corr_cell(rold, pold)}{fmt_corr_cell(rnew, pnew)}"
            f"{dr_html}<td>{diag}</td></tr>"
        )

        csv_records.append({
            "factor": col,
            "label": label,
            "group": grp,
            "transform": transform,
            "corr_60d_daily": round(r60, 4) if r60 is not None else np.nan,
            "corr_1y_weekly": round(r1y, 4) if r1y is not None else np.nan,
            "corr_2010_2021": round(rold, 4) if rold is not None else np.nan,
            "corr_2022_now": round(rnew, 4) if rnew is not None else np.nan,
            "regime_delta": round(delta_r, 4) if delta_r is not None else np.nan,
        })

    pd.DataFrame(csv_records).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    # 롤링 상관계수 데이터 (2011~현재)
    print("[3/4] 롤링 상관 · 다중회귀 · 시차 · 위기장/ISA 분석 중...")
    roll_cols = [c for c in ["TIPS10", "DXY", "SPY", "TLT", "HY_OAS"] if c in weekly_chg.columns]
    roll_payload = {}
    for w_key, w_len in (("52w", 52), ("26w", 26)):
        r_df = pd.DataFrame(index=weekly_chg.index)
        for c in roll_cols:
            r_df[c] = weekly_chg["GLD"].rolling(w_len).corr(weekly_chg[c])
        r_df = r_df[r_df.index >= pd.Timestamp("2011-01-01")]
        roll_payload[w_key] = {
            "labels": [d.strftime("%Y-%m-%d") for d in r_df.index],
            **{c: json_safe_list(r_df[c]) for c in ["TIPS10", "DXY", "SPY", "TLT", "HY_OAS"] if c in r_df.columns},
        }
        for c in ["TIPS10", "DXY", "SPY", "TLT", "HY_OAS"]:
            if c not in roll_payload[w_key]:
                roll_payload[w_key][c] = []

    # 다중회귀 (구 레짐 vs 신 레짐 vs 최근 2년)
    ols_factors = [
        ("TIPS10", "10Y TIPS 실질금리 (Δ)"),
        ("DXY", "달러 인덱스 DXY (Δln)"),
        ("BEI10", "10Y 기대물가 BEI (Δ)"),
        ("HY_OAS", "HY 스프레드 (Δ)"),
        ("NET_LIQ", "연준 순유동성 (Δln)"),
    ]
    f_keys = [k for k, _ in ols_factors if k in weekly_chg.columns]
    two_yr_start = (weekly_chg.index[-1] - pd.Timedelta(weeks=104)).strftime("%Y-%m-%d")

    ols_old = run_standardized_ols(weekly_chg, "GLD", f_keys, OLD_REGIME_START, OLD_REGIME_END)
    ols_new = run_standardized_ols(weekly_chg, "GLD", f_keys, NEW_REGIME_START, None)
    ols_2y = run_standardized_ols(weekly_chg, "GLD", f_keys, two_yr_start, None)

    def fmt_beta(ols_res: dict | None, key: str) -> str:
        if not ols_res or key not in ols_res["coefs"]:
            return "<td class='muted'>-</td>"
        c = ols_res["coefs"][key]
        stars = "**" if c["p"] < 0.01 else ("*" if c["p"] < 0.05 else "")
        cls = "pos" if (c["beta"] > 0 and c["p"] < 0.05) else ("danger" if (c["beta"] < 0 and c["p"] < 0.05) else "muted")
        return f"<td class='{cls}'>{c['beta']:+.2f}%p{stars} <span class='muted'>(t={c['t']:+.1f})</span></td>"

    ols_rows_html = []
    for k, lbl in ols_factors:
        ols_rows_html.append(
            f"<tr><td><b>{lbl}</b></td>{fmt_beta(ols_old, k)}{fmt_beta(ols_new, k)}{fmt_beta(ols_2y, k)}</tr>"
        )
    r2_old_s = f"{ols_old['r2']*100:.1f}% (n={ols_old['n']})" if ols_old else "-"
    r2_new_s = f"{ols_new['r2']*100:.1f}% (n={ols_new['n']})" if ols_new else "-"
    r2_2y_s = f"{ols_2y['r2']*100:.1f}% (n={ols_2y['n']})" if ols_2y else "-"
    ols_rows_html.append(
        f"<tr class='hl'><td><b>모형 설명력 (R²)</b></td><td class='ok'>{r2_old_s}</td><td class='gold'>{r2_new_s}</td><td class='warn'>{r2_2y_s}</td></tr>"
    )
    ols_note = (
        "* 다중공선성(TIPS↔DXY 동조화)을 통제한 순수 요인 민감도입니다. "
        "<b>R²가 하락할수록</b> 금리·달러 외의 수급 요인(중앙은행·재정·지정학·포지션 청산)이 가격을 더 크게 설명하고 있음을 의미합니다."
    )

    gap_payload = build_macro_fair_value_gap(weekly_chg)

    # 시차(Lead-Lag) 교차상관 (신 레짐 2022~현재)
    lag_specs = [
        ("TIPS10", "10Y TIPS 실질금리"),
        ("DXY", "달러 인덱스 (DXY)"),
        ("BEI10", "10Y 기대물가 (BEI)"),
        ("HY_OAS", "HY 스프레드"),
        ("NET_LIQ", "연준 순유동성"),
        ("SPY", "S&P 500 (SPY)"),
    ]
    lags = [-4, -2, -1, 0, 1, 2]
    lag_rows_html = []
    for k, lbl in lag_specs:
        if k not in w_new.columns:
            continue
        cells = []
        best_lag, best_abs = 0, -1.0
        for lg in lags:
            # lg < 0: 거시변수가 선행 (factor.shift(|lg|) vs GLD_t)
            # lg > 0: 거시변수가 후행 (factor.shift(-lg) vs GLD_t)
            s_shifted = w_new[k].shift(-lg)
            r_v, p_v, _ = safe_pearson(w_new["GLD"], s_shifted)
            cells.append(fmt_corr_cell(r_v, p_v))
            if r_v is not None and abs(r_v) > best_abs:
                best_abs = abs(r_v)
                best_lag = lg
        best_txt = "동행(0w)" if best_lag == 0 else (f"변수 {abs(best_lag)}주 선행" if best_lag < 0 else f"금 {best_lag}주 선행")
        lag_rows_html.append(f"<tr><td><b>{lbl}</b></td>{''.join(cells)}<td class='gold'>{best_txt}</td></tr>")

    # Tab 4-A: 위기장 조건부 분석 (2010~현재)
    w_all = weekly_chg[weekly_chg.index >= pd.Timestamp(OLD_REGIME_START)].copy()
    w_lvl_all = weekly_lvl.reindex(w_all.index)
    stress_masks = [
        ("전체 주간 (기준)", pd.Series(True, index=w_all.index)),
        ("주식 급락 주간 (SPY ≤ -1.5%)", w_all["SPY"] <= -0.015 if "SPY" in w_all else pd.Series(False, index=w_all.index)),
        ("공포장 (VIX ≥ 25)", w_lvl_all["VIX"] >= 25.0 if "VIX" in w_lvl_all else pd.Series(False, index=w_all.index)),
        ("실질금리 급등 (TIPS ≥ +10bp)", w_all["TIPS10"] >= 0.10 if "TIPS10" in w_all else pd.Series(False, index=w_all.index)),
        ("실질금리 급락 (TIPS ≤ -10bp)", w_all["TIPS10"] <= -0.10 if "TIPS10" in w_all else pd.Series(False, index=w_all.index)),
    ]
    stress_rows_html = []
    for lbl, mask in stress_masks:
        sub = w_all[mask.fillna(False)]
        cnt = len(sub)
        if cnt < 5:
            stress_rows_html.append(f"<tr><td>{lbl} (0주)</td><td colspan='4' class='muted'>표본 부족</td></tr>")
            continue
        g_usd = float((np.exp(sub["GLD"]) - 1.0).mean() * 100.0)
        g_krw = float((np.exp(sub["GLD_KRW"]) - 1.0).mean() * 100.0) if "GLD_KRW" in sub else np.nan
        tlt_m = float((np.exp(sub["TLT"]) - 1.0).mean() * 100.0) if "TLT" in sub else np.nan
        r_spy, p_spy, _ = safe_pearson(sub["GLD"], sub["SPY"]) if "SPY" in sub else (None, None, 0)

        def fmt_ret(v: float) -> str:
            if pd.isna(v):
                return "<td class='muted'>-</td>"
            c = "pos" if v > 0 else ("danger" if v < 0 else "muted")
            return f"<td class='{c}'>{v:+.2f}%</td>"

        stress_rows_html.append(
            f"<tr><td><b>{lbl}</b> <span class='muted'>({cnt}주)</span></td>"
            f"{fmt_ret(g_usd)}{fmt_ret(g_krw)}{fmt_ret(tlt_m)}{fmt_corr_cell(r_spy, p_spy)}</tr>"
        )

    # Tab 4-B: 국제 금(USD) vs 한투 ISA 원화 금(GLD_KRW)
    isa_factors = [
        ("TIPS10", "10Y TIPS 실질금리"),
        ("DXY", "달러 인덱스 (DXY)"),
        ("US10Y", "10Y 명목금리"),
        ("HY_OAS", "HY 스프레드"),
        ("SPY", "S&P 500 (SPY)"),
        ("USDKRW", "원/달러 환율 (USD/KRW)"),
    ]
    isa_rows_html = []
    for k, lbl in isa_factors:
        if k not in weekly_chg.columns:
            continue
        u_1y = safe_pearson(w_1y["GLD"], w_1y[k])
        k_1y = safe_pearson(w_1y["GLD_KRW"], w_1y[k]) if "GLD_KRW" in w_1y else (None, None, 0)
        u_new = safe_pearson(w_new["GLD"], w_new[k])
        k_new = safe_pearson(w_new["GLD_KRW"], w_new[k]) if "GLD_KRW" in w_new else (None, None, 0)
        isa_rows_html.append(
            f"<tr><td><b>{lbl}</b></td>"
            f"{fmt_corr_cell(u_1y[0], u_1y[1])}{fmt_corr_cell(k_1y[0], k_1y[1])}"
            f"{fmt_corr_cell(u_new[0], u_new[1])}{fmt_corr_cell(k_new[0], k_new[1])}</tr>"
        )

    krw_dxy_60, _, _ = safe_pearson(d_60["USDKRW"], d_60["DXY"]) if ("USDKRW" in d_60 and "DXY" in d_60) else (None, None, 0)
    krw_dxy_1y, _, _ = safe_pearson(w_1y["USDKRW"], w_1y["DXY"]) if ("USDKRW" in w_1y and "DXY" in w_1y) else (None, None, 0)
    krw_state = (
        "현재 KRW-DXY 탈동조화(환율 자연 완충 약화 구간)"
        if (krw_dxy_60 is not None and krw_dxy_60 < 0.25)
        else "현재 KRW-DXY 동조화(강달러 시 원화 환율 자연 완충 작동)"
    )
    krw_note = (
        f"* <b>한투 ISA (SOL 국제금 · 환노출) 진단:</b> 최근 60일 KRW-DXY 상관계수 <b>"
        f"{f'{krw_dxy_60:+.2f}' if krw_dxy_60 is not None else '-'}</b> (1년 주간 "
        f"<b>{f'{krw_dxy_1y:+.2f}' if krw_dxy_1y is not None else '-'}</b>) → {krw_state}."
    )

    # 상단 요약 진단 배지
    r_tips_1y, _, _ = safe_pearson(w_1y["GLD"], w_1y["TIPS10"]) if "TIPS10" in w_1y else (None, None, 0)
    r_dxy_1y, _, _ = safe_pearson(w_1y["GLD"], w_1y["DXY"]) if "DXY" in w_1y else (None, None, 0)
    r2_2y_val = (ols_2y["r2"] * 100.0) if ols_2y else 0.0

    if r_tips_1y is not None and r_tips_1y <= -0.40 and r2_2y_val >= 35.0:
        regime_pill = "<span class='pill blue'>레짐 진단: 전통 실질금리·달러 공식 우세</span>"
    elif r_tips_1y is not None and r_tips_1y > -0.15:
        regime_pill = "<span class='pill gold'>레짐 진단: 금리 탈동조화 · 구조적 수급 주도</span>"
    else:
        regime_pill = "<span class='pill warn'>레짐 진단: 전통 금리 ↔ 구조적 수급 줄다리기</span>"

    last_dt = daily_df.index[-1]
    last_gld = float(daily_df["GLD"].iloc[-1])
    last_tips = float(daily_df["TIPS10"].dropna().iloc[-1]) if "TIPS10" in daily_df and not daily_df["TIPS10"].dropna().empty else np.nan
    last_dxy = float(daily_df["DXY"].dropna().iloc[-1]) if "DXY" in daily_df and not daily_df["DXY"].dropna().empty else np.nan
    last_krw = float(daily_df["USDKRW"].dropna().iloc[-1]) if "USDKRW" in daily_df and not daily_df["USDKRW"].dropna().empty else np.nan

    top_pills = "".join([
        regime_pill,
        f"<span class='pill'>GLD: ${last_gld:,.2f}</span>",
        f"<span class='pill'>10Y TIPS: {last_tips:.2f}%</span>" if pd.notna(last_tips) else "",
        f"<span class='pill'>DXY: {last_dxy:.2f}</span>" if pd.notna(last_dxy) else "",
        f"<span class='pill'>USD/KRW: {last_krw:,.1f}</span>" if pd.notna(last_krw) else "",
        f"<span class='pill {'ok' if r_tips_1y is not None and r_tips_1y < -0.3 else 'warn'}'>1Y 상관(TIPS / DXY): {f'{r_tips_1y:+.2f}' if r_tips_1y is not None else '-'} / {f'{r_dxy_1y:+.2f}' if r_dxy_1y is not None else '-'}</span>",
    ])

    now_str = datetime.now(TZ_KR).strftime("%Y-%m-%d %H:%M KST")
    sample_span = f"{OLD_REGIME_START} ~ {last_dt.strftime('%Y-%m-%d')}"
    gap_str = f"{gap_payload['gap_pct']:+.1f}%"

    html = (
        HTML_TEMPLATE
        .replace("__SAMPLE_SPAN__", sample_span)
        .replace("__LAST_DATE__", last_dt.strftime("%Y-%m-%d"))
        .replace("__NOW_STR__", now_str)
        .replace("__TOP_PILLS__", top_pills)
        .replace("__SCORE_ROWS__", "".join(score_rows_html))
        .replace("__OLS_ROWS__", "".join(ols_rows_html))
        .replace("__OLS_NOTE__", ols_note)
        .replace("__GAP_PCT__", gap_str)
        .replace("__TRAIN_R2__", str(gap_payload["train_r2"]))
        .replace("__LAG_ROWS__", "".join(lag_rows_html))
        .replace("__STRESS_ROWS__", "".join(stress_rows_html))
        .replace("__ISA_ROWS__", "".join(isa_rows_html))
        .replace("__KRW_NOTE__", krw_note)
        .replace("__ROLL_JSON__", json.dumps(roll_payload))
        .replace("__GAP_JSON__", json.dumps(gap_payload))
    )

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"[4/4] 완료! HTML={OUT_HTML} | CSV={OUT_CSV} | 2022~ 구조적 괴리={gap_str}")


if __name__ == "__main__":
    main()
