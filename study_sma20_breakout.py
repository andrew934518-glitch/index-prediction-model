"""
SMA 20일선 → 50·100·200일선 돌파 이벤트 스터디 (확률적·통계적 검증)
- 유니버스: S&P 500 PIT(시점별 편입·편출 반영) + 미국 대표/섹터 ETF 13종
- 선행편향 차단: t일 종가 신호 확정 → t+1일 종가 진입 + 60일 절단 무결성 검사
- 착시 차단: 절대 승률 + SPY 대비 초과수익 + 동일 날짜 비신호 S&P 500 대비 Cross-Sectional Alpha
- 군집 보정: 월별(YYYY-MM) 클러스터링 t-통계량 & p-value 산출
"""

import bisect
import csv
import json
import logging
import math
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

TZ_KR = timezone(timedelta(hours=9))

START_DATE = "2016-01-01"       # 이벤트 집계 시작 (2015년은 200일선 워밍업)
PRICE_FETCH_START = "2014-12-01"
HORIZONS = [5, 20, 60, 120, 252]
HORIZON_LABELS = {5: "5D (1주)", 20: "20D (1개월)", 60: "60D (3개월)", 120: "120D (6개월)", 252: "252D (1년)"}
COOLDOWN_DAYS = 20              # 동일 종목 중복 신호 방지 쿨다운
SQUEEZE_WINDOW = 15             # 15거래일 내 3선 연속 돌파
RT_COST = 0.0030                # 왕복 거래비용 + 슬리피지 30bps (편도 15bps)
LOOKAHEAD_CUTOFF = 60

SECTOR_ETFS = [
    "SPY", "QQQ", "XLK", "XLF", "XLV", "XLY", "XLP",
    "XLE", "XLI", "XLB", "XLU", "XLRE", "XLC",
]

CACHE_DIR = Path("cache_sma20_study")
OUT_HTML = Path("docs/sma20_breakout_study.html")
OUT_CSV = Path("sma20_breakout_events.csv")

PIT_CSV_URLS = [
    "https://raw.githubusercontent.com/hanshof/sp500_constituents/main/sp_500_historical_components.csv",
    "https://raw.githubusercontent.com/hanshof/sp500_constituents/master/sp_500_historical_components.csv",
    "https://raw.githubusercontent.com/fja05680/sp500/master/S%26P%20500%20Historical%20Components%20%26%20Changes.csv",
]

DELISTED_SUFFIX_RE = re.compile(r"-\d{6}$")


def normalize_yf_ticker(raw: str) -> str | None:
    t = str(raw).strip().upper()
    if not t or DELISTED_SUFFIX_RE.search(t):
        return None
    return t.replace(".", "-")


def load_sp500_pit() -> tuple[list[tuple[pd.Timestamp, list[str]]], list[str]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / "sp500_pit.csv"
    gh_headers = {"User-Agent": "sma20-breakout-study"}

    use_cache = (
        cache_file.exists()
        and cache_file.stat().st_size > 10_000
        and (time.time() - cache_file.stat().st_mtime) < 7 * 86400
    )
    if not use_cache:
        candidate_urls = list(PIT_CSV_URLS)
        for repo in ("hanshof/sp500_constituents", "fja05680/sp500"):
            try:
                api_r = requests.get(
                    f"https://api.github.com/repos/{repo}/contents",
                    headers={**gh_headers, "Accept": "application/vnd.github.v3+json"},
                    timeout=15,
                )
                if api_r.ok:
                    found = []
                    for item in api_r.json():
                        fname = str(item.get("name", ""))
                        dl = item.get("download_url")
                        if dl and fname.lower().endswith(".csv") and "historical" in fname.lower():
                            found.append((fname, dl))
                    for _, dl in sorted(found, reverse=True):
                        if dl not in candidate_urls:
                            candidate_urls.append(dl)
            except Exception as exc:
                print(f"[PIT WARN] GitHub API 탐색 실패({repo}): {exc}")

        downloaded = False
        for url in candidate_urls:
            try:
                r = requests.get(url, headers=gh_headers, timeout=30)
                if r.ok and len(r.text) > 10_000 and "," in r.text[:300]:
                    cache_file.write_text(r.text, encoding="utf-8")
                    downloaded = True
                    print(f"[PIT] 다운로드 완료: {url.split('/')[-1]}")
                    break
            except Exception:
                continue
        if not downloaded and not cache_file.exists():
            raise RuntimeError("S&P 500 PIT CSV 다운로드에 실패했습니다.")

    snapshots: list[tuple[pd.Timestamp, list[str]]] = []
    with cache_file.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            dt = pd.to_datetime(row[0].strip(), errors="coerce")
            if pd.isna(dt):
                continue
            if len(row) == 2:
                raw_list = [x.strip().upper() for x in row[1].replace('"', "").split(",") if x.strip()]
            else:
                raw_list = [x.strip().upper() for x in row[1:] if x.strip()]
            if raw_list:
                snapshots.append((pd.Timestamp(dt).normalize(), raw_list))

    snapshots.sort(key=lambda x: x[0])

    cutoff_ts = pd.Timestamp("2015-01-01")
    all_yf: set[str] = set()
    for dt, members in snapshots:
        if dt >= cutoff_ts:
            for m in members:
                nt = normalize_yf_ticker(m)
                if nt:
                    all_yf.add(nt)
    prior = [s for s in snapshots if s[0] < cutoff_ts]
    if prior:
        for m in prior[-1][1]:
            nt = normalize_yf_ticker(m)
            if nt:
                all_yf.add(nt)

    print(f"[PIT] 스냅샷 {len(snapshots)}건 | 2015년 이후 고유 티커 {len(all_yf)}개")
    return snapshots, sorted(all_yf)


def fetch_price_panels(tickers: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    close_cache = CACHE_DIR / "prices_close.pkl"
    vol_cache = CACHE_DIR / "prices_vol.pkl"

    if (
        close_cache.exists()
        and vol_cache.exists()
        and (time.time() - close_cache.stat().st_mtime) < 24 * 3600
    ):
        c = pd.read_pickle(close_cache)
        v = pd.read_pickle(vol_cache)
        print(f"[PRICE] 캐시 로드: {c.shape[1]}개 티커 × {len(c)}거래일")
        return c, v

    full_list = sorted(set(tickers) | set(SECTOR_ETFS))
    c_parts, v_parts = [], []
    batch_size = 90
    print(f"[PRICE] yfinance 다운로드 시작 ({len(full_list)}개 티커)...")
    for start_i in range(0, len(full_list), batch_size):
        batch = full_list[start_i : start_i + batch_size]
        try:
            raw = yf.download(
                tickers=batch,
                start=PRICE_FETCH_START,
                auto_adjust=True,
                threads=True,
                progress=False,
            )
            if raw is None or raw.empty:
                continue
            if isinstance(raw.columns, pd.MultiIndex):
                c_parts.append(raw["Close"].copy())
                v_parts.append(raw["Volume"].copy())
            else:
                sym = batch[0]
                c_parts.append(raw[["Close"]].rename(columns={"Close": sym}))
                v_parts.append(raw[["Volume"]].rename(columns={"Volume": sym}))
        except Exception as exc:
            print(f"  [WARN] batch {start_i}: {exc}")
        print(f"  진행: {min(start_i + batch_size, len(full_list))}/{len(full_list)}")

    close_df = pd.concat(c_parts, axis=1)
    vol_df = pd.concat(v_parts, axis=1)
    close_df = close_df.loc[:, ~close_df.columns.duplicated()].sort_index()
    vol_df = vol_df.loc[:, ~vol_df.columns.duplicated()].sort_index()

    if close_df.index.tz is not None:
        close_df.index = close_df.index.tz_localize(None)
        vol_df.index = vol_df.index.tz_localize(None)
    close_df.index = close_df.index.normalize()
    vol_df.index = vol_df.index.normalize()

    master_idx = close_df["SPY"].replace(0, np.nan).dropna().index
    close_df = close_df.reindex(master_idx).replace(0, np.nan)
    vol_df = vol_df.reindex(master_idx)

    for etf in SECTOR_ETFS:
        if etf in close_df.columns:
            close_df[etf] = close_df[etf].ffill()
    stock_cols = [c for c in close_df.columns if c not in SECTOR_ETFS]
    close_df[stock_cols] = close_df[stock_cols].ffill(limit=2)

    valid_cols = [c for c in close_df.columns if close_df[c].notna().sum() >= 250]
    close_df = close_df[valid_cols].copy()
    vol_df = vol_df[valid_cols].copy()

    close_df.to_pickle(close_cache)
    vol_df.to_pickle(vol_cache)
    print(f"[PRICE] 저장 완료: 유효 티커 {len(valid_cols)}개")
    return close_df, vol_df


def build_pit_mask(
    dates: pd.DatetimeIndex,
    stock_cols: list[str],
    snapshots: list[tuple[pd.Timestamp, list[str]]],
) -> tuple[np.ndarray, np.ndarray]:
    """
    dates × stock_cols 불리언 PIT 멤버 마스크와 각 날짜별 원시 PIT 종목 수 반환.
    """
    col_to_j = {c: j for j, c in enumerate(stock_cols)}
    snap_dates = [s[0] for s in snapshots]
    n_days, n_cols = len(dates), len(stock_cols)
    mask = np.zeros((n_days, n_cols), dtype=bool)
    raw_counts = np.zeros(n_days, dtype=int)

    row_cache: dict[int, tuple[np.ndarray, int]] = {}
    for i, dt in enumerate(dates):
        pos = bisect.bisect_right(snap_dates, dt) - 1
        if pos < 0:
            pos = 0
        if pos not in row_cache:
            raw_m = snapshots[pos][1]
            r = np.zeros(n_cols, dtype=bool)
            for m in raw_m:
                nt = normalize_yf_ticker(m)
                if nt and nt in col_to_j:
                    r[col_to_j[nt]] = True
            row_cache[pos] = (r, len(raw_m))
        mask[i], raw_counts[i] = row_cache[pos]

    return mask, raw_counts


def extract_events(
    close_sub: pd.DataFrame,
    vol_sub: pd.DataFrame,
    spy_series: pd.Series,
    pit_mask: np.ndarray | None,
    start_ts: pd.Timestamp,
) -> tuple[pd.DataFrame, dict]:
    """
    SMA20이 50·100·200일선 모두를 상향 돌파하는 이벤트 추출 및
    익거래일(t+1) 진입 기준 다중 보유기간 수익률·초과수익 계산.
    """
    dates = close_sub.index
    cols = list(close_sub.columns)
    n_days, n_cols = close_sub.shape

    sma20 = close_sub.rolling(20, min_periods=20).mean()
    sma50 = close_sub.rolling(50, min_periods=50).mean()
    sma100 = close_sub.rolling(100, min_periods=100).mean()
    sma200 = close_sub.rolling(200, min_periods=200).mean()
    vol20 = vol_sub.rolling(20, min_periods=15).mean()

    valid_ma = sma20.notna() & sma50.notna() & sma100.notna() & sma200.notna()
    above50 = (sma20 > sma50) & valid_ma
    above100 = (sma20 > sma100) & valid_ma
    above200 = (sma20 > sma200) & valid_ma
    all_above = above50 & above100 & above200

    # 핵심 돌파 이벤트: 어제는 3선 중 하나 이상 아래(valid), 오늘은 3선 모두 위
    prev_valid = valid_ma.shift(1, fill_value=False)
    prev_all = all_above.shift(1, fill_value=False)
    cross_mat = (all_above & (~prev_all) & prev_valid).values

    # 조건 ②: 최근 SQUEEZE_WINDOW일 이내에 50·100·200선 각각 아래에 있던 날이 모두 존재
    bel50_win = ((sma20 <= sma50) & valid_ma).shift(1, fill_value=False).rolling(SQUEEZE_WINDOW, min_periods=1).max().fillna(0).values > 0
    bel100_win = ((sma20 <= sma100) & valid_ma).shift(1, fill_value=False).rolling(SQUEEZE_WINDOW, min_periods=1).max().fillna(0).values > 0
    bel200_win = ((sma20 <= sma200) & valid_ma).shift(1, fill_value=False).rolling(SQUEEZE_WINDOW, min_periods=1).max().fillna(0).values > 0
    squeeze_mat = cross_mat & bel50_win & bel100_win & bel200_win

    # 조건 ③: 최근 5거래일 내 거래량 20일 평균의 1.5배 이상 돌파
    vol_surge = ((vol_sub >= 1.5 * vol20) & vol20.notna()).rolling(5, min_periods=1).max().fillna(0).values > 0
    vol_mat = cross_mat & vol_surge

    # 조건 ④ vs ⑤: 역배열 바닥 탈출 (SMA50 < SMA200) vs 상승 추세 재돌파 (SMA50 >= SMA200)
    uptrend_mat = (sma50 >= sma200).fillna(False).values

    # t+1 종가 진입 → t+1+H 종가 청산 전방 수익률 (엄격 t+1 지연)
    c_vals = close_sub.values
    fwd_ret: dict[int, np.ndarray] = {}
    spy_fwd: dict[int, np.ndarray] = {}
    univ_ctrl_fwd: dict[int, np.ndarray] = {}

    spy_vals = spy_series.reindex(dates).values
    for h in HORIZONS:
        mat = np.full((n_days, n_cols), np.nan, dtype=float)
        if n_days > h + 1:
            p_ent = c_vals[1 : n_days - h]
            p_ext = c_vals[1 + h : n_days]
            with np.errstate(divide="ignore", invalid="ignore"):
                r_mat = p_ext / p_ent - 1.0
            r_mat[~np.isfinite(r_mat)] = np.nan
            mat[0 : n_days - h - 1] = r_mat
        fwd_ret[h] = mat

        s_arr = np.full(n_days, np.nan, dtype=float)
        if n_days > h + 1:
            with np.errstate(divide="ignore", invalid="ignore"):
                s_arr[0 : n_days - h - 1] = spy_vals[1 + h : n_days] / spy_vals[1 : n_days - h] - 1.0
        spy_fwd[h] = s_arr

        # 동일 날짜 비신호 PIT 종목 평균 수익률 (시장 베타 + 잔여 생존자 편향 동시 상쇄)
        ctrl = np.full(n_days, np.nan, dtype=float)
        if pit_mask is not None:
            ctrl_mask = pit_mask & (~cross_mat) & np.isfinite(mat)
        else:
            ctrl_mask = (~cross_mat) & np.isfinite(mat)
        cnts = ctrl_mask.sum(axis=1)
        sums = np.where(ctrl_mask, mat, 0.0).sum(axis=1)
        valid_c = cnts >= 5
        ctrl[valid_c] = sums[valid_c] / cnts[valid_c]
        univ_ctrl_fwd[h] = ctrl

    start_idx = int(dates.searchsorted(start_ts))
    last_valid_sig_idx = n_days - 2  # 익일 진입가(t+1)가 존재해야 함

    events = []
    for j, sym in enumerate(cols):
        sig_days = np.flatnonzero(cross_mat[:, j])
        last_t = -9999
        for t in sig_days:
            if t < start_idx or t > last_valid_sig_idx:
                continue
            if pit_mask is not None and not pit_mask[t, j]:
                continue
            if not np.isfinite(c_vals[t + 1, j]):
                continue
            if t - last_t < COOLDOWN_DAYS:
                continue
            last_t = int(t)

            rec = {
                "date": dates[t].strftime("%Y-%m-%d"),
                "ym": dates[t].strftime("%Y-%m"),
                "year": int(dates[t].year),
                "ticker": sym,
                "is_squeeze": bool(squeeze_mat[t, j]),
                "is_vol": bool(vol_mat[t, j]),
                "is_uptrend": bool(uptrend_mat[t, j]),
                "entry_px": float(c_vals[t + 1, j]),
            }
            for h in HORIZONS:
                r = fwd_ret[h][t, j]
                sr = spy_fwd[h][t]
                cr = univ_ctrl_fwd[h][t]
                rec[f"r_{h}"] = float(r) if np.isfinite(r) else np.nan
                rec[f"ex_spy_{h}"] = float(r - sr) if (np.isfinite(r) and np.isfinite(sr)) else np.nan
                rec[f"ex_univ_{h}"] = float(r - cr) if (np.isfinite(r) and np.isfinite(cr)) else np.nan
            events.append(rec)

    # 벤치마크(비신호 전체 PIT 표본의 기본 승률·평균수익) 기준선 산출
    base_stats = {}
    for h in HORIZONS:
        sl_rows = slice(start_idx, max(start_idx, n_days - h - 1))
        m_sub = fwd_ret[h][sl_rows]
        if pit_mask is not None:
            valid_b = pit_mask[sl_rows] & np.isfinite(m_sub)
        else:
            valid_b = np.isfinite(m_sub)
        vals_b = m_sub[valid_b]
        if len(vals_b) > 0:
            base_stats[h] = {
                "win": float((vals_b > 0).mean() * 100.0),
                "mean": float(vals_b.mean() * 100.0),
                "median": float(np.median(vals_b) * 100.0),
            }
        else:
            base_stats[h] = {"win": 0.0, "mean": 0.0, "median": 0.0}

    return pd.DataFrame(events), base_stats


def verify_no_lookahead(
    close_sub: pd.DataFrame,
    vol_sub: pd.DataFrame,
    spy_series: pd.Series,
    pit_mask: np.ndarray,
    full_events: pd.DataFrame,
    start_ts: pd.Timestamp,
) -> dict:
    if len(close_sub) <= 300 + LOOKAHEAD_CUTOFF:
        return {"passed": False, "detail": "데이터 부족"}

    c_tr = close_sub.iloc[:-LOOKAHEAD_CUTOFF].copy()
    v_tr = vol_sub.iloc[:-LOOKAHEAD_CUTOFF].copy()
    m_tr = pit_mask[:-LOOKAHEAD_CUTOFF].copy()
    ev_tr, _ = extract_events(c_tr, v_tr, spy_series.iloc[:-LOOKAHEAD_CUTOFF], m_tr, start_ts)

    cutoff_date = c_tr.index[-2].strftime("%Y-%m-%d")
    f_sub = full_events[full_events["date"] <= cutoff_date][["date", "ticker", "is_squeeze", "is_vol", "is_uptrend"]].reset_index(drop=True)
    t_sub = ev_tr[ev_tr["date"] <= cutoff_date][["date", "ticker", "is_squeeze", "is_vol", "is_uptrend"]].reset_index(drop=True)

    passed = f_sub.equals(t_sub)
    detail = (
        f"PASS ({LOOKAHEAD_CUTOFF}d 절단 · 이벤트 {len(f_sub):,}건 100% 일치)"
        if passed
        else f"FAIL (전체 {len(f_sub)}건 vs 절단 {len(t_sub)}건 불일치)"
    )
    return {"passed": passed, "detail": detail}


def summarize_horizon(df: pd.DataFrame, h: int) -> dict | None:
    col_r = f"r_{h}"
    col_spy = f"ex_spy_{h}"
    col_u = f"ex_univ_{h}"
    sub = df.dropna(subset=[col_r])
    n = len(sub)
    if n == 0:
        return None

    r = sub[col_r].values
    r_net = r - RT_COST
    wins = r[r > 0]
    losses = r[r <= 0]
    avg_win = float(wins.mean() * 100.0) if len(wins) else 0.0
    avg_loss = float(losses.mean() * 100.0) if len(losses) else 0.0
    payoff = (avg_win / abs(avg_loss)) if avg_loss < 0 else float("inf")

    ex_spy = sub[col_spy].dropna().values
    ex_u_df = sub.dropna(subset=[col_u])

    # 월별 클러스터링 t-검정 (동시 반등일 표본 과장 차단)
    m_means = ex_u_df.groupby("ym")[col_u].mean().values
    m_cnt = len(m_means)
    if m_cnt >= 5 and np.std(m_means, ddof=1) > 1e-12:
        t_stat = float(np.mean(m_means) / (np.std(m_means, ddof=1) / math.sqrt(m_cnt)))
        p_val = float(math.erfc(abs(t_stat) / math.sqrt(2.0)))
    else:
        t_stat, p_val = 0.0, 1.0

    # 월별 클러스터링 SPY 초과수익 t-검정
    m_spy = sub.dropna(subset=[col_spy]).groupby("ym")[col_spy].mean().values
    if len(m_spy) >= 5 and np.std(m_spy, ddof=1) > 1e-12:
        t_spy = float(np.mean(m_spy) / (np.std(m_spy, ddof=1) / math.sqrt(len(m_spy))))
        p_spy = float(math.erfc(abs(t_spy) / math.sqrt(2.0)))
    else:
        t_spy, p_spy = 0.0, 1.0

    return {
        "n": n,
        "months": m_cnt,
        "win_gross": float((r > 0).mean() * 100.0),
        "win_net": float((r_net > 0).mean() * 100.0),
        "mean_gross": float(r.mean() * 100.0),
        "mean_net": float(r_net.mean() * 100.0),
        "median_gross": float(np.median(r) * 100.0),
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "payoff": payoff,
        "ex_spy": float(ex_spy.mean() * 100.0) if len(ex_spy) else 0.0,
        "beat_spy": float((ex_spy > 0).mean() * 100.0) if len(ex_spy) else 0.0,
        "ex_univ": float(ex_u_df[col_u].mean() * 100.0) if len(ex_u_df) else 0.0,
        "beat_univ": float((ex_u_df[col_u] > 0).mean() * 100.0) if len(ex_u_df) else 0.0,
        "t_univ": t_stat,
        "p_univ": p_val,
        "t_spy": t_spy,
        "p_spy": p_spy,
    }


def fmt_p(p: float) -> str:
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SMA 20 → 50·100·200일선 돌파 이벤트 스터디 (확률적 검증)</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    background: #191919; color: #e6e6e6;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans KR", sans-serif;
    padding: 8px; overflow-x: hidden;
  }
  .card { max-width: 1200px; margin: 0 auto; background: #202020; border: 1px solid #2e2e2e; border-radius: 10px; padding: 12px 14px; }
  .head { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }
  .head h2 { font-size: 15px; font-weight: 700; color: #f3f3f3; }
  .meta { font-size: 11px; color: #8b949e; }
  .diag-bar { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
  .pill { font-size: 10.5px; padding: 3px 8px; border-radius: 5px; background: #191919; border: 1px solid #2e2e2e; color: #c9d1d9; }
  .pill.ok { border-color: #244a34; background: #16261d; color: #3fb950; font-weight: 600; }
  .pill.warn { border-color: #4c3f1d; background: #262115; color: #e3b341; font-weight: 600; }
  .pill.danger { border-color: #5a2626; background: #2b1818; color: #ff7b72; font-weight: 600; }
  .pill.blue { border-color: #1f4266; background: #132030; color: #58a6ff; font-weight: 600; }
  .section-title { font-size: 12px; font-weight: 700; color: #c9d1d9; margin: 12px 0 5px; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; margin-top: 8px; }
  .panel { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 8px 10px; }
  .chart-box { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 8px; height: 220px; }
  table { width: 100%; border-collapse: collapse; font-size: 11px; }
  th, td { padding: 4px 6px; border-bottom: 1px solid #2a2a2a; text-align: left; font-variant-numeric: tabular-nums; }
  th { color: #8b949e; font-weight: 600; }
  tr.hl { background: #18271e; }
  .pos { color: #3fb950; font-weight: 700; }
  .ok { color: #58a6ff; font-weight: 700; }
  .warn { color: #e3b341; font-weight: 700; }
  .danger { color: #ff7b72; font-weight: 700; }
  .note { margin-top: 8px; font-size: 10.5px; color: #8b949e; line-height: 1.5; background: #181818; border: 1px solid #2b2b2b; border-radius: 6px; padding: 8px 10px; }
  @media (max-width: 860px) { .grid-2 { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="card">
  <div class="head">
    <h2>SMA 20일선 → 50·100·200일선 상향 돌파 확률적 검증 (S&amp;P 500 PIT 10년 이벤트 스터디)</h2>
    <div class="meta">검증 기간: __PERIOD__ | 진입: 익거래일(t+1) 종가 | 비용: 왕복 30bps | 쿨다운: 20거래일 | Updated: __NOW__</div>
  </div>

  <div class="diag-bar">__BADGES__</div>

  <div class="section-title">1. 핵심 결과: 보유 기간별 상승 확률 · 손익비 · 시장(SPY) 및 비신호 종목 대비 초과수익 (기본 3선 돌파 전체)</div>
  <table>
    <thead>
      <tr>
        <th>보유 기간</th><th>표본 수 (월수)</th><th>상승확률 (기준선)</th><th>비용후 승률</th>
        <th>평균 / 중앙값</th><th>손익비 (익/손)</th><th>vs SPY 초과 (승률)</th>
        <th>vs 비신호 S&amp;P500</th><th>월별 t값 (p값)</th><th>통계 판정</th>
      </tr>
    </thead>
    <tbody>__MAIN_ROWS__</tbody>
  </table>

  <div class="grid-2">
    <div class="chart-box"><canvas id="barChart"></canvas></div>
    <div class="chart-box"><canvas id="histChart"></canvas></div>
  </div>

  <div class="section-title">2. 세부 조건별 비교 (60거래일 · 3개월 보유 기준 — 어떤 필터가 진짜 확률을 높이는가?)</div>
  <table>
    <thead>
      <tr>
        <th>세부 신호 조건</th><th>표본 수</th><th>상승확률</th><th>평균 수익률 (비용후)</th>
        <th>중앙값</th><th>손익비</th><th>vs SPY 초과 (승률)</th><th>vs 비신호 S&amp;P500</th><th>월별 t값 (p값)</th>
      </tr>
    </thead>
    <tbody>__VAR_ROWS__</tbody>
  </table>

  <div class="grid-2">
    <div class="panel">
      <div class="section-title" style="margin-top:0;">3. 연도별 성과 (60일 보유 · 기본 3선 돌파)</div>
      <table>
        <thead><tr><th>연도</th><th>신호수</th><th>상승확률</th><th>평균수익</th><th>vs SPY</th><th>vs 비신호</th></tr></thead>
        <tbody>__YEAR_ROWS__</tbody>
      </table>
    </div>

    <div class="panel">
      <div class="section-title" style="margin-top:0;">4. 미국 대표·11개 섹터 ETF 동일 신호 검증 (60일/120일)</div>
      <table>
        <thead><tr><th>보유 기간</th><th>표본 수</th><th>상승확률</th><th>평균 수익</th><th>손익비</th><th>vs SPY (승률)</th></tr></thead>
        <tbody>__ETF_ROWS__</tbody>
      </table>

      <div class="section-title" style="margin-top:10px;">5. 최근 20거래일 내 실제 돌파 포착 종목 (참고용)</div>
      <table>
        <thead><tr><th>돌파일</th><th>티커</th><th>유형</th><th>거래량1.5x</th><th>수렴15D</th></tr></thead>
        <tbody>__RECENT_ROWS__</tbody>
      </table>
    </div>
  </div>

  <div class="note">
    <b>[통계 판정 읽는 법]</b><br />
    1) <b>상승확률 (기준선)</b>: 괄호 안 숫자는 같은 기간 S&amp;P 500 PIT 종목을 아무 날이나 매수했을 때의 기본 상승 확률입니다. 신호 승률이 기준선보다 의미 있게 높아야 진짜 엣지입니다.<br />
    2) <b>vs 비신호 S&amp;P500</b>: 정확히 같은 날 돌파 신호가 뜨지 않은 나머지 S&amp;P 500 종목 평균과의 차이입니다. 시장 상승 효과와 잔여 생존자 편향을 동시에 제거한 가장 엄밀한 알파 지표입니다.<br />
    3) <b>월별 t값 (p값)</b>: 동시 반등일에 신호가 몰리는 군집 착시를 막기 위해 월별 평균 초과수익으로 계산했습니다. 보통 <b>t ≥ +2.0 (p &lt; 0.05)</b>이면 통계적으로 유의한 양(+)의 엣지, <b>|t| &lt; 2.0</b>이면 우연(노이즈) 범위로 판정합니다.
  </div>
</div>

<script>
const d = __CHART_JSON__;
new Chart(document.getElementById('barChart'), {
  type: 'bar',
  data: {
    labels: d.h_labels,
    datasets: [
      { label: '돌파 신호 평균수익 (%)', data: d.sig_mean, backgroundColor: '#3fb950' },
      { label: '비신호 S&P500 기준선 (%)', data: d.base_mean, backgroundColor: '#58a6ff' },
      { label: '동일기간 SPY 평균 (%)', data: d.spy_mean, backgroundColor: '#8b949e' }
    ]
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    plugins: {
      title: { display: true, text: '보유 기간별 평균 수익률 비교 (신호군 vs 기준선 vs SPY)', color: '#c9d1d9', font: { size: 11 } },
      legend: { labels: { color: '#c9d1d9', font: { size: 9.5 }, boxWidth: 10 } }
    },
    scales: {
      x: { ticks: { color: '#8b949e', font: { size: 10 } }, grid: { color: '#262626' } },
      y: { ticks: { color: '#8b949e', font: { size: 10 }, callback: v => v + '%' }, grid: { color: '#262626' } }
    }
  }
});

new Chart(document.getElementById('histChart'), {
  type: 'bar',
  data: {
    labels: d.hist_labels,
    datasets: [{
      label: '60일(3개월) 후 수익률 분포 (건수)',
      data: d.hist_counts,
      backgroundColor: d.hist_colors
    }]
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    plugins: {
      title: { display: true, text: '60일(3개월) 후 수익률 분포 (오른쪽 꼬리 비대칭성 확인)', color: '#c9d1d9', font: { size: 11 } },
      legend: { display: false }
    },
    scales: {
      x: { ticks: { color: '#8b949e', font: { size: 9.5 } }, grid: { color: '#262626' } },
      y: { ticks: { color: '#8b949e', font: { size: 10 } }, grid: { color: '#262626' } }
    }
  }
});
</script>
</body>
</html>
"""


def main() -> None:
    snapshots, pit_tickers = load_sp500_pit()
    close_df, vol_df = fetch_price_panels(pit_tickers)

    spy_series = close_df["SPY"].copy()
    stock_cols = [c for c in close_df.columns if c not in SECTOR_ETFS]
    etf_cols = [c for c in SECTOR_ETFS if c in close_df.columns]

    stock_close = close_df[stock_cols]
    stock_vol = vol_df[stock_cols]
    pit_mask, raw_counts = build_pit_mask(stock_close.index, stock_cols, snapshots)

    start_ts = pd.Timestamp(START_DATE)
    print("[STUDY] S&P 500 PIT 이벤트 추출 및 통계 검정 실행 중...")
    ev_df, base_stats = extract_events(stock_close, stock_vol, spy_series, pit_mask, start_ts)
    etf_df, _ = extract_events(close_df[etf_cols], vol_df[etf_cols], spy_series, None, start_ts)
    la = verify_no_lookahead(stock_close, stock_vol, spy_series, pit_mask, ev_df, start_ts)

    ev_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    # PIT 커버리지 계산
    s_i = int(stock_close.index.searchsorted(start_ts))
    valid_px = stock_close.notna().values
    cov_daily = (pit_mask[s_i:] & valid_px[s_i:]).sum(axis=1) / np.maximum(1, raw_counts[s_i:]) * 100.0
    cov_first, cov_last, cov_avg = float(cov_daily[0]), float(cov_daily[-1]), float(cov_daily.mean())

    # 1. 메인 표 (기간별)
    main_rows = []
    bar_sig, bar_base, bar_spy = [], [], []
    for h in HORIZONS:
        st = summarize_horizon(ev_df, h)
        bs = base_stats[h]
        if not st:
            continue
        bar_sig.append(round(st["mean_gross"], 2))
        bar_base.append(round(bs["mean"], 2))
        bar_spy.append(round(st["mean_gross"] - st["ex_spy"], 2))

        if st["t_univ"] >= 2.0 and st["p_univ"] < 0.05:
            verdict = "<span class='pos'>유의한 양(+) 엣지</span>"
        elif st["t_univ"] <= -2.0 and st["p_univ"] < 0.05:
            verdict = "<span class='danger'>유의한 음(-) 열위</span>"
        else:
            verdict = "<span class='warn'>유의성 없음 (노이즈)</span>"

        ex_u_cls = "pos" if st["ex_univ"] > 0 else "danger"
        ex_s_cls = "pos" if st["ex_spy"] > 0 else "danger"
        hl = " class='hl'" if h == 60 else ""
        main_rows.append(
            f"<tr{hl}><td><b>{HORIZON_LABELS[h]}</b></td>"
            f"<td>{st['n']:,} ({st['months']}개월)</td>"
            f"<td><b>{st['win_gross']:.1f}%</b> <span style='color:#8b949e'>({bs['win']:.1f}%)</span></td>"
            f"<td>{st['win_net']:.1f}%</td>"
            f"<td>{st['mean_gross']:+.2f}% / {st['median_gross']:+.2f}%</td>"
            f"<td>{st['payoff']:.2f} <span style='color:#8b949e'>({st['avg_win']:+.1f}/{st['avg_loss']:.1f})</span></td>"
            f"<td class='{ex_s_cls}'>{st['ex_spy']:+.2f}%p ({st['beat_spy']:.1f}%)</td>"
            f"<td class='{ex_u_cls}'>{st['ex_univ']:+.2f}%p</td>"
            f"<td>{st['t_univ']:+.2f} ({fmt_p(st['p_univ'])})</td>"
            f"<td>{verdict}</td></tr>"
        )

    # 2. 세부 조건별 비교 (60D 기준)
    variants = [
        ("① 기본 3선 돌파 (전체)", ev_df),
        ("② 단기 수렴 돌파 (15일 내 50·100·200 연속 돌파)", ev_df[ev_df["is_squeeze"]]),
        ("③ 거래량 폭발 동반 (5일 내 20일 평균 1.5x↑)", ev_df[ev_df["is_vol"]]),
        ("④ 역배열 바닥 탈출 (돌파 시 SMA50 < SMA200)", ev_df[~ev_df["is_uptrend"]]),
        ("⑤ 상승 추세 재돌파 (돌파 시 SMA50 ≥ SMA200)", ev_df[ev_df["is_uptrend"]]),
        ("⑥ 수렴 + 거래량 동반 (② & ③ 교집합)", ev_df[ev_df["is_squeeze"] & ev_df["is_vol"]]),
    ]
    var_rows = []
    for lbl, sub_df in variants:
        st = summarize_horizon(sub_df, 60)
        if not st:
            var_rows.append(f"<tr><td><b>{lbl}</b></td><td colspan='8'>표본 없음</td></tr>")
            continue
        ex_u_cls = "pos" if st["ex_univ"] > 0 else "danger"
        ex_s_cls = "pos" if st["ex_spy"] > 0 else "danger"
        var_rows.append(
            f"<tr><td><b>{lbl}</b></td><td>{st['n']:,}</td><td>{st['win_gross']:.1f}%</td>"
            f"<td>{st['mean_gross']:+.2f}% ({st['mean_net']:+.2f}%)</td><td>{st['median_gross']:+.2f}%</td>"
            f"<td>{st['payoff']:.2f}</td>"
            f"<td class='{ex_s_cls}'>{st['ex_spy']:+.2f}%p ({st['beat_spy']:.1f}%)</td>"
            f"<td class='{ex_u_cls}'>{st['ex_univ']:+.2f}%p</td>"
            f"<td>{st['t_univ']:+.2f} ({fmt_p(st['p_univ'])})</td></tr>"
        )

    # 3. 연도별 성과 (60D)
    yr_rows = []
    for yr, grp in ev_df.dropna(subset=["r_60"]).groupby("year"):
        w_r = (grp["r_60"] > 0).mean() * 100.0
        m_r = grp["r_60"].mean() * 100.0
        ex_s = grp["ex_spy_60"].mean() * 100.0
        ex_u = grp["ex_univ_60"].mean() * 100.0
        yr_rows.append(
            f"<tr><td><b>{yr}</b></td><td>{len(grp):,}</td><td>{w_r:.1f}%</td>"
            f"<td class='{'pos' if m_r>0 else 'danger'}'>{m_r:+.2f}%</td>"
            f"<td class='{'pos' if ex_s>0 else 'danger'}'>{ex_s:+.2f}%p</td>"
            f"<td class='{'pos' if ex_u>0 else 'danger'}'>{ex_u:+.2f}%p</td></tr>"
        )

    # 4. ETF 결과
    etf_rows = []
    for h in HORIZONS:
        st = summarize_horizon(etf_df, h)
        if not st:
            continue
        ex_s_cls = "pos" if st["ex_spy"] > 0 else "danger"
        etf_rows.append(
            f"<tr><td><b>{HORIZON_LABELS[h]}</b></td><td>{st['n']:,}</td><td>{st['win_gross']:.1f}%</td>"
            f"<td>{st['mean_gross']:+.2f}%</td><td>{st['payoff']:.2f}</td>"
            f"<td class='{ex_s_cls}'>{st['ex_spy']:+.2f}%p ({st['beat_spy']:.1f}%)</td></tr>"
        )

    # 5. 최근 20거래일 내 실제 포착 종목
    recent_cut = stock_close.index[-20].strftime("%Y-%m-%d")
    rec_df = ev_df[ev_df["date"] >= recent_cut].sort_values(["date", "ticker"], ascending=[False, True]).head(12)
    recent_rows = []
    for _, rr in rec_df.iterrows():
        typ = "상승재돌파" if rr["is_uptrend"] else "바닥탈출"
        recent_rows.append(
            f"<tr><td>{rr['date']}</td><td><b>{rr['ticker']}</b></td><td>{typ}</td>"
            f"<td>{'O' if rr['is_vol'] else '-'}</td><td>{'O' if rr['is_squeeze'] else '-'}</td></tr>"
        )
    if not recent_rows:
        recent_rows.append("<tr><td colspan='5'>최근 20거래일 내 돌파 종목 없음</td></tr>")

    # 60일 수익률 히스토그램
    r60_pct = ev_df["r_60"].dropna().values * 100.0
    bins = [-999, -20, -10, -5, 0, 5, 10, 20, 35, 999]
    b_labels = ["<-20%", "-20~-10%", "-10~-5%", "-5~0%", "0~+5%", "+5~+10%", "+10~+20%", "+20~+35%", ">+35%"]
    counts, _ = np.histogram(r60_pct, bins=bins)
    b_colors = ["#ff7b72" if i < 4 else "#3fb950" for i in range(len(b_labels))]

    # 배지
    la_cls = "ok" if la["passed"] else "danger"
    st60 = summarize_horizon(ev_df, 60)
    badges = "".join([
        f"<span class='pill {la_cls}'>선행편향: {la['detail']}</span>",
        f"<span class='pill blue'>PIT 커버리지: {cov_first:.1f}% → {cov_last:.1f}% (평균 {cov_avg:.1f}%)</span>",
        f"<span class='pill'>총 검증 이벤트: {len(ev_df):,}건 (ETF {len(etf_df):,}건)</span>",
        (
            f"<span class='pill {'ok' if st60 and st60['t_univ']>=2 else 'warn'}'>"
            f"60일 핵심 알파(vs 비신호): {st60['ex_univ']:+.2f}%p (t={st60['t_univ']:+.2f}, p={fmt_p(st60['p_univ'])})</span>"
            if st60 else ""
        ),
    ])

    chart_payload = {
        "h_labels": [HORIZON_LABELS[h] for h in HORIZONS],
        "sig_mean": bar_sig,
        "base_mean": bar_base,
        "spy_mean": bar_spy,
        "hist_labels": b_labels,
        "hist_counts": [int(x) for x in counts],
        "hist_colors": b_colors,
    }

    period_str = f"{START_DATE} ~ {stock_close.index[-1].strftime('%Y-%m-%d')}"
    now_str = datetime.now(TZ_KR).strftime("%Y-%m-%d %H:%M KST")

    html = (
        HTML_TEMPLATE
        .replace("__PERIOD__", period_str)
        .replace("__NOW__", now_str)
        .replace("__BADGES__", badges)
        .replace("__MAIN_ROWS__", "".join(main_rows))
        .replace("__VAR_ROWS__", "".join(var_rows))
        .replace("__YEAR_ROWS__", "".join(yr_rows))
        .replace("__ETF_ROWS__", "".join(etf_rows))
        .replace("__RECENT_ROWS__", "".join(recent_rows))
        .replace("__CHART_JSON__", json.dumps(chart_payload))
    )

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")

    print("\n================ SMA20 돌파 이벤트 스터디 요약 ================")
    print(f"기간: {period_str} | 선행편향: {la['detail']} | 총 이벤트: {len(ev_df):,}건")
    for h in HORIZONS:
        st = summarize_horizon(ev_df, h)
        if st:
            print(
                f"  {HORIZON_LABELS[h]:<12} | N={st['n']:4d} | 승률 {st['win_gross']:5.1f}% (기준 {base_stats[h]['win']:5.1f}%) | "
                f"평균 {st['mean_gross']:+6.2f}% | vs SPY {st['ex_spy']:+5.2f}%p | "
                f"vs 비신호 {st['ex_univ']:+5.2f}%p (t={st['t_univ']:+5.2f}, p={fmt_p(st['p_univ'])})"
            )
    print(f"HTML 저장 완료: {OUT_HTML.resolve()}")


if __name__ == "__main__":
    main()
