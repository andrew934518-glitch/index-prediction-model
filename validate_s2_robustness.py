"""
S2 위성 전략 (분기 A+B 펀더멘털 + Close > SMA200) 7대 보수적 통계·스트레스 감사 배터리
- QuantConnect 없이 무료 데이터 환경에서 수행 가능한 모든 통계적 왜곡·과최적화·생존자 편향 스트레스 검증
  Gate 1. Deflated Sharpe Ratio (Bailey & López de Prado 2014, N=20/50) & 21일 블록 부트스트랩 (2,000회)
  Gate 2. 파라미터 평탄도 (27조합 격자 + 파라미터 평균화 앙상블) & 리밸런싱 타이밍 운 (9개 분기·일자 이동)
  Gate 3. 대박주 강제 몰수 (Top 1 / Top 3 / Top 5 기여 종목 수익을 대체종목 없이 SHY로 치환)
  Gate 4. 잔여 생존자 편향 '상폐 폭탄' 몬테카를로 (실제 PIT 누락률 기반 -30%/-50%/-70% 쇼크 × 1,000회)
  Gate 5. 실행 지연(t+2, t+5) · 비용 3배(50bps) · 22% 양도세 복합 고문 테스트
  Gate 6. 레이어 분해(Ablation) & 무작위 랭킹 50회 대조 (규칙 취약성 진단)
  Gate 7. 고커버리지 최근 5년(2022~2026 · 커버리지 ~96%) · 3년 롤링 승률 · 60일 절단 무결성 검사
"""

import bisect
import csv
import json
import logging
import math
import re
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from scipy import stats

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

TZ_KR = timezone(timedelta(hours=9))
SEED = 42

START_DATE = "2016-01-04"
PRICE_FETCH_START = "2014-11-01"
BASE_SAT_COST = 0.0015
ETF_COST = 0.0010
KR_CAP_TAX = 0.22
MAX_STALE_DAYS = 210
LOOKAHEAD_CUTOFF = 60

PRICE_CACHE_DIR = Path("cache_sma20_study")
SEC_CACHE_DIR = Path("cache_sec_sma20")
SNAP_CACHE_FILE = SEC_CACHE_DIR / "sec_pit_snapshots_v1.json"

OUT_HTML = Path("docs/s2_robustness_audit.html")
OUT_JSON = Path("s2_robustness_summary.json")

SECTOR_ETFS = [
    "SPY", "QQQ", "XLK", "XLF", "XLV", "XLY", "XLP",
    "XLE", "XLI", "XLB", "XLU", "XLRE", "XLC",
]
CORE_TICKERS = [
    "SPY", "QQQ", "EWY", "EFA", "GLD", "TLT", "IEF",
    "XLP", "XLY", "HYG", "DBC", "UUP", "SHY", "^VIX",
]
TAA_RISK_ASSETS = ["SPY", "QQQ", "EWY", "EFA", "GLD", "TLT"]
TAA_SUB_CANDS = [
    ((21, 63, 126), 2), ((21, 63, 126), 3),
    ((63, 126, 189), 2), ((63, 126, 189), 3),
    ((63, 126, 252), 2), ((63, 126, 252), 3),
]
MACRO_ASSETS = ["SPY", "XLP", "GLD", "TLT", "IEF", "UUP", "HYG", "DBC", "SHY"]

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


def _parse_date(s: str) -> date | None:
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d").date()
    except Exception:
        return None


def safe_f(v: float, nd: int = 2, default: float = 0.0) -> float:
    return round(float(v), nd) if (v is not None and np.isfinite(v)) else default


def load_sp500_pit() -> tuple[list[tuple[pd.Timestamp, list[str]]], list[str]]:
    PRICE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = PRICE_CACHE_DIR / "sp500_pit.csv"
    gh_headers = {"User-Agent": "s2-robustness-audit"}

    if not (cache_file.exists() and cache_file.stat().st_size > 10_000):
        for url in PIT_CSV_URLS:
            try:
                r = requests.get(url, headers=gh_headers, timeout=30)
                if r.ok and len(r.text) > 10_000 and "," in r.text[:300]:
                    cache_file.write_text(r.text, encoding="utf-8")
                    break
            except Exception:
                continue
        if not cache_file.exists():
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
    return snapshots, sorted(all_yf)


def load_stock_and_core_panels(pit_tickers: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    close_cache = PRICE_CACHE_DIR / "prices_close.pkl"
    core_cache = PRICE_CACHE_DIR / "core_etfs_close.pkl"

    if close_cache.exists():
        close_df = pd.read_pickle(close_cache)
        print(f"[PRICE] 기존 캐시 로드: {close_df.shape[1]}개 티커 × {len(close_df)}거래일")
    else:
        full_list = sorted(set(pit_tickers) | {"SPY", "QQQ", "SHY"})
        parts = []
        for i in range(0, len(full_list), 90):
            batch = full_list[i : i + 90]
            raw = yf.download(batch, start=PRICE_FETCH_START, auto_adjust=True, threads=True, progress=False)
            if raw is None or raw.empty:
                continue
            if isinstance(raw.columns, pd.MultiIndex):
                parts.append(raw["Close"].copy())
            else:
                parts.append(raw[["Close"]].rename(columns={"Close": batch[0]}))
        close_df = pd.concat(parts, axis=1)
        close_df = close_df.loc[:, ~close_df.columns.duplicated()].sort_index()
        if close_df.index.tz is not None:
            close_df.index = close_df.index.tz_localize(None)
        close_df.index = close_df.index.normalize()
        master_idx = close_df["SPY"].replace(0, np.nan).dropna().index
        close_df = close_df.reindex(master_idx).replace(0, np.nan)
        stock_cols_tmp = [c for c in close_df.columns if c not in set(SECTOR_ETFS) | {"SHY"}]
        close_df[stock_cols_tmp] = close_df[stock_cols_tmp].ffill(limit=2)
        valid_cols = [c for c in close_df.columns if close_df[c].notna().sum() >= 250]
        close_df = close_df[valid_cols].copy()
        close_df.to_pickle(close_cache)

    master_idx = close_df.index
    stock_cols = [c for c in close_df.columns if c not in set(SECTOR_ETFS) | {"SHY"}]
    stock_close = close_df[stock_cols].copy()

    if core_cache.exists() and (time.time() - core_cache.stat().st_mtime) < 24 * 3600:
        core_raw = pd.read_pickle(core_cache)
        if all(t in core_raw.columns for t in CORE_TICKERS) and core_raw.index[-1] >= master_idx[-1]:
            return stock_close, core_raw.reindex(master_idx).ffill().bfill()

    print(f"[CORE] 코어 ETF {len(CORE_TICKERS)}종 다운로드 중...")
    raw_c = yf.download(CORE_TICKERS, start=PRICE_FETCH_START, auto_adjust=True, threads=True, progress=False)
    c_df = raw_c["Close"].copy() if isinstance(raw_c.columns, pd.MultiIndex) else raw_c[["Close"]].copy()
    if c_df.index.tz is not None:
        c_df.index = c_df.index.tz_localize(None)
    c_df.index = c_df.index.normalize()
    c_df = c_df[~c_df.index.duplicated(keep="last")].sort_index()
    c_df.to_pickle(core_cache)
    return stock_close, c_df.reindex(master_idx).ffill().bfill()


def build_pit_mask_with_counts(
    dates: pd.DatetimeIndex,
    stock_cols: list[str],
    snapshots: list[tuple[pd.Timestamp, list[str]]],
) -> tuple[np.ndarray, np.ndarray]:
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


def build_raw_fundamental_matrices(
    dates: pd.DatetimeIndex,
    stock_cols: list[str],
    snap_cache: dict[str, list[dict]],
) -> dict[str, np.ndarray]:
    """모든 파라미터 격자·Ablation 테스트를 밀리초 단위로 수행하기 위한 원시 PIT 펀더멘털 행렬."""
    n_days, n_cols = len(dates), len(stock_cols)
    d_strs = [d.strftime("%Y-%m-%d") for d in dates]
    d_objs = [d.date() for d in dates]

    rev_yoy = np.full((n_days, n_cols), np.nan, dtype=float)
    rev_accel = np.full((n_days, n_cols), np.nan, dtype=float)
    margin_exp = np.zeros((n_days, n_cols), dtype=bool)
    ocf_pos = np.zeros((n_days, n_cols), dtype=bool)
    rule40 = np.full((n_days, n_cols), np.nan, dtype=float)
    sec_valid = np.zeros((n_days, n_cols), dtype=bool)

    for j, sym in enumerate(stock_cols):
        snaps = snap_cache.get(sym)
        if not snaps:
            continue
        parsed = []
        for s in snaps:
            qe = _parse_date(s["q_end"])
            if not qe:
                continue
            ry = s.get("rev_yoy")
            ra = s.get("rev_accel")
            gd = s.get("gpm_delta")
            od = s.get("opm_delta")
            op = bool(s.get("ocf_pos")) if s.get("ocf_pos") is not None else False
            r40 = s.get("rule40")
            mexp = (gd is not None and gd > 0) or (od is not None and od > 0)
            parsed.append((
                s["filed"], qe,
                float(ry) if ry is not None else np.nan,
                float(ra) if ra is not None else np.nan,
                mexp, op,
                float(r40) if r40 is not None else np.nan,
            ))
        if not parsed:
            continue
        p = -1
        n_s = len(parsed)
        for i in range(n_days):
            ds = d_strs[i]
            while p + 1 < n_s and parsed[p + 1][0] <= ds:
                p += 1
            if p >= 0:
                _, qe, ry, ra, mexp, op, r40 = parsed[p]
                if (d_objs[i] - qe).days <= MAX_STALE_DAYS:
                    sec_valid[i, j] = True
                    rev_yoy[i, j] = ry
                    rev_accel[i, j] = ra
                    margin_exp[i, j] = mexp
                    ocf_pos[i, j] = op
                    rule40[i, j] = r40

    score_ab = np.where(
        sec_valid,
        np.nan_to_num(rule40, nan=-1e6) + 1.5 * np.nan_to_num(rev_accel, nan=-1e6),
        -1e9,
    )
    return {
        "rev_yoy": rev_yoy,
        "rev_accel": rev_accel,
        "margin_exp": margin_exp,
        "ocf_pos": ocf_pos,
        "rule40": rule40,
        "sec_valid": sec_valid,
        "score_ab": score_ab,
    }


def make_elig_mask(
    raw_f: dict[str, np.ndarray],
    px: np.ndarray,
    sma_arr: np.ndarray | None,
    rev_thr: float = 15.0,
    use_accel: bool = True,
    use_margin: bool = True,
    use_ocf: bool = True,
    r40_thr: float | None = 35.0,
) -> np.ndarray:
    m = raw_f["sec_valid"].copy()
    m &= np.isfinite(raw_f["rev_yoy"]) & (raw_f["rev_yoy"] >= rev_thr)
    if use_accel:
        m &= np.isfinite(raw_f["rev_accel"]) & (raw_f["rev_accel"] > 0.0)
    if use_margin:
        m &= raw_f["margin_exp"]
    if use_ocf:
        m &= raw_f["ocf_pos"]
    if r40_thr is not None:
        m &= np.isfinite(raw_f["rule40"]) & (raw_f["rule40"] >= r40_thr)
    if sma_arr is not None:
        m &= np.isfinite(px) & np.isfinite(sma_arr) & (px > sma_arr)
    return m


def compute_core_engine(core_df: pd.DataFrame, start_idx: int) -> dict[str, np.ndarray]:
    all_assets = list(dict.fromkeys(TAA_RISK_ASSETS + MACRO_ASSETS))
    sig_assets = list(dict.fromkeys(all_assets + ["XLY"]))
    px = core_df[all_assets]
    vix = core_df["^VIX"]
    daily_ret = px.pct_change(fill_method=None).fillna(0.0)
    idx = px.index
    n = len(idx)

    rebal_days = [i for i in range(start_idx, n - 1) if (i == start_idx or idx[i].month != idx[i - 1].month)]
    core_exec: dict[int, dict[str, float]] = {}

    for i in rebal_days:
        px_h = px.iloc[: i + 1]
        cand_ws = []
        for lbs, top_k in TAA_SUB_CANDS:
            mom = {
                sym: float(np.mean([px_h[sym].iloc[-1] / px_h[sym].iloc[-1 - min(lb, len(px_h) - 1)] - 1.0 for lb in lbs]))
                for sym in TAA_RISK_ASSETS + ["SHY"]
            }
            ranked = sorted(TAA_RISK_ASSETS, key=lambda x: mom[x], reverse=True)[:top_k]
            passed = [s for s in ranked if mom[s] > mom["SHY"]]
            w = {s: 0.0 for s in all_assets}
            w["SHY"] = (top_k - len(passed)) / top_k
            if passed:
                vols = px_h[passed].pct_change(fill_method=None).iloc[-60:].std().replace(0, np.nan).fillna(0.01)
                inv_v = 1.0 / vols
                rb = len(passed) / top_k
                for s in passed:
                    w[s] = float(rb * inv_v[s] / inv_v.sum())
            cand_ws.append(w)
        w_taa = {s: float(np.mean([cw[s] for cw in cand_ws])) for s in all_assets}
        tot_t = sum(w_taa.values())
        w_taa = {s: v / tot_t for s, v in w_taa.items()} if tot_t > 0 else w_taa

        w_mac = {s: 0.0 for s in all_assets}
        v_now = float(vix.iloc[i])
        r63 = {s: float(core_df[s].iloc[i] / core_df[s].iloc[max(0, i - 63)] - 1.0) for s in sig_assets}

        if v_now < 18.0:
            p1 = {"SPY": 0.50, "HYG": 0.50}
        elif v_now < 25.0:
            p1 = {"SPY": 0.25, "XLP": 0.25, "IEF": 0.25, "GLD": 0.25}
        else:
            p1 = {"TLT": 0.40, "GLD": 0.40, "SHY": 0.20}
        p2 = {"SPY": 0.50, "HYG": 0.50} if r63["HYG"] > r63["IEF"] else {"TLT": 0.35, "IEF": 0.35, "GLD": 0.30}
        p3 = {"SPY": 0.60, "GLD": 0.20, "DBC": 0.20} if r63["XLY"] > r63["XLP"] else {"XLP": 0.40, "TLT": 0.30, "GLD": 0.30}
        if r63["DBC"] > 0.0 and r63["DBC"] > r63["TLT"]:
            p4 = {"GLD": 0.40, "DBC": 0.30, "UUP": 0.30}
        elif r63["UUP"] > 0.0:
            p4 = {"UUP": 0.40, "SHY": 0.30, "GLD": 0.30}
        else:
            p4 = {"TLT": 0.40, "GLD": 0.30, "IEF": 0.30}
        for p_dict in (p1, p2, p3, p4):
            for k, val in p_dict.items():
                w_mac[k] += 0.25 * val

        core_exec[i + 1] = {s: 0.50 * w_taa[s] + 0.50 * w_mac[s] for s in all_assets}

    ret_mat = daily_ret[all_assets].values.astype(float)
    n_sim = n - start_idx
    eq = np.ones(n_sim, dtype=float)
    w = np.zeros(len(all_assets), dtype=float)
    w[all_assets.index("SHY")] = 1.0
    cur_eq = 1.0
    for t in range(start_idx, n):
        r_t = ret_mat[t]
        gross_r = float(np.dot(w, r_t)) if t > start_idx else 0.0
        w_after = w * (1.0 + r_t)
        if w_after.sum() > 0:
            w = w_after / w_after.sum()
        cost = 0.0
        if t in core_exec:
            target = np.array([core_exec[t][c] for c in all_assets], dtype=float)
            diff = np.abs(target - w)
            if np.all(diff < 0.05):
                eff = w.copy()
            else:
                moved = diff >= 0.05
                eff = w.copy()
                avail = 1.0 - float(w[~moved].sum())
                m_sum = float(target[moved].sum())
                if m_sum > 0.0 and avail >= 0.0:
                    eff[moved] = target[moved] * (avail / m_sum)
                else:
                    eff = target.copy()
            cost = float(np.abs(eff - w).sum()) * ETF_COST
            w = eff
        if t > start_idx:
            cur_eq *= (1.0 + gross_r - cost)
        eq[t - start_idx] = cur_eq

    spy_eq = core_df["SPY"].values[start_idx:] / core_df["SPY"].values[start_idx]
    qqq_eq = core_df["QQQ"].values[start_idx:] / core_df["QQQ"].values[start_idx]
    shy_eq = core_df["SHY"].values[start_idx:] / core_df["SHY"].values[start_idx]
    return {"CORE": eq, "SPY": spy_eq, "QQQ": qqq_eq, "SHY": shy_eq}


def get_rebal_signal_days(
    dates: pd.DatetimeIndex,
    start_idx: int,
    rebal_months: tuple[int, ...],
    day_offset: int = 0,
    exec_delay: int = 1,
) -> set[int]:
    n = len(dates)
    ym_days: dict[tuple[int, int], list[int]] = {}
    for i in range(start_idx, n - exec_delay):
        ym = (dates[i].year, dates[i].month)
        ym_days.setdefault(ym, []).append(i)

    sig_days = {start_idx}
    for (y, m), idxs in ym_days.items():
        if m in rebal_months:
            sig_days.add(idxs[min(day_offset, len(idxs) - 1)])
    return sig_days


def simulate_s2_variant(
    dates: pd.DatetimeIndex,
    stock_cols: list[str],
    px: np.ndarray,
    shy_px: np.ndarray,
    pit_mask: np.ndarray,
    elig_mask: np.ndarray,
    score_arr: np.ndarray,
    start_idx: int,
    max_slots: int = 12,
    buffer_rank: int = 24,
    band_thr: float = 0.05,
    cost_rate: float = BASE_SAT_COST,
    rebal_months: tuple[int, ...] = (3, 6, 9, 12),
    day_offset: int = 0,
    exec_delay: int = 1,
    random_rank: bool = False,
    rng: np.random.Generator | None = None,
    record_details: bool = False,
) -> dict:
    n_days, n_cols = px.shape
    n_sim = n_days - start_idx
    eq_arr = np.ones(n_sim, dtype=float)
    eq_at = np.ones(n_sim, dtype=float)

    sig_days = get_rebal_signal_days(dates, start_idx, rebal_months, day_offset, exec_delay)
    exec_queue: dict[int, dict[int, float]] = {}

    cash = 1.0
    positions: dict[int, dict] = {}
    turnover_sum = 0.0
    yr_pnl: dict[int, float] = {}
    cum_tax = 0.0

    # 상세 추적용 (Top-N 대박주 제거 & 상폐 폭탄 몬테카를로 입력)
    rebal_log: list[dict] = []
    ticker_excess_contrib = np.zeros(n_cols, dtype=float)
    daily_ticker_deltas: list[dict[int, float]] = [] if record_details else []

    for t in range(start_idx, n_days):
        idx = t - start_idx
        cur_yr = int(dates[t].year)
        shy_r = (shy_px[t] / shy_px[t - 1] - 1.0) if (t > start_idx and np.isfinite(shy_px[t]) and np.isfinite(shy_px[t - 1]) and shy_px[t - 1] > 0) else 0.0
        if t > start_idx:
            cash *= (1.0 + shy_r)

        # 시가평가 & 일간 종목별 초과 기여 기록 (전일 보유 비중 기준)
        prev_eq = eq_arr[idx - 1] if idx > 0 else 1.0
        val_stocks = 0.0
        missing_j = []
        day_delta_map: dict[int, float] = {}
        for j, pos in positions.items():
            old_p = pos["last_px"]
            p_now = px[t, j]
            if np.isfinite(p_now) and p_now > 0:
                pos["last_px"] = p_now
                if record_details and idx > 0 and old_p > 0 and prev_eq > 0:
                    w_prev = (pos["shares"] * old_p) / prev_eq
                    r_j = p_now / old_p - 1.0
                    ex_c = w_prev * (r_j - shy_r)
                    ticker_excess_contrib[j] += ex_c
                    day_delta_map[j] = ex_c
            else:
                missing_j.append(j)
            val_stocks += pos["shares"] * pos["last_px"]
        if record_details:
            daily_ticker_deltas.append(day_delta_map)

        equity = cash + val_stocks

        # 예약된 리밸런싱 주문 집행
        if t in exec_queue:
            tgt_map = exec_queue.pop(t)
            day_notional = 0.0
            prev_held = set(positions.keys())

            for j in list(positions.keys()):
                pos = positions[j]
                p_exec = px[t, j] if (np.isfinite(px[t, j]) and px[t, j] > 0) else pos["last_px"]
                cur_val = pos["shares"] * p_exec
                cur_w = cur_val / equity if equity > 0 else 0.0
                tgt_w = tgt_map.get(j, 0.0)
                if tgt_w == 0.0:
                    gross = cur_val
                    cost = gross * cost_rate
                    cash += gross - cost
                    day_notional += gross
                    yr_pnl[cur_yr] = yr_pnl.get(cur_yr, 0.0) + (p_exec - pos["avg_cost"]) * pos["shares"] - cost
                    del positions[j]
                elif cur_w - tgt_w >= band_thr:
                    sell_val = (cur_w - tgt_w) * equity
                    sell_sh = min(pos["shares"], sell_val / p_exec)
                    gross = sell_sh * p_exec
                    cost = gross * cost_rate
                    cash += gross - cost
                    pos["shares"] -= sell_sh
                    day_notional += gross
                    yr_pnl[cur_yr] = yr_pnl.get(cur_yr, 0.0) + (p_exec - pos["avg_cost"]) * sell_sh - cost

            newly_opened = 0
            for j, tgt_w in tgt_map.items():
                if tgt_w <= 0:
                    continue
                p_exec = px[t, j]
                if not (np.isfinite(p_exec) and p_exec > 0):
                    continue
                cur_val = positions[j]["shares"] * p_exec if j in positions else 0.0
                cur_w = cur_val / equity if equity > 0 else 0.0
                if j not in positions or (tgt_w - cur_w >= band_thr):
                    buy_val = max(0.0, tgt_w * equity - cur_val)
                    actual_buy = min(buy_val, cash / (1.0 + cost_rate))
                    if actual_buy > 1e-6:
                        sh = actual_buy / p_exec
                        cost = actual_buy * cost_rate
                        cash -= (actual_buy + cost)
                        day_notional += actual_buy
                        if j in positions:
                            o_sh, o_c = positions[j]["shares"], positions[j]["avg_cost"]
                            positions[j]["avg_cost"] = (o_sh * o_c + actual_buy + cost) / (o_sh + sh)
                            positions[j]["shares"] += sh
                        else:
                            newly_opened += 1
                            positions[j] = {"shares": sh, "avg_cost": p_exec * (1.0 + cost_rate), "last_px": p_exec}

            if equity > 0 and day_notional > 0:
                turnover_sum += 0.5 * day_notional / equity
            if record_details:
                rebal_log.append({
                    "sim_idx": idx,
                    "raw_t": t,
                    "n_new": newly_opened,
                    "n_held": len(positions),
                    "slot_w": 1.0 / max_slots,
                })

        for j in missing_j:
            if j in positions:
                pos = positions[j]
                gross = pos["shares"] * pos["last_px"]
                cost = gross * cost_rate
                cash += gross - cost
                yr_pnl[cur_yr] = yr_pnl.get(cur_yr, 0.0) + (pos["last_px"] - pos["avg_cost"]) * pos["shares"] - cost
                del positions[j]

        equity = cash + sum(pos["shares"] * pos["last_px"] for pos in positions.values())
        eq_arr[idx] = equity

        if t > start_idx and dates[t].year != dates[t - 1].year:
            prev_yr = int(dates[t - 1].year)
            if yr_pnl.get(prev_yr, 0.0) > 0:
                cum_tax += yr_pnl[prev_yr] * KR_CAP_TAX
        eq_at[idx] = max(0.05, equity - cum_tax)

        # 인과적 시그널 생성
        if t in sig_days and t + exec_delay < n_days:
            elig = [
                j for j in range(n_cols)
                if pit_mask[t, j] and elig_mask[t, j] and np.isfinite(px[t, j]) and px[t, j] > 0
            ]
            if random_rank and rng is not None:
                rng.shuffle(elig)
            else:
                elig.sort(key=lambda j: (-score_arr[t, j], stock_cols[j]))

            if buffer_rank > 0:
                top_buf = set(elig[:buffer_rank])
                selected = [j for j in sorted(positions.keys()) if j in top_buf]
                if not random_rank:
                    selected.sort(key=lambda j: (-score_arr[t, j], stock_cols[j]))
                selected = selected[:max_slots]
                sel_set = set(selected)
                for j in elig:
                    if len(selected) >= max_slots:
                        break
                    if j not in sel_set:
                        selected.append(j)
                        sel_set.add(j)
            else:
                selected = elig[:max_slots]

            slot_w = 1.0 / max_slots
            exec_queue[t + exec_delay] = {j: slot_w for j in selected}

    last_yr = int(dates[-1].year)
    eq_at[-1] = max(0.05, eq_arr[-1] - (cum_tax + max(0.0, yr_pnl.get(last_yr, 0.0)) * KR_CAP_TAX))

    return {
        "equity": eq_arr,
        "eq_at": eq_at,
        "turnover": turnover_sum * (252.0 / max(1, n_sim)) * 100.0,
        "rebal_log": rebal_log,
        "ticker_contrib": ticker_excess_contrib,
        "daily_ticker_deltas": daily_ticker_deltas,
    }


def blend_quarterly_single(
    eq_core: np.ndarray,
    eq_sat: np.ndarray,
    dates: pd.DatetimeIndex,
    w_core: float = 0.80,
    w_sat: float = 0.20,
    rebal_cost: float = 0.0012,
) -> np.ndarray:
    r_c = pd.Series(eq_core).pct_change().fillna(0.0).values
    r_s = pd.Series(eq_sat).pct_change().fillna(0.0).values
    n = len(dates)
    out = np.ones(n, dtype=float)
    vc, vs = w_core, w_sat
    for t in range(1, n):
        vc *= (1.0 + r_c[t])
        vs *= (1.0 + r_s[t])
        tot = vc + vs
        if dates[t].month != dates[t - 1].month and dates[t].month in (3, 6, 9, 12):
            delta = abs(vc - tot * w_core)
            tot -= delta * rebal_cost
            vc = tot * w_core
            vs = tot * w_sat
        out[t] = tot
    return out


def blend_quarterly_batch(
    r_core: np.ndarray,
    r_sat_mat: np.ndarray,
    is_q_rebal: np.ndarray,
    w_core: float = 0.80,
    w_sat: float = 0.20,
    rebal_cost: float = 0.0012,
) -> np.ndarray:
    """(M × N) 몬테카를로 수익률 행렬을 코어와 분기 리밸런싱으로 벡터화 합산."""
    m_runs, n_days = r_sat_mat.shape
    out = np.ones((m_runs, n_days), dtype=float)
    vc = np.full(m_runs, w_core, dtype=float)
    vs = np.full(m_runs, w_sat, dtype=float)
    for t in range(1, n_days):
        vc *= (1.0 + r_core[t])
        vs *= (1.0 + r_sat_mat[:, t])
        tot = vc + vs
        if is_q_rebal[t]:
            delta = np.abs(vc - tot * w_core)
            tot -= delta * rebal_cost
            vc = tot * w_core
            vs = tot * w_sat
        out[:, t] = tot
    return out


def quick_metrics(eq: np.ndarray, dates: pd.DatetimeIndex, shy_ret: np.ndarray, eq_at: np.ndarray | None = None) -> dict:
    rets = pd.Series(eq).pct_change().fillna(0.0).values
    years = max(1e-6, (dates[-1] - dates[0]).days / 365.25)
    cagr = ((eq[-1] / eq[0]) ** (1.0 / years) - 1.0) * 100.0
    cagr_at = (((eq_at[-1] / eq_at[0]) ** (1.0 / years) - 1.0) * 100.0) if eq_at is not None else cagr
    sd = float(np.std(rets, ddof=1))
    ex = rets - shy_ret
    sharpe = float((np.mean(ex) / sd) * math.sqrt(252)) if sd > 1e-12 else 0.0
    dd = eq / np.maximum.accumulate(eq) - 1.0
    mdd = float(dd.min()) * 100.0
    calmar = (cagr / abs(mdd)) if mdd < -1e-6 else 0.0
    return {"cagr": cagr, "cagr_at": cagr_at, "sharpe": sharpe, "mdd": mdd, "calmar": calmar, "rets": rets}


def compute_dsr_and_minbtl(ex_rets: np.ndarray, n_trials: int, emp_sr_var: float | None = None) -> dict:
    """Bailey & López de Prado (2014) Deflated Sharpe Ratio (DSR) & 95% 신뢰 최소 백테스트 연수."""
    T = len(ex_rets)
    sr_hat = float(np.mean(ex_rets) / np.std(ex_rets, ddof=1))
    g3 = float(stats.skew(ex_rets))
    g4 = float(stats.kurtosis(ex_rets, fisher=False))
    denom = max(1e-12, (1.0 - g3 * sr_hat + ((g4 - 1.0) / 4.0) * (sr_hat ** 2)) / (T - 1))
    se_sr = math.sqrt(denom)

    # 순수 PSR (SR > 0)
    psr_0 = float(stats.norm.cdf(sr_hat / se_sr))

    # DSR (N회 탐색 페널티)
    emc = 0.5772156649
    z1 = float(stats.norm.ppf(1.0 - 1.0 / n_trials))
    z2 = float(stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
    e_max_z = (1.0 - emc) * z1 + emc * z2

    var_null = 1.0 / (T - 1)
    sr0_null = math.sqrt(var_null) * e_max_z
    dsr_null = float(stats.norm.cdf((sr_hat - sr0_null) / se_sr))

    if emp_sr_var is not None and emp_sr_var > 0:
        sr0_emp = math.sqrt(emp_sr_var) * e_max_z
        dsr_emp = float(stats.norm.cdf((sr_hat - sr0_emp) / se_sr))
    else:
        sr0_emp, dsr_emp = sr0_null, dsr_null

    # 95% 신뢰수준에서 SR > 0을 입증하는 데 필요한 최소 백테스트 연수
    z95 = float(stats.norm.ppf(0.95))
    min_yrs_95 = ((z95 ** 2) * (1.0 - g3 * sr_hat + ((g4 - 1.0) / 4.0) * (sr_hat ** 2)) / max(1e-12, sr_hat ** 2)) / 252.0

    return {
        "sr_ann": sr_hat * math.sqrt(252),
        "skew": g3,
        "kurt": g4,
        "psr_0": psr_0 * 100.0,
        "sr0_null_ann": sr0_null * math.sqrt(252),
        "dsr_null": dsr_null * 100.0,
        "sr0_emp_ann": sr0_emp * math.sqrt(252),
        "dsr_emp": dsr_emp * 100.0,
        "min_yrs_95": min_yrs_95,
    }


def run_block_bootstrap(
    r_s2: np.ndarray,
    r_core: np.ndarray,
    r_c80_s2: np.ndarray,
    r_c80_qqq: np.ndarray,
    r_shy: np.ndarray,
    n_boot: int = 2000,
    block_len: int = 21,
) -> dict:
    """21거래일(1개월) 블록 부트스트랩 2,000회 — 자기상관·변동성 군집·자산간 상관 보존."""
    rng = np.random.default_rng(SEED)
    T = len(r_s2)
    n_blocks = int(math.ceil(T / block_len))
    starts = rng.integers(0, T - block_len + 1, size=(n_boot, n_blocks))
    offsets = np.arange(block_len)
    idx_mat = (starts[:, :, None] + offsets[None, None, :]).reshape(n_boot, -1)[:, :T]

    def batch_stats(r_arr: np.ndarray, shy_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ex = r_arr - shy_arr
        sd = np.std(r_arr, axis=1, ddof=1)
        sh = np.where(sd > 1e-12, (np.mean(ex, axis=1) / sd) * math.sqrt(252), 0.0)
        eq = np.cumprod(1.0 + r_arr, axis=1)
        yrs = T / 252.0
        cagr = (eq[:, -1] ** (1.0 / yrs) - 1.0) * 100.0
        peaks = np.maximum.accumulate(eq, axis=1)
        mdd = np.min(eq / peaks - 1.0, axis=1) * 100.0
        calmar = np.where(mdd < -1e-6, cagr / np.abs(mdd), 0.0)
        return sh, calmar, mdd

    shy_b = r_shy[idx_mat]
    sh_s2, cal_s2, _ = batch_stats(r_s2[idx_mat], shy_b)
    sh_core, cal_core, _ = batch_stats(r_core[idx_mat], shy_b)
    sh_c80s, cal_c80s, mdd_c80s = batch_stats(r_c80_s2[idx_mat], shy_b)
    sh_c80q, cal_c80q, mdd_c80q = batch_stats(r_c80_qqq[idx_mat], shy_b)

    return {
        "s2_sh_ci": (float(np.percentile(sh_s2, 2.5)), float(np.percentile(sh_s2, 97.5))),
        "s2_sh_pos_pct": float((sh_s2 > 0).mean() * 100.0),
        "c80s_beat_core_sh_pct": float((sh_c80s > sh_core).mean() * 100.0),
        "c80s_beat_core_cal_pct": float((cal_c80s > cal_core).mean() * 100.0),
        "c80s_beat_qqq_cal_pct": float((cal_c80s > cal_c80q).mean() * 100.0),
        "c80s_better_mdd_qqq_pct": float((mdd_c80s > mdd_c80q).mean() * 100.0),
    }


def run_delisting_shock_mc(
    r_s2: np.ndarray,
    r_core: np.ndarray,
    r_shy: np.ndarray,
    dates: pd.DatetimeIndex,
    rebal_log: list[dict],
    miss_rates_sim: np.ndarray,
    n_mc: int = 1000,
) -> list[dict]:
    """실제 PIT 누락률(miss_rate)만큼 매 분기 상장폐지 폭탄(-30%/-50%/-70%)을 무작위 주입."""
    rng = np.random.default_rng(SEED + 7)
    T = len(r_s2)
    is_q_rebal = np.zeros(T, dtype=bool)
    for i in range(1, T):
        if dates[i].month != dates[i - 1].month and dates[i].month in (3, 6, 9, 12):
            is_q_rebal[i] = True

    quarters = []
    for k, ev in enumerate(rebal_log):
        q_start = ev["sim_idx"]
        q_end = rebal_log[k + 1]["sim_idx"] if (k + 1 < len(rebal_log)) else (T - 1)
        if q_end - q_start >= 8:
            p_miss = float(miss_rates_sim[q_start])
            quarters.append((q_start, q_end, max(1, ev["n_new"]), ev["n_held"], ev["slot_w"], p_miss))

    scenarios = [
        ("A. 현실-보수 (-30% 상폐 손실 · 1.0x 누락률)", 1.0, 0.30),
        ("B. 가혹 (-50% 상폐 손실 · 1.0x 누락률)", 1.0, 0.50),
        ("C. 극한 파산 (-70% 폭탄 · 1.5x 누락률)", 1.5, 0.70),
    ]
    out_list = []
    yrs = (dates[-1] - dates[0]).days / 365.25

    for name, p_mult, loss_pct in scenarios:
        r_mat = np.tile(r_s2, (n_mc, 1))
        daily_slot_drop = 1.0 - (1.0 - loss_pct) ** (1.0 / 5.0)
        tot_bombs = np.zeros(n_mc, dtype=int)

        for q_start, q_end, n_new, n_held, slot_w, p_miss in quarters:
            p_eff = min(0.90, p_miss * p_mult)
            # 신규 편입 슬롯 + 기존 보유 슬롯(25% 위험도) 모두 상폐 폭탄 노출 가정
            hits_new = rng.binomial(n_new, p_eff, size=n_mc)
            hits_old = rng.binomial(max(0, n_held - n_new), min(0.90, p_eff * 0.25), size=n_mc)
            hits = np.minimum(max(1, n_held), hits_new + hits_old)
            tot_bombs += hits

            hit_mc = np.flatnonzero(hits > 0)
            if len(hit_mc) > 0:
                hi_day = max(q_start + 2, q_end - 6)
                d0s = rng.integers(q_start + 1, hi_day + 1, size=len(hit_mc))
                for idx_m, d0 in zip(hit_mc, d0s):
                    k_h = int(hits[idx_m])
                    shock_per_day = min(0.50, k_h * slot_w * daily_slot_drop)
                    r_mat[idx_m, d0 : d0 + 5] -= shock_per_day

        r_mat = np.clip(r_mat, -0.95, None)
        # S2 단독 충격 지표
        eq_s2 = np.cumprod(1.0 + r_mat, axis=1)
        cagr_s2 = (eq_s2[:, -1] ** (1.0 / yrs) - 1.0) * 100.0
        ex_s2 = r_mat - r_shy[None, :]
        sd_s2 = np.std(r_mat, axis=1, ddof=1)
        sh_s2 = (np.mean(ex_s2, axis=1) / sd_s2) * math.sqrt(252)
        mdd_s2 = np.min(eq_s2 / np.maximum.accumulate(eq_s2, axis=1) - 1.0, axis=1) * 100.0

        # Core 80% + Shocked S2 20% 합산 지표
        eq_b = blend_quarterly_batch(r_core, r_mat, is_q_rebal, 0.80, 0.20)
        r_b = np.diff(eq_b, axis=1, prepend=1.0) / np.maximum(1e-9, np.concatenate([np.ones((n_mc, 1)), eq_b[:, :-1]], axis=1))
        r_b[:, 0] = 0.0
        cagr_b = (eq_b[:, -1] ** (1.0 / yrs) - 1.0) * 100.0
        sh_b = (np.mean(r_b - r_shy[None, :], axis=1) / np.std(r_b, axis=1, ddof=1)) * math.sqrt(252)
        mdd_b = np.min(eq_b / np.maximum.accumulate(eq_b, axis=1) - 1.0, axis=1) * 100.0
        cal_b = cagr_b / np.maximum(1e-6, np.abs(mdd_b))

        out_list.append({
            "name": name,
            "avg_bombs": float(tot_bombs.mean()),
            "s2_cagr_med": float(np.median(cagr_s2)),
            "s2_cagr_p5": float(np.percentile(cagr_s2, 5)),
            "s2_sh_med": float(np.median(sh_s2)),
            "s2_sh_p5": float(np.percentile(sh_s2, 5)),
            "b_cagr_med": float(np.median(cagr_b)),
            "b_cagr_p5": float(np.percentile(cagr_b, 5)),
            "b_sh_med": float(np.median(sh_b)),
            "b_sh_p5": float(np.percentile(sh_b, 5)),
            "b_mdd_med": float(np.median(mdd_b)),
            "b_mdd_p5": float(np.percentile(mdd_b, 5)),
            "b_cal_med": float(np.median(cal_b)),
            "b_cal_p5": float(np.percentile(cal_b, 5)),
            "b_cagr_samples": cagr_b.tolist(),
        })
    return out_list


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>S2 위성 전략 7대 보수적 통계·스트레스 감사 리포트</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    background: #191919; color: #e6e6e6;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans KR", sans-serif;
    padding: 8px; overflow-x: hidden;
  }
  .card { max-width: 1280px; margin: 0 auto; background: #202020; border: 1px solid #2e2e2e; border-radius: 10px; padding: 12px 14px; }
  .head { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }
  .head h2 { font-size: 15px; font-weight: 700; color: #f3f3f3; }
  .meta { font-size: 11px; color: #8b949e; }
  .diag-bar { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
  .pill { font-size: 10.5px; padding: 3px 8px; border-radius: 5px; background: #191919; border: 1px solid #2e2e2e; color: #c9d1d9; }
  .pill.ok { border-color: #244a34; background: #16261d; color: #3fb950; font-weight: 600; }
  .pill.warn { border-color: #4c3f1d; background: #262115; color: #e3b341; font-weight: 600; }
  .pill.danger { border-color: #5a2626; background: #2b1818; color: #ff7b72; font-weight: 600; }
  .pill.blue { border-color: #1f4266; background: #132030; color: #58a6ff; font-weight: 600; }
  .verdict-box { background: #18212b; border: 1px solid #26425f; border-radius: 8px; padding: 9px 12px; margin-bottom: 10px; font-size: 11.5px; line-height: 1.55; }
  .section-title { font-size: 12px; font-weight: 700; color: #c9d1d9; margin: 13px 0 5px; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; margin-top: 8px; }
  .panel { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 8px 10px; }
  .chart-box { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 8px; height: 235px; }
  table { width: 100%; border-collapse: collapse; font-size: 10.7px; }
  th, td { padding: 4.5px 5.5px; border-bottom: 1px solid #2a2a2a; text-align: left; font-variant-numeric: tabular-nums; }
  th { color: #8b949e; font-weight: 600; background: #1a1a1a; }
  tr.hl { background: #17271d; }
  tr.ctrl { background: #1e222b; }
  .pos { color: #3fb950; font-weight: 700; }
  .ok { color: #58a6ff; font-weight: 700; }
  .warn { color: #e3b341; font-weight: 700; }
  .danger { color: #ff7b72; font-weight: 700; }
  .sub { color: #8b949e; font-size: 9.7px; }
  .note { margin-top: 10px; font-size: 10.5px; color: #8b949e; line-height: 1.55; background: #181818; border: 1px solid #2b2b2b; border-radius: 6px; padding: 8px 10px; }
  @media (max-width: 920px) { .grid-2 { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="card">
  <div class="head">
    <h2>S2 위성 전략 (분기 A+B 펀더멘털 + Close &gt; SMA200) 7대 보수적 통계·스트레스 감사</h2>
    <div class="meta">기간: __PERIOD__ | 기본 비용: 15bps | 표본: __NDAYS__거래일 | Updated: __NOW__</div>
  </div>

  <div class="diag-bar">__BADGES__</div>
  <div class="verdict-box">__VERDICT_HTML__</div>

  <div class="section-title">0. 7대 보수적 감사 종합 스코어카드 (Pass / Fail)</div>
  <table>
    <thead><tr><th>감사 관문</th><th>검증 항목</th><th>핵심 실측 결과</th><th>통과 기준</th><th>판정</th></tr></thead>
    <tbody>__SCORE_ROWS__</tbody>
  </table>

  <div class="grid-2">
    <div class="panel">
      <div class="section-title" style="margin-top:0;">Gate 1. 다중 테스트 보정 (DSR · Bailey 2014) &amp; 21D 블록 부트스트랩</div>
      <table>
        <thead><tr><th>통계 지표</th><th>실측치</th><th>해석</th></tr></thead>
        <tbody>__G1_ROWS__</tbody>
      </table>
    </div>
    <div class="panel">
      <div class="section-title" style="margin-top:0;">Gate 3. 대박주 강제 몰수 (대체 종목 없이 SHY 치환)</div>
      <table>
        <thead><tr><th>제거 조건 (제외된 최고 기여 종목)</th><th>S2 CAGR (샤프)</th><th>Core80+S2 CAGR</th><th>Core80+S2 샤프 / 칼마</th></tr></thead>
        <tbody>__G3_ROWS__</tbody>
      </table>
    </div>
  </div>

  <div class="section-title">Gate 4. 잔여 생존자 편향 '상폐 폭탄' 몬테카를로 (실제 PIT 누락률 __MISS_RANGE__ × 1,000회)</div>
  <table>
    <thead>
      <tr>
        <th>상폐 폭탄 시나리오 (평균 피격 수)</th>
        <th>S2 중앙 CAGR (하위5%)</th><th>S2 중앙 샤프 (하위5%)</th>
        <th>Core80+S2 중앙 CAGR (하위5%)</th><th>Core80+S2 중앙 샤프 (하위5%)</th>
        <th>Core80+S2 중앙 MDD (하위5%)</th><th>Core80+S2 중앙 칼마 (하위5%)</th>
      </tr>
    </thead>
    <tbody>__G4_ROWS__</tbody>
  </table>

  <div class="grid-2">
    <div class="chart-box"><canvas id="mcChart"></canvas></div>
    <div class="chart-box"><canvas id="timingChart"></canvas></div>
  </div>

  <div class="grid-2">
    <div class="panel">
      <div class="section-title" style="margin-top:0;">Gate 2-A. 파라미터 평탄도 (27조합 격자 &amp; 파라미터 평균화 앙상블)</div>
      <table>
        <thead><tr><th>구분</th><th>CAGR</th><th>순샤프</th><th>MDD</th><th>Core80+Sat 칼마</th></tr></thead>
        <tbody>__G2A_ROWS__</tbody>
      </table>
    </div>
    <div class="panel">
      <div class="section-title" style="margin-top:0;">Gate 2-B. 리밸런싱 타이밍 운 검사 (3개 분기월 × 3개 일자 이동 = 9일정)</div>
      <table>
        <thead><tr><th>리밸런싱 일정</th><th>S2 CAGR (샤프)</th><th>S2 MDD</th><th>Core80+Sat 칼마</th><th>vs Core(0.60)</th></tr></thead>
        <tbody>__G2B_ROWS__</tbody>
      </table>
    </div>
  </div>

  <div class="grid-2">
    <div class="panel">
      <div class="section-title" style="margin-top:0;">Gate 5. 실행 지연 · 비용 3배 · 양도세(22%) 복합 고문 테스트</div>
      <table>
        <thead><tr><th>고문 조건</th><th>S2 CAGR</th><th>세후 추정(22%)</th><th>순샤프</th><th>MDD</th><th>Core80+S2 칼마</th></tr></thead>
        <tbody>__G5_ROWS__</tbody>
      </table>
    </div>
    <div class="panel">
      <div class="section-title" style="margin-top:0;">Gate 6. 규칙 분해 (Ablation) &amp; 무작위 랭킹 50회 대조</div>
      <table>
        <thead><tr><th>제거/변형 규칙</th><th>S2 CAGR</th><th>순샤프</th><th>MDD</th><th>칼마 변화</th></tr></thead>
        <tbody>__G6_ROWS__</tbody>
      </table>
    </div>
  </div>

  <div class="section-title">Gate 7. 고커버리지 최근 구간 (2020~2026 · 2022~2026) &amp; 3년 롤링 윈도우 승률</div>
  <table>
    <thead>
      <tr>
        <th>포트폴리오</th><th>최근 7년(20~26) CAGR (샤프 / MDD)</th>
        <th>최근 5년(22~26 · 커버리지 95%+) CAGR (샤프 / MDD / 칼마)</th><th>3년 롤링 비교</th>
      </tr>
    </thead>
    <tbody>__G7_ROWS__</tbody>
  </table>

  <div class="note">
    <b>[보수적 최종 해석 가이드]</b><br />
    1) <b>7개 관문 중 6~7개 PASS</b>: 무료 데이터 한계를 감안하더라도 통계적 견고성이 매우 높아, 규칙을 완전 동결한 뒤 <b>6개월 실시간 봉인 전진 검증(또는 소액 파일럿)</b>으로 승격할 자격이 충분합니다.<br />
    2) <b>4~5개 PASS</b>: 엣지는 존재하나 특정 조건(세금·생존자 편향·타이밍)에 민감하므로 <b>파라미터 평균화 앙상블</b>로 단순화하거나 <b>관찰용 스크리너</b>로만 활용하는 것이 안전합니다.<br />
    3) <b>3개 이하 PASS</b>: 백테스트 과최적화 또는 생존자 편향 착시 비중이 크므로 위성 모델화를 중단하고 <b>기존 Core 100%(또는 ISA QQQ 20%)</b>를 유지합니다.
  </div>
</div>

<script>
const d = __CHART_JSON__;
new Chart(document.getElementById('mcChart'), {
  type: 'bar',
  data: {
    labels: d.mc_labels,
    datasets: [{
      label: '상폐 폭탄(-50% · 1,000회) Core80+S2 CAGR 분포',
      data: d.mc_counts,
      backgroundColor: d.mc_colors
    }]
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    plugins: {
      title: { display: true, text: 'Gate 4: -50% 상폐 폭탄 1,000회 시 Core80+S2 CAGR 분포 (초록=Core 단독 초과)', color: '#c9d1d9', font: { size: 10.5 } },
      legend: { display: false }
    },
    scales: {
      x: { ticks: { color: '#8b949e', font: { size: 9 } }, grid: { color: '#262626' } },
      y: { ticks: { color: '#8b949e', font: { size: 9.5 } }, grid: { color: '#262626' } }
    }
  }
});

new Chart(document.getElementById('timingChart'), {
  type: 'bar',
  data: {
    labels: d.tm_labels,
    datasets: [
      { label: 'Core80+S2 칼마 (일정별)', data: d.tm_calmars, backgroundColor: d.tm_colors },
      { label: 'Core 100% 기준 칼마', data: d.tm_core_line, type: 'line', borderColor: '#58a6ff', borderDash: [4,3], borderWidth: 1.8, pointRadius: 0 }
    ]
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    plugins: {
      title: { display: true, text: 'Gate 2-B: 리밸런싱 월·일자 이동(9일정) 시 Core80+S2 칼마비율 안정성', color: '#c9d1d9', font: { size: 10.5 } },
      legend: { labels: { color: '#c9d1d9', font: { size: 9.5 }, boxWidth: 10 } }
    },
    scales: {
      x: { ticks: { color: '#8b949e', font: { size: 9 } }, grid: { color: '#262626' } },
      y: { ticks: { color: '#8b949e', font: { size: 9.5 } }, grid: { color: '#262626' } }
    }
  }
});
</script>
</body>
</html>
"""


def main() -> None:
    if not SNAP_CACHE_FILE.exists():
        raise FileNotFoundError(f"{SNAP_CACHE_FILE} 캐시가 없습니다.")

    snapshots, pit_tickers = load_sp500_pit()
    stock_close, core_df = load_stock_and_core_panels(pit_tickers)
    dates = stock_close.index
    stock_cols = list(stock_close.columns)
    start_idx = int(dates.searchsorted(pd.Timestamp(START_DATE)))
    sim_dates = dates[start_idx:]

    pit_mask, raw_counts = build_pit_mask_with_counts(dates, stock_cols, snapshots)
    snap_cache = json.loads(SNAP_CACHE_FILE.read_text(encoding="utf-8"))
    raw_f = build_raw_fundamental_matrices(dates, stock_cols, snap_cache)

    px = stock_close.values.astype(float)
    shy_px = core_df["SHY"].values.astype(float)
    smas = {lb: stock_close.rolling(lb, min_periods=lb).mean().values.astype(float) for lb in (150, 200, 250)}

    # 실제 PIT 누락률 계산 (시뮬레이션 기간)
    valid_px = np.isfinite(px)
    cov_daily = (pit_mask[start_idx:] & valid_px[start_idx:]).sum(axis=1) / np.maximum(1, raw_counts[start_idx:])
    miss_rates_sim = np.clip(1.0 - cov_daily, 0.0, 0.50)
    miss_first, miss_last, miss_avg = float(miss_rates_sim[0] * 100), float(miss_rates_sim[-1] * 100), float(miss_rates_sim.mean() * 100)
    print(f"[INFO] PIT 누락률: 초기 {miss_first:.1f}% → 최근 {miss_last:.1f}% (평균 {miss_avg:.1f}%)")

    # 코어 & 기준선 S2 실행
    cores = compute_core_engine(core_df, start_idx)
    eq_core, eq_spy, eq_qqq, eq_shy = cores["CORE"], cores["SPY"], cores["QQQ"], cores["SHY"]
    r_shy = pd.Series(eq_shy).pct_change().fillna(0.0).values
    r_core = pd.Series(eq_core).pct_change().fillna(0.0).values

    elig_s2 = make_elig_mask(raw_f, px, smas[200], 15.0, True, True, True, 35.0)
    res_s2 = simulate_s2_variant(
        dates, stock_cols, px, shy_px, pit_mask, elig_s2, raw_f["score_ab"], start_idx,
        max_slots=12, buffer_rank=24, band_thr=0.05, cost_rate=BASE_SAT_COST,
        rebal_months=(3, 6, 9, 12), day_offset=0, exec_delay=1, record_details=True,
    )
    eq_s2 = res_s2["equity"]
    eq_c80_s2 = blend_quarterly_single(eq_core, eq_s2, sim_dates, 0.80, 0.20, 0.0012)
    eq_c80_qqq = blend_quarterly_single(eq_core, eq_qqq, sim_dates, 0.80, 0.20, 0.0010)

    m_s2 = quick_metrics(eq_s2, sim_dates, r_shy, res_s2["eq_at"])
    m_core = quick_metrics(eq_core, sim_dates, r_shy)
    m_c80s = quick_metrics(eq_c80_s2, sim_dates, r_shy)
    m_c80q = quick_metrics(eq_c80_qqq, sim_dates, r_shy)

    # ---------------- GATE 2-A: 파라미터 평탄도 (27조합 + 슬롯 + 파라미터 평균화) ----------------
    print("[Gate 2] 파라미터 평탄도 (27조합) & 리밸런싱 타이밍 이동 (9일정) 실행 중...")
    grid_rows = []
    grid_eqs = []
    grid_non_ann_srs = []
    for rv in (10.0, 15.0, 20.0):
        for r40 in (25.0, 35.0, 45.0):
            for lb in (150, 200, 250):
                em = make_elig_mask(raw_f, px, smas[lb], rv, True, True, True, r40)
                r_g = simulate_s2_variant(dates, stock_cols, px, shy_px, pit_mask, em, raw_f["score_ab"], start_idx)
                mg = quick_metrics(r_g["equity"], sim_dates, r_shy, r_g["eq_at"])
                mb = quick_metrics(blend_quarterly_single(eq_core, r_g["equity"], sim_dates, 0.80, 0.20), sim_dates, r_shy)
                grid_rows.append({"tag": f"Rev≥{int(rv)}/R40≥{int(r40)}/SMA{lb}", "m": mg, "mb": mb})
                grid_eqs.append(r_g["equity"])
                grid_non_ann_srs.append(mg["sharpe"] / math.sqrt(252))

    # 슬롯 수 변화 (8, 16)
    slot_rows = []
    for sl in (8, 16):
        r_sl = simulate_s2_variant(dates, stock_cols, px, shy_px, pit_mask, elig_s2, raw_f["score_ab"], start_idx, max_slots=sl, buffer_rank=sl * 2)
        msl = quick_metrics(r_sl["equity"], sim_dates, r_shy, r_sl["eq_at"])
        mbsl = quick_metrics(blend_quarterly_single(eq_core, r_sl["equity"], sim_dates, 0.80, 0.20), sim_dates, r_shy)
        slot_rows.append((f"슬롯 변화: Top {sl} (버퍼 {sl*2})", msl, mbsl))

    # 파라미터 평균화 앙상블 (27조합 균등 분산)
    r_ens_mat = np.vstack([pd.Series(e).pct_change().fillna(0.0).values for e in grid_eqs])
    eq_ens = np.cumprod(1.0 + r_ens_mat.mean(axis=0))
    m_ens = quick_metrics(eq_ens, sim_dates, r_shy)
    mb_ens = quick_metrics(blend_quarterly_single(eq_core, eq_ens, sim_dates, 0.80, 0.20), sim_dates, r_shy)

    g_shs = [x["m"]["sharpe"] for x in grid_rows]
    g_cals = [x["mb"]["calmar"] for x in grid_rows]
    pct_grid_sh60 = sum(s >= 0.60 for s in g_shs) / len(g_shs) * 100.0
    pct_grid_beat_core = sum(c > m_core["calmar"] for c in g_cals) / len(g_cals) * 100.0
    worst_grid = min(grid_rows, key=lambda x: x["m"]["sharpe"])
    best_grid = max(grid_rows, key=lambda x: x["m"]["sharpe"])

    # ---------------- GATE 2-B: 타이밍 운 검사 (9일정) ----------------
    timing_res = []
    for m_lbl, m_tup in [("1·4·7·10월", (1, 4, 7, 10)), ("2·5·8·11월", (2, 5, 8, 11)), ("3·6·9·12월", (3, 6, 9, 12))]:
        for d_off in (0, 5, 10):
            r_tm = simulate_s2_variant(
                dates, stock_cols, px, shy_px, pit_mask, elig_s2, raw_f["score_ab"], start_idx,
                rebal_months=m_tup, day_offset=d_off, exec_delay=1,
            )
            mt = quick_metrics(r_tm["equity"], sim_dates, r_shy, r_tm["eq_at"])
            mbt = quick_metrics(blend_quarterly_single(eq_core, r_tm["equity"], sim_dates, 0.80, 0.20), sim_dates, r_shy)
            timing_res.append({
                "label": f"{m_lbl} (+{d_off}d)",
                "is_base": (m_tup == (3, 6, 9, 12) and d_off == 0),
                "m": mt,
                "mb": mbt,
            })
    tm_beat_cnt = sum(x["mb"]["calmar"] > m_core["calmar"] for x in timing_res)
    gate2_pass = (pct_grid_sh60 >= 80.0) and (tm_beat_cnt >= 7)

    # ---------------- GATE 1: DSR & 21일 블록 부트스트랩 ----------------
    print("[Gate 1] DSR (Bailey 2014) & 21일 블록 부트스트랩 2,000회 실행 중...")
    emp_var_sr = float(np.var(grid_non_ann_srs, ddof=1))
    dsr20 = compute_dsr_and_minbtl(m_s2["rets"] - r_shy, 20, emp_var_sr)
    dsr50 = compute_dsr_and_minbtl(m_s2["rets"] - r_shy, 50, emp_var_sr)
    dsr20_c80 = compute_dsr_and_minbtl(m_c80s["rets"] - r_shy, 20, emp_var_sr)
    boot = run_block_bootstrap(m_s2["rets"], r_core, m_c80s["rets"], m_c80q["rets"], r_shy, n_boot=2000, block_len=21)
    gate1_pass = (dsr20["dsr_null"] >= 90.0) and (boot["c80s_beat_core_cal_pct"] >= 85.0)

    # ---------------- GATE 3: 대박주 강제 몰수 (Top 1 / 3 / 5) ----------------
    print("[Gate 3] 대박주 강제 몰수 (Top 1 · 3 · 5 종목 SHY 치환) 실행 중...")
    contrib = res_s2["ticker_contrib"]
    top_order = np.argsort(-contrib)
    top_names = [f"{stock_cols[j]}({contrib[j]*100:+.1f}%)" for j in top_order[:5]]
    deltas_list = res_s2["daily_ticker_deltas"]

    g3_results = []
    for k_drop in (0, 1, 3, 5):
        drop_set = set(int(j) for j in top_order[:k_drop])
        r_mod = m_s2["rets"].copy()
        if drop_set:
            for i_d, dmap in enumerate(deltas_list):
                for j in drop_set:
                    if j in dmap:
                        r_mod[i_d] -= dmap[j]
        eq_mod = np.cumprod(1.0 + np.clip(r_mod, -0.95, None))
        mm = quick_metrics(eq_mod, sim_dates, r_shy)
        mmb = quick_metrics(blend_quarterly_single(eq_core, eq_mod, sim_dates, 0.80, 0.20), sim_dates, r_shy)
        lbl = "원본 S2 (기준)" if k_drop == 0 else f"Top {k_drop} 제거: {', '.join(top_names[:k_drop])}"
        g3_results.append({"k": k_drop, "lbl": lbl, "m": mm, "mb": mmb})
    g3_top3 = [x for x in g3_results if x["k"] == 3][0]
    gate3_pass = (g3_top3["mb"]["cagr"] > m_core["cagr"]) and (g3_top3["mb"]["calmar"] > m_core["calmar"])

    # ---------------- GATE 4: 상폐 폭탄 몬테카를로 (1,000회) ----------------
    print("[Gate 4] 잔여 생존자 편향 '상폐 폭탄' 몬테카를로 1,000회 실행 중...")
    mc_res = run_delisting_shock_mc(m_s2["rets"], r_core, r_shy, sim_dates, res_s2["rebal_log"], miss_rates_sim, n_mc=1000)
    mc_harsh = mc_res[1]  # -50% 상폐 폭탄
    gate4_pass = (mc_harsh["b_cal_med"] > m_core["calmar"]) and (mc_harsh["b_mdd_p5"] > m_c80q["mdd"])

    # ---------------- GATE 5: 지연 체결 · 비용 3배 · 양도세 복합 고문 ----------------
    print("[Gate 5] 실행 지연 · 비용 3배 · 세후 복합 고문 테스트 실행 중...")
    torture_specs = [
        ("기준: t+1 종가 · 15bps", 1, 0.0015),
        ("지연 1: t+2 종가 (1일 늦게 체결) · 15bps", 2, 0.0015),
        ("지연 2: t+5 종가 (1주 늦게 체결) · 15bps", 5, 0.0015),
        ("비용 2x: t+1 종가 · 편도 30bps (왕복 60bps)", 1, 0.0030),
        ("비용 3.3x: t+1 종가 · 편도 50bps (왕복 100bps)", 1, 0.0050),
        ("복합 고문: t+2 지연 + 편도 30bps + 22% 양도세", 2, 0.0030),
    ]
    g5_res = []
    for lbl, dly, cst in torture_specs:
        rt = simulate_s2_variant(dates, stock_cols, px, shy_px, pit_mask, elig_s2, raw_f["score_ab"], start_idx, cost_rate=cst, exec_delay=dly)
        mt = quick_metrics(rt["equity"], sim_dates, r_shy, rt["eq_at"])
        mbt = quick_metrics(blend_quarterly_single(eq_core, rt["equity"], sim_dates, 0.80, 0.20, 0.0020), sim_dates, r_shy)
        g5_res.append({"lbl": lbl, "m": mt, "mb": mbt})
    g5_50bps = g5_res[4]["m"]
    g5_combo = g5_res[5]["m"]
    gate5_pass = (g5_combo["cagr_at"] >= 11.0) and (g5_50bps["sharpe"] >= 0.60)

    # ---------------- GATE 6: 규칙 분해 (Ablation) & 무작위 랭킹 50회 ----------------
    print("[Gate 6] 레이어 분해(Ablation) & 무작위 랭킹 50회 대조 실행 중...")
    ablation_specs = [
        ("원본 S2 (기준)", elig_s2, 24),
        ("- 매출 가속(ΔYoY>0) 제거", make_elig_mask(raw_f, px, smas[200], 15.0, False, True, True, 35.0), 24),
        ("- 마진 확장 제거", make_elig_mask(raw_f, px, smas[200], 15.0, True, False, True, 35.0), 24),
        ("- OCF 흑자 제거", make_elig_mask(raw_f, px, smas[200], 15.0, True, True, False, 35.0), 24),
        ("- Rule of 40≥35 제거", make_elig_mask(raw_f, px, smas[200], 15.0, True, True, True, None), 24),
        ("- 상승추세(Close>SMA200) 제거", make_elig_mask(raw_f, px, None, 15.0, True, True, True, 35.0), 24),
        ("- 버퍼 룰(24위) 제거", elig_s2, 0),
    ]
    g6_res = []
    for lbl, em, buf in ablation_specs:
        ra = simulate_s2_variant(dates, stock_cols, px, shy_px, pit_mask, em, raw_f["score_ab"], start_idx, buffer_rank=buf)
        ma = quick_metrics(ra["equity"], sim_dates, r_shy, ra["eq_at"])
        g6_res.append({"lbl": lbl, "m": ma})

    # 무작위 랭킹 50회
    rng_rand = np.random.default_rng(SEED + 99)
    rand_shs, rand_cagrs, rand_mdds = [], [], []
    for _ in range(50):
        rr = simulate_s2_variant(dates, stock_cols, px, shy_px, pit_mask, elig_s2, raw_f["score_ab"], start_idx, random_rank=True, rng=rng_rand)
        mr = quick_metrics(rr["equity"], sim_dates, r_shy)
        rand_shs.append(mr["sharpe"])
        rand_cagrs.append(mr["cagr"])
        rand_mdds.append(mr["mdd"])
    rand_med = {"cagr": float(np.median(rand_cagrs)), "sharpe": float(np.median(rand_shs)), "mdd": float(np.median(rand_mdds))}
    rand_med["calmar"] = rand_med["cagr"] / abs(rand_med["mdd"])
    g6_res.append({"lbl": "무작위 종목선정 50회 중앙값 (A+B+SMA200 내)", "m": rand_med})
    min_ab_sh = min(x["m"]["sharpe"] for x in g6_res[1:7])
    gate6_pass = (min_ab_sh >= 0.55) and (m_s2["sharpe"] >= rand_med["sharpe"] - 0.03)

    # ---------------- GATE 7: 고커버리지 최근 구간 · 3년 롤링 · 60일 절단 ----------------
    print("[Gate 7] 고커버리지 최근 5년 · 3년 롤링 승률 · 60일 절단 무결성 검증 실행 중...")
    # 60일 절단 검사
    c_tr = stock_close.iloc[:-LOOKAHEAD_CUTOFF]
    d_tr = c_tr.index
    px_tr = c_tr.values.astype(float)
    sma200_tr = c_tr.rolling(200, min_periods=200).mean().values.astype(float)
    raw_f_tr = {k: v[:-LOOKAHEAD_CUTOFF] for k, v in raw_f.items()}
    elig_tr = make_elig_mask(raw_f_tr, px_tr, sma200_tr, 15.0, True, True, True, 35.0)
    res_tr = simulate_s2_variant(
        d_tr, stock_cols, px_tr, core_df["SHY"].values[:-LOOKAHEAD_CUTOFF].astype(float),
        pit_mask[:-LOOKAHEAD_CUTOFF], elig_tr, raw_f_tr["score_ab"], start_idx,
    )
    n_chk = len(res_tr["equity"])
    trunc_ok = bool(np.allclose(eq_s2[:n_chk], res_tr["equity"], atol=1e-9, rtol=1e-9))

    def sub_period_stats(eq_arr: np.ndarray, yr_from: int) -> dict:
        mask = sim_dates.year >= yr_from
        sub_eq = eq_arr[mask]
        sub_eq = sub_eq / sub_eq[0]
        return quick_metrics(sub_eq, sim_dates[mask], r_shy[mask])

    # 3년(756거래일) 롤링 윈도우 비교
    win_d = 756
    roll_beat_core_cagr, roll_beat_core_cal, roll_better_mdd_qqq = [], [], []
    for st_i in range(0, len(sim_dates) - win_d, 21):
        sl = slice(st_i, st_i + win_d)
        mc_w = quick_metrics(eq_core[sl] / eq_core[st_i], sim_dates[sl], r_shy[sl])
        ms_w = quick_metrics(eq_c80_s2[sl] / eq_c80_s2[st_i], sim_dates[sl], r_shy[sl])
        mq_w = quick_metrics(eq_c80_qqq[sl] / eq_c80_qqq[st_i], sim_dates[sl], r_shy[sl])
        roll_beat_core_cagr.append(ms_w["cagr"] > mc_w["cagr"])
        roll_beat_core_cal.append(ms_w["calmar"] > mc_w["calmar"])
        roll_better_mdd_qqq.append(ms_w["mdd"] > mq_w["mdd"])

    roll_core_cagr_pct = float(np.mean(roll_beat_core_cagr) * 100.0)
    roll_core_cal_pct = float(np.mean(roll_beat_core_cal) * 100.0)
    roll_qqq_mdd_pct = float(np.mean(roll_better_mdd_qqq) * 100.0)

    r5_core = sub_period_stats(eq_core, 2022)
    r5_c80s = sub_period_stats(eq_c80_s2, 2022)
    r5_c80q = sub_period_stats(eq_c80_qqq, 2022)
    gate7_pass = (
        trunc_ok
        and (r5_c80s["sharpe"] > r5_core["sharpe"])
        and (r5_c80s["sharpe"] > r5_c80q["sharpe"])
        and (r5_c80s["calmar"] > r5_c80q["calmar"])
        and (roll_qqq_mdd_pct >= 80.0)
    )

    # ---------------- 종합 스코어카드 ----------------
    gates = [
        ("Gate 1", "다중 테스트(DSR) & 블록 부트스트랩",
         f"S2 DSR(N=20)={dsr20['dsr_null']:.1f}% (엄격 {dsr20['dsr_emp']:.1f}%) · Boot 칼마승률 {boot['c80s_beat_core_cal_pct']:.1f}%",
         "DSR(N=20) ≥ 90% & Boot 칼마승률 ≥ 85%", gate1_pass),
        ("Gate 2", "파라미터 평탄도(27) & 타이밍 운(9)",
         f"격자 샤프≥0.60 비율 {pct_grid_sh60:.0f}% · 9개 일정 중 {tm_beat_cnt}/9 Core 칼마 초과",
         "격자 ≥ 80% & 타이밍 ≥ 7/9", gate2_pass),
        ("Gate 3", "대박주 강제 몰수 (Top 3 → SHY)",
         f"Top3 제거 후 Core80+S2 CAGR {g3_top3['mb']['cagr']:+.2f}% / 칼마 {g3_top3['mb']['calmar']:.2f} (Core {m_core['cagr']:+.2f}%/{m_core['calmar']:.2f})",
         "Top 3 제거 후에도 Core 대비 CAGR·칼마 우위", gate3_pass),
        ("Gate 4", "생존자 편향 '상폐 폭탄' MC (1,000회)",
         f"-50% 폭탄: 중앙 칼마 {mc_harsh['b_cal_med']:.2f} (Core {m_core['calmar']:.2f}) · 하위5% MDD {mc_harsh['b_mdd_p5']:.1f}% (QQQ합산 {m_c80q['mdd']:.1f}%)",
         "-50% 중앙 칼마 > Core & 하위5% MDD > QQQ합산", gate4_pass),
        ("Gate 5", "지연·비용3배·세후 복합 고문",
         f"t+2+30bps+22%세 세후 CAGR {g5_combo['cagr_at']:+.2f}% · 50bps 샤프 {g5_50bps['sharpe']:.2f}",
         "복합 세후 CAGR ≥ +11% & 50bps 샤프 ≥ 0.60", gate5_pass),
        ("Gate 6", "규칙 분해(Ablation) & 무작위 대조",
         f"단일 규칙 제거 최저 샤프 {min_ab_sh:.2f} · S2({m_s2['sharpe']:.2f}) vs 무작위 중앙({rand_med['sharpe']:.2f})",
         "규칙 제거 최저 샤프 ≥ 0.55 & 무작위 이상", gate6_pass),
        ("Gate 7", "고커버리지 최근 5년 · 롤링 · 절단",
         f"60d절단={'PASS' if trunc_ok else 'FAIL'} · 22~26 샤프 {r5_c80s['sharpe']:.2f} vs QQQ합산 {r5_c80q['sharpe']:.2f} · 3Y MDD방어 {roll_qqq_mdd_pct:.0f}%",
         "절단 PASS & 22~26 샤프·칼마 1위 & MDD방어 ≥ 80%", gate7_pass),
    ]
    pass_cnt = sum(1 for _, _, _, _, p in gates if p)

    if pass_cnt >= 6:
        v_cls, v_title = "pos", f"최종 판정: 보수적 감사 통과 ({pass_cnt}/7 PASS) — 6개월 실시간 봉인 전진 검증 승격 권장"
        v_desc = "무료 데이터 환경에서 적용 가능한 가장 가혹한 다중테스트·상폐폭탄·대박주제거·지연비용 고문을 대부분 통과했습니다. 규칙을 지금 이대로 동결하고 실시간 봉인 트랙으로 넘겨 마지막 생존자·미래 편향을 0%로 종결하는 것이 정석입니다."
    elif pass_cnt >= 4:
        v_cls, v_title = "warn", f"최종 판정: 조건부 통과 ({pass_cnt}/7 PASS) — 소액/관찰 또는 파라미터 평균화 검토"
        v_desc = "핵심 펀더멘털 엣지는 확인되나 일부 보수적 관문(DSR·세금·상폐 극한 충격 등)에서 경계선에 걸렸습니다. 단독 자동매매보다는 27조합 파라미터 평균화 또는 관찰 스크리너 활용이 안전합니다."
    else:
        v_cls, v_title = "danger", f"최종 판정: 감사 탈락 ({pass_cnt}/7 PASS) — 위성 모델화 중단 · Core 유지"
        v_desc = "보수적 스트레스 하에서 백테스트 우위가 상당 부분 소실되었습니다. 기존 Core 100%(또는 ISA QQQ 20%) 유지가 합리적입니다."

    # ---------------- HTML 행 렌더링 ----------------
    score_rows = []
    for g_id, g_nm, res_s, crit_s, p in gates:
        p_html = "<span class='pos'>PASS</span>" if p else "<span class='danger'>FAIL</span>"
        score_rows.append(
            f"<tr class='{'hl' if p else ''}'><td><b>{g_id}</b></td><td><b>{g_nm}</b></td>"
            f"<td>{res_s}</td><td class='sub'>{crit_s}</td><td>{p_html}</td></tr>"
        )

    g1_rows = "".join([
        f"<tr><td><b>S2 순샤프 · 왜도 / 첨도</b></td><td>{dsr20['sr_ann']:.2f} <span class='sub'>(skew {dsr20['skew']:+.2f} / kurt {dsr20['kurt']:.1f})</span></td><td class='sub'>비정규성(꼬리위험) 보정 반영</td></tr>",
        f"<tr><td><b>PSR (진짜 샤프 &gt; 0 확률)</b></td><td class='{'pos' if dsr20['psr_0']>=95 else 'warn'}'>{dsr20['psr_0']:.1f}%</td><td class='sub'>단일 전략 기준 통계적 유의확률</td></tr>",
        f"<tr><td><b>DSR (N=20회 탐색 · 표준귀무)</b></td><td class='{'pos' if dsr20['dsr_null']>=90 else 'warn'}'>{dsr20['dsr_null']:.1f}% <span class='sub'>(문턱 SR0={dsr20['sr0_null_ann']:.2f})</span></td><td class='sub'>20회 노이즈 탐색 대비 우위 확률</td></tr>",
        f"<tr><td><b>DSR (N=20회 · 격자분산 엄격)</b></td><td class='{'pos' if dsr20['dsr_emp']>=90 else 'warn'}'>{dsr20['dsr_emp']:.1f}% <span class='sub'>(문턱 SR0={dsr20['sr0_emp_ann']:.2f})</span></td><td class='sub'>격자 실측 분산 적용 최엄격 기준</td></tr>",
        f"<tr><td><b>DSR (N=50회 · 극보수)</b></td><td class='{'pos' if dsr50['dsr_null']>=90 else 'warn'}'>{dsr50['dsr_null']:.1f}% <span class='sub'>(문턱 SR0={dsr50['sr0_null_ann']:.2f})</span></td><td class='sub'>50회 반복 탐색 가정 시 확률</td></tr>",
        f"<tr><td><b>95% 신뢰 최소 백테스트 연수</b></td><td><b>{dsr20['min_yrs_95']:.1f}년</b> <span class='sub'>(현재 11.0년)</span></td><td class='sub'>현재 기간이 최소 요구치 초과 여부</td></tr>",
        f"<tr><td><b>Boot S2 샤프 95% 신뢰구간</b></td><td>[{boot['s2_sh_ci'][0]:+.2f}, {boot['s2_sh_ci'][1]:+.2f}] <span class='sub'>(양수 {boot['s2_sh_pos_pct']:.1f}%)</span></td><td class='sub'>21일 블록 재표본 2,000회</td></tr>",
        f"<tr><td><b>Boot Core80+S2 우위 확률</b></td><td class='pos'>vs Core 칼마 {boot['c80s_beat_core_cal_pct']:.1f}% · vs QQQ 칼마 {boot['c80s_beat_qqq_cal_pct']:.1f}%</td><td class='sub'>vs Core 샤프 {boot['c80s_beat_core_sh_pct']:.1f}% · vs QQQ MDD {boot['c80s_better_mdd_qqq_pct']:.1f}%</td></tr>",
    ])

    g2a_rows = "".join([
        f"<tr class='hl'><td><b>원본 S2 (Rev≥15 / R40≥35 / SMA200)</b></td><td>{m_s2['cagr']:+.2f}%</td><td>{m_s2['sharpe']:.2f}</td><td class='danger'>{m_s2['mdd']:.1f}%</td><td class='pos'>{m_c80s['calmar']:.2f}</td></tr>",
        f"<tr><td><b>27조합 격자 중앙값 (Median)</b></td><td>{float(np.median([x['m']['cagr'] for x in grid_rows])):+.2f}%</td><td>{float(np.median(g_shs)):.2f}</td><td class='danger'>{float(np.median([x['m']['mdd'] for x in grid_rows])):.1f}%</td><td class='pos'>{float(np.median(g_cals)):.2f}</td></tr>",
        f"<tr><td><b>27조합 파라미터 평균화 (Ensemble)</b></td><td>{m_ens['cagr']:+.2f}%</td><td class='pos'>{m_ens['sharpe']:.2f}</td><td class='danger'>{m_ens['mdd']:.1f}%</td><td class='pos'>{mb_ens['calmar']:.2f}</td></tr>",
        f"<tr><td><b>27조합 최악 ({worst_grid['tag']})</b></td><td>{worst_grid['m']['cagr']:+.2f}%</td><td>{worst_grid['m']['sharpe']:.2f}</td><td class='danger'>{worst_grid['m']['mdd']:.1f}%</td><td>{worst_grid['mb']['calmar']:.2f}</td></tr>",
        f"<tr><td><b>27조합 최고 ({best_grid['tag']})</b></td><td>{best_grid['m']['cagr']:+.2f}%</td><td>{best_grid['m']['sharpe']:.2f}</td><td class='danger'>{best_grid['m']['mdd']:.1f}%</td><td>{best_grid['mb']['calmar']:.2f}</td></tr>",
    ] + [
        f"<tr><td><b>{lbl}</b></td><td>{msl['cagr']:+.2f}%</td><td>{msl['sharpe']:.2f}</td><td class='danger'>{msl['mdd']:.1f}%</td><td>{mbsl['calmar']:.2f}</td></tr>"
        for lbl, msl, mbsl in slot_rows
    ])

    g2b_rows = "".join([
        f"<tr class='{'hl' if x['is_base'] else ''}'><td><b>{x['label']}</b></td>"
        f"<td>{x['m']['cagr']:+.2f}% <span class='sub'>({x['m']['sharpe']:.2f})</span></td>"
        f"<td class='danger'>{x['m']['mdd']:.1f}%</td>"
        f"<td class='{'pos' if x['mb']['calmar']>m_core['calmar'] else 'danger'}'>{x['mb']['calmar']:.2f}</td>"
        f"<td>{'<span class=pos>초과</span>' if x['mb']['calmar']>m_core['calmar'] else '<span class=danger>열위</span>'}</td></tr>"
        for x in timing_res
    ])

    g3_rows = "".join([
        f"<tr class='{'hl' if x['k']==0 else ''}'><td><b>{x['lbl']}</b></td>"
        f"<td>{x['m']['cagr']:+.2f}% <span class='sub'>({x['m']['sharpe']:.2f})</span></td>"
        f"<td class='{'pos' if x['mb']['cagr']>m_core['cagr'] else 'danger'}'>{x['mb']['cagr']:+.2f}%</td>"
        f"<td>{x['mb']['sharpe']:.2f} / <b class='{'pos' if x['mb']['calmar']>m_core['calmar'] else 'danger'}'>{x['mb']['calmar']:.2f}</b></td></tr>"
        for x in g3_results
    ] + [
        f"<tr class='ctrl'><td><b>비교 기준: Core 100% 단독</b></td><td>-</td><td>{m_core['cagr']:+.2f}%</td><td>{m_core['sharpe']:.2f} / <b>{m_core['calmar']:.2f}</b></td></tr>"
    ])

    g4_rows = "".join([
        f"<tr class='{'hl' if i==1 else ''}'><td><b>{x['name']}</b> <span class='sub'>(연 {x['avg_bombs']/11.0:.1f}건)</span></td>"
        f"<td>{x['s2_cagr_med']:+.2f}% <span class='sub'>({x['s2_cagr_p5']:+.2f}%)</span></td>"
        f"<td>{x['s2_sh_med']:.2f} <span class='sub'>({x['s2_sh_p5']:.2f})</span></td>"
        f"<td class='{'pos' if x['b_cagr_med']>m_core['cagr'] else 'warn'}'>{x['b_cagr_med']:+.2f}% <span class='sub'>({x['b_cagr_p5']:+.2f}%)</span></td>"
        f"<td>{x['b_sh_med']:.2f} <span class='sub'>({x['b_sh_p5']:.2f})</span></td>"
        f"<td class='danger'>{x['b_mdd_med']:.1f}% <span class='sub'>({x['b_mdd_p5']:.1f}%)</span></td>"
        f"<td class='{'pos' if x['b_cal_med']>m_core['calmar'] else 'danger'}'>{x['b_cal_med']:.2f} <span class='sub'>({x['b_cal_p5']:.2f})</span></td></tr>"
        for i, x in enumerate(mc_res)
    ] + [
        f"<tr class='ctrl'><td><b>비교 기준: Core 100% / Core80+QQQ20</b></td><td colspan='2' class='sub'>무충격 벤치마크 기준선</td>"
        f"<td>Core {m_core['cagr']:+.2f}% / QQQ합산 {m_c80q['cagr']:+.2f}%</td>"
        f"<td>{m_core['sharpe']:.2f} / {m_c80q['sharpe']:.2f}</td>"
        f"<td class='danger'>{m_core['mdd']:.1f}% / {m_c80q['mdd']:.1f}%</td>"
        f"<td><b>{m_core['calmar']:.2f} / {m_c80q['calmar']:.2f}</b></td></tr>"
    ])

    g5_rows = "".join([
        f"<tr class='{'hl' if i==0 else ''}'><td><b>{x['lbl']}</b></td>"
        f"<td>{x['m']['cagr']:+.2f}%</td>"
        f"<td class='{'pos' if x['m']['cagr_at']>=11.0 else 'danger'}'>{x['m']['cagr_at']:+.2f}%</td>"
        f"<td class='{'pos' if x['m']['sharpe']>=0.60 else 'danger'}'>{x['m']['sharpe']:.2f}</td>"
        f"<td class='danger'>{x['m']['mdd']:.1f}%</td>"
        f"<td>{x['mb']['calmar']:.2f}</td></tr>"
        for i, x in enumerate(g5_res)
    ])

    g6_rows = "".join([
        f"<tr class='{'hl' if i==0 else ''}'><td><b>{x['lbl']}</b></td>"
        f"<td>{x['m']['cagr']:+.2f}%</td>"
        f"<td class='{'pos' if x['m']['sharpe']>=0.60 else 'warn'}'>{x['m']['sharpe']:.2f}</td>"
        f"<td class='danger'>{x['m']['mdd']:.1f}%</td>"
        f"<td>{x['m']['calmar'] - m_s2['calmar']:+.2f} <span class='sub'>({x['m']['calmar']:.2f})</span></td></tr>"
        for i, x in enumerate(g6_res)
    ])

    g7_items = [
        ("Core 100% (기준)", eq_core, "ctrl", "기준선"),
        ("Core 80% + S2 20% (제안)", eq_c80_s2, "hl", f"vs Core CAGR승률 {roll_core_cagr_pct:.0f}% · 칼마승률 {roll_core_cal_pct:.0f}% · vs QQQ MDD방어 {roll_qqq_mdd_pct:.0f}%"),
        ("Core 80% + QQQ 20% (대조)", eq_c80_qqq, "", "ISA 무세금 대조군"),
        ("S2 위성 100% 단독", eq_s2, "", f"고커버리지(22~26) 누락률 {miss_last:.1f}%"),
        ("SPY 단순보유", eq_spy, "", "시장 벤치마크"),
    ]
    g7_rows = []
    for nm, eq_v, rc, note_s in g7_items:
        s7 = sub_period_stats(eq_v, 2020)
        s5 = sub_period_stats(eq_v, 2022)
        g7_rows.append(
            f"<tr class='{' ' + rc if rc else ''}'><td><b>{nm}</b></td>"
            f"<td>{s7['cagr']:+.2f}% <span class='sub'>(샤프 {s7['sharpe']:.2f} / MDD {s7['mdd']:.1f}%)</span></td>"
            f"<td><b>{s5['cagr']:+.2f}%</b> <span class='sub'>(샤프 {s5['sharpe']:.2f} / MDD {s5['mdd']:.1f}% / 칼마 {s5['calmar']:.2f})</span></td>"
            f"<td class='sub'>{note_s}</td></tr>"
        )

    # 차트 데이터 (Gate 4 -50% 상폐 폭탄 히스토그램 + Gate 2-B 타이밍 칼마)
    mc_samples = np.array(mc_harsh["b_cagr_samples"])
    bins = np.linspace(float(np.percentile(mc_samples, 1)), float(np.percentile(mc_samples, 99)), 13)
    counts, edges = np.histogram(mc_samples, bins=bins)
    mc_labels = [f"{edges[i]:.1f}~{edges[i+1]:.1f}%" for i in range(len(counts))]
    mc_colors = ["#3fb950" if (edges[i] + edges[i + 1]) / 2 >= m_core["cagr"] else "#ff7b72" for i in range(len(counts))]

    chart_payload = {
        "mc_labels": mc_labels,
        "mc_counts": [int(c) for c in counts],
        "mc_colors": mc_colors,
        "tm_labels": [x["label"] for x in timing_res],
        "tm_calmars": [safe_f(x["mb"]["calmar"], 2) for x in timing_res],
        "tm_colors": ["#58a6ff" if x["is_base"] else ("#3fb950" if x["mb"]["calmar"] > m_core["calmar"] else "#ff7b72") for x in timing_res],
        "tm_core_line": [safe_f(m_core["calmar"], 2) for _ in timing_res],
    }

    badges = "".join([
        f"<span class='pill {'ok' if pass_cnt>=6 else ('warn' if pass_cnt>=4 else 'danger')}'>보수적 감사 스코어: {pass_cnt} / 7 PASS</span>",
        f"<span class='pill {'ok' if trunc_ok else 'danger'}'>60일 절단 무결성: {'PASS' if trunc_ok else 'FAIL'}</span>",
        f"<span class='pill blue'>DSR(N=20): {dsr20['dsr_null']:.1f}% · 엄격 {dsr20['dsr_emp']:.1f}%</span>",
        f"<span class='pill'>PIT 누락률: {miss_first:.1f}% → {miss_last:.1f}% (평균 {miss_avg:.1f}%)</span>",
    ])
    verdict_html = f"<span class='{v_cls}'><b>{v_title}</b></span><br />{v_desc}"

    period_str = f"{sim_dates[0].strftime('%Y-%m-%d')} ~ {sim_dates[-1].strftime('%Y-%m-%d')}"
    now_str = datetime.now(TZ_KR).strftime("%Y-%m-%d %H:%M KST")

    html = (
        HTML_TEMPLATE
        .replace("__PERIOD__", period_str)
        .replace("__NDAYS__", f"{len(sim_dates):,}")
        .replace("__NOW__", now_str)
        .replace("__BADGES__", badges)
        .replace("__VERDICT_HTML__", verdict_html)
        .replace("__SCORE_ROWS__", "".join(score_rows))
        .replace("__G1_ROWS__", g1_rows)
        .replace("__G2A_ROWS__", g2a_rows)
        .replace("__G2B_ROWS__", g2b_rows)
        .replace("__G3_ROWS__", g3_rows)
        .replace("__G4_ROWS__", g4_rows)
        .replace("__G5_ROWS__", g5_rows)
        .replace("__G6_ROWS__", g6_rows)
        .replace("__G7_ROWS__", "".join(g7_rows))
        .replace("__MISS_RANGE__", f"{miss_first:.1f}%→{miss_last:.1f}%")
        .replace("__CHART_JSON__", json.dumps(chart_payload))
    )

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    OUT_JSON.write_text(json.dumps({
        "updated": now_str,
        "pass_count": int(pass_cnt),
        "total_gates": 7,
        "gates": [{"id": g[0], "name": g[1], "result": g[2], "pass": bool(g[4])} for g in gates],
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n================ S2 7대 보수적 감사 결과: {pass_cnt}/7 PASS ================")
    for g_id, g_nm, res_s, _, p in gates:
        print(f"  [{ 'PASS' if p else 'FAIL' }] {g_id} {g_nm:<26} | {res_s}")
    print(f"HTML 저장 완료: {OUT_HTML.resolve()}")


if __name__ == "__main__":
    main()
