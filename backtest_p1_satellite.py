"""
P1(A+B 펀더멘털) 분기 저회전 위성(Satellite) 최적화 & 기존 코어(TAA+Macro) 합산 최종 검증
- 위성 5종:
    S0. 기존 P1 기준선 (월간 12슬롯 · 24위 버퍼 · ±5%p 밴드)
    S1. 분기 저회전 (3·6·9·12월 초 · 순수 A+B · 12슬롯 · 24위 버퍼)
    S2. 분기 저회전 + 상승추세 상태 필터 (Close > SMA200)
    S3. 분기 저회전 + Close > SMA200 + Let Winners Run (승자 비중 축소/강제 교체 없음)
    S4. S2 + 시장 브레이크 (SPY > SMA200 일 때만 신규 진입)
- 코어 합산 검증:
    Core 100% (TAA v2.2 50% + Macro 4-Pillar 50%) vs Core 80% + BestSat 20% vs Core 70% + BestSat 30%
    vs Core 80% + QQQ 20% (현실 대조군) vs TAA v2.2 80% + BestSat 20%
- 편향 차단: t일 종가(filed <= t) → t+1일 종가 체결 · 편도 15bps(+30bps 스트레스) · 22% 해외주식 양도세 추정 · 60일 절단 무결성 검사
"""

import bisect
import csv
import json
import logging
import math
import os
import re
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

TZ_KR = timezone(timedelta(hours=9))

START_DATE = "2016-01-04"
PRICE_FETCH_START = "2014-11-01"
SAT_COST = 0.0015           # 개별주 편도 15bps (왕복 30bps)
SAT_STRESS_COST = 0.0030    # 스트레스 편도 30bps
ETF_COST = 0.0010           # 코어 ETF 편도 10bps (기존 TAA v2.2 동일)
KR_CAP_TAX = 0.22           # 해외주식 양도소득세 22% (보수적 추정 · 기본공제 미차감)
MAX_STALE_DAYS = 210
LOOKAHEAD_CUTOFF = 60
REBAL_QUARTERS = {3, 6, 9, 12}  # 10-K(2월말)·10-Q(5/8/11월말) 공시 직후 분기 리밸런싱

PRICE_CACHE_DIR = Path("cache_sma20_study")
SEC_CACHE_DIR = Path("cache_sec_sma20")
SNAP_CACHE_FILE = SEC_CACHE_DIR / "sec_pit_snapshots_v1.json"

OUT_HTML = Path("docs/p1_satellite_study.html")
OUT_CSV = Path("p1_satellite_equity.csv")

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


def load_sp500_pit() -> tuple[list[tuple[pd.Timestamp, list[str]]], list[str]]:
    PRICE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = PRICE_CACHE_DIR / "sp500_pit.csv"
    gh_headers = {"User-Agent": "p1-satellite-study"}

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
        print(f"[PRICE] 개별주 캐시 로드: {close_df.shape[1]}개 티커 × {len(close_df)}거래일")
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

    # 코어 ETF 패널 (TAA v2.2 + Macro 4-Pillar + 벤치마크)
    use_core_cache = (
        core_cache.exists()
        and (time.time() - core_cache.stat().st_mtime) < 24 * 3600
    )
    if use_core_cache:
        core_raw = pd.read_pickle(core_cache)
        if all(t in core_raw.columns for t in CORE_TICKERS) and core_raw.index[-1] >= master_idx[-1]:
            core_df = core_raw.reindex(master_idx).ffill().bfill()
            print(f"[CORE] 코어 ETF 캐시 로드 완료 ({len(CORE_TICKERS)}종)")
            return stock_close, core_df

    print(f"[CORE] 코어 ETF {len(CORE_TICKERS)}종 다운로드 중...")
    raw_c = yf.download(CORE_TICKERS, start=PRICE_FETCH_START, auto_adjust=True, threads=True, progress=False)
    c_df = raw_c["Close"].copy() if isinstance(raw_c.columns, pd.MultiIndex) else raw_c[["Close"]].copy()
    if c_df.index.tz is not None:
        c_df.index = c_df.index.tz_localize(None)
    c_df.index = c_df.index.normalize()
    c_df = c_df[~c_df.index.duplicated(keep="last")].sort_index()
    c_df.to_pickle(core_cache)
    core_df = c_df.reindex(master_idx).ffill().bfill()
    return stock_close, core_df


def build_pit_mask(
    dates: pd.DatetimeIndex,
    stock_cols: list[str],
    snapshots: list[tuple[pd.Timestamp, list[str]]],
) -> np.ndarray:
    col_to_j = {c: j for j, c in enumerate(stock_cols)}
    snap_dates = [s[0] for s in snapshots]
    n_days, n_cols = len(dates), len(stock_cols)
    mask = np.zeros((n_days, n_cols), dtype=bool)
    row_cache: dict[int, np.ndarray] = {}
    for i, dt in enumerate(dates):
        pos = bisect.bisect_right(snap_dates, dt) - 1
        if pos < 0:
            pos = 0
        if pos not in row_cache:
            r = np.zeros(n_cols, dtype=bool)
            for m in snapshots[pos][1]:
                nt = normalize_yf_ticker(m)
                if nt and nt in col_to_j:
                    r[col_to_j[nt]] = True
            row_cache[pos] = r
        mask[i] = row_cache[pos]
    return mask


def load_sec_snapshots(stock_cols: list[str]) -> dict[str, list[dict]]:
    if not SNAP_CACHE_FILE.exists():
        raise FileNotFoundError(
            f"{SNAP_CACHE_FILE} 캐시가 없습니다. 먼저 Run SMA20 Fundamental Breakout Study를 실행해 주세요."
        )
    snap_cache = json.loads(SNAP_CACHE_FILE.read_text(encoding="utf-8"))
    print(f"[SEC] 기존 PIT 스냅샷 캐시 로드: {len(snap_cache)}종목")
    return snap_cache


def build_daily_fundamental_matrices(
    dates: pd.DatetimeIndex,
    stock_cols: list[str],
    snap_cache: dict[str, list[dict]],
) -> dict[str, np.ndarray]:
    n_days, n_cols = len(dates), len(stock_cols)
    d_strs = [d.strftime("%Y-%m-%d") for d in dates]
    d_objs = [d.date() for d in dates]

    fund_AB = np.zeros((n_days, n_cols), dtype=bool)
    fund_broken = np.zeros((n_days, n_cols), dtype=bool)
    score_AB = np.full((n_days, n_cols), -1e9, dtype=float)

    for j, sym in enumerate(stock_cols):
        snaps = snap_cache.get(sym)
        if not snaps:
            continue
        parsed = []
        for s in snaps:
            qe = _parse_date(s["q_end"])
            if not qe:
                continue
            rev_yoy = s.get("rev_yoy")
            rev_accel = s.get("rev_accel")
            gpm_d = s.get("gpm_delta")
            opm_d = s.get("opm_delta")
            ocf_pos = bool(s.get("ocf_pos")) if s.get("ocf_pos") is not None else False
            rule40 = s.get("rule40")

            m_exp = (gpm_d is not None and gpm_d > 0) or (opm_d is not None and opm_d > 0)
            is_A = (rev_yoy is not None and rev_yoy >= 15.0) and (rev_accel is not None and rev_accel > 0.0)
            is_B = m_exp and ocf_pos and (rule40 is not None and rule40 >= 35.0)
            is_AB = is_A and is_B
            is_brk = (rev_yoy is not None and rev_yoy < 0.0) or ((not m_exp) and (not ocf_pos))
            sc_ab = (float(rule40) if rule40 is not None else 0.0) + 1.5 * (float(rev_accel) if rev_accel is not None else 0.0)
            parsed.append((s["filed"], qe, is_AB, is_brk, sc_ab))

        if not parsed:
            continue
        p = -1
        n_s = len(parsed)
        for i in range(n_days):
            ds = d_strs[i]
            while p + 1 < n_s and parsed[p + 1][0] <= ds:
                p += 1
            if p >= 0:
                _, qe, is_AB, is_brk, sc_ab = parsed[p]
                if (d_objs[i] - qe).days <= MAX_STALE_DAYS:
                    fund_AB[i, j] = is_AB
                    fund_broken[i, j] = is_brk
                    score_AB[i, j] = sc_ab

    return {"AB": fund_AB, "broken": fund_broken, "score_AB": score_AB}


def compute_core_engines(core_df: pd.DataFrame, start_idx: int) -> dict[str, dict]:
    """
    1) TAA v2.2: 기존 1호 엔진 100% 동일 규율 (6모델 앙상블 · 60d InvVol · ±5%p 밴드 · 10bps)
    2) Macro 4-Pillar: 4대 거시 필러(VIX · HYG/IEF · XLY/XLP · DBC/UUP) 월간 1/4 합의 프록시 (10bps)
    3) Core 50:50: 단일계좌 상쇄(Netting) 월간 리밸런싱 (±5%p 밴드 · 10bps)
    """
    all_assets = list(dict.fromkeys(TAA_RISK_ASSETS + MACRO_ASSETS))
    px = core_df[all_assets]
    vix = core_df["^VIX"]
    daily_ret = px.pct_change(fill_method=None).fillna(0.0)
    idx = px.index
    n = len(idx)

    # 매월 첫 거래일 종가 시그널 → 익일(t+1) 종가 체결 (엄격 인과 · 절단 무결성 보장)
    rebal_days = [i for i in range(start_idx, n - 1) if (i == start_idx or idx[i].month != idx[i - 1].month)]

    taa_exec: dict[int, dict[str, float]] = {}
    macro_exec: dict[int, dict[str, float]] = {}
    core_exec: dict[int, dict[str, float]] = {}

    for i in rebal_days:
        # --- A. TAA v2.2 ---
        px_h = px.iloc[: i + 1]
        cand_ws = []
        for lbs, top_k in TAA_SUB_CANDS:
            mom = {
                sym: float(np.mean([px_h[sym].iloc[-1] / px_h[sym].iloc[-1 - lb] - 1.0 for lb in lbs]))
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

        # --- B. Macro 4-Pillar Proxy (각 25%) ---
        w_mac = {s: 0.0 for s in all_assets}
        v_now = float(vix.iloc[i])
        r63 = {s: float(px[s].iloc[i] / px[s].iloc[max(0, i - 63)] - 1.0) for s in all_assets}

        # Pillar 1: Volatility (VIX)
        if v_now < 18.0:
            p1 = {"SPY": 0.50, "HYG": 0.50}
        elif v_now < 25.0:
            p1 = {"SPY": 0.25, "XLP": 0.25, "IEF": 0.25, "GLD": 0.25}
        else:
            p1 = {"TLT": 0.40, "GLD": 0.40, "SHY": 0.20}

        # Pillar 2: Credit (HYG vs IEF)
        if r63["HYG"] > r63["IEF"]:
            p2 = {"SPY": 0.50, "HYG": 0.50}
        else:
            p2 = {"TLT": 0.35, "IEF": 0.35, "GLD": 0.30}

        # Pillar 3: Growth (XLY vs XLP)
        if r63["XLY"] > r63["XLP"]:
            p3 = {"SPY": 0.60, "GLD": 0.20, "DBC": 0.20}
        else:
            p3 = {"XLP": 0.40, "TLT": 0.30, "GLD": 0.30}

        # Pillar 4: Inflation / Dollar (DBC, UUP, TLT)
        if r63["DBC"] > 0.0 and r63["DBC"] > r63["TLT"]:
            p4 = {"GLD": 0.40, "DBC": 0.30, "UUP": 0.30}
        elif r63["UUP"] > 0.0:
            p4 = {"UUP": 0.40, "SHY": 0.30, "GLD": 0.30}
        else:
            p4 = {"TLT": 0.40, "GLD": 0.30, "IEF": 0.30}

        for p_dict in (p1, p2, p3, p4):
            for k, val in p_dict.items():
                w_mac[k] += 0.25 * val

        # --- C. Core 50:50 Netting ---
        w_core = {s: 0.50 * w_taa[s] + 0.50 * w_mac[s] for s in all_assets}

        taa_exec[i + 1] = w_taa
        macro_exec[i + 1] = w_mac
        core_exec[i + 1] = w_core

    def run_etf_sim(exec_map: dict[int, dict[str, float]], band: float = 0.05) -> dict:
        ret_mat = daily_ret[all_assets].values.astype(float)
        n_sim = n - start_idx
        eq = np.ones(n_sim, dtype=float)
        to_sum = 0.0
        w = np.zeros(len(all_assets), dtype=float)
        w[all_assets.index("SHY")] = 1.0

        cur_eq = 1.0
        for t in range(start_idx, n):
            idx_s = t - start_idx
            r_t = ret_mat[t]
            gross_r = float(np.dot(w, r_t)) if t > start_idx else 0.0
            w_after = w * (1.0 + r_t)
            if w_after.sum() > 0:
                w = w_after / w_after.sum()

            cost = 0.0
            if t in exec_map:
                target = np.array([exec_map[t][c] for c in all_assets], dtype=float)
                diff = np.abs(target - w)
                if np.all(diff < band):
                    eff = w.copy()
                else:
                    moved = diff >= band
                    eff = w.copy()
                    avail = 1.0 - float(w[~moved].sum())
                    m_sum = float(target[moved].sum())
                    if m_sum > 0.0 and avail >= 0.0:
                        eff[moved] = target[moved] * (avail / m_sum)
                    else:
                        eff = target.copy()
                traded = float(np.abs(eff - w).sum())
                cost = traded * ETF_COST
                to_sum += 0.5 * traded
                w = eff

            if t > start_idx:
                cur_eq *= (1.0 + gross_r - cost)
            eq[idx_s] = cur_eq

        return {
            "equity": eq,
            "turnover_ann": to_sum * (252.0 / max(1, n_sim)) * 100.0,
        }

    return {
        "TAA": run_etf_sim(taa_exec),
        "MACRO": run_etf_sim(macro_exec),
        "CORE": run_etf_sim(core_exec),
    }


def simulate_p1_satellite(
    dates: pd.DatetimeIndex,
    stock_cols: list[str],
    px: np.ndarray,
    sma200: np.ndarray,
    shy_px: np.ndarray,
    spy_bull: np.ndarray,
    pit_mask: np.ndarray,
    fund_AB: np.ndarray,
    fund_broken: np.ndarray,
    score_AB: np.ndarray,
    start_idx: int,
    rebal_mode: str = "quarterly",      # "monthly" or "quarterly"
    use_sma200: bool = False,           # Close > SMA200 상승추세 상태 필터
    let_winners_run: bool = False,      # 승자 비중 축소/강제 교체 안 함
    use_spy_brake: bool = False,        # SPY <= SMA200 시 신규 진입 정지
    max_slots: int = 12,
    buffer_rank: int = 24,
    band_thr: float = 0.05,
    cost_rate: float = SAT_COST,
) -> dict:
    """
    S0~S4 위성 포트폴리오 시뮬레이터 (해외주식 22% 양도소득세 연간 추정치 포함).
    """
    n_days, n_cols = px.shape
    n_sim = n_days - start_idx
    eq_arr = np.ones(n_sim, dtype=float)
    eq_after_tax = np.ones(n_sim, dtype=float)
    exp_arr = np.zeros(n_sim, dtype=float)
    cnt_arr = np.zeros(n_sim, dtype=int)

    cash = 1.0
    # pos: {shares, avg_cost, entry_px, entry_day, last_px}
    positions: dict[int, dict] = {}
    pending_action: dict | None = None
    trades: list[dict] = []
    turnover_sum = 0.0

    # 연간 실현손익 추적 (해외주식 22% 양도세 세후 수익률 보수 추정용)
    yr_realized_pnl: dict[int, float] = {}
    cum_tax_paid = 0.0

    for t in range(start_idx, n_days):
        idx = t - start_idx
        cur_yr = int(dates[t].year)
        if t > start_idx:
            shy_r = (shy_px[t] / shy_px[t - 1] - 1.0) if (np.isfinite(shy_px[t]) and np.isfinite(shy_px[t - 1]) and shy_px[t - 1] > 0) else 0.0
            cash *= (1.0 + shy_r)

        # 시가평가 및 결측 감지
        val_stocks = 0.0
        missing_j = []
        for j, pos in positions.items():
            p_now = px[t, j]
            if np.isfinite(p_now) and p_now > 0:
                pos["last_px"] = p_now
            else:
                missing_j.append(j)
            val_stocks += pos["shares"] * pos["last_px"]
        equity = cash + val_stocks

        # 전일(t-1) 확정 주문 집행 (t일 종가)
        day_notional = 0.0
        if pending_action is not None:
            mode = pending_action["mode"]

            if mode == "target_weights":
                tgt_map = pending_action["targets"]
                # 1) 매도/축소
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
                        realized = (p_exec - pos["avg_cost"]) * pos["shares"] - cost
                        yr_realized_pnl[cur_yr] = yr_realized_pnl.get(cur_yr, 0.0) + realized
                        trades.append({
                            "ticker": stock_cols[j],
                            "ret": (p_exec / pos["entry_px"] - 1.0) - 2 * cost_rate,
                            "days": t - pos["entry_day"],
                        })
                        del positions[j]
                    elif cur_w - tgt_w >= band_thr:
                        sell_val = (cur_w - tgt_w) * equity
                        sell_sh = min(pos["shares"], sell_val / p_exec)
                        gross = sell_sh * p_exec
                        cost = gross * cost_rate
                        cash += gross - cost
                        pos["shares"] -= sell_sh
                        day_notional += gross
                        realized = (p_exec - pos["avg_cost"]) * sell_sh - cost
                        yr_realized_pnl[cur_yr] = yr_realized_pnl.get(cur_yr, 0.0) + realized

                # 2) 매수/확대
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
                        max_afford = cash / (1.0 + cost_rate)
                        actual_buy = min(buy_val, max_afford)
                        if actual_buy > 1e-6:
                            sh = actual_buy / p_exec
                            cost = actual_buy * cost_rate
                            cash -= (actual_buy + cost)
                            day_notional += actual_buy
                            if j in positions:
                                old_sh = positions[j]["shares"]
                                old_c = positions[j]["avg_cost"]
                                positions[j]["avg_cost"] = (old_sh * old_c + actual_buy + cost) / (old_sh + sh)
                                positions[j]["shares"] += sh
                            else:
                                positions[j] = {
                                    "shares": sh,
                                    "avg_cost": p_exec * (1.0 + cost_rate),
                                    "entry_px": p_exec,
                                    "entry_day": t,
                                    "last_px": p_exec,
                                }

            elif mode == "let_winners_run":
                sells = pending_action["sells"]
                buys = pending_action["buys"]
                # 1) 탈락 종목 전량 매도 (보유 승자는 건드리지 않음)
                for j in sells:
                    if j not in positions:
                        continue
                    pos = positions[j]
                    p_exec = px[t, j] if (np.isfinite(px[t, j]) and px[t, j] > 0) else pos["last_px"]
                    gross = pos["shares"] * p_exec
                    cost = gross * cost_rate
                    cash += gross - cost
                    day_notional += gross
                    realized = (p_exec - pos["avg_cost"]) * pos["shares"] - cost
                    yr_realized_pnl[cur_yr] = yr_realized_pnl.get(cur_yr, 0.0) + realized
                    trades.append({
                        "ticker": stock_cols[j],
                        "ret": (p_exec / pos["entry_px"] - 1.0) - 2 * cost_rate,
                        "days": t - pos["entry_day"],
                    })
                    del positions[j]

                # 2) 빈 슬롯에만 신규 주도주 진입
                valid_buys = [j for j in buys if (j not in positions) and np.isfinite(px[t, j]) and px[t, j] > 0]
                if valid_buys and cash > 1e-6:
                    cur_eq = cash + sum(pos["shares"] * pos["last_px"] for pos in positions.values())
                    slot_budget = cur_eq / max_slots
                    max_afford_each = (cash / (1.0 + cost_rate)) / len(valid_buys)
                    per_buy = min(slot_budget, max_afford_each)
                    for j in valid_buys:
                        if len(positions) >= max_slots or per_buy <= 1e-6:
                            break
                        p_exec = px[t, j]
                        sh = per_buy / p_exec
                        cost = per_buy * cost_rate
                        cash -= (per_buy + cost)
                        day_notional += per_buy
                        positions[j] = {
                            "shares": sh,
                            "avg_cost": p_exec * (1.0 + cost_rate),
                            "entry_px": p_exec,
                            "entry_day": t,
                            "last_px": p_exec,
                        }

            if equity > 0 and day_notional > 0:
                turnover_sum += 0.5 * day_notional / equity
            pending_action = None

        # 결측 종목 강제 청산
        for j in missing_j:
            if j in positions:
                pos = positions[j]
                gross = pos["shares"] * pos["last_px"]
                cost = gross * cost_rate
                cash += gross - cost
                realized = (pos["last_px"] - pos["avg_cost"]) * pos["shares"] - cost
                yr_realized_pnl[cur_yr] = yr_realized_pnl.get(cur_yr, 0.0) + realized
                trades.append({"ticker": stock_cols[j], "ret": (pos["last_px"] / pos["entry_px"] - 1.0) - 2 * cost_rate, "days": t - pos["entry_day"]})
                del positions[j]

        val_stocks = sum(pos["shares"] * pos["last_px"] for pos in positions.values())
        equity = cash + val_stocks
        eq_arr[idx] = equity
        exp_arr[idx] = (val_stocks / equity * 100.0) if equity > 0 else 0.0
        cnt_arr[idx] = len(positions)

        # 연도 변경 시 전년도 실현 양도차익 22% 세후 추정 반영
        if t > start_idx and dates[t].year != dates[t - 1].year:
            prev_yr = int(dates[t - 1].year)
            pnl_prev = yr_realized_pnl.get(prev_yr, 0.0)
            if pnl_prev > 0:
                cum_tax_paid += pnl_prev * KR_CAP_TAX
        eq_after_tax[idx] = max(0.05, equity - cum_tax_paid)

        # 인과적 리밸런싱 시그널 생성 (t일 종가 → t+1일 체결)
        if t >= n_days - 1:
            break

        is_first_of_month = (t == start_idx) or (dates[t].month != dates[t - 1].month)
        if rebal_mode == "monthly":
            is_rebal = is_first_of_month
        else:
            is_rebal = (t == start_idx) or (is_first_of_month and dates[t].month in REBAL_QUARTERS)

        if is_rebal:
            def _uptrend_ok(j_idx: int) -> bool:
                if not use_sma200:
                    return True
                return bool(np.isfinite(px[t, j_idx]) and np.isfinite(sma200[t, j_idx]) and px[t, j_idx] > sma200[t, j_idx])

            elig = [
                j for j in range(n_cols)
                if pit_mask[t, j] and fund_AB[t, j] and np.isfinite(px[t, j]) and px[t, j] > 0 and _uptrend_ok(j)
            ]
            elig.sort(key=lambda j: (-score_AB[t, j], stock_cols[j]))
            can_buy_new = (not use_spy_brake) or bool(spy_bull[t])

            if let_winners_run:
                sells = []
                for j in sorted(positions.keys()):
                    # 상장/지수 편출 OR 200일선 이탈 OR 펀더멘털 훼손 시에만 매도
                    if (not pit_mask[t, j]) or (not _uptrend_ok(j)) or fund_broken[t, j]:
                        sells.append(j)
                keep_cnt = len(positions) - len(sells)
                open_slots = max(0, max_slots - keep_cnt)
                buys = []
                if can_buy_new and open_slots > 0:
                    cur_set = set(positions.keys())
                    buys = [j for j in elig if j not in cur_set][:open_slots]
                pending_action = {"mode": "let_winners_run", "sells": sells, "buys": buys}
            else:
                top_buf = set(elig[:buffer_rank])
                selected = [j for j in sorted(positions.keys()) if j in top_buf]
                selected.sort(key=lambda j: (-score_AB[t, j], stock_cols[j]))
                selected = selected[:max_slots]
                sel_set = set(selected)
                if can_buy_new:
                    for j in elig:
                        if len(selected) >= max_slots:
                            break
                        if j not in sel_set:
                            selected.append(j)
                            sel_set.add(j)
                slot_w = 1.0 / max_slots
                pending_action = {"mode": "target_weights", "targets": {j: slot_w for j in selected}}

    # 마지막 해 미결산 양도세 반영 (세후 CAGR 계산용)
    last_yr = int(dates[-1].year)
    final_tax_total = cum_tax_paid + max(0.0, yr_realized_pnl.get(last_yr, 0.0)) * KR_CAP_TAX
    final_eq_after_tax = max(0.05, eq_arr[-1] - final_tax_total)
    eq_after_tax[-1] = final_eq_after_tax

    holdings_now = [
        (stock_cols[j], pos["shares"] * pos["last_px"] / eq_arr[-1] * 100.0, (pos["last_px"] / pos["entry_px"] - 1.0) * 100.0, (n_days - 1) - pos["entry_day"])
        for j, pos in positions.items()
    ]
    holdings_now.sort(key=lambda x: -x[1])

    return {
        "equity": eq_arr,
        "eq_after_tax": eq_after_tax,
        "exposure": exp_arr,
        "count": cnt_arr,
        "trades": trades,
        "turnover_ann": turnover_sum * (252.0 / max(1, n_sim)) * 100.0,
        "holdings": holdings_now,
    }


def blend_portfolios_quarterly(
    eq_core: np.ndarray,
    eq_sat: np.ndarray,
    dates: pd.DatetimeIndex,
    w_core: float,
    w_sat: float,
    rebal_cost: float = 0.0012,
) -> np.ndarray:
    """분기 초(3·6·9·12월) 리밸런싱으로 Core + Satellite 합산 수익곡선 산출."""
    r_c = pd.Series(eq_core).pct_change().fillna(0.0).values
    r_s = pd.Series(eq_sat).pct_change().fillna(0.0).values
    n = len(dates)
    out = np.ones(n, dtype=float)
    vc, vs = w_core, w_sat
    for t in range(1, n):
        vc *= (1.0 + r_c[t])
        vs *= (1.0 + r_s[t])
        tot = vc + vs
        if dates[t].month != dates[t - 1].month and dates[t].month in REBAL_QUARTERS:
            delta = abs(vc - tot * w_core)
            tot -= delta * rebal_cost
            vc = tot * w_core
            vs = tot * w_sat
        out[t] = tot
    return out


def compute_metrics(
    eq: np.ndarray,
    dates: pd.DatetimeIndex,
    shy_ret: np.ndarray,
    core_ret: np.ndarray,
    qqq_ret: np.ndarray,
    res: dict | None = None,
) -> dict:
    rets = pd.Series(eq, index=dates).pct_change().fillna(0.0).values
    years = max(1e-6, (dates[-1] - dates[0]).days / 365.25)
    cagr = (eq[-1] / eq[0]) ** (1.0 / years) - 1.0
    vol = float(np.std(rets, ddof=1) * math.sqrt(252)) if len(rets) > 2 else 0.0
    ex = rets - shy_ret
    sharpe = float((np.mean(ex) / np.std(rets, ddof=1)) * math.sqrt(252)) if (len(rets) > 2 and np.std(rets, ddof=1) > 1e-12) else 0.0

    # 세후(22% 양도세) 추정 CAGR
    if res is not None and "eq_after_tax" in res:
        at_eq = res["eq_after_tax"]
        cagr_at = ((at_eq[-1] / at_eq[0]) ** (1.0 / years) - 1.0) * 100.0
    else:
        cagr_at = None

    peaks = np.maximum.accumulate(eq)
    dd = eq / peaks - 1.0
    mdd = float(dd.min())
    calmar = (cagr / abs(mdd)) if mdd < -1e-9 else 0.0

    max_dur, cur_dur = 0, 0
    for d_val in dd:
        if d_val < -1e-9:
            cur_dur += 1
            if cur_dur > max_dur:
                max_dur = cur_dur
        else:
            cur_dur = 0

    corr_core = float(np.corrcoef(rets, core_ret)[0, 1]) if np.std(rets) > 1e-12 else 0.0
    corr_qqq = float(np.corrcoef(rets, qqq_ret)[0, 1]) if np.std(rets) > 1e-12 else 0.0

    # 2022 하락장
    m22 = dates.year == 2022
    if m22.sum() >= 2:
        i0, i1 = int(np.flatnonzero(m22)[0]), int(np.flatnonzero(m22)[-1])
        ret_2022 = (eq[i1] / (eq[i0 - 1] if i0 > 0 else eq[i0]) - 1.0) * 100.0
    else:
        ret_2022 = 0.0

    # 연도별
    yr_rets = {}
    for yr in sorted(set(dates.year)):
        idx_y = np.flatnonzero(dates.year == yr)
        b_v = eq[idx_y[0] - 1] if idx_y[0] > 0 else eq[idx_y[0]]
        yr_rets[int(yr)] = (eq[idx_y[-1]] / b_v - 1.0) * 100.0

    # 전/후반기 분리
    def sub_stat(mask_sub: np.ndarray) -> tuple[float, float]:
        idx_s = np.flatnonzero(mask_sub)
        if len(idx_s) < 20:
            return 0.0, 0.0
        yrs_s = max(1e-6, (dates[idx_s[-1]] - dates[idx_s[0]]).days / 365.25)
        c_s = ((eq[idx_s[-1]] / eq[idx_s[0]]) ** (1.0 / yrs_s) - 1.0) * 100.0
        sd_s = np.std(rets[idx_s], ddof=1)
        sh_s = float((np.mean(ex[idx_s]) / sd_s) * math.sqrt(252)) if sd_s > 1e-12 else 0.0
        return c_s, sh_s

    e_cagr, e_sh = sub_stat(dates.year <= 2021)
    l_cagr, l_sh = sub_stat(dates.year >= 2022)

    tr_cnt, tr_win, tr_payoff, tr_days = 0, 0.0, 0.0, 0.0
    if res and res.get("trades"):
        tr_r = np.array([x["ret"] for x in res["trades"]], dtype=float)
        tr_d = np.array([x["days"] for x in res["trades"]], dtype=float)
        tr_cnt = len(tr_r)
        tr_win = float((tr_r > 0).mean() * 100.0)
        w_arr, l_arr = tr_r[tr_r > 0], tr_r[tr_r <= 0]
        avg_w = float(w_arr.mean()) if len(w_arr) else 0.0
        avg_l = float(l_arr.mean()) if len(l_arr) else 0.0
        tr_payoff = (avg_w / abs(avg_l)) if avg_l < 0 else float("inf")
        tr_days = float(tr_d.mean())

    return {
        "cagr": cagr * 100.0,
        "cagr_at": cagr_at,
        "vol": vol * 100.0,
        "sharpe": sharpe,
        "mdd": mdd * 100.0,
        "mdd_days": max_dur,
        "mdd_months": max_dur / 21.0,
        "calmar": calmar,
        "turnover": res["turnover_ann"] if (res and "turnover_ann" in res) else 0.0,
        "avg_exp": float(np.mean(res["exposure"])) if (res and "exposure" in res) else 100.0,
        "avg_cnt": float(np.mean(res["count"])) if (res and "count" in res) else 1.0,
        "ret_2022": ret_2022,
        "corr_core": corr_core,
        "corr_qqq": corr_qqq,
        "early_cagr": e_cagr,
        "early_sharpe": e_sh,
        "late_cagr": l_cagr,
        "late_sharpe": l_sh,
        "tr_cnt": tr_cnt,
        "tr_win": tr_win,
        "tr_payoff": tr_payoff,
        "tr_days": tr_days,
        "yr_rets": yr_rets,
        "dd_series": dd * 100.0,
    }


def run_all_satellites(
    stock_close: pd.DataFrame,
    core_df: pd.DataFrame,
    pit_mask: np.ndarray,
    snap_cache: dict[str, list[dict]],
    sat_cost: float = SAT_COST,
) -> tuple[dict[str, dict], dict[str, dict], pd.DatetimeIndex]:
    dates = stock_close.index
    stock_cols = list(stock_close.columns)
    start_idx = int(dates.searchsorted(pd.Timestamp(START_DATE)))

    px = stock_close.values.astype(float)
    sma200 = stock_close.rolling(200, min_periods=200).mean().values.astype(float)
    shy_px = core_df["SHY"].values.astype(float)
    spy_s = core_df["SPY"]
    spy_bull = (spy_s > spy_s.rolling(200, min_periods=200).mean()).fillna(False).values

    fund = build_daily_fundamental_matrices(dates, stock_cols, snap_cache)

    sats = {}
    sats["S0"] = simulate_p1_satellite(
        dates, stock_cols, px, sma200, shy_px, spy_bull, pit_mask, fund["AB"], fund["broken"], fund["score_AB"],
        start_idx, rebal_mode="monthly", use_sma200=False, let_winners_run=False, use_spy_brake=False, cost_rate=sat_cost,
    )
    sats["S1"] = simulate_p1_satellite(
        dates, stock_cols, px, sma200, shy_px, spy_bull, pit_mask, fund["AB"], fund["broken"], fund["score_AB"],
        start_idx, rebal_mode="quarterly", use_sma200=False, let_winners_run=False, use_spy_brake=False, cost_rate=sat_cost,
    )
    sats["S2"] = simulate_p1_satellite(
        dates, stock_cols, px, sma200, shy_px, spy_bull, pit_mask, fund["AB"], fund["broken"], fund["score_AB"],
        start_idx, rebal_mode="quarterly", use_sma200=True, let_winners_run=False, use_spy_brake=False, cost_rate=sat_cost,
    )
    sats["S3"] = simulate_p1_satellite(
        dates, stock_cols, px, sma200, shy_px, spy_bull, pit_mask, fund["AB"], fund["broken"], fund["score_AB"],
        start_idx, rebal_mode="quarterly", use_sma200=True, let_winners_run=True, use_spy_brake=False, cost_rate=sat_cost,
    )
    sats["S4"] = simulate_p1_satellite(
        dates, stock_cols, px, sma200, shy_px, spy_bull, pit_mask, fund["AB"], fund["broken"], fund["score_AB"],
        start_idx, rebal_mode="quarterly", use_sma200=True, let_winners_run=False, use_spy_brake=True, cost_rate=sat_cost,
    )

    cores = compute_core_engines(core_df, start_idx)
    sim_dates = dates[start_idx:]
    return sats, cores, sim_dates


def verify_truncation_integrity(
    stock_close: pd.DataFrame,
    core_df: pd.DataFrame,
    pit_mask: np.ndarray,
    snap_cache: dict[str, list[dict]],
    full_sats: dict[str, dict],
    full_cores: dict[str, dict],
) -> dict:
    tr_sats, tr_cores, tr_dates = run_all_satellites(
        stock_close.iloc[:-LOOKAHEAD_CUTOFF],
        core_df.iloc[:-LOOKAHEAD_CUTOFF],
        pit_mask[:-LOOKAHEAD_CUTOFF],
        snap_cache,
        SAT_COST,
    )
    n_chk = len(tr_dates)
    ok_s1 = bool(np.allclose(full_sats["S1"]["equity"][:n_chk], tr_sats["S1"]["equity"], atol=1e-9, rtol=1e-9))
    ok_s2 = bool(np.allclose(full_sats["S2"]["equity"][:n_chk], tr_sats["S2"]["equity"], atol=1e-9, rtol=1e-9))
    ok_s3 = bool(np.allclose(full_sats["S3"]["equity"][:n_chk], tr_sats["S3"]["equity"], atol=1e-9, rtol=1e-9))
    ok_core = bool(np.allclose(full_cores["CORE"]["equity"][:n_chk], tr_cores["CORE"]["equity"], atol=1e-9, rtol=1e-9))
    passed = ok_s1 and ok_s2 and ok_s3 and ok_core
    detail = (
        f"PASS ({LOOKAHEAD_CUTOFF}d 절단 · S1/S2/S3/Core {n_chk:,}거래일 수익곡선 100% 일치)"
        if passed
        else f"FAIL (S1={ok_s1}, S2={ok_s2}, S3={ok_s3}, Core={ok_core})"
    )
    return {"passed": passed, "detail": detail}


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>P1 펀더멘털 분기 저회전 위성(Satellite) & 기존 코어 합산 검증</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    background: #191919; color: #e6e6e6;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans KR", sans-serif;
    padding: 8px; overflow-x: hidden;
  }
  .card { max-width: 1260px; margin: 0 auto; background: #202020; border: 1px solid #2e2e2e; border-radius: 10px; padding: 12px 14px; }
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
  .section-title { font-size: 12px; font-weight: 700; color: #c9d1d9; margin: 12px 0 5px; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; margin-top: 8px; }
  .panel { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 8px 10px; }
  .chart-box { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 8px; height: 245px; }
  table { width: 100%; border-collapse: collapse; font-size: 10.8px; }
  th, td { padding: 4.5px 5.5px; border-bottom: 1px solid #2a2a2a; text-align: left; font-variant-numeric: tabular-nums; }
  th { color: #8b949e; font-weight: 600; background: #1a1a1a; }
  tr.ctrl { background: #1e222b; }
  tr.hl { background: #17271d; }
  tr.hl2 { background: #1b2433; }
  tr.bench { background: #1d1d1d; }
  .pos { color: #3fb950; font-weight: 700; }
  .ok { color: #58a6ff; font-weight: 700; }
  .warn { color: #e3b341; font-weight: 700; }
  .danger { color: #ff7b72; font-weight: 700; }
  .sub { color: #8b949e; font-size: 9.8px; }
  .note { margin-top: 10px; font-size: 10.5px; color: #8b949e; line-height: 1.55; background: #181818; border: 1px solid #2b2b2b; border-radius: 6px; padding: 8px 10px; }
  @media (max-width: 920px) { .grid-2 { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="card">
  <div class="head">
    <h2>P1 (A+B 펀더멘털) 분기 저회전 위성 최적화 &amp; 기존 코어(TAA+Macro) 합산 최종 검증</h2>
    <div class="meta">기간: __PERIOD__ | 위성 비용: 편도 15bps | 코어 비용: 편도 10bps | 분기 주기: 3·6·9·12월 | Updated: __NOW__</div>
  </div>

  <div class="diag-bar">__BADGES__</div>
  <div class="verdict-box">__VERDICT_HTML__</div>

  <div class="section-title">1. 위성(Satellite) 단독 성과 비교 — 분기 저회전 · 추세 필터 · Let Winners Run · 추정 세후(22%)</div>
  <table>
    <thead>
      <tr>
        <th>위성 전략 (A+B 펀더멘털 기반)</th><th>CAGR</th><th>세후 추정(22%)</th><th>순샤프</th><th>MDD</th>
        <th>MDD 기간</th><th>칼마</th><th>연 회전율</th><th>평균 노출</th><th>2022년</th><th>Core 상관</th>
      </tr>
    </thead>
    <tbody>__SAT_ROWS__</tbody>
  </table>

  <div class="section-title">2. 핵심 결론: 기존 코어(50:50) 합산 시너지 대결 — [Core + 위성] vs [Core + QQQ] vs [Core 단독]</div>
  <table>
    <thead>
      <tr>
        <th>합산 포트폴리오 구성</th><th>CAGR</th><th>변동성</th><th>순샤프</th><th>MDD</th>
        <th>MDD 최대기간</th><th>칼마</th><th>2022 하락장</th><th>전반기(16~21)</th><th>후반기(22~26)</th>
      </tr>
    </thead>
    <tbody>__BLEND_ROWS__</tbody>
  </table>

  <div class="grid-2">
    <div class="chart-box"><canvas id="eqChart"></canvas></div>
    <div class="chart-box"><canvas id="ddChart"></canvas></div>
  </div>

  <div class="grid-2">
    <div class="panel">
      <div class="section-title" style="margin-top:0;">3. 위성 외표본 일관성 (2016~2021 vs 2022~2026)</div>
      <table>
        <thead><tr><th>위성 전략</th><th>전반기 CAGR (샤프)</th><th>후반기 CAGR (샤프)</th><th>일관성</th></tr></thead>
        <tbody>__OOS_ROWS__</tbody>
      </table>
    </div>
    <div class="panel">
      <div class="section-title" style="margin-top:0;">4. 위성 30bps 비용 스트레스 &amp; 매매 품질</div>
      <table>
        <thead><tr><th>위성 전략</th><th>30bps CAGR (샤프)</th><th>총 매매</th><th>승률 / 손익비</th><th>평균 보유</th></tr></thead>
        <tbody>__STRESS_ROWS__</tbody>
      </table>
    </div>
  </div>

  <div class="section-title">5. 연도별 수익률 비교 (2016 ~ 최신 · %)</div>
  <table>
    <thead>__YEAR_HEAD__</thead>
    <tbody>__YEAR_ROWS__</tbody>
  </table>

  <div class="panel" style="margin-top: 8px;">
    <div class="section-title" style="margin-top:0;">6. 최고 위성 모델(__BEST_TITLE__) 최신 보유 포지션 스냅샷</div>
    <table>
      <thead><tr><th>티커</th><th>현재 비중</th><th>진입 후 수익</th><th>보유 거래일</th></tr></thead>
      <tbody>__HOLD_BEST__</tbody>
    </table>
  </div>

  <div class="note">
    <b>[최종 의사결정 기준]</b><br />
    1) <b>Core + 위성 vs Core 단독</b>: 위성 20%를 얹었을 때 Core 100% 대비 <b>CAGR이 뚜렷이 오르면서 순샤프·칼마가 유지 또는 개선</b>돼야 위성 투입 명분이 생깁니다.<br />
    2) <b>Core 80% + 위성 20% vs Core 80% + QQQ 20%</b>: 개별주 12종목(해외 직투 22% 양도세·분기 관리 부담)을 굳이 넣으려면, 한투 ISA에서 세금 없이 담을 수 있는 <b>Core 80% + QQQ 20%보다 순샤프·칼마 또는 하락장 방어력이 뚜렷하게 우월</b>해야 실전 실익이 있습니다.<br />
    3) <i>참고: Core 50:50 중 TAA v2.2는 기존 1호 엔진과 100% 동일 규율이며, Macro는 동일 자산·4대 거시 필러 기반 월간 프록시로 구현했습니다(TAA 80% + 위성 20% 행에서 순수 TAA 기준 합산 효과도 함께 확인 가능).</i>
  </div>
</div>

<script>
const d = __CHART_JSON__;
new Chart(document.getElementById('eqChart'), {
  type: 'line',
  data: {
    labels: d.dates,
    datasets: [
      { label: 'Core 100% (TAA50+Macro50)', data: d.eq.CORE, borderColor: '#58a6ff', borderWidth: 1.8, pointRadius: 0 },
      { label: 'Core 80% + 최고위성 20%', data: d.eq.C80_SAT, borderColor: '#3fb950', borderWidth: 2.2, pointRadius: 0 },
      { label: 'Core 80% + QQQ 20% (대조군)', data: d.eq.C80_QQQ, borderColor: '#ffa657', borderDash: [4,3], borderWidth: 1.8, pointRadius: 0 },
      { label: '최고위성 100% 단독', data: d.eq.BEST_SAT, borderColor: '#d2a8ff', borderWidth: 1.5, pointRadius: 0 },
      { label: 'SPY 단순보유', data: d.eq.SPY, borderColor: '#8b949e', borderDash: [2,2], borderWidth: 1.3, pointRadius: 0 }
    ]
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    plugins: {
      title: { display: true, text: '누적 자산 곡선 — Core 단독 vs Core+위성 vs Core+QQQ', color: '#c9d1d9', font: { size: 11 } },
      legend: { labels: { color: '#c9d1d9', font: { size: 9.2 }, boxWidth: 10 } }
    },
    scales: {
      x: { ticks: { color: '#8b949e', font: { size: 9.5 }, maxTicksLimit: 9 }, grid: { color: '#262626' } },
      y: { ticks: { color: '#8b949e', font: { size: 9.5 }, callback: v => v.toFixed(1) + 'x' }, grid: { color: '#262626' } }
    }
  }
});

new Chart(document.getElementById('ddChart'), {
  type: 'line',
  data: {
    labels: d.dates,
    datasets: [
      { label: 'Core 100%', data: d.dd.CORE, borderColor: '#58a6ff', borderWidth: 1.7, pointRadius: 0 },
      { label: 'Core 80% + 최고위성 20%', data: d.dd.C80_SAT, borderColor: '#3fb950', borderWidth: 2.0, pointRadius: 0 },
      { label: 'Core 80% + QQQ 20%', data: d.dd.C80_QQQ, borderColor: '#ffa657', borderDash: [4,3], borderWidth: 1.6, pointRadius: 0 },
      { label: 'SPY 단순보유', data: d.dd.SPY, borderColor: '#8b949e', borderDash: [2,2], borderWidth: 1.3, pointRadius: 0 }
    ]
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    plugins: {
      title: { display: true, text: '낙폭(Drawdown) 비교 — 위성 20% 추가 시 하방 방어력 변화', color: '#c9d1d9', font: { size: 11 } },
      legend: { labels: { color: '#c9d1d9', font: { size: 9.2 }, boxWidth: 10 } }
    },
    scales: {
      x: { ticks: { color: '#8b949e', font: { size: 9.5 }, maxTicksLimit: 9 }, grid: { color: '#262626' } },
      y: { ticks: { color: '#8b949e', font: { size: 9.5 }, callback: v => v + '%' }, grid: { color: '#262626' } }
    }
  }
});
</script>
</body>
</html>
"""


def main() -> None:
    snapshots, pit_tickers = load_sp500_pit()
    stock_close, core_df = load_stock_and_core_panels(pit_tickers)
    stock_cols = list(stock_close.columns)
    pit_mask = build_pit_mask(stock_close.index, stock_cols, snapshots)
    snap_cache = load_sec_snapshots(stock_cols)

    print("[1/3] 기본 비용(위성 15bps · 코어 10bps) 백테스트 실행 중...")
    sats, cores, sim_dates = run_all_satellites(stock_close, core_df, pit_mask, snap_cache, SAT_COST)

    print("[2/3] 위성 30bps 비용 스트레스 실행 중...")
    sats_stress, _, _ = run_all_satellites(stock_close, core_df, pit_mask, snap_cache, SAT_STRESS_COST)

    print("[3/3] 60거래일 선행편향 절단 무결성 검증 실행 중...")
    la = verify_truncation_integrity(stock_close, core_df, pit_mask, snap_cache, sats, cores)

    start_idx = int(stock_close.index.searchsorted(pd.Timestamp(START_DATE)))
    spy_eq = core_df["SPY"].values[start_idx:] / core_df["SPY"].values[start_idx]
    qqq_eq = core_df["QQQ"].values[start_idx:] / core_df["QQQ"].values[start_idx]
    shy_eq = core_df["SHY"].values[start_idx:] / core_df["SHY"].values[start_idx]

    shy_ret = pd.Series(shy_eq, index=sim_dates).pct_change().fillna(0.0).values
    core_ret = pd.Series(cores["CORE"]["equity"], index=sim_dates).pct_change().fillna(0.0).values
    qqq_ret = pd.Series(qqq_eq, index=sim_dates).pct_change().fillna(0.0).values

    sat_defs = [
        ("S0", "S0. 기존 P1 기준선 (월간 · 순수 A+B · 12슬롯)", "ctrl"),
        ("S1", "S1. 분기 저회전 (3·6·9·12월 · 순수 A+B)", ""),
        ("S2", "S2. 분기 저회전 + 상승추세 필터 (Close>SMA200)", ""),
        ("S3", "S3. 분기 + Close>SMA200 + Let Winners Run", ""),
        ("S4", "S4. S2 + SPY>SMA200 시장 브레이크", ""),
    ]

    sat_metrics = {k: compute_metrics(sats[k]["equity"], sim_dates, shy_ret, core_ret, qqq_ret, sats[k]) for k, _, _ in sat_defs}
    sat_stress_m = {k: compute_metrics(sats_stress[k]["equity"], sim_dates, shy_ret, core_ret, qqq_ret, sats_stress[k]) for k, _, _ in sat_defs}

    # 분기 모델 S1~S4 중 순샤프 1위 자동 선정
    best_k = max(["S1", "S2", "S3", "S4"], key=lambda k: sat_metrics[k]["sharpe"])
    best_name = dict((k, nm) for k, nm, _ in sat_defs)[best_k]

    # 코어 + 위성 합산 수익곡선 생성
    core_eq = cores["CORE"]["equity"]
    taa_eq = cores["TAA"]["equity"]
    mac_eq = cores["MACRO"]["equity"]
    best_sat_eq = sats[best_k]["equity"]

    c80_sat_eq = blend_portfolios_quarterly(core_eq, best_sat_eq, sim_dates, 0.80, 0.20)
    c70_sat_eq = blend_portfolios_quarterly(core_eq, best_sat_eq, sim_dates, 0.70, 0.30)
    c80_qqq_eq = blend_portfolios_quarterly(core_eq, qqq_eq, sim_dates, 0.80, 0.20, rebal_cost=0.0010)
    t80_sat_eq = blend_portfolios_quarterly(taa_eq, best_sat_eq, sim_dates, 0.80, 0.20)

    blend_defs = [
        ("CORE", "Core 100% (TAA v2.2 50% + Macro 50%)", core_eq, "ctrl"),
        ("C80_SAT", f"Core 80% + {best_k} 위성 20% (제안 조합)", c80_sat_eq, "hl"),
        ("C70_SAT", f"Core 70% + {best_k} 위성 30% (공격 조합)", c70_sat_eq, ""),
        ("C80_QQQ", "Core 80% + QQQ 20% (ISA 무세금 대조군)", c80_qqq_eq, "hl2"),
        ("TAA", "참고: TAA v2.2 100% 단독 (정확 복제)", taa_eq, ""),
        ("T80_SAT", f"참고: TAA v2.2 80% + {best_k} 위성 20%", t80_sat_eq, ""),
        ("SPY", "벤치마크: SPY 단순보유", spy_eq, "bench"),
        ("QQQ", "벤치마크: QQQ 단순보유", qqq_eq, "bench"),
    ]
    blend_metrics = {k: compute_metrics(eq_v, sim_dates, shy_ret, core_ret, qqq_ret, None) for k, _, eq_v, _ in blend_defs}

    # 자동 최종 판정 문구
    m_s0, m_best = sat_metrics["S0"], sat_metrics[best_k]
    m_core, m_c80s, m_c80q = blend_metrics["CORE"], blend_metrics["C80_SAT"], blend_metrics["C80_QQQ"]

    to_drop = m_s0["turnover"] - m_best["turnover"]
    sh_vs_core = m_c80s["sharpe"] - m_core["sharpe"]
    cagr_vs_core = m_c80s["cagr"] - m_core["cagr"]
    sh_vs_qqq = m_c80s["sharpe"] - m_c80q["sharpe"]
    cagr_vs_qqq = m_c80s["cagr"] - m_c80q["cagr"]

    line1 = (
        f"<b>[1. 위성 최적화 결과]</b> 분기 1위 <b>{best_k}</b>: CAGR <b>{m_best['cagr']:+.2f}%</b>(세후추정 {m_best['cagr_at']:+.2f}%), "
        f"순샤프 <b>{m_best['sharpe']:.2f}</b>, MDD <b>{m_best['mdd']:.1f}%</b>, 연 회전율 <b>{m_best['turnover']:.0f}%</b> "
        f"(기존 월간 S0 {m_s0['turnover']:.0f}% 대비 <b>{-to_drop:+.0f}%p</b>)."
    )
    if sh_vs_qqq >= 0.03 and m_c80s["calmar"] >= m_c80q["calmar"]:
        line2 = (
            f"<span class='pos'>[2. 합산 최종 판정: 위성 편입 가치 확인(GO 후보)]</span> "
            f"<b>Core 80% + {best_k} 20%</b>(CAGR {m_c80s['cagr']:+.2f}%, 샤프 {m_c80s['sharpe']:.2f}, MDD {m_c80s['mdd']:.1f}%)가 "
            f"Core 단독 대비 CAGR <b>{cagr_vs_core:+.2f}%p</b>(샤프 {sh_vs_core:+.2f}), "
            f"<b>Core 80% + QQQ 20%</b> 대비로도 샤프 <b>{sh_vs_qqq:+.2f}</b> 우위를 보였습니다."
        )
    elif cagr_vs_core > 0.5 and sh_vs_core >= -0.02 and sh_vs_qqq >= -0.02:
        line2 = (
            f"<span class='warn'>[2. 합산 최종 판정: 조건부 보류(QQQ와 박빙)]</span> "
            f"Core 80% + {best_k} 20%(CAGR {m_c80s['cagr']:+.2f}%, 샤프 {m_c80s['sharpe']:.2f})가 Core 수익은 높였으나, "
            f"관리·세금이 없는 <b>Core 80% + QQQ 20%</b>(CAGR {m_c80q['cagr']:+.2f}%, 샤프 {m_c80q['sharpe']:.2f}) 대비 뚜렷한 우위가 작습니다."
        )
    else:
        line2 = (
            f"<span class='danger'>[2. 합산 최종 판정: 위성 모델화 불필요(Core 유지 또는 QQQ 대안)]</span> "
            f"Core 80% + {best_k} 20%(CAGR {m_c80s['cagr']:+.2f}%, 샤프 {m_c80s['sharpe']:.2f})가 "
            f"<b>Core 80% + QQQ 20%</b>(CAGR {m_c80q['cagr']:+.2f}%, 샤프 {m_c80q['sharpe']:.2f})보다 CAGR {cagr_vs_qqq:+.2f}%p · 샤프 {sh_vs_qqq:+.2f} 열위입니다."
        )
    verdict_html = f"{line1}<br />{line2}"

    # 표 1: 위성 단독
    sat_rows, oos_rows, stress_rows = [], [], []
    for k, lbl, rcls in sat_defs:
        m = sat_metrics[k]
        ms = sat_stress_m[k]
        tr_cls = " class='hl'" if k == best_k else (f" class='{rcls}'" if rcls else "")
        sh_cls = "pos" if m["sharpe"] >= blend_metrics["QQQ"]["sharpe"] else ("ok" if m["sharpe"] >= blend_metrics["SPY"]["sharpe"] else "warn")
        sat_rows.append(
            f"<tr{tr_cls}><td><b>{lbl}</b></td>"
            f"<td class='{'pos' if m['cagr']>=blend_metrics['SPY']['cagr'] else 'warn'}'>{m['cagr']:+.2f}%</td>"
            f"<td>{m['cagr_at']:+.2f}%</td>"
            f"<td class='{sh_cls}'>{m['sharpe']:.2f}</td>"
            f"<td class='danger'>{m['mdd']:.1f}%</td>"
            f"<td>{m['mdd_days']}일 <span class='sub'>({m['mdd_months']:.1f}m)</span></td>"
            f"<td>{m['calmar']:.2f}</td>"
            f"<td>{m['turnover']:.0f}%</td>"
            f"<td>{m['avg_exp']:.1f}% <span class='sub'>({m['avg_cnt']:.1f}종목)</span></td>"
            f"<td class='{'pos' if m['ret_2022']>0 else 'danger'}'>{m['ret_2022']:+.1f}%</td>"
            f"<td>{m['corr_core']:+.2f}</td></tr>"
        )
        cons = "<span class='pos'>양 구간 견조</span>" if (m["early_sharpe"] >= 0.5 and m["late_sharpe"] >= 0.5) else "<span class='warn'>구간 편차</span>"
        oos_rows.append(
            f"<tr{tr_cls}><td><b>{lbl.split('(')[0].strip()}</b></td>"
            f"<td>{m['early_cagr']:+.1f}% <span class='sub'>({m['early_sharpe']:.2f})</span></td>"
            f"<td>{m['late_cagr']:+.1f}% <span class='sub'>({m['late_sharpe']:.2f})</span></td>"
            f"<td>{cons}</td></tr>"
        )
        pf_str = f"{m['tr_payoff']:.2f}" if math.isfinite(m["tr_payoff"]) else "∞"
        stress_rows.append(
            f"<tr{tr_cls}><td><b>{lbl.split('(')[0].strip()}</b></td>"
            f"<td>{ms['cagr']:+.2f}% <span class='sub'>({ms['sharpe']:.2f})</span></td>"
            f"<td>{m['tr_cnt']:,}건</td>"
            f"<td>{m['tr_win']:.1f}% / {pf_str}</td>"
            f"<td>{m['tr_days']:.0f}일</td></tr>"
        )

    # 표 2: 코어 합산 비교
    blend_rows = []
    for k, lbl, _, rcls in blend_defs:
        m = blend_metrics[k]
        tr_cls = f" class='{rcls}'" if rcls else ""
        sh_cls = "pos" if m["sharpe"] >= m_core["sharpe"] else ("ok" if m["sharpe"] >= 0.8 else "warn")
        blend_rows.append(
            f"<tr{tr_cls}><td><b>{lbl}</b></td>"
            f"<td class='{'pos' if m['cagr']>m_core['cagr'] else 'ok'}'>{m['cagr']:+.2f}%</td>"
            f"<td>{m['vol']:.1f}%</td>"
            f"<td class='{sh_cls}'>{m['sharpe']:.2f}</td>"
            f"<td class='danger'>{m['mdd']:.1f}%</td>"
            f"<td>{m['mdd_days']}일 <span class='sub'>({m['mdd_months']:.1f}m)</span></td>"
            f"<td>{m['calmar']:.2f}</td>"
            f"<td class='{'pos' if m['ret_2022']>0 else 'danger'}'>{m['ret_2022']:+.1f}%</td>"
            f"<td>{m['early_cagr']:+.1f}% <span class='sub'>({m['early_sharpe']:.2f})</span></td>"
            f"<td>{m['late_cagr']:+.1f}% <span class='sub'>({m['late_sharpe']:.2f})</span></td></tr>"
        )

    # 표 5: 연도별 수익률
    years_all = sorted(set(sim_dates.year))
    yr_head = "<tr><th>전략</th>" + "".join(f"<th>{y}</th>" for y in years_all) + "</tr>"
    yr_rows = []
    yr_items = [
        (f"{best_k} 위성 단독", sat_metrics[best_k], "hl"),
        ("S0. 기존 P1(월간)", sat_metrics["S0"], ""),
        ("Core 100%", blend_metrics["CORE"], "ctrl"),
        (f"Core 80% + {best_k} 20%", blend_metrics["C80_SAT"], "hl"),
        ("Core 80% + QQQ 20%", blend_metrics["C80_QQQ"], "hl2"),
        ("SPY 단순보유", blend_metrics["SPY"], "bench"),
        ("QQQ 단순보유", blend_metrics["QQQ"], "bench"),
    ]
    for nm, m, rc in yr_items:
        tr_cls = f" class='{rc}'" if rc else ""
        cells = [f"<td class='{'pos' if m['yr_rets'].get(y,0)>=0 else 'danger'}'>{m['yr_rets'].get(y,0):+.1f}%</td>" for y in years_all]
        yr_rows.append(f"<tr{tr_cls}><td><b>{nm}</b></td>{''.join(cells)}</tr>")

    # 최신 보유 스냅샷
    hold_rows = []
    for tk, w, r, d_held in sats[best_k]["holdings"][:12]:
        hold_rows.append(
            f"<tr><td><b>{tk}</b></td><td>{w:.1f}%</td>"
            f"<td class='{'pos' if r>=0 else 'danger'}'>{r:+.1f}%</td><td>{d_held}일</td></tr>"
        )
    if not hold_rows:
        hold_rows.append("<tr><td colspan='4'>전액 SHY 대기</td></tr>")

    # 차트 데이터 (주간 다운샘플링)
    step = 5
    idx_p = list(range(0, len(sim_dates), step))
    if idx_p[-1] != len(sim_dates) - 1:
        idx_p.append(len(sim_dates) - 1)

    chart_payload = {
        "dates": [sim_dates[i].strftime("%Y-%m-%d") for i in idx_p],
        "eq": {
            "CORE": [round(float(core_eq[i]), 4) for i in idx_p],
            "C80_SAT": [round(float(c80_sat_eq[i]), 4) for i in idx_p],
            "C80_QQQ": [round(float(c80_qqq_eq[i]), 4) for i in idx_p],
            "BEST_SAT": [round(float(best_sat_eq[i]), 4) for i in idx_p],
            "SPY": [round(float(spy_eq[i]), 4) for i in idx_p],
        },
        "dd": {
            "CORE": [round(float(blend_metrics["CORE"]["dd_series"][i]), 2) for i in idx_p],
            "C80_SAT": [round(float(blend_metrics["C80_SAT"]["dd_series"][i]), 2) for i in idx_p],
            "C80_QQQ": [round(float(blend_metrics["C80_QQQ"]["dd_series"][i]), 2) for i in idx_p],
            "SPY": [round(float(blend_metrics["SPY"]["dd_series"][i]), 2) for i in idx_p],
        },
    }

    # CSV 내보내기
    pd.DataFrame({
        "date": [d.strftime("%Y-%m-%d") for d in sim_dates],
        **{k: np.round(sats[k]["equity"], 6) for k, _, _ in sat_defs},
        "CORE": np.round(core_eq, 6),
        "TAA": np.round(taa_eq, 6),
        "C80_SAT": np.round(c80_sat_eq, 6),
        "C80_QQQ": np.round(c80_qqq_eq, 6),
        "SPY": np.round(spy_eq, 6),
        "QQQ": np.round(qqq_eq, 6),
    }).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    la_cls = "ok" if la["passed"] else "danger"
    badges = "".join([
        f"<span class='pill {la_cls}'>선행편향 검증: {la['detail']}</span>",
        f"<span class='pill blue'>최고 분기 위성: {best_k} (샤프 {m_best['sharpe']:.2f} · 회전율 {m_best['turnover']:.0f}%)</span>",
        f"<span class='pill {'ok' if sh_vs_qqq >= 0 else 'warn'}'>Core80+위성20 vs Core80+QQQ20: 샤프 {sh_vs_qqq:+.2f} / CAGR {cagr_vs_qqq:+.2f}%p</span>",
    ])

    period_str = f"{sim_dates[0].strftime('%Y-%m-%d')} ~ {sim_dates[-1].strftime('%Y-%m-%d')}"
    now_str = datetime.now(TZ_KR).strftime("%Y-%m-%d %H:%M KST")

    html = (
        HTML_TEMPLATE
        .replace("__PERIOD__", period_str)
        .replace("__NOW__", now_str)
        .replace("__BADGES__", badges)
        .replace("__VERDICT_HTML__", verdict_html)
        .replace("__SAT_ROWS__", "".join(sat_rows))
        .replace("__BLEND_ROWS__", "".join(blend_rows))
        .replace("__OOS_ROWS__", "".join(oos_rows))
        .replace("__STRESS_ROWS__", "".join(stress_rows))
        .replace("__YEAR_HEAD__", yr_head)
        .replace("__YEAR_ROWS__", "".join(yr_rows))
        .replace("__BEST_TITLE__", best_name)
        .replace("__HOLD_BEST__", "".join(hold_rows))
        .replace("__CHART_JSON__", json.dumps(chart_payload))
    )

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")

    print("\n================ P1 분기 위성 & 코어 합산 요약 ================")
    print(f"선행편향: {la['detail']}")
    for k, lbl, _ in sat_defs:
        m = sat_metrics[k]
        print(f"  {k:<4} | CAGR {m['cagr']:+6.2f}% (세후 {m['cagr_at']:+6.2f}%) | 샤프 {m['sharpe']:4.2f} | MDD {m['mdd']:6.1f}% | 회전율 {m['turnover']:4.0f}%")
    print("--- 코어 합산 ---")
    for k, lbl, _, _ in blend_defs[:6]:
        m = blend_metrics[k]
        print(f"  {k:<8} | CAGR {m['cagr']:+6.2f}% | 샤프 {m['sharpe']:4.2f} | MDD {m['mdd']:6.1f}% ({m['mdd_months']:4.1f}m) | 칼마 {m['calmar']:4.2f} | 2022 {m['ret_2022']:+5.1f}%")
    print(f"HTML 저장 완료: {OUT_HTML.resolve()}")


if __name__ == "__main__":
    main()
