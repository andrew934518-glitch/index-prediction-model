"""
SMA 20 돌파 + SEC 시점별(PIT) 펀더멘털 실전 포트폴리오 백테스트 & 원인 분해 엔진
- 핵심 목적 1 (원인 분해): P1(A+B 펀더멘털 단독) vs P2~P4(A+B + SMA20 돌파) 정면 비교
- 핵심 목적 2 (실전 검증): 최대 슬롯 제한 · Let Winners Run · 트레일링 스톱/추세 청산 · SPY>SMA200 레짐 · 빈 슬롯 SHY 대기
- 편향 차단: t일 종가 신호 확정(filed <= t) → t+1일 종가 체결 · 편도 15bps(+30bps 스트레스) · 60거래일 절단 무결성 검증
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
PRICE_FETCH_START = "2014-12-01"
BASE_COST = 0.0015          # 편도 15bps (왕복 30bps, 개별주 수수료+슬리피지)
STRESS_COST = 0.0030        # 스트레스 편도 30bps (왕복 60bps)
MAX_STALE_DAYS = 210
COOLDOWN_DAYS = 20
LOOKAHEAD_CUTOFF = 60

PRICE_CACHE_DIR = Path("cache_sma20_study")
SEC_CACHE_DIR = Path("cache_sec_sma20")
SNAP_CACHE_FILE = SEC_CACHE_DIR / "sec_pit_snapshots_v1.json"

OUT_HTML = Path("docs/sma20_portfolio_backtest.html")
OUT_EQUITY_CSV = Path("sma20_portfolio_equity.csv")

SECTOR_ETFS = [
    "SPY", "QQQ", "XLK", "XLF", "XLV", "XLY", "XLP",
    "XLE", "XLI", "XLB", "XLU", "XLRE", "XLC",
]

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
    gh_headers = {"User-Agent": "sma20-portfolio-backtest"}

    if not (cache_file.exists() and cache_file.stat().st_size > 10_000):
        candidate_urls = list(PIT_CSV_URLS)
        for repo in ("hanshof/sp500_constituents", "fja05680/sp500"):
            try:
                api_r = requests.get(
                    f"https://api.github.com/repos/{repo}/contents",
                    headers={**gh_headers, "Accept": "application/vnd.github.v3+json"},
                    timeout=15,
                )
                if api_r.ok:
                    for item in api_r.json():
                        fname = str(item.get("name", ""))
                        dl = item.get("download_url")
                        if dl and fname.lower().endswith(".csv") and "historical" in fname.lower():
                            if dl not in candidate_urls:
                                candidate_urls.append(dl)
            except Exception:
                pass
        for url in candidate_urls:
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


def _extract_single_close(raw: pd.DataFrame, sym: str) -> pd.Series:
    if isinstance(raw.columns, pd.MultiIndex):
        s = raw["Close"][sym] if sym in raw["Close"].columns else raw["Close"].iloc[:, 0]
    else:
        s = raw["Close"]
    s = s.copy()
    if s.index.tz is not None:
        s.index = s.index.tz_localize(None)
    s.index = s.index.normalize()
    return s.astype(float)


def load_price_panel(tickers: list[str]) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    close_cache = PRICE_CACHE_DIR / "prices_close.pkl"
    shy_cache = PRICE_CACHE_DIR / "shy_close.pkl"

    if close_cache.exists():
        close_df = pd.read_pickle(close_cache)
        print(f"[PRICE] 기존 캐시 로드: {close_df.shape[1]}개 티커 × {len(close_df)}거래일")
    else:
        full_list = sorted(set(tickers) | {"SPY", "QQQ", "SHY"})
        parts = []
        batch_size = 90
        print(f"[PRICE] 캐시 없음 → yfinance 다운로드 ({len(full_list)}개 티커)...")
        for i in range(0, len(full_list), batch_size):
            batch = full_list[i : i + batch_size]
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
        for etf in ("SPY", "QQQ", "SHY"):
            if etf in close_df.columns:
                close_df[etf] = close_df[etf].ffill()
        stock_cols_tmp = [c for c in close_df.columns if c not in set(SECTOR_ETFS) | {"SHY"}]
        close_df[stock_cols_tmp] = close_df[stock_cols_tmp].ffill(limit=2)
        valid_cols = [c for c in close_df.columns if close_df[c].notna().sum() >= 250]
        close_df = close_df[valid_cols].copy()
        close_df.to_pickle(close_cache)

    dates = close_df.index
    spy = close_df["SPY"].ffill()
    qqq = close_df["QQQ"].ffill()

    if "SHY" in close_df.columns:
        shy = close_df["SHY"].ffill()
    elif shy_cache.exists() and (time.time() - shy_cache.stat().st_mtime) < 7 * 86400:
        shy = pd.read_pickle(shy_cache).reindex(dates).ffill().bfill()
    else:
        print("[PRICE] 대기 현금 수익률용 SHY 다운로드...")
        raw_shy = yf.download("SHY", start=PRICE_FETCH_START, auto_adjust=True, progress=False)
        shy_raw = _extract_single_close(raw_shy, "SHY")
        shy_raw.to_pickle(shy_cache)
        shy = shy_raw.reindex(dates).ffill().bfill()

    stock_cols = [c for c in close_df.columns if c not in set(SECTOR_ETFS) | {"SHY"}]
    stock_close = close_df[stock_cols].copy()
    return stock_close, spy, qqq, shy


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
    SEC_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    snap_cache: dict[str, list[dict]] = {}
    if SNAP_CACHE_FILE.exists():
        snap_cache = json.loads(SNAP_CACHE_FILE.read_text(encoding="utf-8"))
        print(f"[SEC] 기존 PIT 스냅샷 캐시 로드: {len(snap_cache)}개 종목")

    missing = [t for t in stock_cols if t not in snap_cache]
    sec_ua = os.getenv("SEC_USER_AGENT", "").strip()

    if not snap_cache and not sec_ua:
        raise RuntimeError(
            "SEC PIT 캐시(cache_sec_sma20/sec_pit_snapshots_v1.json)와 SEC_USER_AGENT가 모두 없습니다. "
            "먼저 Run SMA20 Fundamental Breakout Study를 실행하거나 SEC_USER_AGENT 시크릿을 등록해 주세요."
        )

    if missing and sec_ua:
        # 누락 소수 종목(돌파 이벤트가 없던 종목 포함) 보완 수집 → P1 단독 대조군 완전성 확보
        try:
            import study_sma20_fundamental as sf

            ticker_cik = sf.fetch_ticker_cik_map()
            to_fetch = [t for t in missing if t in ticker_cik]
            if to_fetch:
                print(f"[SEC] P1 대조군 보완용 미캐시 종목 {len(to_fetch)}개 추가 조회...")
                for idx, sym in enumerate(to_fetch, start=1):
                    facts = sf.fetch_company_facts(ticker_cik[sym])
                    snap_cache[sym] = sf.build_pit_snapshots_from_facts(facts) if facts else []
                    if idx % 30 == 0 or idx == len(to_fetch):
                        SNAP_CACHE_FILE.write_text(json.dumps(snap_cache), encoding="utf-8")
                    time.sleep(0.13)
        except Exception as exc:
            print(f"[SEC WARN] 추가 종목 보완 스킵(기존 캐시 사용): {exc}")

    return snap_cache


def build_daily_fundamental_matrices(
    dates: pd.DatetimeIndex,
    stock_cols: list[str],
    snap_cache: dict[str, list[dict]],
) -> dict[str, np.ndarray]:
    """
    모든 거래일 t에 대해 엄격히 filed <= dates[t] & (dates[t] - q_end <= 210일) 인
    최신 공시만 반영해 (n_days × n_cols) 펀더멘털 마스크와 순위 점수 행렬을 생성 (선행편향 0%).
    """
    n_days, n_cols = len(dates), len(stock_cols)
    d_strs = [d.strftime("%Y-%m-%d") for d in dates]
    d_objs = [d.date() for d in dates]

    fund_AB = np.zeros((n_days, n_cols), dtype=bool)
    fund_D = np.zeros((n_days, n_cols), dtype=bool)
    fund_broken = np.zeros((n_days, n_cols), dtype=bool)
    score_AB = np.full((n_days, n_cols), -1e9, dtype=float)
    score_D = np.full((n_days, n_cols), -1e9, dtype=float)
    sec_cov = np.zeros((n_days, n_cols), dtype=bool)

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
            inv_yoy = s.get("inv_yoy")
            drev_yoy = s.get("def_rev_yoy")

            m_exp = (gpm_d is not None and gpm_d > 0) or (opm_d is not None and opm_d > 0)
            is_A = (rev_yoy is not None and rev_yoy >= 15.0) and (rev_accel is not None and rev_accel > 0.0)
            is_B = m_exp and ocf_pos and (rule40 is not None and rule40 >= 35.0)
            is_AB = is_A and is_B

            inv_sq = (inv_yoy is not None) and (rev_yoy is not None and rev_yoy > 0.0) and (rev_yoy > inv_yoy + 5.0)
            def_sg = (drev_yoy is not None and drev_yoy > 0.0) and (rev_yoy is not None) and (drev_yoy > rev_yoy + 5.0)
            is_D = (inv_sq or def_sg) and m_exp
            is_brk = (rev_yoy is not None and rev_yoy < 0.0) or ((not m_exp) and (not ocf_pos))

            sc_ab = (float(rule40) if rule40 is not None else 0.0) + 1.5 * (float(rev_accel) if rev_accel is not None else 0.0)
            gap_inv = (float(rev_yoy - inv_yoy) if (inv_sq and rev_yoy is not None and inv_yoy is not None) else 0.0)
            gap_def = (float(drev_yoy - rev_yoy) if (def_sg and drev_yoy is not None and rev_yoy is not None) else 0.0)
            sc_d = max(gap_inv, gap_def) + 2.0 * max(float(gpm_d or 0.0), float(opm_d or 0.0))

            parsed.append((s["filed"], qe, is_AB, is_D, is_brk, sc_ab, sc_d))

        if not parsed:
            continue

        p = -1
        n_s = len(parsed)
        for i in range(n_days):
            ds = d_strs[i]
            while p + 1 < n_s and parsed[p + 1][0] <= ds:
                p += 1
            if p >= 0:
                _, qe, is_AB, is_D, is_brk, sc_ab, sc_d = parsed[p]
                if (d_objs[i] - qe).days <= MAX_STALE_DAYS:
                    sec_cov[i, j] = True
                    fund_AB[i, j] = is_AB
                    fund_D[i, j] = is_D
                    fund_broken[i, j] = is_brk
                    score_AB[i, j] = sc_ab
                    score_D[i, j] = sc_d

    return {
        "AB": fund_AB,
        "D": fund_D,
        "broken": fund_broken,
        "score_AB": score_AB,
        "score_D": score_D,
        "sec_cov": sec_cov,
    }


def compute_technical_matrices(stock_close: pd.DataFrame, spy: pd.Series) -> dict[str, np.ndarray]:
    sma20 = stock_close.rolling(20, min_periods=20).mean()
    sma50 = stock_close.rolling(50, min_periods=50).mean()
    sma100 = stock_close.rolling(100, min_periods=100).mean()
    sma200 = stock_close.rolling(200, min_periods=200).mean()

    valid = sma20.notna() & sma50.notna() & sma100.notna() & sma200.notna()
    all_above = (sma20 > sma50) & (sma20 > sma100) & (sma20 > sma200) & valid
    prev_valid = valid.shift(1, fill_value=False)
    prev_all = all_above.shift(1, fill_value=False)
    raw_cross = (all_above & (~prev_all) & prev_valid).values

    # 20거래일 쿨다운 적용 (1·2단계와 동일한 인과적 돌파 신호)
    n_days, n_cols = raw_cross.shape
    cross_cd = np.zeros_like(raw_cross)
    for j in range(n_cols):
        last_t = -9999
        for t in np.flatnonzero(raw_cross[:, j]):
            if t - last_t >= COOLDOWN_DAYS:
                cross_cd[t, j] = True
                last_t = int(t)

    spy_sma200 = spy.rolling(200, min_periods=200).mean()
    spy_bull = (spy > spy_sma200).fillna(False).values

    return {
        "px": stock_close.values.astype(float),
        "sma50": sma50.values.astype(float),
        "sma100": sma100.values.astype(float),
        "sma200": sma200.values.astype(float),
        "cross": cross_cd,
        "is_bottom": ((sma50 < sma200) & valid).values,
        "spy_bull": spy_bull,
    }


def simulate_monthly_fundamental(
    dates: pd.DatetimeIndex,
    stock_cols: list[str],
    px: np.ndarray,
    shy_px: np.ndarray,
    pit_mask: np.ndarray,
    fund_mask: np.ndarray,
    rank_score: np.ndarray,
    start_idx: int,
    max_slots: int = 12,
    buffer_rank: int = 24,
    band_thr: float = 0.05,
    cost_rate: float = BASE_COST,
) -> dict:
    """
    P1 대조군: SMA20 돌파 없이 순수 A+B 펀더멘털만으로 매월 첫 거래일 종가 시그널 → 익일(t+1) 종가 리밸런싱.
    (빈 슬롯은 SHY 대기, ±5%p 비중 밴드 및 24위 버퍼 적용)
    """
    n_days, n_cols = px.shape
    n_sim = n_days - start_idx
    eq_arr = np.ones(n_sim, dtype=float)
    exp_arr = np.zeros(n_sim, dtype=float)
    cnt_arr = np.zeros(n_sim, dtype=int)

    cash = 1.0
    positions: dict[int, dict] = {}
    pending_target: dict[int, float] | None = None
    trades: list[dict] = []
    turnover_sum = 0.0

    for t in range(start_idx, n_days):
        idx = t - start_idx
        if t > start_idx:
            shy_r = (shy_px[t] / shy_px[t - 1] - 1.0) if (np.isfinite(shy_px[t]) and np.isfinite(shy_px[t - 1]) and shy_px[t - 1] > 0) else 0.0
            cash *= (1.0 + shy_r)

        # 시가평가 & 상폐/결측 강제 청산 처리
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

        # 전일(t-1) 확정된 리밸런싱 주문 집행 (t일 종가)
        if pending_target is not None:
            day_notional = 0.0
            # 1) 매도/비중 축소 먼저
            for j in list(positions.keys()):
                p_exec = px[t, j] if (np.isfinite(px[t, j]) and px[t, j] > 0) else positions[j]["last_px"]
                cur_val = positions[j]["shares"] * p_exec
                cur_w = cur_val / equity if equity > 0 else 0.0
                tgt_w = pending_target.get(j, 0.0)

                if tgt_w == 0.0:
                    gross = cur_val
                    cost = gross * cost_rate
                    cash += gross - cost
                    day_notional += gross
                    trades.append({
                        "ticker": stock_cols[j],
                        "ret": (p_exec / positions[j]["entry_px"] - 1.0) - 2 * cost_rate,
                        "days": t - positions[j]["entry_day"],
                    })
                    del positions[j]
                elif cur_w - tgt_w >= band_thr:
                    sell_val = (cur_w - tgt_w) * equity
                    sell_sh = min(positions[j]["shares"], sell_val / p_exec)
                    gross = sell_sh * p_exec
                    cash += gross * (1.0 - cost_rate)
                    positions[j]["shares"] -= sell_sh
                    day_notional += gross

            # 2) 매수/비중 확대
            for j, tgt_w in pending_target.items():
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
                        cash -= actual_buy * (1.0 + cost_rate)
                        day_notional += actual_buy
                        if j in positions:
                            positions[j]["shares"] += sh
                        else:
                            positions[j] = {"shares": sh, "entry_px": p_exec, "entry_day": t, "last_px": p_exec}

            if equity > 0:
                turnover_sum += 0.5 * day_notional / equity
            pending_target = None

        # 결측 강제 청산
        for j in missing_j:
            if j in positions:
                p_exec = positions[j]["last_px"]
                gross = positions[j]["shares"] * p_exec
                cash += gross * (1.0 - cost_rate)
                trades.append({"ticker": stock_cols[j], "ret": (p_exec / positions[j]["entry_px"] - 1.0) - 2 * cost_rate, "days": t - positions[j]["entry_day"]})
                del positions[j]

        val_stocks = sum(pos["shares"] * pos["last_px"] for pos in positions.values())
        equity = cash + val_stocks
        eq_arr[idx] = equity
        exp_arr[idx] = (val_stocks / equity * 100.0) if equity > 0 else 0.0
        cnt_arr[idx] = len(positions)

        # 인과적 월간 리밸런싱 시그널 생성 (매월 첫 거래일 종가 → 익일 체결)
        is_first_of_month = (t == start_idx) or (dates[t].month != dates[t - 1].month)
        if is_first_of_month and t < n_days - 1:
            elig = [
                j for j in range(n_cols)
                if pit_mask[t, j] and fund_mask[t, j] and np.isfinite(px[t, j]) and px[t, j] > 0
            ]
            # 결정적 정렬 (점수 내림차순, 티커 오름차순)
            elig.sort(key=lambda j: (-rank_score[t, j], stock_cols[j]))
            top_buf = set(elig[:buffer_rank])

            selected = [j for j in sorted(positions.keys()) if j in top_buf]
            selected.sort(key=lambda j: (-rank_score[t, j], stock_cols[j]))
            selected = selected[:max_slots]
            sel_set = set(selected)
            for j in elig:
                if len(selected) >= max_slots:
                    break
                if j not in sel_set:
                    selected.append(j)
                    sel_set.add(j)

            slot_w = 1.0 / max_slots
            pending_target = {j: slot_w for j in selected}

    holdings_now = [
        (stock_cols[j], pos["shares"] * pos["last_px"] / eq_arr[-1] * 100.0, (pos["last_px"] / pos["entry_px"] - 1.0) * 100.0, (n_days - 1) - pos["entry_day"])
        for j, pos in positions.items()
    ]
    holdings_now.sort(key=lambda x: -x[1])

    return {
        "equity": eq_arr,
        "exposure": exp_arr,
        "count": cnt_arr,
        "trades": trades,
        "turnover_ann": turnover_sum * (252.0 / max(1, n_sim)) * 100.0,
        "holdings": holdings_now,
    }


def simulate_breakout_portfolio(
    dates: pd.DatetimeIndex,
    stock_cols: list[str],
    px: np.ndarray,
    shy_px: np.ndarray,
    pit_mask: np.ndarray,
    entry_signal: np.ndarray,
    rank_score: np.ndarray,
    sma_exit: np.ndarray,
    fund_broken: np.ndarray,
    regime_ok: np.ndarray | None,
    start_idx: int,
    max_slots: int = 12,
    trail_stop: float = 0.15,
    max_hold_days: int | None = None,
    use_fund_exit: bool = True,
    cost_rate: float = BASE_COST,
) -> dict:
    """
    P2~P6 실전형 SMA20 돌파 포트폴리오 엔진:
    - t일 종가 신호 확정 → t+1일 종가 체결
    - Let Winners Run: 진입 시 목표 슬롯(1/max_slots) 투입 후 수익 종목은 강제 축소하지 않음
    - 빈 슬롯은 SHY 대기
    """
    n_days, n_cols = px.shape
    n_sim = n_days - start_idx
    eq_arr = np.ones(n_sim, dtype=float)
    exp_arr = np.zeros(n_sim, dtype=float)
    cnt_arr = np.zeros(n_sim, dtype=int)

    cash = 1.0
    positions: dict[int, dict] = {}
    pending_sells: list[int] = []
    pending_buys: list[int] = []
    trades: list[dict] = []
    turnover_sum = 0.0

    for t in range(start_idx, n_days):
        idx = t - start_idx
        if t > start_idx:
            shy_r = (shy_px[t] / shy_px[t - 1] - 1.0) if (np.isfinite(shy_px[t]) and np.isfinite(shy_px[t - 1]) and shy_px[t - 1] > 0) else 0.0
            cash *= (1.0 + shy_r)

        # 시가평가 및 고점 업데이트
        val_stocks = 0.0
        missing_j = []
        for j, pos in positions.items():
            p_now = px[t, j]
            if np.isfinite(p_now) and p_now > 0:
                pos["last_px"] = p_now
                if p_now > pos["peak_px"]:
                    pos["peak_px"] = p_now
            else:
                missing_j.append(j)
            val_stocks += pos["shares"] * pos["last_px"]
        equity = cash + val_stocks

        # 1) 전일 예약 매도 집행 (t일 종가)
        day_notional = 0.0
        for j in pending_sells:
            if j not in positions:
                continue
            pos = positions[j]
            p_exec = px[t, j] if (np.isfinite(px[t, j]) and px[t, j] > 0) else pos["last_px"]
            gross = pos["shares"] * p_exec
            cash += gross * (1.0 - cost_rate)
            day_notional += gross
            trades.append({
                "ticker": stock_cols[j],
                "ret": (p_exec / pos["entry_px"] - 1.0) - 2 * cost_rate,
                "days": t - pos["entry_day"],
            })
            del positions[j]
        pending_sells = []

        # 결측 종목 즉시 정리
        for j in missing_j:
            if j in positions:
                pos = positions[j]
                gross = pos["shares"] * pos["last_px"]
                cash += gross * (1.0 - cost_rate)
                day_notional += gross
                trades.append({"ticker": stock_cols[j], "ret": (pos["last_px"] / pos["entry_px"] - 1.0) - 2 * cost_rate, "days": t - pos["entry_day"]})
                del positions[j]

        # 2) 전일 예약 매수 집행 (t일 종가)
        valid_buys = [j for j in pending_buys if (j not in positions) and np.isfinite(px[t, j]) and px[t, j] > 0]
        if valid_buys and cash > 1e-6:
            cur_eq = cash + sum(pos["shares"] * pos["last_px"] for pos in positions.values())
            slot_budget = cur_eq / max_slots
            max_spendable = cash / (1.0 + cost_rate)
            per_buy = min(slot_budget, max_spendable / len(valid_buys))
            for j in valid_buys:
                if len(positions) >= max_slots or per_buy <= 1e-6:
                    break
                p_exec = px[t, j]
                sh = per_buy / p_exec
                cash -= per_buy * (1.0 + cost_rate)
                day_notional += per_buy
                positions[j] = {
                    "shares": sh,
                    "entry_px": p_exec,
                    "peak_px": p_exec,
                    "entry_day": t,
                    "last_px": p_exec,
                }
        pending_buys = []

        if equity > 0 and day_notional > 0:
            turnover_sum += 0.5 * day_notional / equity

        val_stocks = sum(pos["shares"] * pos["last_px"] for pos in positions.values())
        equity = cash + val_stocks
        eq_arr[idx] = equity
        exp_arr[idx] = (val_stocks / equity * 100.0) if equity > 0 else 0.0
        cnt_arr[idx] = len(positions)

        # 3) 오늘(t) 종가 기준 익일(t+1) 매도/매수 시그널 확정
        if t >= n_days - 1:
            break

        next_sells = []
        for j, pos in positions.items():
            p_now = px[t, j]
            held_days = t - pos["entry_day"]
            exit_hit = False
            if not pit_mask[t, j]:
                exit_hit = True
            elif held_days >= 1 and np.isfinite(p_now) and p_now > 0:
                ma_val = sma_exit[t, j]
                if np.isfinite(ma_val) and p_now < ma_val:
                    exit_hit = True
                elif p_now <= pos["peak_px"] * (1.0 - trail_stop):
                    exit_hit = True
                elif use_fund_exit and fund_broken[t, j]:
                    exit_hit = True
                elif max_hold_days is not None and held_days >= max_hold_days:
                    exit_hit = True
            if exit_hit:
                next_sells.append(j)
        pending_sells = next_sells

        open_slots = max_slots - (len(positions) - len(next_sells))
        can_enter = True if regime_ok is None else bool(regime_ok[t])
        if can_enter and open_slots > 0:
            cands = [
                j for j in np.flatnonzero(entry_signal[t])
                if pit_mask[t, j] and (j not in positions) and np.isfinite(px[t, j]) and px[t, j] > 0
            ]
            if cands:
                cands.sort(key=lambda j: (-rank_score[t, j], stock_cols[j]))
                pending_buys = cands[:open_slots]

    holdings_now = [
        (stock_cols[j], pos["shares"] * pos["last_px"] / eq_arr[-1] * 100.0, (pos["last_px"] / pos["entry_px"] - 1.0) * 100.0, (n_days - 1) - pos["entry_day"])
        for j, pos in positions.items()
    ]
    holdings_now.sort(key=lambda x: -x[1])

    return {
        "equity": eq_arr,
        "exposure": exp_arr,
        "count": cnt_arr,
        "trades": trades,
        "turnover_ann": turnover_sum * (252.0 / max(1, n_sim)) * 100.0,
        "holdings": holdings_now,
    }


def compute_metrics(
    eq: np.ndarray,
    dates: pd.DatetimeIndex,
    shy_ret: np.ndarray,
    spy_ret: np.ndarray,
    qqq_ret: np.ndarray,
    res: dict | None = None,
) -> dict:
    s = pd.Series(eq, index=dates)
    rets = s.pct_change().fillna(0.0).values
    n = len(rets)
    years = max(1e-6, (dates[-1] - dates[0]).days / 365.25)
    cagr = (eq[-1] / eq[0]) ** (1.0 / years) - 1.0
    vol = float(np.std(rets, ddof=1) * math.sqrt(252)) if n > 2 else 0.0
    ex = rets - shy_ret
    sharpe = float((np.mean(ex) / np.std(rets, ddof=1)) * math.sqrt(252)) if (n > 2 and np.std(rets, ddof=1) > 1e-12) else 0.0

    peaks = np.maximum.accumulate(eq)
    dd = eq / peaks - 1.0
    mdd = float(dd.min())
    calmar = (cagr / abs(mdd)) if mdd < -1e-9 else 0.0

    # 최대 낙폭 회복 기간 (거래일)
    max_dur, cur_dur = 0, 0
    for d_val in dd:
        if d_val < -1e-9:
            cur_dur += 1
            if cur_dur > max_dur:
                max_dur = cur_dur
        else:
            cur_dur = 0

    corr_spy = float(np.corrcoef(rets, spy_ret)[0, 1]) if np.std(rets) > 1e-12 else 0.0
    corr_qqq = float(np.corrcoef(rets, qqq_ret)[0, 1]) if np.std(rets) > 1e-12 else 0.0

    # 2022 하락장 수익률
    mask_22 = dates.year == 2022
    if mask_22.sum() >= 2:
        i0 = int(np.flatnonzero(mask_22)[0])
        i1 = int(np.flatnonzero(mask_22)[-1])
        base_px = eq[i0 - 1] if i0 > 0 else eq[i0]
        ret_2022 = (eq[i1] / base_px - 1.0) * 100.0
    else:
        ret_2022 = 0.0

    # 연도별 수익률
    yr_rets = {}
    for yr in sorted(set(dates.year)):
        m = dates.year == yr
        idx_y = np.flatnonzero(m)
        b_v = eq[idx_y[0] - 1] if idx_y[0] > 0 else eq[idx_y[0]]
        yr_rets[int(yr)] = (eq[idx_y[-1]] / b_v - 1.0) * 100.0

    # 전/후반기 분리 (2016~2021 vs 2022~2026)
    def sub_stat(mask_sub: np.ndarray) -> tuple[float, float]:
        idx_s = np.flatnonzero(mask_sub)
        if len(idx_s) < 20:
            return 0.0, 0.0
        sub_eq = eq[idx_s]
        sub_r = rets[idx_s]
        sub_ex = ex[idx_s]
        yrs_s = max(1e-6, (dates[idx_s[-1]] - dates[idx_s[0]]).days / 365.25)
        c_s = ((sub_eq[-1] / sub_eq[0]) ** (1.0 / yrs_s) - 1.0) * 100.0
        sd_s = np.std(sub_r, ddof=1)
        sh_s = float((np.mean(sub_ex) / sd_s) * math.sqrt(252)) if sd_s > 1e-12 else 0.0
        return c_s, sh_s

    e_cagr, e_sh = sub_stat(dates.year <= 2021)
    l_cagr, l_sh = sub_stat(dates.year >= 2022)

    # 매매 통계
    tr_cnt, tr_win, tr_payoff, tr_days = 0, 0.0, 0.0, 0.0
    if res and res["trades"]:
        tr_r = np.array([x["ret"] for x in res["trades"]], dtype=float)
        tr_d = np.array([x["days"] for x in res["trades"]], dtype=float)
        tr_cnt = len(tr_r)
        tr_win = float((tr_r > 0).mean() * 100.0)
        wins = tr_r[tr_r > 0]
        losses = tr_r[tr_r <= 0]
        avg_w = float(wins.mean()) if len(wins) else 0.0
        avg_l = float(losses.mean()) if len(losses) else 0.0
        tr_payoff = (avg_w / abs(avg_l)) if avg_l < 0 else float("inf")
        tr_days = float(tr_d.mean())

    return {
        "cagr": cagr * 100.0,
        "vol": vol * 100.0,
        "sharpe": sharpe,
        "mdd": mdd * 100.0,
        "mdd_days": max_dur,
        "mdd_months": max_dur / 21.0,
        "calmar": calmar,
        "turnover": res["turnover_ann"] if res else 0.0,
        "avg_exp": float(np.mean(res["exposure"])) if res else 100.0,
        "avg_cnt": float(np.mean(res["count"])) if res else 1.0,
        "ret_2022": ret_2022,
        "corr_spy": corr_spy,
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


def run_all_models(
    stock_close: pd.DataFrame,
    spy: pd.Series,
    qqq: pd.Series,
    shy: pd.Series,
    pit_mask: np.ndarray,
    snap_cache: dict[str, list[dict]],
    cost_rate: float = BASE_COST,
) -> tuple[dict[str, dict], pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray]:
    dates = stock_close.index
    stock_cols = list(stock_close.columns)
    start_idx = int(dates.searchsorted(pd.Timestamp(START_DATE)))

    tech = compute_technical_matrices(stock_close, spy)
    fund = build_daily_fundamental_matrices(dates, stock_cols, snap_cache)

    px = tech["px"]
    shy_px = shy.values.astype(float)

    sig_AB = tech["cross"] & fund["AB"]
    sig_D2 = tech["cross"] & tech["is_bottom"] & fund["D"]
    sig_HYB = sig_AB | sig_D2
    score_HYB = np.where(sig_AB, fund["score_AB"] + 100.0, fund["score_D"])

    results = {}
    results["P1"] = simulate_monthly_fundamental(
        dates, stock_cols, px, shy_px, pit_mask, fund["AB"], fund["score_AB"],
        start_idx, max_slots=12, buffer_rank=24, band_thr=0.05, cost_rate=cost_rate,
    )
    results["P2"] = simulate_breakout_portfolio(
        dates, stock_cols, px, shy_px, pit_mask, sig_AB, fund["score_AB"],
        tech["sma50"], fund["broken"], None, start_idx,
        max_slots=12, trail_stop=0.15, max_hold_days=None, use_fund_exit=True, cost_rate=cost_rate,
    )
    results["P3"] = simulate_breakout_portfolio(
        dates, stock_cols, px, shy_px, pit_mask, sig_AB, fund["score_AB"],
        tech["sma50"], fund["broken"], tech["spy_bull"], start_idx,
        max_slots=12, trail_stop=0.15, max_hold_days=None, use_fund_exit=True, cost_rate=cost_rate,
    )
    results["P4"] = simulate_breakout_portfolio(
        dates, stock_cols, px, shy_px, pit_mask, sig_AB, fund["score_AB"],
        tech["sma200"], fund["broken"], tech["spy_bull"], start_idx,
        max_slots=12, trail_stop=0.20, max_hold_days=None, use_fund_exit=True, cost_rate=cost_rate,
    )
    results["P5"] = simulate_breakout_portfolio(
        dates, stock_cols, px, shy_px, pit_mask, sig_D2, fund["score_D"],
        tech["sma50"], fund["broken"], tech["spy_bull"], start_idx,
        max_slots=12, trail_stop=0.15, max_hold_days=120, use_fund_exit=True, cost_rate=cost_rate,
    )
    results["P6"] = simulate_breakout_portfolio(
        dates, stock_cols, px, shy_px, pit_mask, sig_HYB, score_HYB,
        tech["sma100"], fund["broken"], tech["spy_bull"], start_idx,
        max_slots=15, trail_stop=0.20, max_hold_days=None, use_fund_exit=True, cost_rate=cost_rate,
    )

    sim_dates = dates[start_idx:]
    spy_eq = spy.values[start_idx:] / spy.values[start_idx]
    qqq_eq = qqq.values[start_idx:] / qqq.values[start_idx]
    shy_eq = shy.values[start_idx:] / shy.values[start_idx]

    return results, sim_dates, spy_eq, qqq_eq, shy_eq


def verify_truncation_integrity(
    stock_close: pd.DataFrame,
    spy: pd.Series,
    qqq: pd.Series,
    shy: pd.Series,
    pit_mask: np.ndarray,
    snap_cache: dict[str, list[dict]],
    full_res: dict[str, dict],
) -> dict:
    c_tr = stock_close.iloc[:-LOOKAHEAD_CUTOFF]
    tr_res, tr_dates, _, _, _ = run_all_models(
        c_tr, spy.iloc[:-LOOKAHEAD_CUTOFF], qqq.iloc[:-LOOKAHEAD_CUTOFF],
        shy.iloc[:-LOOKAHEAD_CUTOFF], pit_mask[:-LOOKAHEAD_CUTOFF], snap_cache, BASE_COST
    )
    n_check = len(tr_dates)
    ok_p1 = bool(np.allclose(full_res["P1"]["equity"][:n_check], tr_res["P1"]["equity"], atol=1e-9, rtol=1e-9))
    ok_p3 = bool(np.allclose(full_res["P3"]["equity"][:n_check], tr_res["P3"]["equity"], atol=1e-9, rtol=1e-9))
    ok_p4 = bool(np.allclose(full_res["P4"]["equity"][:n_check], tr_res["P4"]["equity"], atol=1e-9, rtol=1e-9))
    passed = ok_p1 and ok_p3 and ok_p4
    detail = (
        f"PASS ({LOOKAHEAD_CUTOFF}d 절단 · P1/P3/P4 {n_check:,}거래일 수익곡선 100% 일치)"
        if passed
        else f"FAIL (P1={ok_p1}, P3={ok_p3}, P4={ok_p4})"
    )
    return {"passed": passed, "detail": detail}


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SMA 20 + SEC 펀더멘털 포트폴리오 백테스트 & 원인 분해</title>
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
    <h2>SMA 20 돌파 + SEC 펀더멘털 실전 포트폴리오 백테스트 &amp; 원인 분해 (10년 S&amp;P 500 PIT)</h2>
    <div class="meta">기간: __PERIOD__ | 체결: t+1 종가 | 비용: 편도 15bps (왕복 30bps) | 대기현금: SHY | Updated: __NOW__</div>
  </div>

  <div class="diag-bar">__BADGES__</div>
  <div class="verdict-box">__VERDICT_HTML__</div>

  <div class="section-title">1. 핵심 포트폴리오 성과 비교 — 원인 분해(P1 펀더멘털 단독 vs P2~P6 SMA20 돌파) &amp; 벤치마크(SPY · QQQ)</div>
  <table>
    <thead>
      <tr>
        <th>포트폴리오 전략</th><th>CAGR</th><th>변동성</th><th>순샤프(vs SHY)</th><th>MDD</th>
        <th>MDD 최대기간</th><th>칼마</th><th>연 회전율</th><th>평균 주식비중</th><th>2022 하락장</th><th>QQQ 상관</th>
      </tr>
    </thead>
    <tbody>__MAIN_ROWS__</tbody>
  </table>

  <div class="grid-2">
    <div class="chart-box"><canvas id="eqChart"></canvas></div>
    <div class="chart-box"><canvas id="ddChart"></canvas></div>
  </div>

  <div class="grid-2">
    <div class="panel">
      <div class="section-title" style="margin-top:0;">2. 외표본 기간 일관성 (2016~2021 vs 2022~2026)</div>
      <table>
        <thead><tr><th>전략</th><th>전반기 CAGR (샤프)</th><th>후반기 CAGR (샤프)</th><th>일관성</th></tr></thead>
        <tbody>__OOS_ROWS__</tbody>
      </table>
    </div>
    <div class="panel">
      <div class="section-title" style="margin-top:0;">3. 거래비용 스트레스 (30bps) &amp; 매매 품질</div>
      <table>
        <thead><tr><th>전략</th><th>30bps CAGR (샤프)</th><th>총 매매</th><th>승률 / 손익비</th><th>평균 보유</th></tr></thead>
        <tbody>__STRESS_ROWS__</tbody>
      </table>
    </div>
  </div>

  <div class="section-title">4. 연도별 수익률 비교 (2016 ~ 최신 · %)</div>
  <table>
    <thead>__YEAR_HEAD__</thead>
    <tbody>__YEAR_ROWS__</tbody>
  </table>

  <div class="grid-2">
    <div class="panel">
      <div class="section-title" style="margin-top:0;">5-A. 최신 보유 포지션 스냅샷 — P1 (A+B 펀더멘털 단독)</div>
      <table>
        <thead><tr><th>티커</th><th>현재 비중</th><th>진입 후 수익</th><th>보유 거래일</th></tr></thead>
        <tbody>__HOLD_P1__</tbody>
      </table>
    </div>
    <div class="panel">
      <div class="section-title" style="margin-top:0;">5-B. 최신 보유 포지션 스냅샷 — __BEST_HOLD_TITLE__</div>
      <table>
        <thead><tr><th>티커</th><th>현재 비중</th><th>진입 후 수익</th><th>보유 거래일</th></tr></thead>
        <tbody>__HOLD_BEST__</tbody>
      </table>
    </div>
  </div>

  <div class="note">
    <b>[읽는 법]</b><br />
    1) <b>원인 분해 (P1 vs P2~P4)</b>: <b>P1</b>은 SMA20 차트 조건 없이 오직 <code>A+B</code> 펀더멘털만으로 매월 초 상위 12종목을 보유한 대조군입니다. <b>P2~P4</b>가 P1보다 순샤프·칼마·MDD에서 뚜렷이 앞서야만 "SMA20 3선 돌파 + 추세 청산"을 결합할 실익이 입증됩니다.<br />
    2) <b>실전 투자 실익 (vs QQQ)</b>: 해외주식 직투 기준 연 250만 원 초과 수익에 22% 양도세가 부과되므로, 회전율이 높은 개별주 모델이 실전 투입 가치를 가지려면 <b>최소 QQQ 대비 순샤프·칼마 우위 또는 현저히 낮은 MDD</b>를 확보해야 합니다.
  </div>
</div>

<script>
const d = __CHART_JSON__;
new Chart(document.getElementById('eqChart'), {
  type: 'line',
  data: {
    labels: d.dates,
    datasets: [
      { label: 'P1. A+B 펀더멘털 단독', data: d.eq.P1, borderColor: '#58a6ff', borderWidth: 1.8, pointRadius: 0 },
      { label: 'P3. A+B+SMA20 (50D/-15%+레짐)', data: d.eq.P3, borderColor: '#3fb950', borderWidth: 2.0, pointRadius: 0 },
      { label: 'P4. A+B+SMA20 (200D/-20%+레짐)', data: d.eq.P4, borderColor: '#d2a8ff', borderWidth: 2.0, pointRadius: 0 },
      { label: 'P6. 하이브리드(A+B+D2)', data: d.eq.P6, borderColor: '#ffa657', borderWidth: 1.6, pointRadius: 0 },
      { label: 'QQQ 단순보유', data: d.eq.QQQ, borderColor: '#ff7b72', borderDash: [4,3], borderWidth: 1.5, pointRadius: 0 },
      { label: 'SPY 단순보유', data: d.eq.SPY, borderColor: '#8b949e', borderDash: [2,2], borderWidth: 1.4, pointRadius: 0 }
    ]
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    plugins: {
      title: { display: true, text: '누적 자산 곡선 (초기=1.0 · 편도 15bps 차감 · 대기현금 SHY)', color: '#c9d1d9', font: { size: 11 } },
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
      { label: 'P1. 펀더멘털 단독', data: d.dd.P1, borderColor: '#58a6ff', borderWidth: 1.5, pointRadius: 0 },
      { label: 'P3. SMA20 (50D/-15%)', data: d.dd.P3, borderColor: '#3fb950', borderWidth: 1.8, pointRadius: 0 },
      { label: 'P4. SMA20 (200D/-20%)', data: d.dd.P4, borderColor: '#d2a8ff', borderWidth: 1.8, pointRadius: 0 },
      { label: 'QQQ 단순보유', data: d.dd.QQQ, borderColor: '#ff7b72', borderDash: [4,3], borderWidth: 1.4, pointRadius: 0 }
    ]
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    plugins: {
      title: { display: true, text: '낙폭(Drawdown) 비교 — SMA20 돌파·청산이 낙폭을 줄였는가?', color: '#c9d1d9', font: { size: 11 } },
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
    stock_close, spy, qqq, shy = load_price_panel(pit_tickers)
    stock_cols = list(stock_close.columns)
    pit_mask = build_pit_mask(stock_close.index, stock_cols, snapshots)
    snap_cache = load_sec_snapshots(stock_cols)

    print("[BACKTEST] 편도 15bps 기본 백테스트 실행 중...")
    res_base, sim_dates, spy_eq, qqq_eq, shy_eq = run_all_models(
        stock_close, spy, qqq, shy, pit_mask, snap_cache, BASE_COST
    )

    print("[BACKTEST] 편도 30bps 비용 스트레스 실행 중...")
    res_stress, _, _, _, _ = run_all_models(
        stock_close, spy, qqq, shy, pit_mask, snap_cache, STRESS_COST
    )

    print("[CHECK] 60거래일 선행편향 절단 무결성 검증 실행 중...")
    la = verify_truncation_integrity(stock_close, spy, qqq, shy, pit_mask, snap_cache, res_base)

    shy_ret = pd.Series(shy_eq, index=sim_dates).pct_change().fillna(0.0).values
    spy_ret = pd.Series(spy_eq, index=sim_dates).pct_change().fillna(0.0).values
    qqq_ret = pd.Series(qqq_eq, index=sim_dates).pct_change().fillna(0.0).values

    meta_defs = [
        ("P1", "P1. A+B 펀더멘털 단독 (대조군 · 월간 12슬롯)", "ctrl"),
        ("P2", "P2. A+B + SMA20 돌파 (50D / -15% 스톱)", ""),
        ("P3", "P3. A+B + SMA20 돌파 + SPY>200 레짐", ""),
        ("P4", "P4. A+B + SMA20 돌파 (200D / -20% 저회전)", ""),
        ("P5", "P5. D-2 역배열 바닥탈출 + 병목 + SMA20", ""),
        ("P6", "P6. 하이브리드 (A+B + D-2 · 15슬롯 · 레짐)", ""),
    ]

    metrics = {k: compute_metrics(res_base[k]["equity"], sim_dates, shy_ret, spy_ret, qqq_ret, res_base[k]) for k, _, _ in meta_defs}
    metrics["SPY"] = compute_metrics(spy_eq, sim_dates, shy_ret, spy_ret, qqq_ret, None)
    metrics["QQQ"] = compute_metrics(qqq_eq, sim_dates, shy_ret, spy_ret, qqq_ret, None)
    metrics_stress = {k: compute_metrics(res_stress[k]["equity"], sim_dates, shy_ret, spy_ret, qqq_ret, res_stress[k]) for k, _, _ in meta_defs}

    # 최고 SMA20 돌파 모델 자동 선정 (P2~P6 중 순샤프 1위)
    best_k = max(["P2", "P3", "P4", "P5", "P6"], key=lambda k: metrics[k]["sharpe"])
    best_name = dict((k, nm) for k, nm, _ in meta_defs)[best_k]

    # 원인 분해 자동 판정 문구
    m_p1, m_best, m_qqq, m_spy = metrics["P1"], metrics[best_k], metrics["QQQ"], metrics["SPY"]
    diff_sh_p1 = m_best["sharpe"] - m_p1["sharpe"]
    diff_mdd_p1 = m_best["mdd"] - m_p1["mdd"]  # 양수면 MDD 축소(개선)
    diff_sh_qqq = m_best["sharpe"] - m_qqq["sharpe"]

    if diff_sh_p1 >= 0.08 or (diff_sh_p1 >= 0.0 and diff_mdd_p1 >= 5.0):
        decomp_msg = (
            f"<span class='pos'>[원인 분해: SMA20 돌파 결합 우위]</span> 최고 돌파 모델(<b>{best_k}</b>)이 펀더멘털 단독(<b>P1</b>) 대비 "
            f"순샤프 <b>{diff_sh_p1:+.2f}</b> ({m_p1['sharpe']:.2f}→{m_best['sharpe']:.2f}), "
            f"MDD <b>{diff_mdd_p1:+.1f}%p</b> ({m_p1['mdd']:.1f}%→{m_best['mdd']:.1f}%) 개선했습니다."
        )
    else:
        decomp_msg = (
            f"<span class='warn'>[원인 분해: 펀더멘털 단독 우위 또는 차이 미미]</span> 최고 돌파 모델(<b>{best_k}</b>, 샤프 {m_best['sharpe']:.2f} / CAGR {m_best['cagr']:+.1f}%)이 "
            f"펀더멘털 단독(<b>P1</b>, 샤프 {m_p1['sharpe']:.2f} / CAGR {m_p1['cagr']:+.1f}%)을 뚜렷하게 압도하지 못했습니다. "
            f"알파의 주원천이 차트 돌파보다 <b>A+B 펀더멘털 자체</b>에 있을 가능성이 높습니다."
        )

    if m_best["sharpe"] >= m_qqq["sharpe"] + 0.05 and m_best["early_sharpe"] > 0.3 and m_best["late_sharpe"] > 0.3:
        go_msg = (
            f"<span class='pos'>[실전 모델화 판정: GO 후보]</span> {best_k}가 QQQ 대비 순샤프 <b>{diff_sh_qqq:+.2f}</b> 우위 및 전/후반기 일관성을 확보했습니다."
        )
    else:
        go_msg = (
            f"<span class='danger'>[실전 모델화 판정: 보류/No-Go]</span> {best_k}(CAGR {m_best['cagr']:+.2f}%, 샤프 {m_best['sharpe']:.2f}) vs "
            f"QQQ(CAGR {m_qqq['cagr']:+.2f}%, 샤프 {m_qqq['sharpe']:.2f}, 회전율 0%). 비용·양도세를 감안해 자동매매 승격 전 재검토가 필요합니다."
        )
    verdict_html = f"{decomp_msg}<br />{go_msg}"

    # 1. 메인 표
    main_rows = []
    for k, label, rcls in meta_defs + [("SPY", "벤치마크: SPY 단순보유", "bench"), ("QQQ", "벤치마크: QQQ 단순보유", "bench")]:
        m = metrics[k]
        tr_cls = " class='hl'" if k == best_k else (f" class='{rcls}'" if rcls else "")
        c_cls = "pos" if m["cagr"] >= m_spy["cagr"] else ("warn" if m["cagr"] > 0 else "danger")
        sh_cls = "pos" if m["sharpe"] >= m_qqq["sharpe"] else ("ok" if m["sharpe"] >= m_spy["sharpe"] else "warn")
        main_rows.append(
            f"<tr{tr_cls}><td><b>{label}</b></td>"
            f"<td class='{c_cls}'>{m['cagr']:+.2f}%</td>"
            f"<td>{m['vol']:.1f}%</td>"
            f"<td class='{sh_cls}'>{m['sharpe']:.2f}</td>"
            f"<td class='danger'>{m['mdd']:.1f}%</td>"
            f"<td>{m['mdd_days']}일 <span class='sub'>({m['mdd_months']:.1f}m)</span></td>"
            f"<td>{m['calmar']:.2f}</td>"
            f"<td>{m['turnover']:.0f}%</td>"
            f"<td>{m['avg_exp']:.1f}% <span class='sub'>({m['avg_cnt']:.1f}종목)</span></td>"
            f"<td class='{'pos' if m['ret_2022']>0 else 'danger'}'>{m['ret_2022']:+.1f}%</td>"
            f"<td>{m['corr_qqq']:+.2f}</td></tr>"
        )

    # 2. OOS 표 & 3. 스트레스 표
    oos_rows, stress_rows = [], []
    for k, label, rcls in meta_defs + [("SPY", "SPY 단순보유", "bench"), ("QQQ", "QQQ 단순보유", "bench")]:
        m = metrics[k]
        tr_cls = " class='hl'" if k == best_k else (f" class='{rcls}'" if rcls else "")
        short_nm = label.split("(")[0].strip()
        cons = "<span class='pos'>양 구간 견조</span>" if (m["early_sharpe"] >= 0.4 and m["late_sharpe"] >= 0.4) else "<span class='warn'>구간 편차</span>"
        oos_rows.append(
            f"<tr{tr_cls}><td><b>{short_nm}</b></td>"
            f"<td>{m['early_cagr']:+.1f}% <span class='sub'>({m['early_sharpe']:.2f})</span></td>"
            f"<td>{m['late_cagr']:+.1f}% <span class='sub'>({m['late_sharpe']:.2f})</span></td>"
            f"<td>{cons}</td></tr>"
        )
        if k in metrics_stress:
            ms = metrics_stress[k]
            pf_str = f"{m['tr_payoff']:.2f}" if math.isfinite(m["tr_payoff"]) else "∞"
            stress_rows.append(
                f"<tr{tr_cls}><td><b>{short_nm}</b></td>"
                f"<td>{ms['cagr']:+.2f}% <span class='sub'>({ms['sharpe']:.2f})</span></td>"
                f"<td>{m['tr_cnt']:,}건</td>"
                f"<td>{m['tr_win']:.1f}% / {pf_str}</td>"
                f"<td>{m['tr_days']:.0f}일</td></tr>"
            )

    # 4. 연도별 표
    years_all = sorted(set(sim_dates.year))
    yr_head = "<tr><th>전략</th>" + "".join(f"<th>{y}</th>" for y in years_all) + "</tr>"
    yr_rows = []
    for k, label, rcls in meta_defs + [("SPY", "SPY", "bench"), ("QQQ", "QQQ", "bench")]:
        m = metrics[k]
        tr_cls = " class='hl'" if k == best_k else (f" class='{rcls}'" if rcls else "")
        short_nm = label.split("(")[0].strip()
        cells = []
        for y in years_all:
            v = m["yr_rets"].get(y, 0.0)
            cc = "pos" if v >= 0 else "danger"
            cells.append(f"<td class='{cc}'>{v:+.1f}%</td>")
        yr_rows.append(f"<tr{tr_cls}><td><b>{short_nm}</b></td>{''.join(cells)}</tr>")

    # 5. 최신 보유 포지션 스냅샷
    def fmt_holdings(h_list: list) -> str:
        if not h_list:
            return "<tr><td colspan='4'>전액 SHY 대기 (보유 종목 없음)</td></tr>"
        out = []
        for tk, w, r, d_held in h_list[:12]:
            rc = "pos" if r >= 0 else "danger"
            out.append(f"<tr><td><b>{tk}</b></td><td>{w:.1f}%</td><td class='{rc}'>{r:+.1f}%</td><td>{d_held}일</td></tr>")
        return "".join(out)

    # 차트 다운샘플링 (주간 5거래일 간격으로 가볍고 매끄럽게)
    step = 5
    idx_plot = list(range(0, len(sim_dates), step))
    if idx_plot[-1] != len(sim_dates) - 1:
        idx_plot.append(len(sim_dates) - 1)

    chart_payload = {
        "dates": [sim_dates[i].strftime("%Y-%m-%d") for i in idx_plot],
        "eq": {
            "P1": [round(float(res_base["P1"]["equity"][i]), 4) for i in idx_plot],
            "P3": [round(float(res_base["P3"]["equity"][i]), 4) for i in idx_plot],
            "P4": [round(float(res_base["P4"]["equity"][i]), 4) for i in idx_plot],
            "P6": [round(float(res_base["P6"]["equity"][i]), 4) for i in idx_plot],
            "SPY": [round(float(spy_eq[i]), 4) for i in idx_plot],
            "QQQ": [round(float(qqq_eq[i]), 4) for i in idx_plot],
        },
        "dd": {
            "P1": [round(float(metrics["P1"]["dd_series"][i]), 2) for i in idx_plot],
            "P3": [round(float(metrics["P3"]["dd_series"][i]), 2) for i in idx_plot],
            "P4": [round(float(metrics["P4"]["dd_series"][i]), 2) for i in idx_plot],
            "QQQ": [round(float(metrics["QQQ"]["dd_series"][i]), 2) for i in idx_plot],
        },
    }

    # CSV 내보내기
    eq_df = pd.DataFrame({
        "date": [d.strftime("%Y-%m-%d") for d in sim_dates],
        **{k: np.round(res_base[k]["equity"], 6) for k, _, _ in meta_defs},
        "SPY": np.round(spy_eq, 6),
        "QQQ": np.round(qqq_eq, 6),
        "SHY": np.round(shy_eq, 6),
    })
    eq_df.to_csv(OUT_EQUITY_CSV, index=False, encoding="utf-8-sig")

    la_cls = "ok" if la["passed"] else "danger"
    badges = "".join([
        f"<span class='pill {la_cls}'>선행편향 검증: {la['detail']}</span>",
        f"<span class='pill blue'>유니버스: S&amp;P 500 PIT ({len(stock_cols)}종목) · SEC 캐시 {len(snap_cache)}종목</span>",
        f"<span class='pill {'ok' if diff_sh_p1 > 0 else 'warn'}'>돌파 1위: {best_k} (샤프 {m_best['sharpe']:.2f} vs P1 {m_p1['sharpe']:.2f} / QQQ {m_qqq['sharpe']:.2f})</span>",
    ])

    period_str = f"{sim_dates[0].strftime('%Y-%m-%d')} ~ {sim_dates[-1].strftime('%Y-%m-%d')}"
    now_str = datetime.now(TZ_KR).strftime("%Y-%m-%d %H:%M KST")

    html = (
        HTML_TEMPLATE
        .replace("__PERIOD__", period_str)
        .replace("__NOW__", now_str)
        .replace("__BADGES__", badges)
        .replace("__VERDICT_HTML__", verdict_html)
        .replace("__MAIN_ROWS__", "".join(main_rows))
        .replace("__OOS_ROWS__", "".join(oos_rows))
        .replace("__STRESS_ROWS__", "".join(stress_rows))
        .replace("__YEAR_HEAD__", yr_head)
        .replace("__YEAR_ROWS__", "".join(yr_rows))
        .replace("__HOLD_P1__", fmt_holdings(res_base["P1"]["holdings"]))
        .replace("__BEST_HOLD_TITLE__", best_name)
        .replace("__HOLD_BEST__", fmt_holdings(res_base[best_k]["holdings"]))
        .replace("__CHART_JSON__", json.dumps(chart_payload))
    )

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")

    print("\n================ 포트폴리오 백테스트 요약 (15bps) ================")
    print(f"선행편향: {la['detail']}")
    for k, label, _ in meta_defs + [("SPY", "SPY 단순보유", ""), ("QQQ", "QQQ 단순보유", "")]:
        m = metrics[k]
        print(
            f"  {k:<4} | CAGR {m['cagr']:+6.2f}% | 샤프 {m['sharpe']:5.2f} | MDD {m['mdd']:6.1f}% ({m['mdd_months']:4.1f}m) | "
            f"회전율 {m['turnover']:4.0f}% | 노출 {m['avg_exp']:4.1f}% | 2022 {m['ret_2022']:+5.1f}%"
        )
    print(f"HTML 저장 완료: {OUT_HTML.resolve()}")


if __name__ == "__main__":
    main()
