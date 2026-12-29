import io
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from scipy import stats

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

try:
    TZ_KR = ZoneInfo("Asia/Seoul")
except Exception:
    TZ_KR = timezone(timedelta(hours=9))

START_DATE = "2008-01-01"
OLD_REGIME_START = "2010-01-01"
OLD_REGIME_END = "2021-12-31"
NEW_REGIME_START = "2022-01-01"

OUT_HTML = Path("docs/shy_corr_study.html")
OUT_BRIEFING_HTML = Path("docs/shy_corr_briefing.html")
OUT_CSV = Path("shy_corr_metrics.csv")

FRED_API_KEY = os.getenv("FRED_API_KEY", "").strip()
HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}

YF_TICKERS = {
    "SHY": "SHY",      # 미국 1~3년 국채 ETF (기준 타깃)
    "BIL": "BIL",      # 미국 1~3개월 초단기 국채 ETF (한투 ISA 0046A0 프록시)
    "IEF": "IEF",      # 미국 7~10년 국채 ETF
    "TLT": "TLT",      # 미국 20년+ 장기국채 ETF
    "DXY": "DX-Y.NYB", # 달러 인덱스
    "UUP": "UUP",      # 달러 ETF 폴백
    "USDJPY": "JPY=X", # 달러/엔
    "USDKRW": "KRW=X", # 원/달러
    "SPY": "SPY",      # S&P 500
    "QQQ": "QQQ",      # 나스닥 100
    "GLD": "GLD",      # 국제 금 현물
    "VIX": "^VIX",     # 변동성 지수
    "HYG": "HYG",      # 하이일드 채권 ETF (신용 프록시)
    "IRX": "^IRX",     # 미국 3M 단기국채 금리 (%)
    "FVX": "^FVX",     # 미국 5Y 국채 금리 (%)
    "TNX": "^TNX",     # 미국 10Y 국채 금리 (%)
}

YIELD_LIKE_KEYS = {"IRX", "FVX", "TNX", "VIX"}

FRED_SERIES = {
    "US2Y": "DGS2",           # 미국 2년물 국채금리 (%)
    "US3M": "DGS3MO",         # 미국 3개월 국채금리 (%)
    "US10Y": "DGS10",         # 미국 10년물 국채금리 (%)
    "SPREAD_10Y2Y": "T10Y2Y", # 10Y-2Y 장단기 금리차 (%p)
    "HY_OAS": "BAMLH0A0HYM2", # 하이일드 스프레드 (%)
    "DFF": "DFF",             # 연준 실효 기준금리 (%)
}

# (컬럼키, 한글명, 그룹, 변환방식, SHY(USD) 기준 이론방향)
FACTOR_SPECS = [
    ("US2Y", "미국 2Y 국채금리 (핵심)", "금리·커브", "diff", "강한 음(-)"),
    ("US5Y", "미국 5Y 국채금리 (^FVX)", "금리·커브", "diff", "강한 음(-)"),
    ("US10Y", "미국 10Y 국채금리", "금리·커브", "diff", "음(-)"),
    ("US3M", "미국 3M 단기금리 (캐리)", "금리·커브", "diff", "음(-)"),
    ("SPREAD_10Y2Y", "장단기 금리차 (10Y-2Y)", "금리·커브", "diff", "혼조"),
    ("IEF", "미국 중기국채 ETF (IEF)", "채권", "logret", "강한 양(+)"),
    ("TLT", "미국 장기국채 ETF (TLT)", "채권", "logret", "양(+)"),
    ("BIL", "초단기 국채 ETF (BIL · 0046A0)", "채권", "logret", "양(+)"),
    ("DXY", "달러 인덱스 (DXY)", "통화·환율", "logret", "음(-)"),
    ("USDJPY", "달러/엔 환율 (USD/JPY)", "통화·환율", "logret", "음(-)"),
    ("USDKRW", "원/달러 환율 (USD/KRW)", "통화·환율", "logret", "혼조"),
    ("HY_OAS", "하이일드 스프레드 (HY)", "신용·변동성", "diff", "양(+)·방어"),
    ("VIX", "변동성 지수 (VIX)", "신용·변동성", "diff", "양(+)·방어"),
    ("SPY", "S&P 500 ETF (SPY)", "교차자산", "logret", "음(-)·방어"),
    ("QQQ", "나스닥 100 ETF (QQQ)", "교차자산", "logret", "음(-)·방어"),
    ("GLD", "국제 금 현물 ETF (GLD)", "교차자산", "logret", "양(+)"),
]

PROXY_LABEL_MAP = {
    "US2Y": "미국 2Y 금리 (3M·5Y 보간)",
    "US3M": "미국 3M 단기금리 (^IRX)",
    "US10Y": "미국 10Y 국채금리 (^TNX)",
    "SPREAD_10Y2Y": "장단기 금리차 (10Y-3M 프록시)",
    "HY_OAS": "하이일드 스프레드 (HYG/IEF)",
}


def clean_series(s: pd.Series, allow_zero: bool = False) -> pd.Series | None:
    if s is None or s.empty:
        return None
    s = pd.to_numeric(s, errors="coerce")
    if not allow_zero:
        s = s.where(s > 0)
    s = s.dropna()
    if s.empty:
        return None
    idx = pd.to_datetime(s.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    s.index = idx.normalize()
    return s[~s.index.duplicated(keep="last")].sort_index()


def fetch_yf_batch(tickers_map: dict[str, str], start: str = START_DATE) -> dict[str, pd.Series]:
    sym_list = list(tickers_map.values())
    out: dict[str, pd.Series] = {}

    try:
        raw = yf.download(
            tickers=sym_list,
            start=start,
            auto_adjust=True,
            group_by="ticker",
            threads=True,
            progress=False,
        )
        if raw is not None and not raw.empty:
            is_multi = isinstance(raw.columns, pd.MultiIndex)
            for key, sym in tickers_map.items():
                try:
                    if is_multi and sym in raw.columns.get_level_values(0):
                        sub = raw[sym]
                        s_raw = sub["Close"] if "Close" in sub.columns else None
                    elif (not is_multi) and ("Close" in raw.columns) and len(sym_list) == 1:
                        s_raw = raw["Close"]
                    else:
                        s_raw = None
                    s = clean_series(s_raw, allow_zero=(key in YIELD_LIKE_KEYS))
                    if s is not None and len(s) > 100:
                        out[key] = s
                except Exception:
                    pass
    except Exception as e:
        print(f"[WARN] yfinance 배치 다운로드 오류: {e}")

    missing = [(k, sym) for k, sym in tickers_map.items() if k not in out]
    for key, sym in missing:
        try:
            hist = yf.Ticker(sym).history(start=start, auto_adjust=True)
            if hist is not None and not hist.empty and "Close" in hist.columns:
                s = clean_series(hist["Close"], allow_zero=(key in YIELD_LIKE_KEYS))
                if s is not None and len(s) > 100:
                    out[key] = s
        except Exception as e:
            print(f"[WARN] yfinance 개별 조회 실패 ({sym}): {e}")

    return out


def fetch_fred_single(series_id: str, start: str = START_DATE) -> pd.Series | None:
    if FRED_API_KEY:
        try:
            url = "https://api.stlouisfed.org/fred/series/observations"
            params = {
                "series_id": series_id,
                "api_key": FRED_API_KEY,
                "file_type": "json",
                "observation_start": start,
            }
            res = requests.get(url, params=params, headers=HTTP_HEADERS, timeout=(4, 8))
            res.raise_for_status()
            obs = res.json().get("observations", [])
            rows = []
            for o in obs:
                val_s = o.get("value", ".")
                if val_s in (".", "", None):
                    continue
                try:
                    rows.append((o["date"], float(val_s)))
                except ValueError:
                    continue
            if rows:
                df = pd.DataFrame(rows, columns=["date", "val"])
                df["date"] = pd.to_datetime(df["date"])
                s = df.set_index("date")["val"].sort_index()
                return s[~s.index.duplicated(keep="last")]
        except Exception as e:
            print(f"[WARN] FRED API {series_id} 실패: {e}")

    try:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        res = requests.get(url, headers=HTTP_HEADERS, timeout=(3, 5))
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
        return s[~s.index.duplicated(keep="last")]
    except Exception:
        return None


def fetch_fred_parallel(series_map: dict[str, str], start: str = START_DATE) -> dict[str, pd.Series]:
    out: dict[str, pd.Series] = {}
    with ThreadPoolExecutor(max_workers=len(series_map)) as ex:
        fut_map = {ex.submit(fetch_fred_single, fid, start): key for key, fid in series_map.items()}
        for fut in as_completed(fut_map):
            key = fut_map[fut]
            try:
                s = fut.result()
                if s is not None and len(s) > 50:
                    out[key] = s
            except Exception:
                pass
    return out


def collect_raw_data() -> tuple[pd.DataFrame, set[str], int]:
    mode_txt = "공식 FRED API + yfinance" if FRED_API_KEY else "yfinance 배치 + FRED 병렬(자동 프록시 폴백)"
    print(f"[1/4] SHY 데이터 수집 시작 ({mode_txt})...")

    series_map = fetch_yf_batch(YF_TICKERS, start=START_DATE)
    if "SHY" not in series_map:
        raise RuntimeError("핵심 타깃 SHY 데이터를 가져오지 못했습니다.")

    if "DXY" not in series_map or len(series_map["DXY"]) < 500:
        if "UUP" in series_map:
            series_map["DXY"] = series_map["UUP"]

    if "FVX" in series_map:
        series_map["US5Y"] = series_map["FVX"]

    fred_map = fetch_fred_parallel(FRED_SERIES, start=START_DATE)
    fred_ok_cnt = len(fred_map)
    series_map.update(fred_map)
    print(f"    -> yfinance {len(series_map) - fred_ok_cnt}종 / FRED {fred_ok_cnt}/{len(FRED_SERIES)}종 수집 완료")

    proxy_used: set[str] = set()

    if "US3M" not in series_map and "IRX" in series_map:
        series_map["US3M"] = series_map["IRX"]
        proxy_used.add("US3M")

    if "US10Y" not in series_map and "TNX" in series_map:
        series_map["US10Y"] = series_map["TNX"]
        proxy_used.add("US10Y")

    # 비순환(Non-Circular) 2Y 금리 보간 폴백: 0.55 * 3M(^IRX) + 0.45 * 5Y(^FVX)
    if "US2Y" not in series_map and "IRX" in series_map and "FVX" in series_map:
        idx_2y = series_map["IRX"].index.intersection(series_map["FVX"].index)
        series_map["US2Y"] = (0.55 * series_map["IRX"].loc[idx_2y] + 0.45 * series_map["FVX"].loc[idx_2y]).dropna()
        proxy_used.add("US2Y")
    elif "US2Y" not in series_map and "FVX" in series_map:
        series_map["US2Y"] = series_map["FVX"]
        proxy_used.add("US2Y")

    if "SPREAD_10Y2Y" not in series_map and "TNX" in series_map and "IRX" in series_map:
        idx_sp = series_map["TNX"].index.intersection(series_map["IRX"].index)
        series_map["SPREAD_10Y2Y"] = (series_map["TNX"].loc[idx_sp] - series_map["IRX"].loc[idx_sp]).dropna()
        proxy_used.add("SPREAD_10Y2Y")

    if "HY_OAS" not in series_map and "HYG" in series_map and "IEF" in series_map:
        idx_h = series_map["HYG"].index.intersection(series_map["IEF"].index)
        ratio_h = (series_map["HYG"].loc[idx_h] / series_map["IEF"].loc[idx_h]).where(lambda x: x > 0).dropna()
        series_map["HY_OAS"] = (-np.log(ratio_h) / 3.8) * 100.0
        proxy_used.add("HY_OAS")

    if proxy_used:
        print(f"    -> FRED 누락분 시장 프록시 자동 복구: {sorted(proxy_used)}")

    # 원화 환산 타깃 (한투 ISA 환노출 체감 수익률)
    if "USDKRW" in series_map:
        aligned_krw = series_map["USDKRW"].reindex(series_map["SHY"].index).ffill(limit=5)
        series_map["SHY_KRW"] = series_map["SHY"] * aligned_krw
        if "BIL" in series_map:
            aligned_bil = series_map["BIL"].reindex(series_map["SHY"].index).ffill(limit=5)
            series_map["BIL_KRW"] = aligned_bil * aligned_krw

    base_idx = series_map["SHY"].index
    daily_df = pd.DataFrame(index=base_idx)
    skip_raw = {"IRX", "FVX", "TNX", "HYG", "UUP"}
    for k, s in series_map.items():
        if k in skip_raw:
            continue
        combined_idx = base_idx.union(s.index).sort_values()
        s_filled = s.reindex(combined_idx).ffill(limit=10)
        daily_df[k] = s_filled.reindex(base_idx)

    print(f"    -> 최종 패널 완성: {len(daily_df)}거래일 · {len(daily_df.columns)}개 변수 ({base_idx[0].date()} ~ {base_idx[-1].date()})")
    return daily_df, proxy_used, fred_ok_cnt


def build_change_frames(daily_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    weekly_lvl = daily_df.resample("W-FRI").last().dropna(subset=["SHY"])

    logret_cols = {
        "SHY", "SHY_KRW", "BIL", "BIL_KRW", "IEF", "TLT",
        "DXY", "USDJPY", "USDKRW", "SPY", "QQQ", "GLD",
    }
    diff_cols = {"US2Y", "US3M", "US5Y", "US10Y", "SPREAD_10Y2Y", "HY_OAS", "VIX", "DFF"}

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


def fmt_val(v: float | None, spec: str = "+.2f", suffix: str = "") -> str:
    if v is None or pd.isna(v) or not np.isfinite(v):
        return "-"
    return f"{format(float(v), spec)}{suffix}"


def run_standardized_ols(
    df_chg: pd.DataFrame,
    target_col: str,
    factor_cols: list[str],
    start: str | None = None,
    end: str | None = None,
) -> dict | None:
    used_cols = [c for c in factor_cols if c in df_chg.columns]
    if not used_cols or target_col not in df_chg.columns:
        return None
    sub = df_chg[[target_col] + used_cols].copy()
    if start:
        sub = sub[sub.index >= pd.Timestamp(start)]
    if end:
        sub = sub[sub.index <= pd.Timestamp(end)]
    sub = sub.replace([np.inf, -np.inf], np.nan).dropna()
    n = len(sub)
    k = len(used_cols)
    if n < max(30, k + 10):
        return None

    y = sub[target_col].values * 100.0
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

    return {"n": n, "r2": r2, "alpha": float(beta[0]), "coefs": coef_map}


def build_cum_compare_payload(weekly_lvl: pd.DataFrame) -> dict:
    """2022.01=100 기준 SHY(USD) vs BIL(0046A0) vs TLT(USD) vs SHY(KRW) 누적 총수익 궤적."""
    cols = [c for c in ["SHY", "BIL", "TLT", "SHY_KRW"] if c in weekly_lvl.columns]
    sub = weekly_lvl[weekly_lvl.index >= pd.Timestamp(NEW_REGIME_START)][cols].dropna()
    if len(sub) < 10:
        return {"labels": [], "SHY": [], "BIL": [], "TLT": [], "SHY_KRW": [], "shy_ret": 0.0, "bil_ret": 0.0, "tlt_ret": 0.0, "krw_ret": 0.0}

    norm = (sub / sub.iloc[0]) * 100.0
    return {
        "labels": [d.strftime("%Y-%m-%d") for d in norm.index],
        "SHY": [round(float(v), 2) for v in norm["SHY"]] if "SHY" in norm else [],
        "BIL": [round(float(v), 2) for v in norm["BIL"]] if "BIL" in norm else [],
        "TLT": [round(float(v), 2) for v in norm["TLT"]] if "TLT" in norm else [],
        "SHY_KRW": [round(float(v), 2) for v in norm["SHY_KRW"]] if "SHY_KRW" in norm else [],
        "shy_ret": round(float(norm["SHY"].iloc[-1] - 100.0), 1) if "SHY" in norm else 0.0,
        "bil_ret": round(float(norm["BIL"].iloc[-1] - 100.0), 1) if "BIL" in norm else 0.0,
        "tlt_ret": round(float(norm["TLT"].iloc[-1] - 100.0), 1) if "TLT" in norm else 0.0,
        "krw_ret": round(float(norm["SHY_KRW"].iloc[-1] - 100.0), 1) if "SHY_KRW" in norm else 0.0,
    }


def json_safe_list(s: pd.Series) -> list:
    return [None if (pd.isna(v) or not np.isfinite(v)) else round(float(v), 3) for v in s]


def get_display_name(col: str, default_name: str, proxy_used: set[str]) -> str:
    if col in proxy_used and col in PROXY_LABEL_MAP:
        return PROXY_LABEL_MAP[col]
    return default_name


def build_briefing_html(ctx: dict) -> str:
    sc = ctx["score_map"]
    ols_usd_new = ctx["ols_usd_new"]
    ols_krw_new = ctx["ols_krw_new"]
    ols_usd_old = ctx["ols_usd_old"]
    cum = ctx["cum_payload"]
    stress = ctx["stress_summary"]
    vol_info = ctx["vol_info"]
    krw_spy_60 = ctx["krw_spy_60"]
    krw_dxy_60 = ctx["krw_dxy_60"]
    last_us3m = ctx["last_us3m"]
    last_us2y = ctx["last_us2y"]
    last_us10y = ctx["last_us10y"]

    def get_coef(ols_d: dict | None, key: str) -> tuple[float | None, float | None, float | None]:
        if not ols_d or key not in ols_d["coefs"]:
            return None, None, None
        c = ols_d["coefs"][key]
        return c["beta"], c["t"], c["p"]

    u2_b, u2_t, _ = get_coef(ols_usd_new, "US2Y")
    krw_fx_b, krw_fx_t, _ = get_coef(ols_krw_new, "USDKRW")
    r2_usd_old = ols_usd_old["r2"] * 100.0 if ols_usd_old else None
    r2_usd_new = ols_usd_new["r2"] * 100.0 if ols_usd_new else None
    r2_krw_new = ols_krw_new["r2"] * 100.0 if ols_krw_new else None

    vol_usd = vol_info.get("shy_usd_1y")
    vol_krw = vol_info.get("shy_krw_1y")
    vol_fx = vol_info.get("fx_1y")
    fx_share = (
        min(99.0, max(0.0, (vol_fx ** 2) / max(1e-6, vol_krw ** 2) * 100.0))
        if (vol_fx is not None and vol_krw is not None and vol_krw > 0)
        else None
    )

    shy_spy_60 = sc.get("SPY", {}).get("r60")
    shy_spy_1y = sc.get("SPY", {}).get("r1y")
    shy_krw_spy_60 = ctx["shy_krw_spy_60"]
    shy_krw_spy_1y = ctx["shy_krw_spy_1y"]
    shy_2y_1y = sc.get("US2Y", {}).get("r1y")
    shy_tlt_1y = sc.get("TLT", {}).get("r1y")

    high_carry = (last_us3m is not None and last_us3m >= 3.5) or (last_us2y is not None and last_us2y >= 3.5)
    fx_dominant = (vol_krw is not None and vol_usd is not None and vol_krw >= vol_usd * 2.5)

    # 1. Executive Verdict
    if high_carry:
        verdict_cls = "blue"
        verdict_tag = "고금리 캐리 확보 · 달러 방어막 핵심 레짐"
        verdict_text = (
            f"미국 단기금리가 높은 구간(3M <b>{fmt_val(last_us3m, '.2f', '%')}</b> · 2Y <b>{fmt_val(last_us2y, '.2f', '%')}</b>)으로, "
            f"SHY(USD)는 연 변동성 <b>{fmt_val(vol_usd, '.1f', '%')}</b>의 초저변동성으로 이자 캐리를 안정 확보 중입니다. "
            f"다만 한투 ISA 원화 투자자 입장에서는 연 변동성이 <b>{fmt_val(vol_krw, '.1f', '%')}</b>로 확대되며 "
            f"(다중회귀 R²=<b>{fmt_val(r2_krw_new, '.1f', '%')}</b>, 원/달러 β=<b>{fmt_val(krw_fx_b)}%p</b>), "
            f"단기 수익률은 사실상 <b>‘미국 국채 이자를 주는 달러 자산’</b>으로 작동합니다."
        )
    else:
        verdict_cls = "ok"
        verdict_tag = "저금리·완화 국면 · 현금성 대피소 레짐"
        verdict_text = (
            f"미국 단기금리(3M <b>{fmt_val(last_us3m, '.2f', '%')}</b> · 2Y <b>{fmt_val(last_us2y, '.2f', '%')}</b>)의 이자 캐리는 완만하지만, "
            f"주식 변동성 차단과 원/달러 환율 방어(한투 ISA 원화 변동성 <b>{fmt_val(vol_krw, '.1f', '%')}</b>)로 포트폴리오 하방을 지지합니다."
        )

    # 2. 카드 1: 금리·캐리 구조
    dur_diff = cum["shy_ret"] - cum["bil_ret"]
    c1_badge = "<span class='badge blue'>고캐리 우세</span>" if high_carry else "<span class='badge ok'>안정 캐리</span>"
    c1_body = (
        f"• <b>금리 민감도(SHY USD):</b> 2Y 금리 1년 상관 <code>{fmt_val(shy_2y_1y)}</code>, 다중회귀 β=<code>{fmt_val(u2_b)}%p (t={fmt_val(u2_t, '+.1f')})</code>로 듀레이션(~1.8년)이 짧아 금리 상승 충격이 매우 제한적.<br>"
        f"• <b>2022~현재 누적 총수익(USD):</b> SHY <b><code>{fmt_val(cum['shy_ret'], '+.1f', '%')}</code></b> vs 초단기 BIL(0046A0) <b><code>{fmt_val(cum['bil_ret'], '+.1f', '%')}</code></b> vs 장기채 TLT <b><code>{fmt_val(cum['tlt_ret'], '+.1f', '%')}</code></b>.<br>"
        f"• <b>해석:</b> 고금리 구간에서 장기채(TLT)가 크게 흔들릴 때 SHY와 0046A0은 이자 캐리로 플러스를 지켰습니다(2022~ 격차 <code>{fmt_val(dur_diff, '+.1f', '%p')}</code>)."
    )

    # 3. 카드 2: 변동성 분해 (미국채 vs 원/달러 환율)
    c2_badge = "<span class='badge gold'>환율 지배력 절대적</span>" if fx_dominant else "<span class='badge blue'>채권·환율 균형</span>"
    c2_body = (
        f"• <b>최근 1년 연 변동성:</b> SHY(USD) <b><code>{fmt_val(vol_usd, '.2f', '%')}</code></b> vs 원/달러 환율 <b><code>{fmt_val(vol_fx, '.2f', '%')}</code></b> → 한투 ISA 원화 SHY <b><code>{fmt_val(vol_krw, '.2f', '%')}</code></b>.<br>"
        f"• <b>다중회귀 R² 비교:</b> SHY(USD) <code>{fmt_val(r2_usd_new, '.1f', '%')}</code> (구 레짐 {fmt_val(r2_usd_old, '.1f', '%')}) vs SHY(KRW) <b><code>{fmt_val(r2_krw_new, '.1f', '%')}</code></b> (USD/KRW t=<code>{fmt_val(krw_fx_t, '+.1f')}</code>).<br>"
        f"• <b>해석:</b> ISA 계좌에서 0046A0이 흔들린다면 채권 문제가 아니라 대부분 <b>원/달러 환율 변동</b>(분산 기여 추정 약 {fmt_val(fx_share, '.0f', '%')}) 때문입니다."
    )

    # 4. 카드 3: 위기장 방어력 (SHY vs TLT vs SPY)
    crash_cnt = stress.get("spy_crash_cnt", 0)
    c_usd = stress.get("spy_crash_shy_usd")
    c_krw = stress.get("spy_crash_shy_krw")
    c_bil_krw = stress.get("spy_crash_bil_krw")
    c_tlt = stress.get("spy_crash_tlt")

    krw_shield_on = (shy_krw_spy_60 is not None and shy_krw_spy_60 <= -0.15)
    c3_badge = "<span class='badge ok'>원화 방패 정상 작동</span>" if krw_shield_on else "<span class='badge warn'>단기 환율 방패 중립</span>"
    c3_body = (
        f"• <b>주식 급락 주간(SPY ≤ -1.5%, {crash_cnt}주) 평균:</b> SHY(USD) <code>{fmt_val(c_usd, '+.2f', '%')}</code> · "
        f"SHY(KRW) <b><code>{fmt_val(c_krw, '+.2f', '%')}</code></b> · 0046A0(KRW) <b><code>{fmt_val(c_bil_krw, '+.2f', '%')}</code></b> (TLT USD {fmt_val(c_tlt, '+.2f', '%')}).<br>"
        f"• <b>최근 60일 주식(SPY) 상관:</b> SHY(USD) <code>{fmt_val(shy_spy_60)}</code> (1Y {fmt_val(shy_spy_1y)}) vs ISA 원화 SHY <b><code>{fmt_val(shy_krw_spy_60)}</code></b> (1Y {fmt_val(shy_krw_spy_1y)}).<br>"
        f"• <b>해석:</b> 장기 폭락장에서 환노출 달러 단기채는 주식 하락을 원/달러 상승으로 상쇄하며 계좌 MDD를 절단하는 최후 방어축입니다."
    )

    # 5. 카드 4: 한투 ISA 매핑 진단 (0046A0 vs SHY 듀레이션 갭)
    curve_inv = (last_us10y is not None and last_us2y is not None and (last_us10y - last_us2y) < 0.20)
    krw_decoupled = (krw_dxy_60 is not None and krw_dxy_60 < 0.25)
    c4_badge = "<span class='badge warn'>KRW-DXY 탈동조화</span>" if krw_decoupled else "<span class='badge ok'>환율 연동 정상</span>"
    c4_body = (
        f"• <b>듀레이션 갭(SHY 1.8Y vs 0046A0 0.2Y):</b> 금리 재인상·고금리 장기화 국면에서는 듀레이션이 짧은 <b><code>0046A0</code>이 가격 방어에 유리</b>, 향후 연준 급속 금리 인하 전환 시에는 <code>SHY</code>가 소폭(+1~3%) 앞섭니다.<br>"
        f"• <b>최근 60일 환율 연동:</b> <code>KRW-DXY={fmt_val(krw_dxy_60)}</code>, <code>KRW-SPY={fmt_val(krw_spy_60)}</code> — "
        f"{'국내 수급 주도로 글로벌 달러와 일시 탈동조화 중.' if krw_decoupled else '글로벌 달러 및 리스크오프와 정상 연동 중.'}<br>"
        f"• <b>장기채 연결:</b> 1Y SHY-TLT 상관 <code>{fmt_val(shy_tlt_1y)}</code> ({'커브 평탄·고금리 압력 구간' if curve_inv else '정상 커브 구간'})."
    )

    # 6. 실전 포트폴리오 운용 가이드
    actions = [
        f"<b>[핵심 대피소 유지]</b> 현재 SHY는 <code>Quant Portfolio v1.0</code>의 최대 비중 방어축(목표 32%+)입니다. 연 변동성 <code>{fmt_val(vol_usd, '.1f', '%')}</code>의 안정 캐리(3M {fmt_val(last_us3m, '.2f', '%')})를 챙기며 모델이 위험자산 진입 신호를 낼 때까지 대기 자금 역할을 그대로 유지하세요.",
        f"<b>[한투 ISA 0046A0 매핑]</b> 고금리 지속·긴축 압력 구간에서는 <code>TIGER 미국초단기(3개월이하)국채(0046A0)</code> 단일 운용이 보수(0.09%)와 변동성 측면에서 가장 효율적입니다. 향후 연준의 본격 금리 인하 사이클이 확인될 때만 필요 시 <code>0085P0(미국10년)</code> 일부 혼합으로 듀레이션 보정을 검토하세요.",
        (
            f"<b>[환율 노이즈 분리]</b> ISA 원화 변동성(<code>{fmt_val(vol_krw, '.1f', '%')}</code>)의 대부분은 원/달러 환율 영향이며, 최근 <code>KRW-DXY={fmt_val(krw_dxy_60)}</code> 탈동조화 구간에서는 원화 강세로 평가금이 일시 눌릴 수 있습니다. 환율 때문에 대피 자금을 원화 CD/KOFR이나 위험자산으로 임의 이동하지 마세요."
            if krw_decoupled
            else f"<b>[환노출 구조 유지]</b> 주식 급락 주간 평균 <code>{fmt_val(c_krw, '+.2f', '%')}</code> 방어력은 환노출(Unhedged) 구조에서 나옵니다. 환헤지(H) 상품이나 원화 CD/KOFR로 바꾸지 말고 달러 초단기채 구조를 유지하세요."
        ),
    ]
    action_items_html = "".join(f"<li>{a}</li>" for a in actions)

    return (
        BRIEFING_TEMPLATE
        .replace("__LAST_DATE__", ctx["last_date"])
        .replace("__NOW_STR__", ctx["now_str"])
        .replace("__SRC_TAG__", ctx["src_tag"])
        .replace("__VERDICT_CLS__", verdict_cls)
        .replace("__VERDICT_TAG__", verdict_tag)
        .replace("__VERDICT_TEXT__", verdict_text)
        .replace("__C1_BADGE__", c1_badge)
        .replace("__C1_BODY__", c1_body)
        .replace("__C2_BADGE__", c2_badge)
        .replace("__C2_BODY__", c2_body)
        .replace("__C3_BADGE__", c3_badge)
        .replace("__C3_BODY__", c3_body)
        .replace("__C4_BADGE__", c4_badge)
        .replace("__C4_BODY__", c4_body)
        .replace("__ACTION_ITEMS__", action_items_html)
    )


BRIEFING_TEMPLATE = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SHY 거시 상관관계 자동 해석 브리핑</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    background: #191919; color: #e6e6e6;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans KR", sans-serif;
    padding: 4px; overflow-x: hidden;
    scrollbar-width: thin; scrollbar-color: #2e2e2e #191919;
  }
  .wrap { background: #202020; border: 1px solid #2e2e2e; border-radius: 10px; padding: 11px 13px; }
  .head { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }
  .head h2 { font-size: 13px; font-weight: 700; color: #f3f3f3; }
  .meta { font-size: 9.8px; color: #8b949e; }
  .verdict {
    border-radius: 8px; padding: 9px 11px; margin-bottom: 9px;
    border-left: 3.5px solid #58a6ff; background: #152130;
  }
  .verdict.blue { border-left-color: #58a6ff; background: #152130; }
  .verdict.ok { border-left-color: #3fb950; background: #16241b; }
  .verdict.warn { border-left-color: #e3b341; background: #262013; }
  .verdict-top { display: flex; align-items: center; gap: 7px; margin-bottom: 4px; flex-wrap: wrap; }
  .v-label { font-size: 9.5px; font-weight: 800; letter-spacing: 0.3px; color: #58a6ff; text-transform: uppercase; }
  .verdict.ok .v-label { color: #3fb950; }
  .v-tag { font-size: 10.5px; font-weight: 700; color: #f0f6fc; }
  .v-text { font-size: 10.6px; line-height: 1.55; color: #d8dee4; }
  .grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; margin-bottom: 9px; }
  .box { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 8px 10px; }
  .box-head { display: flex; justify-content: space-between; align-items: center; gap: 6px; margin-bottom: 5px; }
  .box-title { font-size: 10.8px; font-weight: 700; color: #f0f6fc; }
  .box-body { font-size: 10px; line-height: 1.58; color: #c9d1d9; }
  .badge { font-size: 9px; font-weight: 700; padding: 1.5px 6px; border-radius: 4px; white-space: nowrap; }
  .badge.gold { background: #2b2310; color: #f2cc60; border: 1px solid #5c4918; }
  .badge.blue { background: #132030; color: #58a6ff; border: 1px solid #1f4266; }
  .badge.ok { background: #16261d; color: #3fb950; border: 1px solid #244a34; }
  .badge.warn { background: #292112; color: #e3b341; border: 1px solid #55421b; }
  .badge.danger { background: #2b1818; color: #ff7b72; border: 1px solid #5a2626; }
  code {
    background: #262626; color: #f0f6fc; padding: 0.5px 4px; border-radius: 3px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 9.5px;
  }
  .action-box { background: #171c19; border: 1px solid #243b2c; border-radius: 8px; padding: 8px 11px; }
  .action-title { font-size: 10.6px; font-weight: 700; color: #3fb950; margin-bottom: 4px; }
  .action-list { padding-left: 15px; font-size: 10px; line-height: 1.58; color: #d0d7de; }
  .action-list li { margin-bottom: 3px; }
  .action-list li:last-child { margin-bottom: 0; }
  @media (max-width: 760px) { .grid { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="wrap">
  <div class="head">
    <h2>SHY (미국 단기국채 · 한투 ISA 0046A0) 지표 자동 판독 브리핑</h2>
    <div class="meta">기준일: __LAST_DATE__ | __SRC_TAG__ | Updated: __NOW_STR__</div>
  </div>

  <div class="verdict __VERDICT_CLS__">
    <div class="verdict-top">
      <span class="v-label">핵심 결론</span>
      <span class="v-tag">__VERDICT_TAG__</span>
    </div>
    <div class="v-text">__VERDICT_TEXT__</div>
  </div>

  <div class="grid">
    <div class="box">
      <div class="box-head">
        <span class="box-title">1. 금리 · 캐리 구조 (SHY vs 0046A0 vs TLT)</span>
        __C1_BADGE__
      </div>
      <div class="box-body">__C1_BODY__</div>
    </div>

    <div class="box">
      <div class="box-head">
        <span class="box-title">2. 변동성 분해 (미국채 vs 원/달러 환율)</span>
        __C2_BADGE__
      </div>
      <div class="box-body">__C2_BODY__</div>
    </div>

    <div class="box">
      <div class="box-head">
        <span class="box-title">3. 위기장 방어력 (주식 급락장 실전 성적)</span>
        __C3_BADGE__
      </div>
      <div class="box-body">__C3_BODY__</div>
    </div>

    <div class="box">
      <div class="box-head">
        <span class="box-title">4. 한투 ISA 매핑 (0046A0 듀레이션·환율)</span>
        __C4_BADGE__
      </div>
      <div class="box-body">__C4_BODY__</div>
    </div>
  </div>

  <div class="action-box">
    <div class="action-title">실전 포트폴리오 운용 가이드 (Quant Portfolio v1.0 · 현금/달러 방어축 기준)</div>
    <ul class="action-list">__ACTION_ITEMS__</ul>
  </div>
</div>
</body>
</html>
"""


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SHY 거시 변수 상관관계 자동 분석 랩</title>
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
  .tab-btn.active { background: #132030; color: #58a6ff; }
  .tab-btn:hover:not(.active) { color: #e6e6e6; }
  .sub-tabs { display: inline-flex; gap: 4px; margin-bottom: 6px; }
  .sub-btn {
    border: 1px solid #303030; background: #191919; color: #8b949e; font-size: 9.8px; font-weight: 600;
    padding: 3px 8px; border-radius: 5px; cursor: pointer;
  }
  .sub-btn.active { border-color: #1f4266; background: #132030; color: #58a6ff; }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }
  .section-title { font-size: 11px; font-weight: 700; color: #d8dee4; margin: 7px 0 4px; display: flex; justify-content: space-between; align-items: center; gap: 6px; flex-wrap: wrap; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
  .panel { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 8px 10px; }
  table { width: 100%; border-collapse: collapse; font-size: 10px; }
  th, td { padding: 3.5px 5px; border-bottom: 1px solid #272727; text-align: left; font-variant-numeric: tabular-nums; line-height: 1.3; }
  th { color: #8b949e; font-weight: 600; background: #1a1a1a; }
  tr:hover { background: #252525; }
  tr.hl { background: #17202b; }
  .pos { color: #3fb950; font-weight: 700; }
  .danger { color: #ff7b72; font-weight: 700; }
  .ok { color: #58a6ff; font-weight: 700; }
  .warn { color: #e3b341; font-weight: 700; }
  .gold { color: #f2cc60; font-weight: 700; }
  .muted { color: #8b949e; }
  .tag { font-size: 9px; padding: 1px 5px; border-radius: 4px; background: #262626; color: #c9d1d9; }
  .chart-box { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 8px; height: 240px; }
  .chart-box-sm { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 8px; height: 205px; }
  .note { margin-top: 6px; font-size: 9.5px; color: #8b949e; line-height: 1.45; }
  @media (max-width: 820px) { .grid-2 { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="card">
  <div class="head">
    <div>
      <h2>SHY (미국 1~3년 단기국채) 핵심 거시 변수 상관관계 · 캐리 · 한투 ISA 환율 자동 분석</h2>
      <div class="meta">표본: __SAMPLE_SPAN__ (가격=수정총수익 로그수익률, 금리·스프레드=변화폭 Δ · 주간 W-FRI 기준) | 기준일: __LAST_DATE__ | Updated: __NOW_STR__</div>
    </div>
  </div>

  <div class="top-bar">
    <div class="pills">__TOP_PILLS__</div>
    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab('tab-score', this)">1. 상관 스코어카드</button>
      <button class="tab-btn" onclick="switchTab('tab-roll', this)">2. 롤링 상관 추이</button>
      <button class="tab-btn" onclick="switchTab('tab-ols', this)">3. 다중회귀·캐리비교</button>
      <button class="tab-btn" onclick="switchTab('tab-isa', this)">4. 위기장·한투 ISA</button>
    </div>
  </div>

  <!-- TAB 1 -->
  <div id="tab-score" class="tab-pane active">
    <div class="section-title" style="margin-top:2px;">
      <span>핵심 거시·교차자산 vs SHY(USD 총수익) 변화량 상관계수 (* p&lt;0.05, ** p&lt;0.01)</span>
      <span class="muted" style="font-weight:400;">저금리 레짐(2010~2021) vs 고금리·캐리 레짐(2022~현재) 비교</span>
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
      * <b>허구적 상관 방지:</b> 수정주가(배당·이자 재투자 포함) 로그수익률(Δln P)과 금리 변화폭(Δr)으로 산출했습니다.
      <b>SHY(USD)</b>는 미국 2Y·5Y 금리와 강한 역상관이지만 듀레이션이 짧아 가격 진폭 자체는 작으며, 원화 계좌(한투 ISA)의 실전 민감도는 3·4번 탭에서 원/달러를 결합해 별도 분해합니다. __PROXY_NOTE__
    </div>
  </div>

  <!-- TAB 2 -->
  <div id="tab-roll" class="tab-pane">
    <div class="section-title" style="margin-top:2px;">
      <span>SHY(USD) &amp; ISA 원화 SHY(KRW) 핵심 변수 롤링 상관계수 추이</span>
      <div class="sub-tabs" style="margin:0;">
        <button class="sub-btn active" onclick="setRollWindow('52w', this)">52주 (중기 1년)</button>
        <button class="sub-btn" onclick="setRollWindow('26w', this)">26주 (단기 6개월)</button>
      </div>
    </div>
    <div class="chart-box"><canvas id="rollChart"></canvas></div>
    <div class="note">
      * <b>판독 포인트:</b> 파란선(SHY USD vs 2Y 금리)은 항상 깊은 음(-)을 유지하며 채권 공식을 따릅니다. 주목할 선은 <b>노란선(ISA 원화 SHY vs USD/KRW)</b>이 +0.9 안팎에 붙어 있다는 점과, <b>보라 점선(ISA 원화 SHY vs SPY)</b>이 음(-)으로 내려갈수록 원화 계좌의 주식 방어력이 강해진다는 점입니다.
    </div>
  </div>

  <!-- TAB 3 -->
  <div id="tab-ols" class="tab-pane">
    <div class="grid-2">
      <div class="panel">
        <div class="section-title" style="margin-top:0;">A. 다중회귀 요인 분해 (표준화 β: 변수 +1σ 시 주간 반응 %p)</div>
        <table>
          <thead>
            <tr><th>독립 변수 (주간 변화)</th><th>SHY USD (10~21)</th><th>SHY USD (22~)</th><th>ISA 원화 (22~)</th></tr>
          </thead>
          <tbody>__OLS_ROWS__</tbody>
        </table>
        <div class="note">__OLS_NOTE__</div>
      </div>

      <div class="panel">
        <div class="section-title" style="margin-top:0;">
          <span>B. 고금리 레짐 누적 총수익 비교 (2022.01=100)</span>
          <span class="ok">SHY __SHY_CUM__ / 0046A0 __BIL_CUM__ / TLT __TLT_CUM__</span>
        </div>
        <div class="chart-box-sm"><canvas id="cumChart"></canvas></div>
        <div class="note">
          * 2022년 긴축 개시 이후 <b>SHY(1~3Y)</b> · <b>BIL(0046A0 초단기 프록시)</b> · <b>TLT(20Y+)</b> · <b>SHY 원화 환산(KRW)</b>의 배당·이자 재투자 누적 총수익 궤적입니다.
        </div>
      </div>
    </div>

    <div class="panel" style="margin-top:8px;">
      <div class="section-title" style="margin-top:0;">C. 선행·동행 시차(Lead-Lag) 교차상관 — SHY(USD) 기준 (신 레짐 2022~현재 · 주간)</div>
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
        <div class="section-title" style="margin-top:0;">A. 위기장·금리충격 조건부 성과 (2010~현재 · 주간 평균)</div>
        <table>
          <thead>
            <tr><th>시장 국면 (주간 표본수)</th><th>SHY(USD)</th><th>0046A0(USD)</th><th>SHY(KRW)</th><th>0046A0(KRW)</th><th>TLT(USD)</th></tr>
          </thead>
          <tbody>__STRESS_ROWS__</tbody>
        </table>
        <div class="note">* 주식 급락장(SPY ≤ -1.5%)과 금리 급등장(2Y ≥ +10bp)에서 <b>SHY(1~3Y) vs 0046A0(초단기) vs TLT(장기채)</b>의 실전 방어 차이를 한눈에 비교합니다.</div>
      </div>

      <div class="panel">
        <div class="section-title" style="margin-top:0;">B. SHY(USD) vs 한투 ISA 원화(SHY×KRW) 민감도 &amp; 변동성</div>
        <table>
          <thead>
            <tr><th>거시 변수</th><th>SHY(USD) 1Y</th><th>ISA 원화 1Y</th><th>SHY(USD) 22~</th><th>ISA 원화 22~</th></tr>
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
const cumPayload = __CUM_JSON__;

let rollChart = null;
let cumChart = null;

function buildRollChart(winKey) {
  const d = rollPayload[winKey];
  const ctx = document.getElementById('rollChart');
  if (rollChart) rollChart.destroy();
  rollChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels: d.labels,
      datasets: [
        { label: 'SHY(USD) vs 2Y 금리', data: d.US2Y, borderColor: '#58a6ff', borderWidth: 2.0, pointRadius: 0, spanGaps: true },
        { label: 'ISA 원화 SHY vs USD/KRW', data: d.KRW_FX, borderColor: '#f2cc60', borderWidth: 2.0, pointRadius: 0, spanGaps: true },
        { label: 'SHY(USD) vs SPY (주식)', data: d.SPY, borderColor: '#3fb950', borderWidth: 1.5, pointRadius: 0, spanGaps: true },
        { label: 'ISA 원화 SHY vs SPY (주식)', data: d.KRW_SPY, borderColor: '#bc8cff', borderWidth: 1.7, borderDash: [4, 3], pointRadius: 0, spanGaps: true },
        { label: 'SHY(USD) vs TLT (장기채)', data: d.TLT, borderColor: '#ff7b72', borderWidth: 1.2, pointRadius: 0, spanGaps: true },
        { label: '0 기준선', data: d.labels.map(() => 0), borderColor: '#484f58', borderWidth: 1, borderDash: [2, 2], pointRadius: 0 }
      ]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: { labels: { color: '#c9d1d9', font: { size: 9.6 }, boxWidth: 12, padding: 8, filter: item => item.text !== '0 기준선' } },
        tooltip: { callbacks: { label: c => c.dataset.label === '0 기준선' ? null : `${c.dataset.label}: ${c.parsed.y !== null ? c.parsed.y.toFixed(2) : '-'}` } }
      },
      scales: {
        x: { ticks: { color: '#8b949e', maxTicksLimit: 12, font: { size: 9 } }, grid: { color: '#242424' } },
        y: { min: -1, max: 1, ticks: { color: '#8b949e', stepSize: 0.25, font: { size: 9 } }, grid: { color: '#262626' } }
      }
    }
  });
}

function buildCumChart() {
  if (cumChart || !cumPayload.labels.length) return;
  const ctx = document.getElementById('cumChart');
  cumChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels: cumPayload.labels,
      datasets: [
        { label: 'SHY 원화 환산 (ISA KRW)', data: cumPayload.SHY_KRW, borderColor: '#f2cc60', borderWidth: 2.0, pointRadius: 0 },
        { label: 'SHY (1~3Y 미국채 USD)', data: cumPayload.SHY, borderColor: '#58a6ff', borderWidth: 2.0, pointRadius: 0 },
        { label: 'BIL (0046A0 초단기 USD)', data: cumPayload.BIL, borderColor: '#3fb950', borderWidth: 1.6, borderDash: [4, 3], pointRadius: 0 },
        { label: 'TLT (20Y+ 장기채 USD)', data: cumPayload.TLT, borderColor: '#ff7b72', borderWidth: 1.4, pointRadius: 0 }
      ]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: { labels: { color: '#c9d1d9', font: { size: 9.3 }, boxWidth: 11, padding: 6 } },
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
    if (!cumChart) buildCumChart();
    else cumChart.resize();
  }
}
</script>
</body>
</html>
"""


def main() -> None:
    daily_df, proxy_used, fred_ok_cnt = collect_raw_data()
    daily_chg, weekly_lvl, weekly_chg = build_change_frames(daily_df)

    print("[2/4] SHY 상관 스코어카드 & 레짐 시프트 분석 중...")
    w_old = weekly_chg[(weekly_chg.index >= pd.Timestamp(OLD_REGIME_START)) & (weekly_chg.index <= pd.Timestamp(OLD_REGIME_END))]
    w_new = weekly_chg[weekly_chg.index >= pd.Timestamp(NEW_REGIME_START)]
    w_1y = weekly_chg.iloc[-52:]
    d_60 = daily_chg.iloc[-60:]

    score_rows_html = []
    score_map: dict[str, dict] = {}
    csv_records = []

    for col, raw_label, grp, transform, theory in FACTOR_SPECS:
        if col not in weekly_chg.columns:
            continue
        label = get_display_name(col, raw_label, proxy_used)
        r60, p60, _ = safe_pearson(d_60["SHY"], d_60[col])
        r1y, p1y, _ = safe_pearson(w_1y["SHY"], w_1y[col])
        rold, pold, _ = safe_pearson(w_old["SHY"], w_old[col])
        rnew, pnew, _ = safe_pearson(w_new["SHY"], w_new[col])
        delta_r = (rnew - rold) if (rnew is not None and rold is not None) else None

        score_map[col] = {
            "r60": r60, "p60": p60, "r1y": r1y, "p1y": p1y,
            "rold": rold, "pold": pold, "rnew": rnew, "pnew": pnew, "delta_r": delta_r,
        }

        if col in ("US2Y", "US5Y", "US10Y"):
            if r1y is not None and r1y <= -0.55:
                diag = "<span class='ok'>채권 공식 정상</span>"
            elif r1y is not None and r1y <= -0.25:
                diag = "<span class='muted'>보통 역상관</span>"
            else:
                diag = "<span class='warn'>금리 연동 약화</span>"
        elif col == "SPY":
            if r1y is not None and r1y <= -0.15:
                diag = "<span class='pos'>안전자산 방어 양호</span>"
            elif r1y is not None and abs(r1y) < 0.20:
                diag = "<span class='ok'>독립 현금성 양호</span>"
            else:
                diag = "<span class='warn'>주식 동조화 주의</span>"
        else:
            if delta_r is not None and abs(delta_r) >= 0.25:
                diag = "<span class='warn'>레짐 변화 큼</span>"
            else:
                diag = "<span class='muted'>안정적</span>"

        if delta_r is not None:
            dr_cls = "warn" if abs(delta_r) >= 0.25 else "muted"
            dr_html = f"<td class='{dr_cls}'>{delta_r:+.2f}</td>"
        else:
            dr_html = "<td class='muted'>-</td>"

        t_txt = "Δln(수익률)" if transform == "logret" else "Δ(변화폭)"
        hl = " class='hl'" if col in ("US2Y", "US3M", "USDKRW", "SPY") else ""
        score_rows_html.append(
            f"<tr{hl}><td><b>{label}</b></td><td><span class='tag'>{grp}</span></td><td>{t_txt}</td><td>{theory}</td>"
            f"{fmt_corr_cell(r60, p60)}{fmt_corr_cell(r1y, p1y)}{fmt_corr_cell(rold, pold)}{fmt_corr_cell(rnew, pnew)}"
            f"{dr_html}<td>{diag}</td></tr>"
        )

        csv_records.append({
            "factor": col,
            "label": label,
            "source": "proxy" if col in proxy_used else "direct",
            "group": grp,
            "transform": transform,
            "corr_60d_daily": round(r60, 4) if r60 is not None else np.nan,
            "corr_1y_weekly": round(r1y, 4) if r1y is not None else np.nan,
            "corr_2010_2021": round(rold, 4) if rold is not None else np.nan,
            "corr_2022_now": round(rnew, 4) if rnew is not None else np.nan,
            "regime_delta": round(delta_r, 4) if delta_r is not None else np.nan,
        })

    pd.DataFrame(csv_records).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    print("[3/4] 롤링 상관 · 다중회귀 · 캐리 비교 · 위기장/ISA · 자동 브리핑 분석 중...")
    roll_payload = {}
    for w_key, w_len in (("52w", 52), ("26w", 26)):
        r_df = pd.DataFrame(index=weekly_chg.index)
        r_df["US2Y"] = weekly_chg["SHY"].rolling(w_len).corr(weekly_chg["US2Y"]) if "US2Y" in weekly_chg else np.nan
        r_df["SPY"] = weekly_chg["SHY"].rolling(w_len).corr(weekly_chg["SPY"]) if "SPY" in weekly_chg else np.nan
        r_df["TLT"] = weekly_chg["SHY"].rolling(w_len).corr(weekly_chg["TLT"]) if "TLT" in weekly_chg else np.nan
        r_df["KRW_FX"] = (
            weekly_chg["SHY_KRW"].rolling(w_len).corr(weekly_chg["USDKRW"])
            if ("SHY_KRW" in weekly_chg and "USDKRW" in weekly_chg)
            else np.nan
        )
        r_df["KRW_SPY"] = (
            weekly_chg["SHY_KRW"].rolling(w_len).corr(weekly_chg["SPY"])
            if ("SHY_KRW" in weekly_chg and "SPY" in weekly_chg)
            else np.nan
        )
        r_df = r_df[r_df.index >= pd.Timestamp("2011-01-01")]
        roll_payload[w_key] = {
            "labels": [d.strftime("%Y-%m-%d") for d in r_df.index],
            **{c: json_safe_list(r_df[c]) for c in ["US2Y", "KRW_FX", "SPY", "KRW_SPY", "TLT"]},
        }

    # 다중회귀: SHY(USD) 구/신 레짐 vs ISA 원화 SHY(KRW) 신 레짐 정면 비교
    ols_factors = [
        ("US2Y", get_display_name("US2Y", "미국 2Y 국채금리 (Δ)", proxy_used)),
        ("SPREAD_10Y2Y", get_display_name("SPREAD_10Y2Y", "장단기 금리차 (Δ)", proxy_used)),
        ("USDKRW", "원/달러 환율 USD/KRW (Δln)"),
        ("DXY", "달러 인덱스 DXY (Δln)"),
        ("HY_OAS", get_display_name("HY_OAS", "HY 스프레드 (Δ)", proxy_used)),
    ]
    f_keys = [k for k, _ in ols_factors if k in weekly_chg.columns]

    ols_usd_old = run_standardized_ols(weekly_chg, "SHY", f_keys, OLD_REGIME_START, OLD_REGIME_END)
    ols_usd_new = run_standardized_ols(weekly_chg, "SHY", f_keys, NEW_REGIME_START, None)
    ols_krw_new = run_standardized_ols(weekly_chg, "SHY_KRW", f_keys, NEW_REGIME_START, None)

    def fmt_beta(ols_res: dict | None, key: str) -> str:
        if not ols_res or key not in ols_res["coefs"]:
            return "<td class='muted'>-</td>"
        c = ols_res["coefs"][key]
        stars = "**" if c["p"] < 0.01 else ("*" if c["p"] < 0.05 else "")
        cls = "pos" if (c["beta"] > 0 and c["p"] < 0.05) else ("danger" if (c["beta"] < 0 and c["p"] < 0.05) else "muted")
        return f"<td class='{cls}'>{c['beta']:+.2f}%p{stars} <span class='muted'>(t={c['t']:+.1f})</span></td>"

    ols_rows_html = []
    for k, lbl in ols_factors:
        if k not in weekly_chg.columns:
            continue
        ols_rows_html.append(
            f"<tr><td><b>{lbl}</b></td>{fmt_beta(ols_usd_old, k)}{fmt_beta(ols_usd_new, k)}{fmt_beta(ols_krw_new, k)}</tr>"
        )
    r2_u_old = f"{ols_usd_old['r2']*100:.1f}% (n={ols_usd_old['n']})" if ols_usd_old else "-"
    r2_u_new = f"{ols_usd_new['r2']*100:.1f}% (n={ols_usd_new['n']})" if ols_usd_new else "-"
    r2_k_new = f"{ols_krw_new['r2']*100:.1f}% (n={ols_krw_new['n']})" if ols_krw_new else "-"
    ols_rows_html.append(
        f"<tr class='hl'><td><b>모형 설명력 (R²)</b></td><td class='ok'>{r2_u_old}</td><td class='ok'>{r2_u_new}</td><td class='gold'>{r2_k_new}</td></tr>"
    )
    ols_note = (
        "* <b>결정적 비교:</b> SHY(USD)는 2Y 금리가 지배하지만, <b>한투 ISA 원화 SHY(KRW)</b>는 원/달러 환율 β가 압도적으로 커지면서 "
        "R²가 95% 이상으로 뛰어오릅니다. 즉 원화 계좌의 단기 등락은 대부분 환율이 결정합니다."
    )

    cum_payload = build_cum_compare_payload(weekly_lvl)

    # 시차(Lead-Lag) 교차상관 (SHY USD, 2022~현재)
    lag_specs = [
        ("US2Y", get_display_name("US2Y", "미국 2Y 국채금리", proxy_used)),
        ("US10Y", get_display_name("US10Y", "미국 10Y 국채금리", proxy_used)),
        ("DXY", "달러 인덱스 (DXY)"),
        ("HY_OAS", get_display_name("HY_OAS", "HY 스프레드", proxy_used)),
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
            s_shifted = w_new[k].shift(-lg)
            r_v, p_v, _ = safe_pearson(w_new["SHY"], s_shifted)
            cells.append(fmt_corr_cell(r_v, p_v))
            if r_v is not None and abs(r_v) > best_abs:
                best_abs = abs(r_v)
                best_lag = lg
        best_txt = "동행(0w)" if best_lag == 0 else (f"변수 {abs(best_lag)}주 선행" if best_lag < 0 else f"SHY {best_lag}주 선행")
        lag_rows_html.append(f"<tr><td><b>{lbl}</b></td>{''.join(cells)}<td class='ok'>{best_txt}</td></tr>")

    # Tab 4-A: 위기장·금리충격 조건부 성과
    w_all = weekly_chg[weekly_chg.index >= pd.Timestamp(OLD_REGIME_START)].copy()
    w_lvl_all = weekly_lvl.reindex(w_all.index)
    u2_tag = "2Y보간" if "US2Y" in proxy_used else "2Y"
    stress_masks = [
        ("all", "전체 주간 (기준)", pd.Series(True, index=w_all.index)),
        ("spy_crash", "주식 급락 주간 (SPY ≤ -1.5%)", w_all["SPY"] <= -0.015 if "SPY" in w_all else pd.Series(False, index=w_all.index)),
        ("vix_high", "공포장 (VIX ≥ 25)", w_lvl_all["VIX"] >= 25.0 if "VIX" in w_lvl_all else pd.Series(False, index=w_all.index)),
        ("rate_up", f"단기금리 급등 ({u2_tag} ≥ +10bp)", w_all["US2Y"] >= 0.10 if "US2Y" in w_all else pd.Series(False, index=w_all.index)),
        ("rate_dn", f"단기금리 급락 ({u2_tag} ≤ -10bp)", w_all["US2Y"] <= -0.10 if "US2Y" in w_all else pd.Series(False, index=w_all.index)),
    ]
    stress_rows_html = []
    stress_summary: dict = {}
    for skey, lbl, mask in stress_masks:
        sub = w_all[mask.fillna(False)]
        cnt = len(sub)
        if cnt < 5:
            stress_rows_html.append(f"<tr><td>{lbl} ({cnt}주)</td><td colspan='5' class='muted'>표본 부족</td></tr>")
            continue

        def mean_pct(col_name: str) -> float:
            if col_name not in sub or sub[col_name].dropna().empty:
                return np.nan
            return float((np.exp(sub[col_name].dropna()) - 1.0).mean() * 100.0)

        s_u = mean_pct("SHY")
        b_u = mean_pct("BIL")
        s_k = mean_pct("SHY_KRW")
        b_k = mean_pct("BIL_KRW")
        t_u = mean_pct("TLT")

        if skey == "spy_crash":
            stress_summary["spy_crash_cnt"] = cnt
            stress_summary["spy_crash_shy_usd"] = s_u
            stress_summary["spy_crash_shy_krw"] = None if pd.isna(s_k) else s_k
            stress_summary["spy_crash_bil_krw"] = None if pd.isna(b_k) else b_k
            stress_summary["spy_crash_tlt"] = None if pd.isna(t_u) else t_u

        def fmt_ret(v: float) -> str:
            if pd.isna(v):
                return "<td class='muted'>-</td>"
            c = "pos" if v > 0 else ("danger" if v < 0 else "muted")
            return f"<td class='{c}'>{v:+.2f}%</td>"

        stress_rows_html.append(
            f"<tr><td><b>{lbl}</b> <span class='muted'>({cnt}주)</span></td>"
            f"{fmt_ret(s_u)}{fmt_ret(b_u)}{fmt_ret(s_k)}{fmt_ret(b_k)}{fmt_ret(t_u)}</tr>"
        )

    # Tab 4-B: SHY(USD) vs ISA 원화 SHY(KRW) 민감도 & 변동성 비교
    isa_factors = [
        ("US2Y", get_display_name("US2Y", "미국 2Y 국채금리", proxy_used)),
        ("US10Y", get_display_name("US10Y", "미국 10Y 국채금리", proxy_used)),
        ("DXY", "달러 인덱스 (DXY)"),
        ("SPY", "S&P 500 (SPY)"),
        ("VIX", "변동성 지수 (VIX)"),
        ("USDKRW", "원/달러 환율 (USD/KRW)"),
    ]
    isa_rows_html = []
    for k, lbl in isa_factors:
        if k not in weekly_chg.columns:
            continue
        u_1y = safe_pearson(w_1y["SHY"], w_1y[k])
        k_1y = safe_pearson(w_1y["SHY_KRW"], w_1y[k]) if "SHY_KRW" in w_1y else (None, None, 0)
        u_new = safe_pearson(w_new["SHY"], w_new[k])
        k_new = safe_pearson(w_new["SHY_KRW"], w_new[k]) if "SHY_KRW" in w_new else (None, None, 0)
        isa_rows_html.append(
            f"<tr><td><b>{lbl}</b></td>"
            f"{fmt_corr_cell(u_1y[0], u_1y[1])}{fmt_corr_cell(k_1y[0], k_1y[1])}"
            f"{fmt_corr_cell(u_new[0], u_new[1])}{fmt_corr_cell(k_new[0], k_new[1])}</tr>"
        )

    def ann_vol(col_name: str, frame: pd.DataFrame) -> float | None:
        if col_name not in frame:
            return None
        s = frame[col_name].dropna()
        if len(s) < 20:
            return None
        return float(s.std(ddof=1) * np.sqrt(52.0) * 100.0)

    vol_info = {
        "shy_usd_1y": ann_vol("SHY", w_1y),
        "shy_krw_1y": ann_vol("SHY_KRW", w_1y),
        "bil_krw_1y": ann_vol("BIL_KRW", w_1y),
        "fx_1y": ann_vol("USDKRW", w_1y),
    }

    krw_dxy_60, _, _ = safe_pearson(d_60["USDKRW"], d_60["DXY"]) if ("USDKRW" in d_60 and "DXY" in d_60) else (None, None, 0)
    krw_spy_60, _, _ = safe_pearson(d_60["USDKRW"], d_60["SPY"]) if ("USDKRW" in d_60 and "SPY" in d_60) else (None, None, 0)
    shy_krw_spy_60, _, _ = safe_pearson(d_60["SHY_KRW"], d_60["SPY"]) if ("SHY_KRW" in d_60 and "SPY" in d_60) else (None, None, 0)
    shy_krw_spy_1y, _, _ = safe_pearson(w_1y["SHY_KRW"], w_1y["SPY"]) if ("SHY_KRW" in w_1y and "SPY" in w_1y) else (None, None, 0)

    krw_note = (
        f"* <b>최근 1년 연 변동성 비교:</b> SHY(USD) <b>{fmt_val(vol_info['shy_usd_1y'], '.2f', '%')}</b> vs "
        f"USD/KRW <b>{fmt_val(vol_info['fx_1y'], '.2f', '%')}</b> vs "
        f"ISA 원화 SHY <b>{fmt_val(vol_info['shy_krw_1y'], '.2f', '%')}</b> (0046A0 원화 {fmt_val(vol_info['bil_krw_1y'], '.2f', '%')}). "
        f"최근 60일 <b>KRW-DXY={fmt_val(krw_dxy_60)}</b> · <b>KRW-SPY={fmt_val(krw_spy_60)}</b>."
    )

    last_dt = daily_df.index[-1]
    last_date_str = last_dt.strftime("%Y-%m-%d")
    last_shy = float(daily_df["SHY"].iloc[-1])
    last_us3m = float(daily_df["US3M"].dropna().iloc[-1]) if ("US3M" in daily_df and not daily_df["US3M"].dropna().empty) else None
    last_us2y = float(daily_df["US2Y"].dropna().iloc[-1]) if ("US2Y" in daily_df and not daily_df["US2Y"].dropna().empty) else None
    last_us10y = float(daily_df["US10Y"].dropna().iloc[-1]) if ("US10Y" in daily_df and not daily_df["US10Y"].dropna().empty) else None
    last_krw = float(daily_df["USDKRW"].dropna().iloc[-1]) if ("USDKRW" in daily_df and not daily_df["USDKRW"].dropna().empty) else None

    if last_us3m is not None and last_us3m >= 3.5:
        regime_pill = "<span class='pill blue'>레짐 진단: 고금리 캐리 확보 · 달러 방어축</span>"
    else:
        regime_pill = "<span class='pill ok'>레짐 진단: 저금리 현금 대피소 구간</span>"

    if fred_ok_cnt >= 3:
        src_pill = "<span class='pill ok'>소스: FRED 공식</span>"
        src_tag = "데이터: FRED 공식 + yfinance"
        proxy_note = ""
    else:
        src_pill = "<span class='pill blue'>소스: 시장 금리·ETF 프록시 복구</span>"
        src_tag = "데이터: 시장 금리·ETF 프록시 + yfinance"
        proxy_note = " (FRED 응답 지연으로 2Y 금리는 3M·5Y 시장금리 보간, HY 스프레드는 HYG/IEF 듀레이션 역산으로 자동 복구되었습니다.)"

    top_pills = "".join([
        regime_pill,
        src_pill,
        f"<span class='pill'>SHY: ${last_shy:,.2f}</span>",
        f"<span class='pill'>US 3M: {last_us3m:.2f}%</span>" if last_us3m is not None else "",
        f"<span class='pill'>US 2Y: {last_us2y:.2f}%</span>" if last_us2y is not None else "",
        f"<span class='pill'>USD/KRW: {last_krw:,.1f}</span>" if last_krw is not None else "",
        f"<span class='pill warn'>1Y 연변동성(USD / KRW): {fmt_val(vol_info['shy_usd_1y'], '.1f', '%')} / {fmt_val(vol_info['shy_krw_1y'], '.1f', '%')}</span>",
    ])

    now_str = datetime.now(TZ_KR).strftime("%Y-%m-%d %H:%M KST")
    sample_span = f"{OLD_REGIME_START} ~ {last_date_str}"

    html = (
        HTML_TEMPLATE
        .replace("__SAMPLE_SPAN__", sample_span)
        .replace("__LAST_DATE__", last_date_str)
        .replace("__NOW_STR__", now_str)
        .replace("__TOP_PILLS__", top_pills)
        .replace("__SCORE_ROWS__", "".join(score_rows_html))
        .replace("__PROXY_NOTE__", proxy_note)
        .replace("__OLS_ROWS__", "".join(ols_rows_html))
        .replace("__OLS_NOTE__", ols_note)
        .replace("__SHY_CUM__", f"{cum_payload['shy_ret']:+.1f}%")
        .replace("__BIL_CUM__", f"{cum_payload['bil_ret']:+.1f}%")
        .replace("__TLT_CUM__", f"{cum_payload['tlt_ret']:+.1f}%")
        .replace("__LAG_ROWS__", "".join(lag_rows_html))
        .replace("__STRESS_ROWS__", "".join(stress_rows_html))
        .replace("__ISA_ROWS__", "".join(isa_rows_html))
        .replace("__KRW_NOTE__", krw_note)
        .replace("__ROLL_JSON__", json.dumps(roll_payload))
        .replace("__CUM_JSON__", json.dumps(cum_payload))
    )

    briefing_html = build_briefing_html({
        "last_date": last_date_str,
        "now_str": now_str,
        "src_tag": src_tag,
        "score_map": score_map,
        "ols_usd_old": ols_usd_old,
        "ols_usd_new": ols_usd_new,
        "ols_krw_new": ols_krw_new,
        "cum_payload": cum_payload,
        "stress_summary": stress_summary,
        "vol_info": vol_info,
        "krw_dxy_60": krw_dxy_60,
        "krw_spy_60": krw_spy_60,
        "shy_krw_spy_60": shy_krw_spy_60,
        "shy_krw_spy_1y": shy_krw_spy_1y,
        "last_us3m": last_us3m,
        "last_us2y": last_us2y,
        "last_us10y": last_us10y,
    })

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    OUT_BRIEFING_HTML.write_text(briefing_html, encoding="utf-8")
    print(f"[4/4] 완료! 대시보드={OUT_HTML} | 자동브리핑={OUT_BRIEFING_HTML} | 2022~ 누적 SHY={cum_payload['shy_ret']:+.1f}% / BIL={cum_payload['bil_ret']:+.1f}%")


if __name__ == "__main__":
    main()
