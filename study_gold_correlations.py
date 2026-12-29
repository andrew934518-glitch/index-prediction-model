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

OUT_HTML = Path("docs/gold_corr_study.html")
OUT_BRIEFING_HTML = Path("docs/gold_corr_briefing.html")
OUT_CSV = Path("gold_corr_metrics.csv")

FRED_API_KEY = os.getenv("FRED_API_KEY", "").strip()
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
    # FRED 차단/지연 시 자동 폴백용 시장 프록시
    "TNX": "^TNX",
    "IRX": "^IRX",
    "TIP": "TIP",
    "IEF": "IEF",
    "HYG": "HYG",
}

YIELD_LIKE_KEYS = {"TNX", "IRX", "VIX", "VIX3M"}

FRED_SERIES = {
    "TIPS10": "DFII10",
    "US10Y": "DGS10",
    "BEI10": "T10YIE",
    "SPREAD_10Y2Y": "T10Y2Y",
    "HY_OAS": "BAMLH0A0HYM2",
    "NFCI": "NFCI",
    "WALCL": "WALCL",
    "TGA": "WTREGEN",
    "RRP": "RRPONTSYD",
}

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

PROXY_LABEL_MAP = {
    "TIPS10": "미국 10Y 실질금리 (TIP 역산)",
    "US10Y": "미국 10Y 명목금리 (^TNX)",
    "BEI10": "미국 10Y 기대물가 (TIP/IEF)",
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
    print(f"[1/4] 데이터 수집 시작 ({mode_txt})...")

    series_map = fetch_yf_batch(YF_TICKERS, start=START_DATE)
    if "GLD" not in series_map:
        raise RuntimeError("핵심 타깃 GLD 데이터를 가져오지 못했습니다.")

    if "DXY" not in series_map or len(series_map["DXY"]) < 500:
        if "UUP" in series_map:
            print("[INFO] DXY 대신 UUP를 달러 프록시로 사용합니다.")
            series_map["DXY"] = series_map["UUP"]

    fred_map = fetch_fred_parallel(FRED_SERIES, start=START_DATE)
    fred_ok_cnt = len(fred_map)
    series_map.update(fred_map)
    print(f"    -> yfinance {len(series_map) - fred_ok_cnt}종 / FRED {fred_ok_cnt}/{len(FRED_SERIES)}종 수집 완료")

    proxy_used: set[str] = set()

    if "US10Y" not in series_map and "TNX" in series_map:
        series_map["US10Y"] = series_map["TNX"]
        proxy_used.add("US10Y")

    if "SPREAD_10Y2Y" not in series_map and "TNX" in series_map and "IRX" in series_map:
        idx_sp = series_map["TNX"].index.intersection(series_map["IRX"].index)
        series_map["SPREAD_10Y2Y"] = (series_map["TNX"].loc[idx_sp] - series_map["IRX"].loc[idx_sp]).dropna()
        proxy_used.add("SPREAD_10Y2Y")

    if "TIPS10" not in series_map and "TIP" in series_map:
        s_tip = series_map["TIP"].where(series_map["TIP"] > 0).dropna()
        series_map["TIPS10"] = (-np.log(s_tip) / 6.7) * 100.0
        proxy_used.add("TIPS10")

    if "BEI10" not in series_map and "TIP" in series_map and "IEF" in series_map:
        idx_b = series_map["TIP"].index.intersection(series_map["IEF"].index)
        ratio = (series_map["TIP"].loc[idx_b] / series_map["IEF"].loc[idx_b]).where(lambda x: x > 0).dropna()
        series_map["BEI10"] = (np.log(ratio) / 6.7) * 100.0
        proxy_used.add("BEI10")

    if "HY_OAS" not in series_map and "HYG" in series_map and "IEF" in series_map:
        idx_h = series_map["HYG"].index.intersection(series_map["IEF"].index)
        ratio_h = (series_map["HYG"].loc[idx_h] / series_map["IEF"].loc[idx_h]).where(lambda x: x > 0).dropna()
        series_map["HY_OAS"] = (-np.log(ratio_h) / 3.8) * 100.0
        proxy_used.add("HY_OAS")

    if proxy_used:
        print(f"    -> FRED 누락분 시장 프록시 자동 복구: {sorted(proxy_used)}")

    if "USDKRW" in series_map:
        aligned_krw = series_map["USDKRW"].reindex(series_map["GLD"].index).ffill(limit=5)
        series_map["GLD_KRW"] = series_map["GLD"] * aligned_krw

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
        if len(net_liq) > 50:
            series_map["NET_LIQ"] = net_liq

    base_idx = series_map["GLD"].index
    daily_df = pd.DataFrame(index=base_idx)
    skip_raw = {"TNX", "IRX", "TIP", "IEF", "HYG", "WALCL", "TGA", "RRP"}
    for k, s in series_map.items():
        if k in skip_raw:
            continue
        combined_idx = base_idx.union(s.index).sort_values()
        s_filled = s.reindex(combined_idx).ffill(limit=10)
        daily_df[k] = s_filled.reindex(base_idx)

    print(f"    -> 최종 패널 완성: {len(daily_df)}거래일 · {len(daily_df.columns)}개 변수 ({base_idx[0].date()} ~ {base_idx[-1].date()})")
    return daily_df, proxy_used, fred_ok_cnt


def build_change_frames(daily_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    weekly_lvl = daily_df.resample("W-FRI").last().dropna(subset=["GLD"])

    logret_cols = {
        "GLD", "GLD_KRW", "DXY", "UUP", "USDCNY", "USDJPY", "USDKRW",
        "NET_LIQ", "SPY", "TLT", "SLV", "COPPER", "WTI", "GDX",
    }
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
    if not used_cols:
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
    core_cols = [c for c in ["TIPS10", "DXY", "BEI10", "HY_OAS"] if c in weekly_chg.columns]
    sub = weekly_chg[["GLD"] + core_cols].replace([np.inf, -np.inf], np.nan).dropna()
    train = sub[(sub.index >= pd.Timestamp(OLD_REGIME_START)) & (sub.index <= pd.Timestamp(OLD_REGIME_END))]
    test = sub[sub.index >= pd.Timestamp(NEW_REGIME_START)]

    if len(train) < 100 or len(test) < 20 or not core_cols:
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


def get_display_name(col: str, default_name: str, proxy_used: set[str]) -> str:
    if col in proxy_used and col in PROXY_LABEL_MAP:
        return PROXY_LABEL_MAP[col]
    return default_name


def build_briefing_html(ctx: dict) -> str:
    """통계 지표를 자동 판독해 노션 단독 임베드용 한국어 브리핑 카드 HTML 생성."""
    sc = ctx["score_map"]
    ols_old = ctx["ols_old"]
    ols_new = ctx["ols_new"]
    ols_2y = ctx["ols_2y"]
    gap = ctx["gap_payload"]
    lag_info = ctx["lag_info"]
    stress = ctx["stress_summary"]
    krw_dxy_60 = ctx["krw_dxy_60"]
    krw_dxy_1y = ctx["krw_dxy_1y"]

    def get_coef(ols_d: dict | None, key: str) -> tuple[float | None, float | None, float | None]:
        if not ols_d or key not in ols_d["coefs"]:
            return None, None, None
        c = ols_d["coefs"][key]
        return c["beta"], c["t"], c["p"]

    tips_b_old, tips_t_old, _ = get_coef(ols_old, "TIPS10")
    tips_b_new, tips_t_new, tips_p_new = get_coef(ols_new, "TIPS10")
    tips_b_2y, tips_t_2y, tips_p_2y = get_coef(ols_2y, "TIPS10")

    dxy_b_old, dxy_t_old, _ = get_coef(ols_old, "DXY")
    dxy_b_new, dxy_t_new, dxy_p_new = get_coef(ols_new, "DXY")
    dxy_b_2y, dxy_t_2y, dxy_p_2y = get_coef(ols_2y, "DXY")

    r2_old = ols_old["r2"] * 100.0 if ols_old else None
    r2_new = ols_new["r2"] * 100.0 if ols_new else None
    r2_2y = ols_2y["r2"] * 100.0 if ols_2y else None
    gap_pct = gap.get("gap_pct", 0.0)

    tips_sig_new = (tips_p_new is not None and tips_p_new < 0.05)
    dxy_sig_new = (dxy_p_new is not None and dxy_p_new < 0.05)

    spy_60 = sc.get("SPY", {}).get("r60")
    spy_1y = sc.get("SPY", {}).get("r1y")
    vix_60 = sc.get("VIX", {}).get("r60")
    hy_60 = sc.get("HY_OAS", {}).get("r60")
    cop_60 = sc.get("COPPER", {}).get("r60")
    tips_60 = sc.get("TIPS10", {}).get("r60")
    dxy_60 = sc.get("DXY", {}).get("r60")
    tlt_60 = sc.get("TLT", {}).get("r60")
    krw_60 = sc.get("USDKRW", {}).get("r60")
    krw_old = sc.get("USDKRW", {}).get("rold")

    # 1. 한 줄 핵심 결론 (Executive Verdict)
    if (not tips_sig_new) and dxy_sig_new and gap_pct >= 25.0:
        verdict_cls = "gold"
        verdict_tag = "달러 단독 지배 · 구조적 수급 프리미엄 레짐"
        verdict_text = (
            f"실질금리(TIPS)는 달러 통제 시 영향력을 거의 잃었고(신 레짐 t={fmt_val(tips_t_new, '+.1f')}), "
            f"전통 거시 변수 중에서는 <b>달러(DXY, β={fmt_val(dxy_b_new, '+.2f')}%p, t={fmt_val(dxy_t_new, '+.1f')})</b>만 살아남았습니다. "
            f"전통 모형 설명력(R²)은 <b>{fmt_val(r2_old, '.1f')}% → {fmt_val(r2_new, '.1f')}%</b>로 낮아졌으며, "
            f"실제 GLD는 전통 적정가 대비 <b>{fmt_val(gap_pct, '+.1f')}%</b> 위에서 구조적 수급 프리미엄을 반영 중입니다."
        )
    elif tips_sig_new and dxy_sig_new and (r2_new is not None and r2_new >= 30.0):
        verdict_cls = "blue"
        verdict_tag = "전통 실질금리 · 달러 공식 복귀 레짐"
        verdict_text = (
            f"실질금리(t={fmt_val(tips_t_new, '+.1f')})와 달러(t={fmt_val(dxy_t_new, '+.1f')})가 모두 통계적으로 유의하며 "
            f"모형 설명력(R²)이 <b>{fmt_val(r2_new, '.1f')}%</b>로 탄탄합니다. "
            f"거시 금리·달러 방향을 금 추세의 핵심 가이드로 신뢰할 수 있는 정석 국면입니다."
        )
    elif (not tips_sig_new) and (not dxy_sig_new):
        verdict_cls = "warn"
        verdict_tag = "거시 변수 완전 탈동조화 · 비금융 수급 주도"
        verdict_text = (
            f"실질금리(t={fmt_val(tips_t_new, '+.1f')})와 달러(t={fmt_val(dxy_t_new, '+.1f')}) 모두 설명력이 약화되었고 "
            f"R²는 <b>{fmt_val(r2_new, '.1f')}%</b>에 불과합니다. "
            f"전통 모형 대비 <b>{fmt_val(gap_pct, '+.1f')}%</b> 괴리가 벌어져 있어 중앙은행·지정학·포지션 수급과 가격 모멘텀이 시장을 주도합니다."
        )
    else:
        verdict_cls = "warn"
        verdict_tag = "전통 거시 변수 ↔ 구조적 수급 줄다리기"
        verdict_text = (
            f"전통 모형 설명력(R²)은 <b>{fmt_val(r2_old, '.1f')}% → {fmt_val(r2_new, '.1f')}%</b>로 변화했고, "
            f"실제 GLD는 전통 예측치 대비 <b>{fmt_val(gap_pct, '+.1f')}%</b> 괴리를 보이고 있습니다. "
            f"실질금리(t={fmt_val(tips_t_new, '+.1f')})와 달러(t={fmt_val(dxy_t_new, '+.1f')}) 중 강한 축을 우선 모니터링하세요."
        )

    # 2. 카드 1: 거시 지배력 (금리 vs 달러)
    if (not tips_sig_new) and dxy_sig_new:
        c1_badge = "<span class='badge gold'>달러 단독 유효</span>"
        c1_body = (
            f"• <b>실질금리 통계적 탈락:</b> 구 레짐 <code>{fmt_val(tips_b_old)}%p (t={fmt_val(tips_t_old, '+.1f')})</code>에서 "
            f"신 레짐 <code>{fmt_val(tips_b_new)}%p (t={fmt_val(tips_t_new, '+.1f')})</code> · 최근 2년 <code>t={fmt_val(tips_t_2y, '+.1f')}</code>로 유의성 소실.<br>"
            f"• <b>달러(DXY) 민감도 확대:</b> 구 레짐 <code>{fmt_val(dxy_b_old)}%p</code> → 신 레짐 <code>{fmt_val(dxy_b_new)}%p</code> → "
            f"최근 2년 <b><code>{fmt_val(dxy_b_2y)}%p (t={fmt_val(dxy_t_2y, '+.1f')})</code></b>로 핵심 거시 변수 지위 독점.<br>"
            f"• <b>해석:</b> 지금 금의 거시 방향을 볼 때 최우선 지표는 금리가 아니라 <b>달러 인덱스(DXY)</b>입니다."
        )
    elif tips_sig_new and dxy_sig_new:
        c1_badge = "<span class='badge blue'>금리·달러 쌍두마차</span>"
        c1_body = (
            f"• <b>실질금리 유효:</b> 신 레짐 <code>{fmt_val(tips_b_new)}%p (t={fmt_val(tips_t_new, '+.1f')})</code>로 기회비용 메커니즘 정상 작동.<br>"
            f"• <b>달러(DXY) 유효:</b> 신 레짐 <code>{fmt_val(dxy_b_new)}%p (t={fmt_val(dxy_t_new, '+.1f')})</code>로 역상관 유지.<br>"
            f"• <b>해석:</b> 10Y TIPS 하락과 달러 약세가 겹칠 때 가장 신뢰도 높은 추세 상승이 나옵니다."
        )
    else:
        c1_badge = "<span class='badge warn'>거시 지배력 약화</span>"
        c1_body = (
            f"• <b>실질금리:</b> 신 레짐 <code>{fmt_val(tips_b_new)}%p (t={fmt_val(tips_t_new, '+.1f')})</code> / "
            f"<b>달러(DXY):</b> <code>{fmt_val(dxy_b_new)}%p (t={fmt_val(dxy_t_new, '+.1f')})</code>.<br>"
            f"• <b>설명력(R²):</b> 구 레짐 <code>{fmt_val(r2_old, '.1f')}%</code> → 최근 2년 <code>{fmt_val(r2_2y, '.1f')}%</code>.<br>"
            f"• <b>해석:</b> 거시 금리·달러만으로 가격을 설명하기 어려워 가격 추세(TAA) 비중이 중요합니다."
        )

    # 3. 카드 2: 구조적 괴리 & 시차(Lead-Lag)
    core_lags = [lag_info.get(k, {}).get("best_lag") for k in ("TIPS10", "DXY", "SPY") if k in lag_info]
    all_coincident = bool(core_lags) and all(lg == 0 for lg in core_lags)
    lag_summary_txt = (
        "TIPS·DXY·SPY 모두 <b>당주 동행(0주)</b>만 유의미하고 1~4주 선행 상관은 미미 → <b>후행 추격 매매의 통계적 우위 없음</b>."
        if all_coincident
        else "일부 변수에 미세 시차가 있으나 주력 반응은 당주에 집중 → 단기 예측보다 정해진 리밸런싱 규칙 유지 권장."
    )
    if gap_pct >= 30.0:
        c2_badge = f"<span class='badge gold'>프리미엄 {fmt_val(gap_pct, '+.1f')}%</span>"
        gap_comment = "중앙은행 매입·화폐 신뢰 프리미엄이 가격 바닥을 끌어올린 상태이나, 수급이 식거나 달러 급등 시 <b>되돌림 변동성 여지</b>도 함께 큼."
    elif gap_pct <= -15.0:
        c2_badge = f"<span class='badge ok'>저평가 괴리 {fmt_val(gap_pct, '+.1f')}%</span>"
        gap_comment = "전통 거시 여건 대비 실제 금값이 눌려 있는 구간으로, 거시 역풍이 잦아들면 반등 탄력이 커질 수 있음."
    else:
        c2_badge = f"<span class='badge blue'>적정권 {fmt_val(gap_pct, '+.1f')}%</span>"
        gap_comment = "실제 금값이 전통 거시 모형 궤적과 큰 이탈 없이 동행하고 있음."

    c2_body = (
        f"• <b>설명력 변화(R²):</b> 구 레짐 <code>{fmt_val(r2_old, '.1f')}%</code> → 신 레짐 <b><code>{fmt_val(r2_new, '.1f')}%</code></b> "
        f"(나머지 {fmt_val(100.0 - r2_new if r2_new is not None else None, '.1f')}%는 비금융 수급·심리 영역).<br>"
        f"• <b>구조적 괴리:</b> 전통 모형 대비 <b><code>{fmt_val(gap_pct, '+.1f')}%</code></b> — {gap_comment}<br>"
        f"• <b>시차(Lead-Lag):</b> {lag_summary_txt}"
    )

    # 4. 카드 3: 단기 성격 (안전자산 vs 위험자산)
    is_risk_on = (
        (spy_60 is not None and spy_60 >= 0.30)
        and ((vix_60 is not None and vix_60 <= -0.20) or (hy_60 is not None and hy_60 <= -0.20))
    )
    is_defensive = (
        (spy_60 is not None and spy_60 <= -0.15)
        or (vix_60 is not None and vix_60 >= 0.20)
    )
    if is_risk_on:
        c3_badge = "<span class='badge danger'>위험자산 동조화 경고</span>"
        c3_body = (
            f"• <b>최근 60일 Risk-On 패턴:</b> 주식(SPY <code>{fmt_val(spy_60)}</code>) · 구리(<code>{fmt_val(cop_60)}</code>)와 동반 등락하고, "
            f"VIX(<code>{fmt_val(vix_60)}</code>) · HY 스프레드(<code>{fmt_val(hy_60)}</code>) 상승 시 같이 하락.<br>"
            f"• <b>금리·채권 단절:</b> 최근 60일 TIPS(<code>{fmt_val(tips_60)}</code>) · 장기채 TLT(<code>{fmt_val(tlt_60)}</code>) 연결 약화.<br>"
            f"• <b>해석:</b> 현재 금은 <b>‘폭락장 즉각 방패’가 아닌 위험선호·유동성 자산</b>처럼 움직이고 있어 단기 분산 과신은 금물입니다."
        )
    elif is_defensive:
        c3_badge = "<span class='badge ok'>안전자산 방어 작동</span>"
        c3_body = (
            f"• <b>최근 60일 방어 패턴:</b> 주식(SPY <code>{fmt_val(spy_60)}</code>)과 반대로 움직이거나 VIX(<code>{fmt_val(vix_60)}</code>) 급등 시 강세.<br>"
            f"• <b>거시 연동:</b> TIPS(<code>{fmt_val(tips_60)}</code>) · DXY(<code>{fmt_val(dxy_60)}</code>) · TLT(<code>{fmt_val(tlt_60)}</code>).<br>"
            f"• <b>해석:</b> 포트폴리오 내 핵심 방패 역할이 교과서적으로 작동 중인 구간입니다."
        )
    else:
        c3_badge = "<span class='badge blue'>독립 분산 양호</span>"
        c3_body = (
            f"• <b>최근 60일 중립 분산:</b> SPY(<code>{fmt_val(spy_60)}</code>) · VIX(<code>{fmt_val(vix_60)}</code>) · "
            f"HY(<code>{fmt_val(hy_60)}</code>)와 뚜렷한 동조화 없이 독립적으로 움직이는 중.<br>"
            f"• <b>거시 연동:</b> DXY(<code>{fmt_val(dxy_60)}</code>) · TIPS(<code>{fmt_val(tips_60)}</code>) · TLT(<code>{fmt_val(tlt_60)}</code>).<br>"
            f"• <b>해석:</b> 주식·채권과 낮은 상관관계를 유지하며 정상적인 분산 효과를 제공하고 있습니다."
        )

    # 5. 카드 4: 한투 ISA (SOL 국제금 · 원화 환산) 체크
    krw_hedge_weak = (krw_dxy_60 is not None and krw_dxy_60 < 0.25) or (krw_60 is not None and krw_60 > 0.05)
    crash_cnt = stress.get("spy_crash_cnt", 0)
    crash_usd = stress.get("spy_crash_usd")
    crash_krw = stress.get("spy_crash_krw")

    if krw_hedge_weak:
        c4_badge = "<span class='badge warn'>단기 환율 완충 약화</span>"
        krw_diag_line = (
            f"최근 60일 <code>GLD-USD/KRW={fmt_val(krw_60)}</code> (과거 {fmt_val(krw_old)}), "
            f"<code>KRW-DXY={fmt_val(krw_dxy_60)}</code>로 <b>단기 자연 환헤지 완충이 약화된 구간</b>입니다."
        )
    else:
        c4_badge = "<span class='badge ok'>자연 환헤지 작동</span>"
        krw_diag_line = (
            f"최근 60일 <code>GLD-USD/KRW={fmt_val(krw_60)}</code>, <code>KRW-DXY={fmt_val(krw_dxy_60)}</code>로 "
            f"국제 금 약세 시 환율 상승이 손실을 상쇄하는 <b>자연 완충이 정상 작동 중</b>입니다."
        )

    crash_line = (
        f"장기 주식 급락 주간(<code>SPY ≤ -1.5%</code>, {crash_cnt}주) 평균 수익률은 "
        f"국제 금(USD) <b><code>{fmt_val(crash_usd, '+.2f', '%')}</code></b> vs "
        f"ISA 원화 환산 <b><code>{fmt_val(crash_krw, '+.2f', '%')}</code></b>로, "
        f"{'큰 위기장에서는 환율 방어 효과가 뚜렷했습니다.' if (crash_krw is not None and crash_usd is not None and crash_krw > crash_usd) else '위기 시 원화·달러 흐름이 유사했습니다.'}"
        if crash_cnt >= 5
        else "장기 급락 주간 표본 확인 중."
    )

    c4_body = (
        f"• <b>단기 환율 동조화:</b> {krw_diag_line}<br>"
        f"• <b>위기장 실전 방어력:</b> {crash_line}<br>"
        f"• <b>운용 팁:</b> ISA 평가손익이 답답해도 <b>국제 금(USD) 추세와 환율 노이즈를 분리</b>해 복기하세요."
    )

    # 6. 실전 포트폴리오 액션 가이드 (3개 자동 선별)
    actions = []
    if is_risk_on:
        actions.append(
            "<b>[방어 과신 금지]</b> 현재 GLD가 주식(SPY)·구리와 동조화 중이므로 실질 주식 노출도가 높아진 상태입니다. "
            "재량으로 금 비중을 더 늘리거나 모델이 배정한 <code>SHY</code>·<code>TLT</code> 방어축을 임의로 줄이지 마세요."
        )
    else:
        actions.append(
            "<b>[분산 비중 유지]</b> 금이 주식과 독립적(또는 방어적)으로 작동 중이므로, 월말 리밸런싱에서 모델이 산출한 <code>GLD</code> 목표 비중을 그대로 신뢰하고 유지하세요."
        )

    if dxy_sig_new and (not tips_sig_new):
        actions.append(
            f"<b>[핵심 관찰 변수]</b> 금리보다 <b>달러(DXY)</b>가 지배적입니다(최근 2년 β={fmt_val(dxy_b_2y)}%p). "
            f"거시 점검 시 <code>Macro</code> 대시보드의 DXY·EUR/USD 방향을 최우선으로 보되, <code>{fmt_val(gap_pct, '+.1f')}%</code> 수급 프리미엄 구간임을 감안해 직관적 역매매 대신 <code>TAA</code> 추세를 따르세요."
        )
    else:
        actions.append(
            f"<b>[거시 모니터링]</b> 실질금리(TIPS)와 달러(DXY) 방향을 함께 체크하되, 모든 핵심 변수가 <b>당주 동행(0주)</b>이므로 뉴스 보고 뒤늦게 추격 매매하지 말고 월말 정시 규칙만 집행하세요."
        )

    if krw_hedge_weak:
        actions.append(
            f"<b>[한투 ISA 환율 유의]</b> <code>KRW-DXY={fmt_val(krw_dxy_60)}</code> 탈동조화 구간에서는 원화 강세 시 <code>SOL 국제금(0066W0)</code> 체감 수익률이 국제 시세보다 눌려 보일 수 있습니다. 환율 흔들림 때문에 모델 비중을 깨지 마세요."
        )
    else:
        actions.append(
            f"<b>[한투 ISA 환노출 유지]</b> <code>KRW-DXY={fmt_val(krw_dxy_60)}</code>로 환율 자연 완충이 작동 중입니다. 환헤지(H) 상품으로 갈아타지 말고 기존 환노출 <code>SOL 국제금(0066W0)</code> 구조를 유지하세요."
        )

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
<title>GLD 거시 상관관계 자동 해석 브리핑</title>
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
    border-left: 3.5px solid #f2cc60; background: #252014;
  }
  .verdict.blue { border-left-color: #58a6ff; background: #152130; }
  .verdict.warn { border-left-color: #e3b341; background: #262013; }
  .verdict.gold { border-left-color: #f2cc60; background: #252014; }
  .verdict-top { display: flex; align-items: center; gap: 7px; margin-bottom: 4px; flex-wrap: wrap; }
  .v-label { font-size: 9.5px; font-weight: 800; letter-spacing: 0.3px; color: #f2cc60; text-transform: uppercase; }
  .verdict.blue .v-label { color: #58a6ff; }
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
    <h2>GLD 지표 자동 판독 브리핑 (Quant Auto-Analyst)</h2>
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
        <span class="box-title">1. 거시 지배력 (실질금리 vs 달러)</span>
        __C1_BADGE__
      </div>
      <div class="box-body">__C1_BODY__</div>
    </div>

    <div class="box">
      <div class="box-head">
        <span class="box-title">2. 구조적 프리미엄 &amp; 시차(Lead-Lag)</span>
        __C2_BADGE__
      </div>
      <div class="box-body">__C2_BODY__</div>
    </div>

    <div class="box">
      <div class="box-head">
        <span class="box-title">3. 단기 성격 (안전자산 vs 위험자산)</span>
        __C3_BADGE__
      </div>
      <div class="box-body">__C3_BODY__</div>
    </div>

    <div class="box">
      <div class="box-head">
        <span class="box-title">4. 한투 ISA (SOL 국제금 · 환율 체크)</span>
        __C4_BADGE__
      </div>
      <div class="box-body">__C4_BODY__</div>
    </div>
  </div>

  <div class="action-box">
    <div class="action-title">실전 포트폴리오 운용 가이드 (Quant Portfolio v1.0 기준)</div>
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
      <b>Δr</b>은 신 레짐(2022~) 상관계수에서 구 레짐(2010~2021) 상관계수를 뺀 값으로, TIPS·DXY에서 양(+)의 Δr이 커질수록 전통 역상관이 약해졌음(탈동조화)을 뜻합니다. __PROXY_NOTE__
    </div>
  </div>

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
    daily_df, proxy_used, fred_ok_cnt = collect_raw_data()
    daily_chg, weekly_lvl, weekly_chg = build_change_frames(daily_df)

    print("[2/4] 상관 스코어카드 & 레짐 시프트 분석 중...")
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
        r60, p60, _ = safe_pearson(d_60["GLD"], d_60[col])
        r1y, p1y, _ = safe_pearson(w_1y["GLD"], w_1y[col])
        rold, pold, _ = safe_pearson(w_old["GLD"], w_old[col])
        rnew, pnew, _ = safe_pearson(w_new["GLD"], w_new[col])
        delta_r = (rnew - rold) if (rnew is not None and rold is not None) else None

        score_map[col] = {
            "r60": r60, "p60": p60, "r1y": r1y, "p1y": p1y,
            "rold": rold, "pold": pold, "rnew": rnew, "pnew": pnew, "delta_r": delta_r,
        }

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

        if delta_r is not None:
            dr_cls = "warn" if abs(delta_r) >= 0.20 else "muted"
            dr_html = f"<td class='{dr_cls}'>{delta_r:+.2f}</td>"
        else:
            dr_html = "<td class='muted'>-</td>"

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

    print("[3/4] 롤링 상관 · 다중회귀 · 시차 · 위기장/ISA · 자동 브리핑 분석 중...")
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

    ols_factors = [
        ("TIPS10", get_display_name("TIPS10", "10Y TIPS 실질금리 (Δ)", proxy_used)),
        ("DXY", "달러 인덱스 DXY (Δln)"),
        ("BEI10", get_display_name("BEI10", "10Y 기대물가 BEI (Δ)", proxy_used)),
        ("HY_OAS", get_display_name("HY_OAS", "HY 스프레드 (Δ)", proxy_used)),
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
        if k not in weekly_chg.columns:
            continue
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

    lag_specs = [
        ("TIPS10", get_display_name("TIPS10", "10Y TIPS 실질금리", proxy_used)),
        ("DXY", "달러 인덱스 (DXY)"),
        ("BEI10", get_display_name("BEI10", "10Y 기대물가 (BEI)", proxy_used)),
        ("HY_OAS", get_display_name("HY_OAS", "HY 스프레드", proxy_used)),
        ("NET_LIQ", "연준 순유동성"),
        ("SPY", "S&P 500 (SPY)"),
    ]
    lags = [-4, -2, -1, 0, 1, 2]
    lag_rows_html = []
    lag_info: dict[str, dict] = {}
    for k, lbl in lag_specs:
        if k not in w_new.columns:
            continue
        cells = []
        best_lag, best_abs, best_r = 0, -1.0, None
        for lg in lags:
            s_shifted = w_new[k].shift(-lg)
            r_v, p_v, _ = safe_pearson(w_new["GLD"], s_shifted)
            cells.append(fmt_corr_cell(r_v, p_v))
            if r_v is not None and abs(r_v) > best_abs:
                best_abs = abs(r_v)
                best_lag = lg
                best_r = r_v
        lag_info[k] = {"best_lag": best_lag, "best_r": best_r}
        best_txt = "동행(0w)" if best_lag == 0 else (f"변수 {abs(best_lag)}주 선행" if best_lag < 0 else f"금 {best_lag}주 선행")
        lag_rows_html.append(f"<tr><td><b>{lbl}</b></td>{''.join(cells)}<td class='gold'>{best_txt}</td></tr>")

    w_all = weekly_chg[weekly_chg.index >= pd.Timestamp(OLD_REGIME_START)].copy()
    w_lvl_all = weekly_lvl.reindex(w_all.index)
    tips_tag = "TIP 역산" if "TIPS10" in proxy_used else "TIPS"
    stress_masks = [
        ("all", "전체 주간 (기준)", pd.Series(True, index=w_all.index)),
        ("spy_crash", "주식 급락 주간 (SPY ≤ -1.5%)", w_all["SPY"] <= -0.015 if "SPY" in w_all else pd.Series(False, index=w_all.index)),
        ("vix_high", "공포장 (VIX ≥ 25)", w_lvl_all["VIX"] >= 25.0 if "VIX" in w_lvl_all else pd.Series(False, index=w_all.index)),
        ("tips_up", f"실질금리 급등 ({tips_tag} ≥ +10bp)", w_all["TIPS10"] >= 0.10 if "TIPS10" in w_all else pd.Series(False, index=w_all.index)),
        ("tips_dn", f"실질금리 급락 ({tips_tag} ≤ -10bp)", w_all["TIPS10"] <= -0.10 if "TIPS10" in w_all else pd.Series(False, index=w_all.index)),
    ]
    stress_rows_html = []
    stress_summary: dict = {}
    for skey, lbl, mask in stress_masks:
        sub = w_all[mask.fillna(False)]
        cnt = len(sub)
        if cnt < 5:
            stress_rows_html.append(f"<tr><td>{lbl} ({cnt}주)</td><td colspan='4' class='muted'>표본 부족</td></tr>")
            continue
        g_usd = float((np.exp(sub["GLD"]) - 1.0).mean() * 100.0)
        g_krw = float((np.exp(sub["GLD_KRW"]) - 1.0).mean() * 100.0) if "GLD_KRW" in sub else np.nan
        tlt_m = float((np.exp(sub["TLT"]) - 1.0).mean() * 100.0) if "TLT" in sub else np.nan
        r_spy, p_spy, _ = safe_pearson(sub["GLD"], sub["SPY"]) if "SPY" in sub else (None, None, 0)

        if skey == "spy_crash":
            stress_summary["spy_crash_cnt"] = cnt
            stress_summary["spy_crash_usd"] = g_usd
            stress_summary["spy_crash_krw"] = None if pd.isna(g_krw) else g_krw

        def fmt_ret(v: float) -> str:
            if pd.isna(v):
                return "<td class='muted'>-</td>"
            c = "pos" if v > 0 else ("danger" if v < 0 else "muted")
            return f"<td class='{c}'>{v:+.2f}%</td>"

        stress_rows_html.append(
            f"<tr><td><b>{lbl}</b> <span class='muted'>({cnt}주)</span></td>"
            f"{fmt_ret(g_usd)}{fmt_ret(g_krw)}{fmt_ret(tlt_m)}{fmt_corr_cell(r_spy, p_spy)}</tr>"
        )

    isa_factors = [
        ("TIPS10", get_display_name("TIPS10", "10Y TIPS 실질금리", proxy_used)),
        ("DXY", "달러 인덱스 (DXY)"),
        ("US10Y", get_display_name("US10Y", "10Y 명목금리", proxy_used)),
        ("HY_OAS", get_display_name("HY_OAS", "HY 스프레드", proxy_used)),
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
        f"* <b>한투 ISA (SOL 국제금 · 환노출) 진단:</b> 최근 60일 KRW-DXY 상관계수 <b>{fmt_val(krw_dxy_60)}</b> "
        f"(1년 주간 <b>{fmt_val(krw_dxy_1y)}</b>) → {krw_state}."
    )

    r_tips_1y = score_map.get("TIPS10", {}).get("r1y")
    r_dxy_1y = score_map.get("DXY", {}).get("r1y")
    r2_2y_val = (ols_2y["r2"] * 100.0) if ols_2y else 0.0

    if r_tips_1y is not None and r_tips_1y <= -0.40 and r2_2y_val >= 35.0:
        regime_pill = "<span class='pill blue'>레짐 진단: 전통 실질금리·달러 공식 우세</span>"
    elif r_tips_1y is not None and r_tips_1y > -0.15:
        regime_pill = "<span class='pill gold'>레짐 진단: 금리 탈동조화 · 구조적 수급 주도</span>"
    else:
        regime_pill = "<span class='pill warn'>레짐 진단: 전통 금리 ↔ 구조적 수급 줄다리기</span>"

    last_dt = daily_df.index[-1]
    last_date_str = last_dt.strftime("%Y-%m-%d")
    last_gld = float(daily_df["GLD"].iloc[-1])
    last_dxy = float(daily_df["DXY"].dropna().iloc[-1]) if "DXY" in daily_df and not daily_df["DXY"].dropna().empty else np.nan
    last_krw = float(daily_df["USDKRW"].dropna().iloc[-1]) if "USDKRW" in daily_df and not daily_df["USDKRW"].dropna().empty else np.nan

    if "TIPS10" in daily_df and "TIPS10" not in proxy_used and not daily_df["TIPS10"].dropna().empty:
        rate_pill = f"<span class='pill'>10Y TIPS: {float(daily_df['TIPS10'].dropna().iloc[-1]):.2f}%</span>"
    elif "US10Y" in daily_df and not daily_df["US10Y"].dropna().empty:
        rate_pill = f"<span class='pill'>US 10Y: {float(daily_df['US10Y'].dropna().iloc[-1]):.2f}%</span>"
    else:
        rate_pill = ""

    if fred_ok_cnt >= 5:
        src_pill = "<span class='pill ok'>소스: FRED 공식</span>"
        src_tag = "데이터: FRED 공식 + yfinance"
        proxy_note = ""
    else:
        src_pill = "<span class='pill blue'>소스: 시장 ETF 프록시 복구</span>"
        src_tag = "데이터: 시장 ETF 프록시 + yfinance"
        proxy_note = " (FRED 서버 응답 지연으로 금리·물가·신용 지표는 ^TNX·TIP·IEF·HYG 시장 듀레이션 역산 프록시로 자동 대체되었습니다.)"

    corr_pill_cls = "ok" if (r_tips_1y is not None and r_tips_1y < -0.3) else "warn"
    top_pills = "".join([
        regime_pill,
        src_pill,
        f"<span class='pill'>GLD: ${last_gld:,.2f}</span>",
        rate_pill,
        f"<span class='pill'>DXY: {last_dxy:.2f}</span>" if pd.notna(last_dxy) else "",
        f"<span class='pill'>USD/KRW: {last_krw:,.1f}</span>" if pd.notna(last_krw) else "",
        f"<span class='pill {corr_pill_cls}'>1Y 상관(TIPS / DXY): {fmt_val(r_tips_1y)} / {fmt_val(r_dxy_1y)}</span>",
    ])

    now_str = datetime.now(TZ_KR).strftime("%Y-%m-%d %H:%M KST")
    sample_span = f"{OLD_REGIME_START} ~ {last_date_str}"
    gap_str = f"{gap_payload['gap_pct']:+.1f}%"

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
        .replace("__GAP_PCT__", gap_str)
        .replace("__TRAIN_R2__", str(gap_payload["train_r2"]))
        .replace("__LAG_ROWS__", "".join(lag_rows_html))
        .replace("__STRESS_ROWS__", "".join(stress_rows_html))
        .replace("__ISA_ROWS__", "".join(isa_rows_html))
        .replace("__KRW_NOTE__", krw_note)
        .replace("__ROLL_JSON__", json.dumps(roll_payload))
        .replace("__GAP_JSON__", json.dumps(gap_payload))
    )

    briefing_html = build_briefing_html({
        "last_date": last_date_str,
        "now_str": now_str,
        "src_tag": src_tag,
        "score_map": score_map,
        "ols_old": ols_old,
        "ols_new": ols_new,
        "ols_2y": ols_2y,
        "gap_payload": gap_payload,
        "lag_info": lag_info,
        "stress_summary": stress_summary,
        "krw_dxy_60": krw_dxy_60,
        "krw_dxy_1y": krw_dxy_1y,
    })

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    OUT_BRIEFING_HTML.write_text(briefing_html, encoding="utf-8")
    print(f"[4/4] 완료! 대시보드={OUT_HTML} | 자동브리핑={OUT_BRIEFING_HTML} | 구조적 괴리={gap_str}")


if __name__ == "__main__":
    main()
