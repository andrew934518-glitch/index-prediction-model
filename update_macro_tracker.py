import datetime as dt
import html
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import StringIO

import pandas as pd
import requests

KST = dt.timezone(dt.timedelta(hours=9))
UTC = dt.timezone.utc

# 11대 핵심 미국 거시 지표 정의
INDICATORS = [
    {
        "key": "core_pce_mom",
        "name": "미국 Core PCE (MoM)",
        "code": "PCEPILFE",
        "category": "물가",
        "cat_group": "inflation",
        "fred_id": "PCEPILFE",
        "fred_transform": "mom_pct",
        "unit": "%",
        "decimals": 2,
        "signed": True,
        "tv_include": [r"core\s+pce\s+price\s+index\s+mom"],
        "tv_exclude": [r"yoy", r"qoq", r"annual"],
    },
    {
        "key": "core_pce_yoy",
        "name": "미국 Core PCE (YoY)",
        "code": "PCEPILFE",
        "category": "물가",
        "cat_group": "inflation",
        "fred_id": "PCEPILFE",
        "fred_transform": "yoy_pct",
        "unit": "%",
        "decimals": 2,
        "signed": False,
        "tv_include": [r"core\s+pce\s+price\s+index\s+yoy"],
        "tv_exclude": [r"mom", r"qoq"],
    },
    {
        "key": "core_cpi_yoy",
        "name": "미국 Core CPI (YoY)",
        "code": "CPILFESL",
        "category": "물가",
        "cat_group": "inflation",
        "fred_id": "CPILFESL",
        "fred_transform": "yoy_pct",
        "unit": "%",
        "decimals": 2,
        "signed": False,
        "tv_include": [r"core\s+inflation\s+rate\s+yoy", r"core\s+cpi\s+yoy"],
        "tv_exclude": [r"mom", r"qoq", r"ex\s+shelter"],
    },
    {
        "key": "nfp",
        "name": "미국 비농업고용 (NFP)",
        "code": "PAYEMS",
        "category": "고용",
        "cat_group": "labor",
        "fred_id": "PAYEMS",
        "fred_transform": "mom_diff_k",
        "unit": "K",
        "decimals": 0,
        "signed": True,
        "tv_include": [r"non\s*farm\s+payrolls"],
        "tv_exclude": [r"private", r"manufacturing", r"government", r"adp"],
    },
    {
        "key": "unemployment",
        "name": "미국 실업률 (Unemployment)",
        "code": "UNRATE",
        "category": "고용",
        "cat_group": "labor",
        "fred_id": "UNRATE",
        "fred_transform": "level",
        "unit": "%",
        "decimals": 1,
        "signed": False,
        "tv_include": [r"unemployment\s+rate"],
        "tv_exclude": [r"u-?6", r"youth", r"initial"],
    },
    {
        "key": "icsa",
        "name": "신규 실업수당 청구 (주간)",
        "code": "ICSA",
        "category": "고용",
        "cat_group": "labor",
        "fred_id": "ICSA",
        "fred_transform": "level_k",
        "unit": "K",
        "decimals": 0,
        "signed": False,
        "tv_include": [r"initial\s+jobless\s+claims"],
        "tv_exclude": [r"4-?week", r"continuing"],
    },
    {
        "key": "ahe_yoy",
        "name": "시간당 평균임금 (YoY)",
        "code": "CES0500000003",
        "category": "임금",
        "cat_group": "labor",
        "fred_id": "CES0500000003",
        "fred_transform": "yoy_pct",
        "unit": "%",
        "decimals": 2,
        "signed": False,
        "tv_include": [r"average\s+hourly\s+earnings\s+yoy"],
        "tv_exclude": [r"mom"],
    },
    {
        "key": "retail_sales_mom",
        "name": "미국 소매판매 (MoM)",
        "code": "RSXFS",
        "category": "소비",
        "cat_group": "growth",
        "fred_id": "RSXFS",
        "fred_transform": "mom_pct",
        "unit": "%",
        "decimals": 2,
        "signed": True,
        "tv_include": [r"retail\s+sales\s+mom"],
        "tv_exclude": [r"ex\s+autos", r"ex\s+gas", r"control", r"yoy", r"core"],
    },
    {
        "key": "ism_mfg",
        "name": "ISM 제조업 PMI",
        "code": "ISM-MFG",
        "category": "경기",
        "cat_group": "growth",
        "fred_id": None,
        "fred_transform": None,
        "unit": "",
        "decimals": 1,
        "signed": False,
        "tv_include": [r"ism\s+manufacturing\s+pmi"],
        "tv_exclude": [r"prices", r"employment", r"new\s+orders", r"s&p"],
    },
    {
        "key": "ism_svc",
        "name": "ISM 서비스업 PMI",
        "code": "ISM-SVC",
        "category": "경기",
        "cat_group": "growth",
        "fred_id": None,
        "fred_transform": None,
        "unit": "",
        "decimals": 1,
        "signed": False,
        "tv_include": [r"ism\s+services\s+pmi", r"ism\s+non-?manufacturing\s+pmi"],
        "tv_exclude": [r"prices", r"employment", r"new\s+orders", r"business\s+activity", r"s&p"],
    },
    {
        "key": "gdpnow",
        "name": "애틀랜타 연은 GDPNow",
        "code": "GDPNOW",
        "category": "성장",
        "cat_group": "growth",
        "fred_id": "GDPNOW",
        "fred_transform": "gdpnow",
        "unit": "%",
        "decimals": 1,
        "signed": True,
        "tv_include": [],
        "tv_exclude": [],
    },
]

HEADERS_WEB = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}


def fetch_fred_series(series_id: str, api_key: str = ""):
    """FRED 공식 API 우선 조회, 실패 시 공개 CSV 폴백."""
    if api_key:
        try:
            url = "https://api.stlouisfed.org/fred/series/observations"
            params = {
                "series_id": series_id,
                "api_key": api_key,
                "file_type": "json",
                "sort_order": "asc",
                "observation_start": "2020-01-01",
            }
            resp = requests.get(url, params=params, headers=HEADERS_WEB, timeout=10)
            resp.raise_for_status()
            obs = resp.json().get("observations", [])
            dates, vals = [], []
            for row in obs:
                v = row.get("value", ".")
                if v in ("", ".", None):
                    continue
                try:
                    vals.append(float(v))
                    dates.append(pd.Timestamp(row["date"]))
                except (ValueError, TypeError):
                    continue
            if vals:
                s = pd.Series(vals, index=pd.DatetimeIndex(dates)).sort_index()
                s = s[~s.index.duplicated(keep="last")]
                return s, "API"
        except Exception as exc:
            print(f"[WARN] FRED API {series_id} failed: {exc}")

    try:
        csv_url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        resp = requests.get(csv_url, headers=HEADERS_WEB, timeout=10)
        resp.raise_for_status()
        df = pd.read_csv(StringIO(resp.text))
        if df.shape[1] >= 2:
            date_col, val_col = df.columns[0], df.columns[1]
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
            df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
            df = df.dropna(subset=[date_col, val_col]).sort_values(date_col)
            df = df.drop_duplicates(subset=[date_col], keep="last")
            s = pd.Series(df[val_col].values, index=pd.DatetimeIndex(df[date_col]))
            if not s.empty:
                return s, "CSV"
    except Exception as exc:
        print(f"[WARN] FRED CSV {series_id} failed: {exc}")

    return None, "FAIL"


def fetch_fred_last_updated(series_id: str, api_key: str = ""):
    """FRED API 시리즈 메타데이터에서 실제 최종 업데이트 날짜(YYYY-MM-DD) 조회."""
    if not api_key:
        return None
    try:
        url = "https://api.stlouisfed.org/fred/series"
        params = {"series_id": series_id, "api_key": api_key, "file_type": "json"}
        resp = requests.get(url, params=params, headers=HEADERS_WEB, timeout=8)
        resp.raise_for_status()
        seriess = resp.json().get("seriess", [])
        if seriess:
            raw = str(seriess[0].get("last_updated", "")).strip()
            m = re.match(r"(\d{4}-\d{2}-\d{2})", raw)
            if m:
                return dt.date.fromisoformat(m.group(1))
    except Exception as exc:
        print(f"[WARN] FRED metadata {series_id} failed: {exc}")
    return None


def _parse_en_date(date_str: str, ref_date: dt.date):
    """'December 23, 2026', 'Jan. 4, 2027', 'January 4' 형태 파싱."""
    cleaned = re.sub(r"\.", "", date_str).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    for fmt in ("%B %d, %Y", "%b %d, %Y"):
        try:
            return dt.datetime.strptime(cleaned, fmt).date()
        except ValueError:
            pass
    for fmt in ("%B %d", "%b %d"):
        try:
            parsed = dt.datetime.strptime(cleaned, fmt).date()
            year = ref_date.year
            if parsed.month < ref_date.month - 6:
                year += 1
            elif parsed.month > ref_date.month + 6:
                year -= 1
            return parsed.replace(year=year)
        except ValueError:
            pass
    return None


def fetch_atlanta_gdpnow():
    """애틀랜타 연은 GDPNow 공식 페이지에서 최신 추정치·갱신일·직전 추정치·다음 발표일 파싱."""
    url = "https://www.atlantafed.org/cqer/research/gdpnow"
    try:
        resp = requests.get(url, headers=HEADERS_WEB, timeout=10)
        resp.raise_for_status()
        raw_html = resp.text
        no_script = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw_html, flags=re.S | re.I)
        text = html.unescape(re.sub(r"<[^>]+>", " ", no_script))
        text = re.sub(r"\s+", " ", text).strip()

        today = dt.datetime.now(KST).date()
        result = {}

        # 1) 최신 추정치 + 업데이트 날짜
        m_latest = re.search(
            r"Latest\s+estimate\s*:\s*([+-]?\d+(?:\.\d+)?)\s*(?:percent|%)\s*[—–\-]\s*([A-Za-z]+\.?\s+\d{1,2}(?:,\s*\d{4})?)",
            text,
            flags=re.I,
        )
        if m_latest:
            result["latest"] = float(m_latest.group(1))
            result["release_date"] = _parse_en_date(m_latest.group(2), today)

        # 2) 대상 분기 (예: fourth quarter of 2026 / Q4 2026 / 2026:Q4)
        q_map = {"first": 1, "second": 2, "third": 3, "fourth": 4}
        m_q_word = re.search(
            r"(first|second|third|fourth)\s+quarter\s+of\s+(\d{4})",
            text,
            flags=re.I,
        )
        if m_q_word:
            q_num = q_map[m_q_word.group(1).lower()]
            result["quarter"] = f"{m_q_word.group(2)} Q{q_num}"
        else:
            m_q_code = re.search(r"(?:Q([1-4])\s+(\d{4})|(\d{4})\s*:?\s*Q([1-4]))", text)
            if m_q_code:
                if m_q_code.group(1):
                    result["quarter"] = f"{m_q_code.group(2)} Q{m_q_code.group(1)}"
                else:
                    result["quarter"] = f"{m_q_code.group(3)} Q{m_q_code.group(4)}"

        # 3) 본문에서 최신치·직전 추정치 보강 (예: is 0.8 percent on December 23, down from 1.5 percent on December 17)
        m_body = re.search(
            r"is\s+([+-]?\d+(?:\.\d+)?)\s*(?:percent|%)\s+on\s+([A-Za-z]+\.?\s+\d{1,2}(?:,\s*\d{4})?)"
            r"(?:,\s*(?:up|down|unchanged)\s+from\s+([+-]?\d+(?:\.\d+)?)\s*(?:percent|%))?",
            text,
            flags=re.I,
        )
        if m_body:
            if "latest" not in result:
                result["latest"] = float(m_body.group(1))
            if not result.get("release_date"):
                result["release_date"] = _parse_en_date(m_body.group(2), today)
            if m_body.group(3) is not None:
                result["prev"] = float(m_body.group(3))
                result["prev_basis"] = "직전추정비"

        if "prev" not in result:
            m_prev = re.search(
                r"(?:up|down|unchanged)\s+from\s+([+-]?\d+(?:\.\d+)?)\s*(?:percent|%)",
                text,
                flags=re.I,
            )
            if m_prev:
                result["prev"] = float(m_prev.group(1))
                result["prev_basis"] = "직전추정비"

        # 4) 다음 업데이트 예정일 (예: The next GDPNow update is Monday, January 4, 2027.)
        m_next = re.search(
            r"next\s+GDPNow\s+update\s+is\s+(?:[A-Za-z]+,\s+)?([A-Za-z]+\.?\s+\d{1,2}(?:,\s*\d{4})?)",
            text,
            flags=re.I,
        )
        if not m_next:
            m_next = re.search(
                r"Next\s+update\s*:?\s*(?:[A-Za-z]+,\s+)?([A-Za-z]+\.?\s+\d{1,2}(?:,\s*\d{4})?)",
                text,
                flags=re.I,
            )
        if m_next:
            ref_next = result.get("release_date") or today
            result["next_date"] = _parse_en_date(m_next.group(1), ref_next)

        if result.get("latest") is not None:
            print(
                f"[GDPNOW] Atlanta Fed parsed: quarter={result.get('quarter')}, "
                f"latest={result.get('latest')}, prev={result.get('prev')}, "
                f"rel={result.get('release_date')}, next={result.get('next_date')}"
            )
            return result
    except Exception as exc:
        print(f"[WARN] Atlanta Fed GDPNow scrape failed (fallback to FRED): {exc}")
    return None


def _fmt_month_label(ts: pd.Timestamp) -> str:
    mon = ts.strftime("%b")
    dot = "" if mon == "May" else "."
    return f"{mon}{dot} {ts.year}"


def _fmt_quarter_label(ts: pd.Timestamp) -> str:
    q = (ts.month - 1) // 3 + 1
    return f"{ts.year} Q{q}"


def compute_fred_metric(s: pd.Series, transform: str):
    """FRED 시계열에서 최신치 · 직전치 · 기준기간 문자열 계산."""
    if s is None or s.empty:
        return None
    s = s.dropna().sort_index()
    s = s[~s.index.duplicated(keep="last")]
    n = len(s)
    latest_dt = s.index[-1]

    if transform == "mom_pct" and n >= 3:
        pct = s.pct_change() * 100.0
        latest = float(pct.iloc[-1])
        prev = float(pct.iloc[-2])
        period = _fmt_month_label(latest_dt)
    elif transform == "yoy_pct" and n >= 14:
        pct = s.pct_change(12) * 100.0
        latest = float(pct.iloc[-1])
        prev = float(pct.iloc[-2])
        period = _fmt_month_label(latest_dt)
    elif transform == "mom_diff_k" and n >= 3:
        diff = s.diff()
        latest = float(diff.iloc[-1])
        prev = float(diff.iloc[-2])
        period = _fmt_month_label(latest_dt)
    elif transform == "level_k" and n >= 2:
        latest = float(s.iloc[-1]) / 1000.0
        prev = float(s.iloc[-2]) / 1000.0
        mon = latest_dt.strftime("%b")
        dot = "" if mon == "May" else "."
        period = f"w/o {mon}{dot} {latest_dt.day}, {latest_dt.year}"
    elif transform == "gdpnow" and n >= 2:
        latest = float(s.iloc[-1])
        prev = float(s.iloc[-2])
        period = _fmt_quarter_label(latest_dt)
    elif transform == "level" and n >= 2:
        latest = float(s.iloc[-1])
        prev = float(s.iloc[-2])
        if latest_dt.day != 1:
            period = latest_dt.strftime("%Y-%m-%d")
        else:
            period = _fmt_month_label(latest_dt)
    else:
        return None

    return {
        "latest": latest,
        "prev": prev,
        "period": period,
        "obs_date": latest_dt.date(),
    }


def fetch_tradingview_calendar():
    """TradingView 미국 경제 캘린더 JSON 조회 (-60일 ~ +45일)."""
    now_utc = dt.datetime.now(UTC)
    dt_from = (now_utc - dt.timedelta(days=60)).strftime("%Y-%m-%dT00:00:00.000Z")
    dt_to = (now_utc + dt.timedelta(days=45)).strftime("%Y-%m-%dT23:59:59.000Z")
    url = "https://economic-calendar.tradingview.com/events"
    params = {"from": dt_from, "to": dt_to, "countries": "US"}
    headers = {
        **HEADERS_WEB,
        "Origin": "https://www.tradingview.com",
        "Referer": "https://www.tradingview.com/",
        "Accept": "application/json",
    }
    try:
        resp = requests.get(url, params=params, headers=headers, timeout=12)
        resp.raise_for_status()
        payload = resp.json()
        events = payload.get("result", [])
        if isinstance(events, list):
            return events, True
    except Exception as exc:
        print(f"[WARN] TradingView calendar fetch failed: {exc}")
    return [], False


def _parse_iso_utc(raw: str):
    if not raw:
        return None
    try:
        txt = raw.replace("Z", "+00:00")
        d = dt.datetime.fromisoformat(txt)
        if d.tzinfo is None:
            d = d.replace(tzinfo=UTC)
        return d.astimezone(UTC)
    except Exception:
        return None


def match_tv_events(events: list, cfg: dict):
    """지표 정규식에 일치하는 직전 확정 이벤트와 차기 예정 이벤트 추출."""
    includes = [re.compile(p, re.I) for p in cfg.get("tv_include", [])]
    excludes = [re.compile(p, re.I) for p in cfg.get("tv_exclude", [])]
    if not includes:
        return None, None

    now_utc = dt.datetime.now(UTC)
    past_list = []
    future_list = []

    for ev in events:
        title = f"{ev.get('title', '')} {ev.get('indicator', '')}".strip()
        if not any(rx.search(title) for rx in includes):
            continue
        if any(rx.search(title) for rx in excludes):
            continue

        ev_dt = _parse_iso_utc(ev.get("date", ""))
        if ev_dt is None:
            continue

        actual = to_float(ev.get("actual"))
        if actual is not None and ev_dt <= now_utc + dt.timedelta(hours=6):
            past_list.append((ev_dt, ev))
        elif ev_dt > now_utc - dt.timedelta(minutes=30):
            future_list.append((ev_dt, ev))

    past_list.sort(key=lambda x: x[0])
    future_list.sort(key=lambda x: x[0])

    latest_past = past_list[-1] if past_list else None
    next_up = future_list[0] if future_list else None
    return latest_past, next_up


def to_float(val):
    if val is None or val == "":
        return None
    if isinstance(val, (int, float)):
        return float(val)
    try:
        cleaned = str(val).replace(",", "").replace("%", "").strip()
        return float(cleaned)
    except (ValueError, TypeError):
        return None


def normalize_tv_values(actual, forecast, previous, target_unit: str):
    """K 단위 지표(NFP, ICSA)가 원단위(예: 181000)로 들어오면 천 단위로 정규화."""
    vals = [actual, forecast, previous]
    if target_unit == "K":
        numeric = [abs(v) for v in vals if v is not None]
        if numeric and max(numeric) >= 2500:
            vals = [v / 1000.0 if v is not None else None for v in vals]
    return vals[0], vals[1], vals[2]


def fmt_val(val, unit: str, decimals: int, signed: bool = False) -> str:
    if val is None:
        return "–"
    if abs(val) < (0.5 * (10 ** -decimals)):
        val = 0.0
    sign_prefix = "+" if (signed and val > 0) else ""
    num_str = f"{sign_prefix}{val:.{decimals}f}"
    return f"{num_str}{unit}"


def fmt_diff(diff: float, unit: str, decimals: int) -> str:
    diff_unit = "%p" if unit == "%" else ("K" if unit == "K" else "pt")
    if abs(diff) < (0.5 * (10 ** -decimals)):
        diff = 0.0
    sign = "+" if diff > 0 else ""
    return f"{sign}{diff:.{decimals}f}{diff_unit}"


def _tv_period_fallback(ev: dict, ev_dt: dt.datetime, key: str) -> str:
    rel_kst = ev_dt.astimezone(KST)
    rel_mmdd = rel_kst.strftime("%m-%d")
    raw_period = str(ev.get("period", "")).strip()
    if raw_period:
        m_mon = re.match(r"^([A-Za-z]{3,9})(?:\s+(\d{4}))?$", raw_period)
        if m_mon:
            mon_txt = m_mon.group(1)[:3].title()
            yr = m_mon.group(2)
            if not yr:
                yr = str(rel_kst.year - 1 if (rel_kst.month == 1 and mon_txt == "Dec") else rel_kst.year)
            dot = "" if mon_txt == "May" else "."
            return f"{mon_txt}{dot} {yr} ({rel_mmdd})"
        return f"{raw_period} ({rel_mmdd})"
    if key == "icsa":
        ref_dt = (rel_kst - dt.timedelta(days=5)).date()
        mon = ref_dt.strftime("%b")
        dot = "" if mon == "May" else "."
        return f"w/o {mon}{dot} {ref_dt.day}, {ref_dt.year} ({rel_mmdd})"
    prev_m = (rel_kst.replace(day=1) - dt.timedelta(days=1))
    mon = prev_m.strftime("%b")
    dot = "" if mon == "May" else "."
    return f"{mon}{dot} {prev_m.year} ({rel_mmdd})"


def build_rows(fred_data: dict, tv_events: list, gdpnow_web: dict, gdpnow_fred_updated):
    rows = []
    upcoming_items = []

    for cfg in INDICATORS:
        key = cfg["key"]
        unit = cfg["unit"]
        decimals = cfg["decimals"]
        signed = cfg["signed"]

        fred_metric = None
        if cfg["fred_id"] and cfg["fred_id"] in fred_data:
            fred_metric = compute_fred_metric(fred_data[cfg["fred_id"]], cfg["fred_transform"])

        latest_tv, next_tv = match_tv_events(tv_events, cfg)

        # --- 특수 처리: 애틀랜타 연은 GDPNow ---
        if key == "gdpnow":
            quarter = None
            latest = None
            prev = None
            rel_date = None
            next_date = None
            basis_label = "전기비"

            if fred_metric:
                quarter = fred_metric["period"]
                latest = fred_metric["latest"]
                prev = fred_metric["prev"]

            if gdpnow_fred_updated:
                rel_date = gdpnow_fred_updated

            if gdpnow_web:
                if gdpnow_web.get("quarter"):
                    quarter = gdpnow_web["quarter"]
                if gdpnow_web.get("latest") is not None:
                    latest = gdpnow_web["latest"]
                if gdpnow_web.get("prev") is not None:
                    prev = gdpnow_web["prev"]
                    basis_label = gdpnow_web.get("prev_basis", "직전추정비")
                if gdpnow_web.get("release_date"):
                    rel_date = gdpnow_web["release_date"]
                if gdpnow_web.get("next_date"):
                    next_date = gdpnow_web["next_date"]

            if quarter and rel_date:
                period_str = f"{quarter} ({rel_date.strftime('%m-%d')})"
            elif quarter:
                period_str = quarter
            elif rel_date:
                period_str = rel_date.strftime("%Y-%m-%d")
            else:
                period_str = "–"

            next_release_str = next_date.strftime("%m.%d") if next_date else "–"

            diff = (latest - prev) if (latest is not None and prev is not None) else None
            tol = 0.5 * (10 ** -decimals)
            if diff is None:
                surp_dir, surp_text, surp_sub = "none", "–", ""
            elif abs(diff) <= tol:
                surp_dir, surp_text, surp_sub = "inline", "● 유지", basis_label
            elif diff > 0:
                surp_dir, surp_text, surp_sub = "up", f"▲ {fmt_diff(diff, unit, decimals)}", basis_label
            else:
                surp_dir, surp_text, surp_sub = "down", f"▼ {fmt_diff(diff, unit, decimals)}", basis_label

            rows.append(
                {
                    "key": key,
                    "name": cfg["name"],
                    "code": cfg["code"],
                    "category": cfg["category"],
                    "cat_group": cfg["cat_group"],
                    "period": period_str,
                    "prev_str": fmt_val(prev, unit, decimals, signed=signed),
                    "cons_str": "모델추정",
                    "latest_str": fmt_val(latest, unit, decimals, signed=signed),
                    "surp_dir": surp_dir,
                    "surp_text": surp_text,
                    "surp_sub": surp_sub,
                    "next_release": next_release_str,
                    "latest_val": latest,
                    "prev_val": prev,
                    "cons_val": None,
                }
            )
            continue

        # --- 일반 10대 지표 (TradingView + FRED 하이브리드) ---
        tv_actual = tv_forecast = tv_prev = None
        tv_rel_dt = None
        tv_ev = None
        if latest_tv:
            tv_rel_dt, tv_ev = latest_tv
            tv_actual, tv_forecast, tv_prev = normalize_tv_values(
                to_float(tv_ev.get("actual")),
                to_float(tv_ev.get("forecast")),
                to_float(tv_ev.get("previous")),
                unit,
            )

        # TradingView 최신 확정치 우선, 없으면 FRED 폴백 (단, FRED가 더 최신이면 FRED 활용)
        latest = tv_actual if tv_actual is not None else (fred_metric["latest"] if fred_metric else None)
        prev = tv_prev if tv_prev is not None else (fred_metric["prev"] if fred_metric else None)
        cons = tv_forecast

        # 기준월 / 발표일 문자열
        if fred_metric and tv_rel_dt is not None:
            rel_kst = tv_rel_dt.astimezone(KST)
            # FRED 관측월과 TV 발표일이 합리적 범위(65일 이내)면 FRED 기준월 + TV 발표일 결합
            if abs((rel_kst.date() - fred_metric["obs_date"]).days) <= 65:
                period_str = f"{fred_metric['period']} ({rel_kst.strftime('%m-%d')})"
            else:
                period_str = _tv_period_fallback(tv_ev, tv_rel_dt, key)
        elif tv_rel_dt is not None:
            period_str = _tv_period_fallback(tv_ev, tv_rel_dt, key)
        elif fred_metric:
            period_str = fred_metric["period"]
        else:
            period_str = "–"

        # 서프라이즈 계산 (컨센서스 우선, 없으면 직전치 대비)
        tol = 0.5 * (10 ** -decimals)
        if latest is not None and cons is not None:
            diff = latest - cons
            sub_lbl = "vs 예상"
            if abs(diff) <= tol:
                surp_dir, surp_text = "inline", "● 부합"
            elif diff > 0:
                surp_dir, surp_text = "up", f"▲ {fmt_diff(diff, unit, decimals)}"
            else:
                surp_dir, surp_text = "down", f"▼ {fmt_diff(diff, unit, decimals)}"
            surp_sub = sub_lbl
        elif latest is not None and prev is not None:
            diff = latest - prev
            sub_lbl = "전기비"
            if abs(diff) <= tol:
                surp_dir, surp_text = "inline", "● 유지"
            elif diff > 0:
                surp_dir, surp_text = "up", f"▲ {fmt_diff(diff, unit, decimals)}"
            else:
                surp_dir, surp_text = "down", f"▼ {fmt_diff(diff, unit, decimals)}"
            surp_sub = sub_lbl
        else:
            surp_dir, surp_text, surp_sub = "none", "–", ""

        # 다음 발표 일정
        next_release_str = "–"
        if next_tv:
            next_dt, next_ev = next_tv
            next_kst = next_dt.astimezone(KST)
            _, next_fc, _ = normalize_tv_values(
                None,
                to_float(next_ev.get("forecast")),
                to_float(next_ev.get("previous")),
                unit,
            )
            mmdd = next_kst.strftime("%m.%d")
            if next_fc is not None:
                fc_str = fmt_val(next_fc, unit, decimals, signed=signed)
                next_release_str = f"{mmdd} (예상 {fc_str})"
                upcoming_items.append(
                    {
                        "dt": next_kst,
                        "time_str": next_kst.strftime("%m.%d %H:%M"),
                        "name": cfg["name"].replace("미국 ", ""),
                        "fc_str": fc_str,
                    }
                )
            else:
                next_release_str = mmdd
                upcoming_items.append(
                    {
                        "dt": next_kst,
                        "time_str": next_kst.strftime("%m.%d %H:%M"),
                        "name": cfg["name"].replace("미국 ", ""),
                        "fc_str": None,
                    }
                )

        rows.append(
            {
                "key": key,
                "name": cfg["name"],
                "code": cfg["code"],
                "category": cfg["category"],
                "cat_group": cfg["cat_group"],
                "period": period_str,
                "prev_str": fmt_val(prev, unit, decimals, signed=signed),
                "cons_str": fmt_val(cons, unit, decimals, signed=signed),
                "latest_str": fmt_val(latest, unit, decimals, signed=signed),
                "surp_dir": surp_dir,
                "surp_text": surp_text,
                "surp_sub": surp_sub,
                "next_release": next_release_str,
                "latest_val": latest,
                "prev_val": prev,
                "cons_val": cons,
            }
        )

    # 다가오는 발표 바 중복 시각·지표 정리 후 최대 4개 선택
    upcoming_items.sort(key=lambda x: x["dt"])
    dedup_up = []
    seen_labels = set()
    for item in upcoming_items:
        label_key = (item["time_str"], item["name"])
        if label_key in seen_labels:
            continue
        seen_labels.add(label_key)
        dedup_up.append(item)
        if len(dedup_up) >= 4:
            break

    return rows, dedup_up


def build_html(rows: list, upcoming: list, meta: dict) -> str:
    updated_str = meta["updated_kst"]
    fred_ok = meta["fred_ok"]
    fred_total = meta["fred_total"]
    fred_mode = meta["fred_mode"]
    tv_ok = meta["tv_ok"]
    gdpnow_src = meta.get("gdpnow_src", "FRED")

    # 다가오는 발표 HTML
    up_chips = []
    for item in upcoming:
        fc_part = f" · 예상 {html.escape(item['fc_str'])}" if item["fc_str"] else ""
        up_chips.append(
            f"<span class='up-item'>"
            f"<span class='up-time'>{html.escape(item['time_str'])}</span> "
            f"<span class='up-name'>{html.escape(item['name'])}</span>"
            f"<span class='up-fc'>{fc_part}</span>"
            f"</span>"
        )
    if not up_chips:
        up_html = "<span class='up-empty'>예정된 주요 미국 거시 발표 일정을 불러오는 중입니다.</span>"
    else:
        up_html = "".join(up_chips)

    # 테이블 행 HTML
    tr_list = []
    for r in rows:
        surp_cls = f"badge-{r['surp_dir']}"
        surp_sub_html = f"<div class='surp-sub'>{html.escape(r['surp_sub'])}</div>" if r["surp_sub"] else ""
        surp_cell = (
            f"<div class='surp-wrap'>"
            f"<span class='surp-badge {surp_cls}'>{html.escape(r['surp_text'])}</span>"
            f"{surp_sub_html}"
            f"</div>"
            if r["surp_dir"] != "none"
            else "<span class='muted'>–</span>"
        )
        cons_cls = "cons-model" if r["cons_str"] == "모델추정" else "num"
        tr_list.append(
            f"<tr data-group='{html.escape(r['cat_group'])}'>"
            f"<td class='col-name'><span class='ind-name'>{html.escape(r['name'])}</span> "
            f"<span class='ind-code'>{html.escape(r['code'])}</span></td>"
            f"<td class='col-cat'><span class='cat-pill'>{html.escape(r['category'])}</span></td>"
            f"<td class='col-period'>{html.escape(r['period'])}</td>"
            f"<td class='num'>{html.escape(r['prev_str'])}</td>"
            f"<td class='{cons_cls}'>{html.escape(r['cons_str'])}</td>"
            f"<td class='num latest-val'>{html.escape(r['latest_str'])}</td>"
            f"<td class='col-surp'>{surp_cell}</td>"
            f"<td class='col-next'>{html.escape(r['next_release'])}</td>"
            f"</tr>"
        )
    rows_html = "\n".join(tr_list)

    tv_status = "컨센서스 연동 OK" if tv_ok else "컨센서스 폴백"
    source_footer = f"소스: FRED {fred_ok}/{fred_total} ({fred_mode}) · GDPNow ({gdpnow_src}) · {tv_status}"

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>미국 핵심 거시 · 물가 · 고용 트래커</title>
<style>
  :root {{
    --bg: #191919;
    --card: #202020;
    --surface: #252525;
    --border: #2e2e2e;
    --text: #ebebeb;
    --muted: #9b9b9b;
    --subtle: #6e6e6e;
    --amber: #f5b942;
    --up-fg: #f87171;
    --up-bg: rgba(248, 113, 113, 0.14);
    --down-fg: #60a5fa;
    --down-bg: rgba(96, 165, 250, 0.14);
    --in-fg: #4ade80;
    --in-bg: rgba(74, 222, 128, 0.14);
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Pretendard", "Segoe UI", Roboto, sans-serif;
    font-size: 13px;
    line-height: 1.45;
    padding: 8px;
  }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px 12px;
    width: 100%;
  }}
  .header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
    margin-bottom: 12px;
  }}
  .header-left {{
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }}
  .title {{
    font-size: 15px;
    font-weight: 700;
    letter-spacing: -0.2px;
    color: #f3f3f3;
  }}
  .filters {{
    display: inline-flex;
    gap: 5px;
    flex-wrap: wrap;
  }}
  .filter-btn {{
    background: #272727;
    color: #b5b5b5;
    border: 1px solid #353535;
    border-radius: 6px;
    padding: 3px 9px;
    font-size: 11.5px;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.15s ease;
  }}
  .filter-btn:hover {{
    background: #303030;
    color: #ffffff;
  }}
  .filter-btn.active {{
    background: #383838;
    color: #ffffff;
    border-color: #555555;
    font-weight: 600;
  }}
  .updated {{
    font-size: 11.5px;
    color: var(--muted);
    white-space: nowrap;
  }}
  .upcoming-bar {{
    display: flex;
    align-items: center;
    gap: 14px;
    flex-wrap: wrap;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 12px;
    margin-bottom: 12px;
    font-size: 12px;
  }}
  .up-label {{
    color: var(--amber);
    font-weight: 700;
    white-space: nowrap;
  }}
  .up-items {{
    display: flex;
    align-items: center;
    gap: 16px;
    flex-wrap: wrap;
    color: #d4d4d4;
  }}
  .up-item {{ white-space: nowrap; }}
  .up-time {{ color: #9ec5fe; font-variant-numeric: tabular-nums; font-weight: 600; }}
  .up-name {{ color: #e5e5e5; font-weight: 600; }}
  .up-fc {{ color: #a3a3a3; }}
  .up-empty {{ color: var(--muted); }}
  .table-wrap {{
    width: 100%;
    overflow-x: auto;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    min-width: 760px;
  }}
  thead th {{
    text-align: center;
    font-size: 11.5px;
    font-weight: 600;
    color: var(--muted);
    padding: 8px 8px 9px;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }}
  thead th:first-child {{ text-align: left; padding-left: 4px; }}
  thead th:last-child {{ text-align: right; padding-right: 4px; }}
  tbody tr {{
    border-bottom: 1px solid #282828;
    transition: background 0.12s ease;
  }}
  tbody tr:hover {{ background: #262626; }}
  tbody tr:last-child {{ border-bottom: none; }}
  tbody tr.hidden {{ display: none; }}
  td {{
    padding: 9px 8px;
    vertical-align: middle;
    text-align: center;
    white-space: nowrap;
  }}
  td.col-name {{ text-align: left; padding-left: 4px; }}
  td.col-next {{ text-align: right; padding-right: 4px; color: #bdbdbd; font-variant-numeric: tabular-nums; font-size: 12px; }}
  .ind-name {{ font-weight: 600; color: #ededed; }}
  .ind-code {{ font-size: 10.5px; color: var(--subtle); margin-left: 4px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .cat-pill {{
    display: inline-block;
    background: #2b2b2b;
    border: 1px solid #383838;
    color: #c7c7c7;
    border-radius: 5px;
    padding: 2px 7px;
    font-size: 11px;
    font-weight: 500;
  }}
  .col-period {{ color: #bdbdbd; font-size: 12px; font-variant-numeric: tabular-nums; }}
  .num {{ font-variant-numeric: tabular-nums; color: #d4d4d4; font-size: 12.5px; }}
  .latest-val {{ font-weight: 700; color: #ffffff; }}
  .cons-model {{ color: #8c8c8c; font-size: 12px; }}
  .surp-wrap {{ display: inline-flex; flex-direction: column; align-items: center; gap: 2px; }}
  .surp-badge {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 5px;
    font-size: 11.5px;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
  }}
  .badge-up {{ color: var(--up-fg); background: var(--up-bg); }}
  .badge-down {{ color: var(--down-fg); background: var(--down-bg); }}
  .badge-inline {{ color: var(--in-fg); background: var(--in-bg); }}
  .surp-sub {{ font-size: 10px; color: var(--subtle); }}
  .muted {{ color: var(--subtle); }}
  .footer {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
    margin-top: 10px;
    padding-top: 9px;
    border-top: 1px solid var(--border);
    font-size: 11px;
    color: var(--subtle);
  }}
</style>
</head>
<body>
  <div class="card">
    <div class="header">
      <div class="header-left">
        <div class="title">미국 핵심 거시 · 물가 · 고용 트래커 (FRED + 시장 컨센서스)</div>
        <div class="filters" id="filterBar">
          <button class="filter-btn active" data-filter="all">전체 ({len(rows)})</button>
          <button class="filter-btn" data-filter="inflation">물가</button>
          <button class="filter-btn" data-filter="labor">고용·임금</button>
          <button class="filter-btn" data-filter="growth">소비·경기·성장</button>
        </div>
      </div>
      <div class="updated">Updated: {html.escape(updated_str)}</div>
    </div>

    <div class="upcoming-bar">
      <span class="up-label">다가오는 발표 (KST)</span>
      <div class="up-items">{up_html}</div>
    </div>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>지표명</th>
            <th>구분</th>
            <th>기준월 / 발표</th>
            <th>이전치</th>
            <th>컨센서스</th>
            <th>최신치</th>
            <th>서프라이즈</th>
            <th>다음 발표 (예상)</th>
          </tr>
        </thead>
        <tbody id="macroBody">
          {rows_html}
        </tbody>
      </table>
    </div>

    <div class="footer">
      <div>{html.escape(source_footer)}</div>
      <div>▲ 상회(예상·전기보다 높음) · ▼ 하회 · ● 예상 부합</div>
    </div>
  </div>

  <script>
    (function() {{
      const buttons = document.querySelectorAll('#filterBar .filter-btn');
      const rows = document.querySelectorAll('#macroBody tr');
      buttons.forEach((btn) => {{
        btn.addEventListener('click', () => {{
          buttons.forEach((b) => b.classList.remove('active'));
          btn.classList.add('active');
          const target = btn.getAttribute('data-filter');
          rows.forEach((row) => {{
            const grp = row.getAttribute('data-group');
            if (target === 'all' || grp === target) {{
              row.classList.remove('hidden');
            }} else {{
              row.classList.add('hidden');
            }}
          }});
        }});
      }});
    }})();
  </script>
</body>
</html>
"""


def main():
    api_key = os.getenv("FRED_API_KEY", "").strip()
    fred_ids = sorted({c["fred_id"] for c in INDICATORS if c["fred_id"]})

    fred_data = {}
    fred_modes = []
    with ThreadPoolExecutor(max_workers=len(fred_ids) + 2) as ex:
        fut_map = {ex.submit(fetch_fred_series, sid, api_key): sid for sid in fred_ids}
        fut_tv = ex.submit(fetch_tradingview_calendar)
        fut_gdpnow = ex.submit(fetch_atlanta_gdpnow)
        fut_gdpnow_meta = ex.submit(fetch_fred_last_updated, "GDPNOW", api_key)

        for fut in as_completed(fut_map):
            sid = fut_map[fut]
            try:
                series, mode = fut.result()
                if series is not None and not series.empty:
                    fred_data[sid] = series
                    fred_modes.append(mode)
            except Exception as exc:
                print(f"[WARN] FRED worker {sid} error: {exc}")

        tv_events, tv_ok = fut_tv.result()
        gdpnow_web = fut_gdpnow.result()
        gdpnow_fred_updated = fut_gdpnow_meta.result()

    fred_ok = len(fred_data)
    fred_total = len(fred_ids)
    fred_mode = "API" if ("API" in fred_modes) else ("CSV" if fred_modes else "NONE")
    gdpnow_src = "Atlanta Fed" if gdpnow_web else ("FRED API" if gdpnow_fred_updated else "FRED")

    rows, upcoming = build_rows(fred_data, tv_events, gdpnow_web, gdpnow_fred_updated)

    now_kst = dt.datetime.now(KST)
    meta = {
        "updated_kst": now_kst.strftime("%Y-%m-%d %H:%M KST"),
        "fred_ok": fred_ok,
        "fred_total": fred_total,
        "fred_mode": fred_mode,
        "tv_ok": tv_ok,
        "gdpnow_src": gdpnow_src,
    }

    os.makedirs("docs", exist_ok=True)
    html_out = build_html(rows, upcoming, meta)
    with open("docs/macro_tracker.html", "w", encoding="utf-8") as f:
        f.write(html_out)

    json_payload = {
        "meta": meta,
        "upcoming": [
            {"time_kst": u["time_str"], "name": u["name"], "forecast": u["fc_str"]}
            for u in upcoming
        ],
        "rows": rows,
    }
    with open("macro_tracker_latest.json", "w", encoding="utf-8") as f:
        json.dump(json_payload, f, ensure_ascii=False, indent=2)

    gdp_row = next((r for r in rows if r["key"] == "gdpnow"), None)
    print(
        f"[OK] docs/macro_tracker.html generated | FRED {fred_ok}/{fred_total} ({fred_mode}) "
        f"| TV={'OK' if tv_ok else 'FALLBACK'} | GDPNow={gdp_row['period']} {gdp_row['latest_str']} (next {gdp_row['next_release']})"
    )


if __name__ == "__main__":
    main()
