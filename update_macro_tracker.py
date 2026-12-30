import datetime as dt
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
        "tv_include": [r"^non\s*farm\s+payrolls$", r"^nonfarm\s+payrolls$"],
        "tv_exclude": [r"private", r"manufacturing", r"government", r"adp", r"revision"],
    },
    {
        "key": "unrate",
        "name": "미국 실업률 (Unemployment)",
        "code": "UNRATE",
        "category": "고용",
        "cat_group": "labor",
        "fred_id": "UNRATE",
        "fred_transform": "level",
        "unit": "%",
        "decimals": 1,
        "signed": False,
        "tv_include": [r"^unemployment\s+rate$"],
        "tv_exclude": [r"u-?6", r"youth", r"long", r"state"],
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
        "tv_include": [r"^initial\s+jobless\s+claims$"],
        "tv_exclude": [r"4-?week", r"continuing", r"average"],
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
        "key": "retail_mom",
        "name": "미국 소매판매 (MoM)",
        "code": "RSXFS",
        "category": "소비",
        "cat_group": "growth",
        "fred_id": "RSXFS",
        "fred_transform": "mom_pct",
        "unit": "%",
        "decimals": 2,
        "signed": True,
        "tv_include": [r"^retail\s+sales\s+mom$"],
        "tv_exclude": [r"ex", r"core", r"control", r"yoy", r"redbook"],
    },
    {
        "key": "ism_mfg",
        "name": "ISM 제조업 PMI",
        "code": "ISM-MFG",
        "category": "경기",
        "cat_group": "growth",
        "fred_id": None,
        "fred_transform": None,
        "unit": "pt",
        "decimals": 1,
        "signed": False,
        "tv_include": [r"^ism\s+manufacturing\s+pmi$"],
        "tv_exclude": [r"price", r"employment", r"order", r"s&p", r"chicago"],
    },
    {
        "key": "ism_svc",
        "name": "ISM 서비스업 PMI",
        "code": "ISM-SVC",
        "category": "경기",
        "cat_group": "growth",
        "fred_id": None,
        "fred_transform": None,
        "unit": "pt",
        "decimals": 1,
        "signed": False,
        "tv_include": [r"^ism\s+services\s+pmi$", r"^ism\s+non-?manufacturing\s+pmi$"],
        "tv_exclude": [r"price", r"employment", r"order", r"business", r"s&p"],
    },
    {
        "key": "gdpnow",
        "name": "애틀랜타 연은 GDPNow",
        "code": "GDPNOW",
        "category": "성장",
        "cat_group": "growth",
        "fred_id": "GDPNOW",
        "fred_transform": "level",
        "unit": "%",
        "decimals": 1,
        "signed": True,
        "tv_include": [],
        "tv_exclude": [],
    },
]


def fetch_fred_series(series_id: str, api_key: str) -> pd.Series | None:
    """FRED 공식 API 우선 조회, 키가 없거나 실패하면 공개 CSV로 8초 타임아웃 폴백."""
    if api_key:
        try:
            r = requests.get(
                "https://api.stlouisfed.org/fred/series/observations",
                params={
                    "series_id": series_id,
                    "api_key": api_key,
                    "file_type": "json",
                    "sort_order": "desc",
                    "limit": 36,
                },
                timeout=8,
            )
            r.raise_for_status()
            obs = r.json().get("observations", [])
            rows = []
            for o in obs:
                val = o.get("value")
                if val in (None, "", "."):
                    continue
                rows.append((pd.Timestamp(o["date"]), float(val)))
            if rows:
                s = pd.Series({d: v for d, v in rows}).sort_index()
                return s
        except Exception as e:
            print(f"[WARN] FRED API {series_id} failed: {e}")

    try:
        r = requests.get(
            f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}",
            timeout=8,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        r.raise_for_status()
        df = pd.read_csv(StringIO(r.text))
        d_col, v_col = df.columns[0], df.columns[1]
        df[d_col] = pd.to_datetime(df[d_col], errors="coerce")
        df[v_col] = pd.to_numeric(df[v_col], errors="coerce")
        s = df.dropna().set_index(d_col)[v_col].sort_index()
        if not s.empty:
            return s.tail(36)
    except Exception as e:
        print(f"[WARN] FRED CSV {series_id} failed: {e}")
    return None


def compute_fred_metric(s: pd.Series | None, transform: str | None) -> dict | None:
    if s is None or s.empty or transform is None:
        return None
    s = s.dropna().sort_index()
    n = len(s)
    latest_dt = s.index[-1]

    try:
        if transform == "mom_pct" and n >= 3:
            latest = (s.iloc[-1] / s.iloc[-2] - 1.0) * 100.0
            prev = (s.iloc[-2] / s.iloc[-3] - 1.0) * 100.0
            period = latest_dt.strftime("%Y-%m")
        elif transform == "yoy_pct" and n >= 14:
            latest = (s.iloc[-1] / s.iloc[-13] - 1.0) * 100.0
            prev = (s.iloc[-2] / s.iloc[-14] - 1.0) * 100.0
            period = latest_dt.strftime("%Y-%m")
        elif transform == "mom_diff_k" and n >= 3:
            latest = float(s.iloc[-1] - s.iloc[-2])
            prev = float(s.iloc[-2] - s.iloc[-3])
            period = latest_dt.strftime("%Y-%m")
        elif transform == "level_k" and n >= 2:
            latest = float(s.iloc[-1])
            prev = float(s.iloc[-2])
            if max(abs(latest), abs(prev)) >= 2000:
                latest /= 1000.0
                prev /= 1000.0
            period = latest_dt.strftime("%Y-%m-%d")
        elif transform == "level" and n >= 2:
            latest = float(s.iloc[-1])
            prev = float(s.iloc[-2])
            period = latest_dt.strftime("%Y-%m-%d") if latest_dt.day != 1 else latest_dt.strftime("%Y-%m")
        else:
            return None
    except Exception:
        return None

    return {
        "latest": float(latest),
        "previous": float(prev),
        "period": period,
        "obs_date": latest_dt.strftime("%Y-%m-%d"),
    }


def fetch_tradingview_calendar(days_back: int = 70, days_ahead: int = 40) -> tuple[list[dict], bool]:
    now_utc = dt.datetime.now(UTC)
    t_from = (now_utc - dt.timedelta(days=days_back)).strftime("%Y-%m-%dT00:00:00.000Z")
    t_to = (now_utc + dt.timedelta(days=days_ahead)).strftime("%Y-%m-%dT23:59:59.000Z")

    headers = {
        "Origin": "https://www.tradingview.com",
        "Referer": "https://www.tradingview.com/",
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json",
    }
    try:
        r = requests.get(
            "https://economic-calendar.tradingview.com/events",
            params={"from": t_from, "to": t_to, "countries": "US"},
            headers=headers,
            timeout=15,
        )
        r.raise_for_status()
        data = r.json()
        events = data.get("result", []) if isinstance(data, dict) else []
        print(f"[OK] TradingView calendar fetched: {len(events)} US events")
        return events, True
    except Exception as e:
        print(f"[WARN] TradingView calendar fetch failed: {e}")
        return [], False


def match_tv_events(events: list[dict], cfg: dict) -> tuple[dict | None, dict | None]:
    """해당 지표의 가장 최근 확정 발표 1건과 가장 가까운 예정 발표 1건 반환."""
    inc = [re.compile(p, re.I) for p in cfg["tv_include"]]
    exc = [re.compile(p, re.I) for p in cfg["tv_exclude"]]
    if not inc:
        return None, None

    matched = []
    for ev in events:
        title = str(ev.get("title") or ev.get("indicator") or "").strip()
        if not title:
            continue
        if any(p.search(title) for p in exc):
            continue
        if any(p.search(title) for p in inc):
            dt_str = ev.get("date")
            if not dt_str:
                continue
            try:
                ev_dt = dt.datetime.fromisoformat(dt_str.replace("Z", "+00:00"))
            except Exception:
                continue
            matched.append((ev_dt, ev))

    if not matched:
        return None, None

    matched.sort(key=lambda x: x[0])
    now_utc = dt.datetime.now(UTC)

    released = [(d, e) for d, e in matched if e.get("actual") is not None]
    upcoming = [(d, e) for d, e in matched if e.get("actual") is None and d >= now_utc - dt.timedelta(hours=3)]

    latest_rel = released[-1] if released else None
    next_up = upcoming[0] if upcoming else None
    return latest_rel, next_up


def to_float(v) -> float | None:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except Exception:
        return None


def normalize_tv_values(ev: dict, unit: str) -> tuple[float | None, float | None, float | None]:
    act = to_float(ev.get("actual"))
    fcst = to_float(ev.get("forecast"))
    prev = to_float(ev.get("previous"))

    if unit == "K":
        nums = [abs(x) for x in (act, fcst, prev) if x is not None]
        if nums and max(nums) >= 2500:
            act = act / 1000.0 if act is not None else None
            fcst = fcst / 1000.0 if fcst is not None else None
            prev = prev / 1000.0 if prev is not None else None

    return act, fcst, prev


def fmt_val(v: float | None, unit: str, decimals: int, signed: bool = False) -> str:
    if v is None:
        return "–"
    sign = "+" if (signed and v > 0) else ""
    num = f"{sign}{v:.{decimals}f}"
    if unit == "%":
        return f"{num}%"
    if unit == "K":
        return f"{num}K"
    return num


def fmt_diff(d: float | None, unit: str, decimals: int) -> str:
    if d is None:
        return "–"
    if abs(d) < (0.5 * (10 ** (-decimals))):
        return "0" + ("%p" if unit == "%" else ("K" if unit == "K" else ""))
    sign = "+" if d > 0 else ""
    suffix = "%p" if unit == "%" else ("K" if unit == "K" else "pt")
    return f"{sign}{d:.{decimals}f}{suffix}"


def build_rows() -> dict:
    api_key = os.getenv("FRED_API_KEY", "").strip()
    fred_ids = sorted({c["fred_id"] for c in INDICATORS if c["fred_id"]})

    fred_map: dict[str, pd.Series | None] = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch_fred_series, fid, api_key): fid for fid in fred_ids}
        for fut in as_completed(futs):
            fid = futs[fut]
            fred_map[fid] = fut.result()

    fred_ok_count = sum(1 for v in fred_map.values() if v is not None)
    tv_events, tv_ok = fetch_tradingview_calendar()

    rows = []
    upcoming_list = []

    for cfg in INDICATORS:
        unit = cfg["unit"]
        dec = cfg["decimals"]
        signed = cfg["signed"]

        fred_m = compute_fred_metric(fred_map.get(cfg["fred_id"]), cfg["fred_transform"])
        tv_rel_pair, tv_next_pair = match_tv_events(tv_events, cfg)

        tv_act = tv_fcst = tv_prev = None
        tv_rel_dt = None
        tv_period = None
        if tv_rel_pair is not None:
            tv_rel_dt, tv_ev = tv_rel_pair
            tv_act, tv_fcst, tv_prev = normalize_tv_values(tv_ev, unit)
            tv_period = str(tv_ev.get("period") or "").strip()

        # 최신치 / 이전치 / 컨센서스 병합 규칙:
        # 1) TV 확정 발표가 있으면 컨센서스 일관성을 위해 TV 수치를 우선 적용 (단, FRED가 더 신규 월이면 FRED 우선)
        use_tv = False
        if tv_act is not None:
            if fred_m is None:
                use_tv = True
            else:
                # FRED 관측월이 TV 발표월보다 명백히 최신이 아닌 경우 TV 확정+예상치 쌍 사용
                tv_date_str = tv_rel_dt.astimezone(KST).strftime("%Y-%m-%d")
                if tv_date_str >= fred_m["obs_date"]:
                    use_tv = True

        if use_tv:
            latest_v = tv_act
            prev_v = tv_prev if tv_prev is not None else (fred_m["previous"] if fred_m else None)
            fcst_v = tv_fcst
            rel_kst = tv_rel_dt.astimezone(KST).strftime("%m-%d")
            period_label = f"{tv_period} ({rel_kst})" if tv_period else tv_rel_dt.astimezone(KST).strftime("%Y-%m-%d")
            source_tag = "TV+FRED" if fred_m else "TV"
        elif fred_m is not None:
            latest_v = fred_m["latest"]
            prev_v = fred_m["previous"]
            fcst_v = None
            period_label = fred_m["period"]
            source_tag = "FRED"
        else:
            latest_v = prev_v = fcst_v = None
            period_label = "–"
            source_tag = "대기"

        # 서프라이즈(실제 - 컨센서스) 우선, 컨센서스 없으면 전월/전기 대비
        if latest_v is not None and fcst_v is not None:
            diff_v = latest_v - fcst_v
            diff_basis = "vs 예상"
        elif latest_v is not None and prev_v is not None:
            diff_v = latest_v - prev_v
            diff_basis = "전기비"
        else:
            diff_v = None
            diff_basis = ""

        eps = 0.5 * (10 ** (-dec))
        if diff_v is None:
            badge_cls = "flat"
            badge_txt = "–"
        elif abs(diff_v) < eps:
            badge_cls = "inline"
            badge_txt = "● 부합" if diff_basis == "vs 예상" else "● 보합"
        elif diff_v > 0:
            badge_cls = "up"
            badge_txt = f"▲ {fmt_diff(diff_v, unit, dec)}"
        else:
            badge_cls = "down"
            badge_txt = f"▼ {fmt_diff(diff_v, unit, dec)}"

        # 차기 발표 예정일 + 예상치
        next_str = "–"
        if tv_next_pair is not None:
            n_dt, n_ev = tv_next_pair
            _, n_fcst, _ = normalize_tv_values(n_ev, unit)
            n_kst = n_dt.astimezone(KST)
            d_label = n_kst.strftime("%m.%d %H:%M")
            fcst_part = f" (예상 {fmt_val(n_fcst, unit, dec, signed)})" if n_fcst is not None else ""
            next_str = f"{n_kst.strftime('%m.%d')}{fcst_part}"
            upcoming_list.append({
                "ts": n_kst.isoformat(),
                "date_short": d_label,
                "name": cfg["name"].replace("미국 ", ""),
                "forecast": fmt_val(n_fcst, unit, dec, signed) if n_fcst is not None else "미정",
            })

        rows.append({
            "key": cfg["key"],
            "name": cfg["name"],
            "code": cfg["code"],
            "category": cfg["category"],
            "cat_group": cfg["cat_group"],
            "period": period_label,
            "previous": fmt_val(prev_v, unit, dec, signed),
            "forecast": fmt_val(fcst_v, unit, dec, signed) if fcst_v is not None else ("모델추정" if cfg["key"] == "gdpnow" else "–"),
            "latest": fmt_val(latest_v, unit, dec, signed),
            "badge_cls": badge_cls,
            "badge_txt": badge_txt,
            "diff_basis": diff_basis,
            "next_release": next_str,
            "source": source_tag,
        })

    upcoming_list.sort(key=lambda x: x["ts"])

    return {
        "updated_kst": dt.datetime.now(KST).strftime("%Y-%m-%d %H:%M KST"),
        "fred_status": f"FRED {fred_ok_count}/{len(fred_ids)}" + (" (API)" if api_key else " (CSV)"),
        "tv_status": "컨센서스 연동 OK" if tv_ok else "컨센서스 폴백(FRED 단독)",
        "upcoming": upcoming_list[:4],
        "rows": rows,
    }


def build_html(payload: dict) -> str:
    data_json = json.dumps(payload, ensure_ascii=False)
    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>미국 핵심 거시·물가·고용 트래커</title>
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
    --red: #f87171;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Pretendard", "Segoe UI", Roboto, sans-serif;
    padding: 8px 10px 10px 10px;
    font-size: 12.5px;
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
    margin-bottom: 10px;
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
    font-size: 11px;
    cursor: pointer;
    font-weight: 500;
  }}
  .tab-btn.active {{
    background: #2c2c2c;
    color: #ffffff;
  }}
  .meta-right {{
    font-size: 11px;
    color: var(--muted);
  }}
  .upcoming-bar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    background: #181818;
    border: 1px solid #2b2b2b;
    border-radius: 7px;
    padding: 7px 10px;
    margin-bottom: 10px;
    font-size: 11px;
  }}
  .up-label {{
    color: var(--amber);
    font-weight: 600;
    margin-right: 4px;
  }}
  .up-chip {{
    background: #222222;
    border: 1px solid #323232;
    border-radius: 5px;
    padding: 2px 7px;
    color: #d1d5db;
  }}
  .up-chip b {{ color: #f9fafb; }}
  .table-wrap {{
    overflow-x: auto;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
  }}
  thead th {{
    color: #8b949e;
    font-weight: 600;
    font-size: 11px;
    text-align: right;
    padding: 7px 8px;
    border-bottom: 1px solid #2f2f2f;
    white-space: nowrap;
  }}
  thead th:nth-child(1) {{ text-align: left; padding-left: 4px; }}
  thead th:nth-child(2), thead th:nth-child(3) {{ text-align: center; }}
  tbody td {{
    padding: 9px 8px;
    border-bottom: 1px solid #292929;
    text-align: right;
    white-space: nowrap;
    vertical-align: middle;
  }}
  tbody tr:last-child td {{ border-bottom: none; }}
  tbody td:nth-child(1) {{ text-align: left; padding-left: 4px; }}
  tbody td:nth-child(2), tbody td:nth-child(3) {{ text-align: center; }}
  .ind-name {{
    font-weight: 600;
    color: #f3f4f6;
  }}
  .ind-code {{
    font-size: 10.5px;
    color: #6b7280;
    margin-left: 5px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  .cat-pill {{
    display: inline-block;
    background: #27272a;
    border: 1px solid #38383d;
    color: #d4d4d8;
    font-size: 10.5px;
    padding: 2px 7px;
    border-radius: 999px;
  }}
  .muted {{ color: #9ca3af; }}
  .latest {{ font-weight: 700; color: #ffffff; }}
  .fcst {{ color: #cbd5e1; }}
  .badge {{
    display: inline-block;
    font-size: 11px;
    font-weight: 600;
    padding: 2px 7px;
    border-radius: 5px;
    min-width: 72px;
    text-align: center;
  }}
  .badge.up {{
    background: rgba(248, 113, 113, 0.16);
    color: #fca5a5;
    border: 1px solid rgba(248, 113, 113, 0.30);
  }}
  .badge.down {{
    background: rgba(56, 189, 248, 0.15);
    color: #7dd3fc;
    border: 1px solid rgba(56, 189, 248, 0.28);
  }}
  .badge.inline {{
    background: rgba(16, 185, 129, 0.15);
    color: #6ee7b7;
    border: 1px solid rgba(16, 185, 129, 0.28);
  }}
  .badge.flat {{
    background: #242424;
    color: #71717a;
  }}
  .basis {{
    display: block;
    font-size: 9.5px;
    color: #6b7280;
    margin-top: 2px;
  }}
  .next-col {{
    font-size: 11px;
    color: #9ca3af;
  }}
  .footer {{
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 10px;
    padding-top: 8px;
    border-top: 1px solid #2a2a2a;
    font-size: 10.5px;
    color: #7c8594;
  }}
</style>
</head>
<body>
  <div class="card">
    <div class="header">
      <div class="title-wrap">
        <span class="title">미국 핵심 거시 · 물가 · 고용 트래커 (FRED + 시장 컨센서스)</span>
        <div class="tabs">
          <button class="tab-btn active" onclick="filterRows('all', this)">전체 (11)</button>
          <button class="tab-btn" onclick="filterRows('inflation', this)">물가</button>
          <button class="tab-btn" onclick="filterRows('labor', this)">고용·임금</button>
          <button class="tab-btn" onclick="filterRows('growth', this)">소비·경기·성장</button>
        </div>
      </div>
      <div class="meta-right" id="updatedAt"></div>
    </div>

    <div class="upcoming-bar" id="upcomingBar"></div>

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
        <tbody id="trackerBody"></tbody>
      </table>
    </div>

    <div class="footer">
      <span id="sourceStatus"></span>
      <span>▲ 상회(예상·전기보다 높음) · ▼ 하회 · ● 예상 부합</span>
    </div>
  </div>

<script>
const DATA = {data_json};
let currentGroup = 'all';

function renderTop() {{
  document.getElementById('updatedAt').textContent = `Updated: ${{DATA.updated_kst}}`;
  document.getElementById('sourceStatus').textContent =
    `소스: ${{DATA.fred_status}} · ${{DATA.tv_status}}`;

  const bar = document.getElementById('upcomingBar');
  if (!DATA.upcoming || DATA.upcoming.length === 0) {{
    bar.innerHTML = `<span class="up-label">예정 발표</span><span class="muted">현재 조회된 향후 주요 일정이 없습니다 (FRED 확정치 정상 표시)</span>`;
    return;
  }}
  let html = `<span class="up-label">다가오는 발표 (KST)</span>`;
  DATA.upcoming.forEach(u => {{
    html += `<span class="up-chip">${{u.date_short}} <b>${{u.name}}</b> · 예상 ${{u.forecast}}</span>`;
  }});
  bar.innerHTML = html;
}}

function renderTable() {{
  const tbody = document.getElementById('trackerBody');
  const filtered = currentGroup === 'all'
    ? DATA.rows
    : DATA.rows.filter(r => r.cat_group === currentGroup);

  tbody.innerHTML = filtered.map(r => `
    <tr>
      <td>
        <span class="ind-name">${{r.name}}</span>
        <span class="ind-code">${{r.code}}</span>
      </td>
      <td><span class="cat-pill">${{r.category}}</span></td>
      <td class="muted">${{r.period}}</td>
      <td class="muted">${{r.previous}}</td>
      <td class="fcst">${{r.forecast}}</td>
      <td class="latest">${{r.latest}}</td>
      <td>
        <span class="badge ${{r.badge_cls}}">${{r.badge_txt}}</span>
        ${{r.diff_basis ? `<span class="basis">${{r.diff_basis}}</span>` : ''}}
      </td>
      <td class="next-col">${{r.next_release}}</td>
    </tr>
  `).join('');
}}

function filterRows(group, btn) {{
  currentGroup = group;
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderTable();
}}

renderTop();
renderTable();
</script>
</body>
</html>
"""


def main():
    os.makedirs("docs", exist_ok=True)
    payload = build_rows()
    with open("docs/macro_tracker.html", "w", encoding="utf-8") as f:
        f.write(build_html(payload))
    with open("macro_tracker_latest.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[OK] Generated docs/macro_tracker.html | {payload['fred_status']} | {payload['tv_status']}")


if __name__ == "__main__":
    main()
