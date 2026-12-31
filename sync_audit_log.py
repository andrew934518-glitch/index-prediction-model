"""
2. 월간 통합 복기 로그 (Portfolio_Audit) 자동 동기화 스크립트
- 매월 새 리밸런싱 월이 시작되면 quant_portfolio_orders.csv 기반으로 신규 복기 행 자동 생성
- 6. 실계좌_수익률_로그의 TWR 지수와 SPY 종가($)를 읽어
  직전 월(확정) 및 현재 월(진행 중)의 월간 수익률(%) · SPY 초과수익을 자동 계산·기록
"""

import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()


def normalize_notion_db_id(raw: str) -> str:
    text = raw.strip().split("?")[0]
    cleaned = text.replace("-", "")
    matches = re.findall(r"[0-9a-fA-F]{32}", cleaned)
    return matches[-1] if matches else raw.strip()


NOTION_TOKEN = os.getenv("NOTION_TOKEN", "").strip()
LOG_DB_ID = normalize_notion_db_id(os.getenv("NOTION_LOG_DB_ID", ""))
AUDIT_DB_ID = normalize_notion_db_id(os.getenv("NOTION_AUDIT_DB_ID", ""))
ORDERS_CSV = Path(os.getenv("ORDERS_CSV_SOURCE", "quant_portfolio_orders.csv"))
SPLIT_COL = os.getenv("SPLIT_COLUMN", "unified_50_50_pct")

NOTION_VERSION = "2022-06-28"
KST = timezone(timedelta(hours=9))
CORE_RATIO = 0.80
MF_EACH_PCT = 10.0


def notion_headers() -> dict:
    return {
        "Authorization": f"Bearer {NOTION_TOKEN}",
        "Notion-Version": NOTION_VERSION,
        "Content-Type": "application/json",
    }


def query_all_pages(db_id: str) -> list[dict]:
    url = f"https://api.notion.com/v1/databases/{db_id}/query"
    results = []
    payload: dict = {"page_size": 100}
    while True:
        res = requests.post(url, headers=notion_headers(), json=payload, timeout=20)
        res.raise_for_status()
        data = res.json()
        results.extend(data.get("results", []))
        if not data.get("has_more"):
            break
        payload["start_cursor"] = data.get("next_cursor")
    return results


def get_db_schema(db_id: str) -> dict:
    res = requests.get(
        f"https://api.notion.com/v1/databases/{db_id}",
        headers=notion_headers(),
        timeout=20,
    )
    res.raise_for_status()
    return res.json().get("properties", {})


def extract_text(prop: dict) -> str:
    if not prop:
        return ""
    ptype = prop.get("type")
    if ptype in ("title", "rich_text"):
        return "".join(t.get("plain_text", "") for t in prop.get(ptype, [])).strip()
    if ptype == "date":
        d = prop.get("date")
        return d.get("start", "")[:10] if d and d.get("start") else ""
    if ptype == "select":
        sel = prop.get("select")
        return sel.get("name", "").strip() if sel else ""
    if ptype == "number":
        v = prop.get("number")
        return "" if v is None else str(v)
    return ""


def find_col(schema: dict, candidates: list[str], fallback_type: str | None = None) -> tuple[str | None, str]:
    for name in candidates:
        if name in schema:
            return name, schema[name].get("type", "")
    for col, meta in schema.items():
        norm = col.replace(" ", "").lower()
        for cand in candidates:
            if cand.replace(" ", "").lower() in norm:
                return col, meta.get("type", "")
    if fallback_type:
        for col, meta in schema.items():
            if meta.get("type") == fallback_type:
                return col, fallback_type
    return None, ""


def build_prop_value(ptype: str, text_val: str, num_val: float | None = None) -> dict | None:
    if ptype == "title":
        return {"title": [{"text": {"content": text_val}}]}
    if ptype == "rich_text":
        return {"rich_text": [{"text": {"content": text_val}}]}
    if ptype == "date":
        return {"date": {"start": text_val[:10]}}
    if ptype == "select":
        return {"select": {"name": text_val}}
    if ptype == "number":
        return {"number": None if num_val is None else round(num_val, 2)}
    return None


def load_return_log() -> list[dict]:
    pages = query_all_pages(LOG_DB_ID)
    rows = []
    for p in pages:
        props = p.get("properties", {})
        date_str = extract_text(props.get("날짜", {}))[:10]
        if not date_str:
            for v in props.values():
                if v.get("type") == "title":
                    date_str = extract_text(v)[:10]
                    break
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", date_str):
            continue
        twr_idx = props.get("TWR 지수", {}).get("number")
        spy_px = props.get("SPY 종가($)", {}).get("number")
        if isinstance(twr_idx, (int, float)) and twr_idx > 0:
            rows.append({
                "date": date_str,
                "twr_idx": float(twr_idx),
                "spy_px": float(spy_px) if isinstance(spy_px, (int, float)) else 0.0,
            })
    rows.sort(key=lambda x: x["date"])
    return rows


def load_v11_summary_from_csv() -> tuple[str, str]:
    """quant_portfolio_orders.csv에서 기준일과 v1.1 합산 핵심 비중 문자열을 생성."""
    if not ORDERS_CSV.exists():
        return "", ""
    df = pd.read_csv(ORDERS_CSV)
    as_of = str(df["as_of_date"].iloc[0]) if ("as_of_date" in df.columns and len(df) > 0) else ""
    weights: list[tuple[str, float]] = []
    for _, r in df.iterrows():
        sym = str(r["ticker"]).strip()
        pct = float(r.get(SPLIT_COL, 0.0)) * CORE_RATIO
        if pct >= 0.5:
            weights.append((sym, round(pct, 1)))
    weights.append(("DBMF", MF_EACH_PCT))
    weights.append(("CTA", MF_EACH_PCT))
    weights.sort(key=lambda x: -x[1])
    summary = " | ".join(f"{sym} {w:.1f}%" for sym, w in weights)
    return as_of, summary


def pick_start_log(logs: list[dict], date_str: str) -> dict | None:
    # 해당 리밸런싱일 이후(당일 포함) 가장 빠른 로그를 시작 기준으로 사용
    for row in logs:
        if row["date"] >= date_str:
            return row
    return None


def pick_end_log(logs: list[dict], cutoff_date: str | None) -> dict | None:
    if not logs:
        return None
    if cutoff_date is None:
        return logs[-1]
    cand = [row for row in logs if row["date"] <= cutoff_date]
    return cand[-1] if cand else None


def main() -> None:
    if not NOTION_TOKEN or not LOG_DB_ID:
        raise RuntimeError("NOTION_TOKEN 또는 NOTION_LOG_DB_ID가 비어 있습니다.")
    if not AUDIT_DB_ID:
        print("[SKIP] NOTION_AUDIT_DB_ID 미설정 — 2번 월간 통합 복기 로그 동기화를 건너뜁니다.")
        return

    print("[AUDIT] 2. 월간 통합 복기 로그 동기화 시작...")
    schema = get_db_schema(AUDIT_DB_ID)
    col_date, t_date = find_col(schema, ["리밸런싱일", "기준일", "날짜"], fallback_type="title")
    col_ratio, t_ratio = find_col(schema, ["배분 비율", "배분비율", "전략"])
    col_weights, t_weights = find_col(schema, ["합산 핵심 비중", "핵심 비중", "비중"])
    col_mret, t_mret = find_col(schema, ["월간 수익률(%)", "월간 수익률", "수익률"])
    col_alpha, t_alpha = find_col(schema, ["SPY 초과수익(%)", "SPY 초과수익(%p)", "SPY 초과수익", "초과수익"])
    col_memo, t_memo = find_col(schema, ["추적오차 메모", "메모", "비고"])

    if not col_date:
        raise RuntimeError("Portfolio_Audit DB에서 '리밸런싱일' 열을 찾지 못했습니다.")

    logs = load_return_log()
    if not logs:
        print("[WARN] 6. 실계좌_수익률_로그에 데이터가 없어 복기 계산을 건너뜁니다.")
        return

    pages = query_all_pages(AUDIT_DB_ID)
    audit_rows = []
    for p in pages:
        props = p.get("properties", {})
        d_raw = extract_text(props.get(col_date, {}))
        m = re.search(r"\d{4}-\d{2}-\d{2}", d_raw)
        if not m:
            continue
        audit_rows.append({
            "page_id": p["id"],
            "date": m.group(0),
            "cur_mret": extract_text(props.get(col_mret, {})) if col_mret else "",
            "cur_alpha": extract_text(props.get(col_alpha, {})) if col_alpha else "",
            "cur_memo": extract_text(props.get(col_memo, {})) if col_memo else "",
        })
    audit_rows.sort(key=lambda x: x["date"])

    # 1) 새 달이 시작됐으면 당월 리밸런싱 스냅샷 행 자동 생성 (월 1회)
    today_kst = datetime.now(KST).strftime("%Y-%m-%d")
    today_ym = today_kst[:7]
    existing_yms = {r["date"][:7] for r in audit_rows}
    if today_ym not in existing_yms:
        as_of, weight_summary = load_v11_summary_from_csv()
        new_props: dict = {}
        v_date = build_prop_value(t_date, today_kst)
        if v_date:
            new_props[col_date] = v_date
        if col_ratio:
            v = build_prop_value(t_ratio, "v1.1 (Core 80% + DBMF 10% + CTA 10%)")
            if v:
                new_props[col_ratio] = v
        if col_weights and weight_summary:
            v = build_prop_value(t_weights, weight_summary)
            if v:
                new_props[col_weights] = v
        if col_mret:
            v = build_prop_value(t_mret, "집계 대기", None)
            if v:
                new_props[col_mret] = v
        if col_alpha:
            v = build_prop_value(t_alpha, "집계 대기", None)
            if v:
                new_props[col_alpha] = v
        if col_memo:
            memo_txt = f"월초 시그널 자동 기록 (기준종가 {as_of or today_kst})"
            v = build_prop_value(t_memo, memo_txt)
            if v:
                new_props[col_memo] = v

        res = requests.post(
            "https://api.notion.com/v1/pages",
            headers=notion_headers(),
            json={"parent": {"database_id": AUDIT_DB_ID}, "properties": new_props},
            timeout=20,
        )
        res.raise_for_status()
        created = res.json()
        audit_rows.append({
            "page_id": created["id"],
            "date": today_kst,
            "cur_mret": "",
            "cur_alpha": "",
            "cur_memo": "",
        })
        audit_rows.sort(key=lambda x: x["date"])
        print(f"[AUDIT] 신규 월간 복기 행 생성: {today_kst}")

    # 2) 각 구간별 실계좌 TWR 월간 수익률 및 SPY 초과수익 자동 계산·갱신
    updated = 0
    for i, row in enumerate(audit_rows):
        is_final = i + 1 < len(audit_rows)
        next_date = audit_rows[i + 1]["date"] if is_final else None

        s_log = pick_start_log(logs, row["date"])
        e_log = pick_end_log(logs, next_date)
        if not s_log or not e_log or e_log["date"] < s_log["date"]:
            continue

        port_ret = (e_log["twr_idx"] / s_log["twr_idx"] - 1.0) * 100.0
        if s_log["spy_px"] > 0 and e_log["spy_px"] > 0:
            spy_ret = (e_log["spy_px"] / s_log["spy_px"] - 1.0) * 100.0
        else:
            spy_ret = 0.0
        excess = port_ret - spy_ret

        if is_final:
            mret_txt = f"{port_ret:+.2f}%"
            alpha_txt = f"{excess:+.2f}%p (SPY {spy_ret:+.2f}%)"
        else:
            end_mmdd = e_log["date"][5:]
            mret_txt = f"{port_ret:+.2f}% (진행 중 · {end_mmdd})"
            alpha_txt = f"{excess:+.2f}%p (SPY {spy_ret:+.2f}%)"

        patch_props: dict = {}
        if col_mret:
            target_cmp = str(round(port_ret, 2)) if t_mret == "number" else mret_txt
            if row["cur_mret"] != target_cmp:
                v = build_prop_value(t_mret, mret_txt, port_ret)
                if v:
                    patch_props[col_mret] = v
        if col_alpha:
            target_cmp = str(round(excess, 2)) if t_alpha == "number" else alpha_txt
            if row["cur_alpha"] != target_cmp:
                v = build_prop_value(t_alpha, alpha_txt, excess)
                if v:
                    patch_props[col_alpha] = v

        if not patch_props:
            continue

        res = requests.patch(
            f"https://api.notion.com/v1/pages/{row['page_id']}",
            headers=notion_headers(),
            json={"properties": patch_props},
            timeout=20,
        )
        res.raise_for_status()
        updated += 1
        tag = "확정" if is_final else "진행 중"
        print(f"  - {row['date']} ({tag}): 월간 {port_ret:+.2f}% | SPY 초과 {excess:+.2f}%p")

    print(f"[AUDIT] 완료 | 갱신 {updated}건 / 전체 {len(audit_rows)}행")


if __name__ == "__main__":
    main()
