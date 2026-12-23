import argparse
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
import requests
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
load_dotenv()


def normalize_notion_db_id(raw: str) -> str:
    text = raw.strip().split("?")[0]
    cleaned = text.replace("-", "")
    matches = re.findall(r"[0-9a-fA-F]{32}", cleaned)
    return matches[-1] if matches else raw.strip()


NOTION_TOKEN = os.getenv("NOTION_TOKEN", "").strip()
HOLDINGS_DB_ID = normalize_notion_db_id(os.getenv("NOTION_DB_ID", ""))
STUDY_DB_ID = normalize_notion_db_id(os.getenv("NOTION_STUDY_DB_ID", ""))

NOTION_VERSION = "2022-06-28"
KST = timezone(timedelta(hours=9))
MIN_HOLDING_KRW = float(os.getenv("STUDY_MIN_HOLDING_KRW", "10000"))

TICKER_ALIAS = {
    "VOO": "SPY",
}


def notion_headers() -> dict:
    return {
        "Authorization": f"Bearer {NOTION_TOKEN}",
        "Notion-Version": NOTION_VERSION,
        "Content-Type": "application/json",
    }


def query_all_pages(db_id: str) -> list[dict]:
    url = f"https://api.notion.com/v1/databases/{db_id}/query"
    results = []
    payload = {"page_size": 100}
    while True:
        res = requests.post(url, headers=notion_headers(), json=payload, timeout=15)
        res.raise_for_status()
        data = res.json()
        results.extend(data.get("results", []))
        if not data.get("has_more"):
            break
        payload["start_cursor"] = data.get("next_cursor")
    return results


def get_db_schema(db_id: str) -> dict:
    url = f"https://api.notion.com/v1/databases/{db_id}"
    res = requests.get(url, headers=notion_headers(), timeout=15)
    res.raise_for_status()
    return res.json().get("properties", {})


def extract_title_text(props: dict) -> str:
    for prop in props.values():
        if prop.get("type") == "title":
            parts = prop.get("title", [])
            return "".join(t.get("plain_text", "") for t in parts).strip()
    return ""


def normalize_ticker(raw: str) -> str:
    cleaned = raw.strip().upper()
    m = re.match(r"^[A-Z0-9]+", cleaned)
    token = m.group(0) if m else cleaned
    return TICKER_ALIAS.get(token, token)


def extract_number(prop: dict) -> float:
    if not prop:
        return 0.0
    ptype = prop.get("type")
    if ptype == "number":
        val = prop.get("number")
        return float(val) if val is not None else 0.0
    if ptype == "formula":
        fval = prop.get("formula", {})
        if fval.get("type") == "number" and fval.get("number") is not None:
            return float(fval["number"])
    if ptype in ("rich_text", "title"):
        raw = "".join(t.get("plain_text", "") for t in prop.get(ptype, []))
        raw = raw.replace(",", "").replace("%", "").replace("₩", "").strip()
        if not raw:
            return 0.0
        try:
            return float(raw)
        except ValueError:
            return 0.0
    return 0.0


def extract_pct_points(prop: dict, prop_meta: dict) -> float:
    val = extract_number(prop)
    if prop_meta.get("type") == "number":
        fmt = (prop_meta.get("number") or {}).get("format", "")
        if fmt == "percent":
            return val * 100.0
    return val


def ensure_sync_date_column(study_schema: dict, dry_run: bool) -> dict:
    if "최근 동기화" in study_schema:
        return study_schema
    if dry_run:
        print("[DRY-RUN] '최근 동기화' (date) 열 생성 예정")
        return study_schema
    url = f"https://api.notion.com/v1/databases/{STUDY_DB_ID}"
    res = requests.patch(
        url,
        headers=notion_headers(),
        json={"properties": {"최근 동기화": {"date": {}}}},
        timeout=15,
    )
    res.raise_for_status()
    print("[STUDY] '최근 동기화' 열 자동 추가 완료")
    return res.json().get("properties", study_schema)


def load_holdings_map() -> dict[str, dict]:
    schema = get_db_schema(HOLDINGS_DB_ID)
    target_meta = schema.get("목표비중(%)", {})
    pages = query_all_pages(HOLDINGS_DB_ID)

    holdings: dict[str, dict] = {}
    for p in pages:
        props = p.get("properties", {})
        raw_ticker = extract_title_text(props)
        if not raw_ticker:
            continue
        ticker = normalize_ticker(raw_ticker)
        if ticker in ("CASH", "KRW", "USD"):
            continue

        target_pct = extract_pct_points(props.get("목표비중(%)", {}), target_meta)
        eval_krw = extract_number(props.get("평가금액(원)", {}))

        if ticker not in holdings:
            holdings[ticker] = {"target_pct": 0.0, "eval_krw": 0.0}
        holdings[ticker]["target_pct"] += target_pct
        holdings[ticker]["eval_krw"] += eval_krw

    return holdings


def decide_status(target_pct: float, eval_krw: float) -> str:
    has_target = target_pct > 0.005
    is_held = eval_krw >= MIN_HOLDING_KRW

    if has_target and is_held:
        return "현재 보유"
    if has_target and not is_held:
        return "편입 예정"
    if not has_target and is_held:
        return "매도 예정"
    return "시그널 대기"


def read_current_target_pct(prop: dict, prop_meta: dict) -> float | None:
    if not prop:
        return None
    ptype = prop_meta.get("type")
    if ptype == "number":
        raw = prop.get("number")
        if raw is None:
            return None
        fmt = (prop_meta.get("number") or {}).get("format", "")
        return round(float(raw) * 100.0, 2) if fmt == "percent" else round(float(raw), 2)
    if ptype == "rich_text":
        txt = "".join(t.get("plain_text", "") for t in prop.get("rich_text", [])).strip()
        if not txt:
            return None
        try:
            return round(float(txt.replace("%", "").replace(",", "").strip()), 2)
        except ValueError:
            return None
    return None


def read_current_text_label(prop: dict, prop_meta: dict) -> str:
    if not prop:
        return ""
    ptype = prop_meta.get("type")
    if ptype == "select":
        sel = prop.get("select")
        return sel.get("name", "") if sel else ""
    if ptype == "status":
        st = prop.get("status")
        return st.get("name", "") if st else ""
    if ptype == "rich_text":
        return "".join(t.get("plain_text", "") for t in prop.get("rich_text", [])).strip()
    return ""


def build_target_prop(target_pct: float, prop_meta: dict) -> dict | None:
    ptype = prop_meta.get("type")
    rounded = round(target_pct, 2)
    if ptype == "number":
        fmt = (prop_meta.get("number") or {}).get("format", "")
        val = round(rounded / 100.0, 4) if fmt == "percent" else rounded
        return {"number": val}
    if ptype == "rich_text":
        return {"rich_text": [{"text": {"content": f"{rounded:.2f}%"}}]}
    return None


def build_status_prop(status_label: str, prop_meta: dict) -> dict | None:
    ptype = prop_meta.get("type")
    if ptype == "select":
        return {"select": {"name": status_label}}
    if ptype == "status":
        return {"status": {"name": status_label}}
    if ptype == "rich_text":
        return {"rich_text": [{"text": {"content": status_label}}]}
    return None


def main():
    parser = argparse.ArgumentParser(
        description="실계좌 통합 현황 DB -> ETF 스터디 DB(목표비중/운용 상태) 자동 동기화"
    )
    parser.add_argument("--dry-run", action="store_true", help="변경 예정 내역만 출력")
    args = parser.parse_args()

    if not NOTION_TOKEN or not HOLDINGS_DB_ID or not STUDY_DB_ID:
        raise SystemExit(
            "[ERROR] NOTION_TOKEN, NOTION_DB_ID, NOTION_STUDY_DB_ID를 확인하세요."
        )

    print("[STUDY] 자산군·ETF 스터디 DB 동기화 시작...")
    holdings = load_holdings_map()
    if not holdings:
        raise SystemExit(
            "[WARN] 실계좌 통합 현황 DB에서 유효한 ETF 행을 찾지 못해 스터디 DB 갱신을 중단합니다."
        )

    study_schema = get_db_schema(STUDY_DB_ID)
    study_schema = ensure_sync_date_column(study_schema, args.dry_run)

    target_meta = study_schema.get("목표비중(%)", {})
    status_meta = study_schema.get("운용 상태", {})
    sync_meta = study_schema.get("최근 동기화", {})

    if not target_meta or not status_meta:
        raise SystemExit(
            "[ERROR] 스터디 DB에 '목표비중(%)' 또는 '운용 상태' 열이 없습니다."
        )

    today_str = datetime.now(KST).strftime("%Y-%m-%d")
    study_pages = query_all_pages(STUDY_DB_ID)

    updated = 0
    unchanged = 0
    matched_tickers = set()

    for page in study_pages:
        props = page.get("properties", {})
        raw_ticker = extract_title_text(props)
        if not raw_ticker:
            continue
        ticker = normalize_ticker(raw_ticker)
        matched_tickers.add(ticker)

        info = holdings.get(ticker, {"target_pct": 0.0, "eval_krw": 0.0})
        new_target = round(info["target_pct"], 2)
        new_status = decide_status(new_target, info["eval_krw"])

        cur_target = read_current_target_pct(props.get("목표비중(%)", {}), target_meta)
        cur_status = read_current_text_label(props.get("운용 상태", {}), status_meta)

        target_changed = (cur_target is None) or (abs(cur_target - new_target) >= 0.01)
        status_changed = cur_status != new_status

        if not target_changed and not status_changed:
            unchanged += 1
            continue

        patch_props: dict = {}
        t_payload = build_target_prop(new_target, target_meta)
        s_payload = build_status_prop(new_status, status_meta)
        if t_payload is not None:
            patch_props["목표비중(%)"] = t_payload
        if s_payload is not None:
            patch_props["운용 상태"] = s_payload
        if sync_meta.get("type") == "date":
            patch_props["최근 동기화"] = {"date": {"start": today_str}}

        cur_target_str = "없음" if cur_target is None else f"{cur_target:.2f}%"
        print(
            f"  - {ticker:4s} | 목표비중: {cur_target_str} -> {new_target:.2f}% | "
            f"운용 상태: '{cur_status}' -> '{new_status}'"
        )

        if not args.dry_run:
            res = requests.patch(
                f"https://api.notion.com/v1/pages/{page['id']}",
                headers=notion_headers(),
                json={"properties": patch_props},
                timeout=15,
            )
            res.raise_for_status()
        updated += 1

    missing = [
        t
        for t, v in holdings.items()
        if t not in matched_tickers
        and (v["target_pct"] > 0 or v["eval_krw"] >= MIN_HOLDING_KRW)
    ]
    if missing:
        print(f"[INFO] 스터디 DB에 없는 실계좌 종목(건너뜀): {', '.join(sorted(missing))}")

    mode_tag = "[DRY-RUN] " if args.dry_run else ""
    print(f"[STUDY] {mode_tag}완료 | 변경 {updated}건 / 유지 {unchanged}건 / 기준일 {today_str}")


if __name__ == "__main__":
    main()
