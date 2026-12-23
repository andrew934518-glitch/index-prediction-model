import os
import re
from datetime import datetime, timezone, timedelta
import requests
from dotenv import load_dotenv

load_dotenv()


def normalize_notion_db_id(raw: str) -> str:
    text = raw.strip().split("?")[0]
    cleaned = text.replace("-", "")
    matches = re.findall(r"[0-9a-fA-F]{32}", cleaned)
    return matches[-1] if matches else raw.strip()


NOTION_TOKEN = os.getenv("NOTION_TOKEN", "").strip()
HOLDINGS_DB_ID = normalize_notion_db_id(os.getenv("NOTION_DB_ID", ""))
LOG_DB_ID = normalize_notion_db_id(os.getenv("NOTION_LOG_DB_ID", ""))
INITIAL_PRINCIPAL_ENV = os.getenv("INITIAL_PRINCIPAL_KRW", "").replace(",", "").strip()

NOTION_VERSION = "2022-06-28"
KST = timezone(timedelta(hours=9))


def notion_headers():
    return {
        "Authorization": f"Bearer {NOTION_TOKEN}",
        "Notion-Version": NOTION_VERSION,
        "Content-Type": "application/json",
    }


def query_all_pages(db_id: str):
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


def get_total_portfolio_value_krw() -> float:
    pages = query_all_pages(HOLDINGS_DB_ID)
    total = 0.0
    for p in pages:
        props = p.get("properties", {})
        val_prop = props.get("평가금액(원)", {})
        val = val_prop.get("number")
        if val is not None:
            total += float(val)
    return round(total)


def get_spy_price() -> float | None:
    url = "https://query1.finance.yahoo.com/v8/finance/chart/SPY?range=1mo&interval=1d"
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        res = requests.get(url, headers=headers, timeout=10)
        res.raise_for_status()
        data = res.json()
        result = data["chart"]["result"][0]
        meta_price = result.get("meta", {}).get("regularMarketPrice")
        if meta_price:
            return round(float(meta_price), 4)
        closes = result["indicators"]["quote"][0].get("close", [])
        valid = [c for c in closes if c is not None]
        if valid:
            return round(float(valid[-1]), 4)
    except Exception as e:
        print(f"[WARN] SPY 가격 조회 실패(직전 값 유지): {e}")
    return None


def ensure_log_db_schema():
    url = f"https://api.notion.com/v1/databases/{LOG_DB_ID}"
    res = requests.get(url, headers=notion_headers(), timeout=15)
    res.raise_for_status()
    props = res.json().get("properties", {})

    title_key = None
    for k, v in props.items():
        if v.get("type") == "title":
            title_key = k
            break

    desired = {
        "날짜": {"date": {}},
        "총 평가금(원)": {"number": {"format": "won"}},
        "당일 순입출금(원)": {"number": {"format": "won"}},
        "누적 투입원금(원)": {"number": {"format": "won"}},
        "총 평가손익(원)": {"number": {"format": "won"}},
        "누적 수익률 TWR(%)": {"number": {"format": "number"}},
        "SPY 누적수익률(%)": {"number": {"format": "number"}},
        "초과수익(%p)": {"number": {"format": "number"}},
        "현재 낙폭 DD(%)": {"number": {"format": "number"}},
        "TWR 지수": {"number": {"format": "number"}},
        "SPY 종가($)": {"number": {"format": "number"}},
    }

    patch_props = {}
    if title_key and title_key != "기준일":
        patch_props[title_key] = {"name": "기준일"}

    for col, spec in desired.items():
        if col not in props:
            patch_props[col] = spec

    if patch_props:
        p_res = requests.patch(
            url, headers=notion_headers(), json={"properties": patch_props}, timeout=15
        )
        p_res.raise_for_status()
        print(f"[LOG] 수익률 DB 컬럼 자동 세팅 완료 ({len(patch_props)}개)")


def parse_log_rows():
    pages = query_all_pages(LOG_DB_ID)
    rows = []
    for p in pages:
        props = p.get("properties", {})

        date_str = ""
        date_prop = props.get("날짜", {}).get("date")
        if date_prop and date_prop.get("start"):
            date_str = date_prop["start"][:10]
        else:
            for v in props.values():
                if v.get("type") == "title":
                    t_list = v.get("title", [])
                    if t_list:
                        date_str = t_list[0].get("plain_text", "").strip()[:10]
                    break

        if not date_str:
            continue

        def num(col_name, default=0.0):
            v = props.get(col_name, {}).get("number")
            return float(v) if v is not None else default

        rows.append(
            {
                "page_id": p["id"],
                "date": date_str,
                "total_val": num("총 평가금(원)", 0.0),
                "cashflow": num("당일 순입출금(원)", 0.0),
                "spy_price": num("SPY 종가($)", 0.0),
                "old_principal": num("누적 투입원금(원)", -1.0),
                "old_pnl": num("총 평가손익(원)", -1.0),
                "old_twr": num("누적 수익률 TWR(%)", -9999.0),
                "old_spy_ret": num("SPY 누적수익률(%)", -9999.0),
                "old_alpha": num("초과수익(%p)", -9999.0),
                "old_dd": num("현재 낙폭 DD(%)", -9999.0),
                "old_twr_idx": num("TWR 지수", -1.0),
            }
        )

    rows.sort(key=lambda x: x["date"])
    return rows


def build_notion_props(r: dict) -> dict:
    return {
        "기준일": {"title": [{"text": {"content": r["date"]}}]},
        "날짜": {"date": {"start": r["date"]}},
        "총 평가금(원)": {"number": round(r["total_val"])},
        "당일 순입출금(원)": {"number": round(r["cashflow"])},
        "누적 투입원금(원)": {"number": round(r["principal"])},
        "총 평가손익(원)": {"number": round(r["pnl"])},
        "누적 수익률 TWR(%)": {"number": r["twr_pct"]},
        "SPY 누적수익률(%)": {"number": r["spy_ret"]},
        "초과수익(%p)": {"number": r["alpha"]},
        "현재 낙폭 DD(%)": {"number": r["dd_pct"]},
        "TWR 지수": {"number": r["twr_idx"]},
        "SPY 종가($)": {"number": r["spy_price"]},
    }


def main():
    if not NOTION_TOKEN or not HOLDINGS_DB_ID or not LOG_DB_ID:
        raise SystemExit(
            "[ERROR] NOTION_TOKEN, NOTION_DB_ID, NOTION_LOG_DB_ID를 확인하세요."
        )

    print("[LOG] 실계좌 수익률 로그 동기화 시작...")
    ensure_log_db_schema()

    today_str = datetime.now(KST).strftime("%Y-%m-%d")
    total_val = get_total_portfolio_value_krw()
    if total_val <= 0:
        raise SystemExit("[WARN] 총 평가금이 0원으로 조회되어 로그 기록을 중단합니다.")

    spy_now = get_spy_price()
    rows = parse_log_rows()
    today_row = next((r for r in rows if r["date"] == today_str), None)

    last_spy = rows[-1]["spy_price"] if rows else 0.0
    spy_price_use = spy_now if spy_now else last_spy

    if today_row:
        today_row["total_val"] = total_val
        if spy_price_use:
            today_row["spy_price"] = spy_price_use
        today_row["force_update"] = True
    else:
        rows.append(
            {
                "page_id": None,
                "date": today_str,
                "total_val": total_val,
                "cashflow": 0.0,
                "spy_price": spy_price_use or 0.0,
                "force_update": True,
            }
        )
        rows.sort(key=lambda x: x["date"])

    twr_idx = 100.0
    hwm = 100.0
    spy_base = next((r["spy_price"] for r in rows if r["spy_price"] > 0), 0.0)
    principal = 0.0

    for i, r in enumerate(rows):
        if i == 0:
            if INITIAL_PRINCIPAL_ENV:
                principal = float(INITIAL_PRINCIPAL_ENV)
            else:
                principal = r["total_val"]
            twr_idx = 100.0
            hwm = 100.0
        else:
            prev_val = rows[i - 1]["total_val"]
            cf = r["cashflow"]
            principal += cf
            denom = prev_val + cf
            daily_ret = (r["total_val"] - prev_val - cf) / denom if denom > 0 else 0.0
            twr_idx = twr_idx * (1.0 + daily_ret)
            hwm = max(hwm, twr_idx)

        r["principal"] = principal
        r["pnl"] = r["total_val"] - principal
        r["twr_idx"] = round(twr_idx, 4)
        r["twr_pct"] = round(twr_idx - 100.0, 2)
        if spy_base > 0 and r["spy_price"] > 0:
            r["spy_ret"] = round((r["spy_price"] / spy_base - 1.0) * 100.0, 2)
        else:
            r["spy_ret"] = 0.0
        r["alpha"] = round(r["twr_pct"] - r["spy_ret"], 2)
        r["dd_pct"] = round((twr_idx / hwm - 1.0) * 100.0, 2) if hwm > 0 else 0.0

        changed = (
            r.get("force_update", False)
            or round(r.get("old_principal", -1)) != round(r["principal"])
            or round(r.get("old_pnl", -1)) != round(r["pnl"])
            or r.get("old_twr") != r["twr_pct"]
            or r.get("old_spy_ret") != r["spy_ret"]
            or r.get("old_alpha") != r["alpha"]
            or r.get("old_dd") != r["dd_pct"]
        )

        if not changed:
            continue

        props_payload = build_notion_props(r)
        if r["page_id"]:
            res = requests.patch(
                f"https://api.notion.com/v1/pages/{r['page_id']}",
                headers=notion_headers(),
                json={"properties": props_payload},
                timeout=15,
            )
            res.raise_for_status()
        else:
            res = requests.post(
                "https://api.notion.com/v1/pages",
                headers=notion_headers(),
                json={"parent": {"database_id": LOG_DB_ID}, "properties": props_payload},
                timeout=15,
            )
            res.raise_for_status()

    latest = rows[-1]
    print(
        f"[LOG] {latest['date']} 기록 완료 | 평가금 {latest['total_val']:,.0f}원 | "
        f"원금 {latest['principal']:,.0f}원 | 손익 {latest['pnl']:+,.0f}원 | "
        f"TWR {latest['twr_pct']:+.2f}% vs SPY {latest['spy_ret']:+.2f}% "
        f"(초과 {latest['alpha']:+.2f}%p) | DD {latest['dd_pct']:.2f}%"
    )


if __name__ == "__main__":
    main()
