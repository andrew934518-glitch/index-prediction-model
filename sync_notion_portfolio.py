import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

TZ_KR = timezone(timedelta(hours=9))
KIS_BASE = "https://openapi.koreainvestment.com:9443"
NOTION_API = "https://api.notion.com/v1"
NOTION_VERSION = "2022-06-28"

# 한투 ISA 국내 상장 ETF 6자리 코드 -> Quant Portfolio 표준 티커 매핑
KR_ETF_TO_MODEL = {
    "360750": "SPY",   # TIGER 미국S&P500
    "379800": "SPY",   # KODEX 미국S&P500
    "360200": "SPY",   # ACE 미국S&P500
    "133690": "QQQ",   # TIGER 미국나스닥100
    "379810": "QQQ",   # KODEX 미국나스닥100
    "069500": "EWY",   # KODEX 200
    "0066W0": "GLD",   # SOL 국제금
    "411060": "GLD",   # ACE KRX금현물
    "476760": "TLT",   # ACE 미국30년국채액티브
    "453850": "TLT",   # ACE 미국30년국채액티브(H)
    "0085P0": "IEF",   # ACE 미국10년국채액티브
    "305080": "IEF",   # TIGER 미국채10년선물
    "453630": "XLP",   # KODEX 미국S&P500필수소비재
    "261240": "UUP",   # KODEX 미국달러선물
    "0046A0": "SHY",   # TIGER 미국초단기(3개월이하)국채
    "459580": "SHY",   # KODEX CD금리액티브(합성)
    "423160": "SHY",   # KODEX KOFR금리액티브(합성)
}


def normalize_notion_db_id(raw: str) -> str:
    text = raw.strip().split("?")[0]
    cleaned = text.replace("-", "")
    matches = re.findall(r"[0-9a-fA-F]{32}", cleaned)
    return matches[-1] if matches else raw.strip()


def validate_env(dry_run: bool = False) -> None:
    required = ["KIS_APP_KEY", "KIS_APP_SECRET", "KIS_CANO"]
    if not dry_run:
        required.extend(["NOTION_TOKEN", "NOTION_DB_ID"])

    missing = [k for k in required if not os.getenv(k, "").strip()]
    if missing:
        print("[ERROR] 필수 환경변수/시크릿이 비어 있습니다:", ", ".join(missing))
        sys.exit(1)


def get_kis_token() -> str:
    cache_path = Path(".kis_token.json")
    now = time.time()
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("expires_at", 0) > now + 300:
                return cached["access_token"]
        except Exception:
            pass

    res = requests.post(
        f"{KIS_BASE}/oauth2/tokenP",
        json={
            "grant_type": "client_credentials",
            "appkey": os.environ["KIS_APP_KEY"].strip(),
            "appsecret": os.environ["KIS_APP_SECRET"].strip(),
        },
        timeout=15,
    )
    res.raise_for_status()
    data = res.json()
    token = data["access_token"]
    cache_path.write_text(
        json.dumps(
            {
                "access_token": token,
                "expires_at": now + int(data.get("expires_in", 86400)),
            }
        ),
        encoding="utf-8",
    )
    return token


def fetch_kis_isa_holdings(dump_raw: bool = False) -> list[dict]:
    """한국투자증권 중개형 ISA(상품코드 01) 보유 종목 및 D+2 예수금 조회."""
    token = get_kis_token()
    cano = re.sub(r"\D", "", os.environ["KIS_CANO"].strip())[:8]
    acnt_prdt_cd = os.getenv("KIS_ACNT_PRDT_CD", "01").strip() or "01"

    headers = {
        "content-type": "application/json; charset=utf-8",
        "authorization": f"Bearer {token}",
        "appkey": os.environ["KIS_APP_KEY"].strip(),
        "appsecret": os.environ["KIS_APP_SECRET"].strip(),
        "tr_id": "TTTC8434R",
        "custtype": "P",
    }
    params = {
        "CANO": cano,
        "ACNT_PRDT_CD": acnt_prdt_cd,
        "AFHR_FLPR_YN": "N",
        "OFL_YN": "",
        "INQR_DVSN": "02",
        "UNPR_DVSN": "01",
        "FUND_STTL_ICLD_YN": "N",
        "FNCG_AMT_AUTO_RDPT_YN": "N",
        "PRCS_DVSN": "00",
        "CTX_AREA_FK100": "",
        "CTX_AREA_NK100": "",
    }
    res = requests.get(
        f"{KIS_BASE}/uapi/domestic-stock/v1/trading/inquire-balance",
        headers=headers,
        params=params,
        timeout=15,
    )
    res.raise_for_status()
    data = res.json()
    if dump_raw:
        print("[KIS ISA RAW]", json.dumps(data, ensure_ascii=False, indent=2)[:2500])

    if str(data.get("rt_cd", "0")) != "0":
        raise RuntimeError(f"KIS API 오류: {data.get('msg_cd')} / {data.get('msg1')}")

    rows = []
    for item in data.get("output1", []):
        qty = float(item.get("hldg_qty", 0) or 0)
        evlu = float(item.get("evlu_amt", 0) or 0)
        if qty <= 0 or evlu <= 0:
            continue
        code = str(item.get("pdno", "")).strip()
        model_sym = KR_ETF_TO_MODEL.get(code, code)
        rows.append({"ticker": model_sym, "source": "한투ISA", "value_krw": evlu})

    # 매도 직후 D+2 누락 방지를 위해 가수도정산금액(prvs_rcdl_excc_amt) 우선 사용
    out2 = data.get("output2", [])
    if out2:
        raw_d2 = out2[0].get("prvs_rcdl_excc_amt")
        raw_d0 = out2[0].get("dnca_tot_amt")
        cash_krw = float(raw_d2 if raw_d2 not in (None, "") else (raw_d0 or 0))
        if cash_krw > 0:
            rows.append({"ticker": "CASH", "source": "한투ISA", "value_krw": cash_krw})
    return rows


def load_target_weights() -> dict[str, float]:
    src = os.getenv("ORDERS_CSV_SOURCE", "quant_portfolio_orders.csv").strip()
    col = os.getenv("SPLIT_COLUMN", "unified_50_50_pct").strip()
    df = pd.read_csv(src)
    return {
        str(r["ticker"]).strip().upper(): float(r[col])
        for _, r in df.iterrows()
        if float(r[col]) > 0
    }


def query_all_notion_pages(db_id: str, headers: dict) -> list[dict]:
    pages = []
    payload = {"page_size": 100}
    while True:
        res = requests.post(
            f"{NOTION_API}/databases/{db_id}/query",
            headers=headers,
            json=payload,
            timeout=15,
        )
        res.raise_for_status()
        data = res.json()
        pages.extend(data.get("results", []))
        if not data.get("has_more"):
            break
        payload["start_cursor"] = data.get("next_cursor")
    return pages


def sync_to_notion(summary_rows: list[dict], updated_str: str) -> None:
    token = os.environ["NOTION_TOKEN"].strip()
    db_id = normalize_notion_db_id(os.environ["NOTION_DB_ID"])
    headers = {
        "Authorization": f"Bearer {token}",
        "Notion-Version": NOTION_VERSION,
        "Content-Type": "application/json",
    }

    existing = {}
    for page in query_all_notion_pages(db_id, headers):
        title_arr = page.get("properties", {}).get("티커", {}).get("title", [])
        if title_arr:
            existing[title_arr[0]["plain_text"].strip()] = page["id"]

    active_tickers = {row["ticker"] for row in summary_rows}

    for row in summary_rows:
        props = {
            "티커": {"title": [{"text": {"content": row["ticker"]}}]},
            "계좌구성": {"rich_text": [{"text": {"content": row["sources"]}}]},
            "평가금액(원)": {"number": round(row["value_krw"])},
            "현재비중(%)": {"number": round(row["cur_pct"], 2)},
            "목표비중(%)": {"number": round(row["target_pct"], 2)},
            "괴리(%p)": {"number": round(row["diff_pct"], 2)},
            "액션": {"select": {"name": row["action"]}},
            "조정금액(원)": {"number": round(row["adjust_krw"])},
            "업데이트": {"rich_text": [{"text": {"content": updated_str}}]},
        }
        if row["ticker"] in existing:
            r = requests.patch(
                f"{NOTION_API}/pages/{existing[row['ticker']]}",
                headers=headers,
                json={"properties": props},
                timeout=15,
            )
        else:
            r = requests.post(
                f"{NOTION_API}/pages",
                headers=headers,
                json={"parent": {"database_id": db_id}, "properties": props},
                timeout=15,
            )
        r.raise_for_status()

    # 더 이상 보유하지 않고 목표 비중도 없는 과거 행(구 토스 소액주 등) 자동 보관 정리
    for old_ticker, page_id in existing.items():
        if old_ticker not in active_tickers:
            r = requests.patch(
                f"{NOTION_API}/pages/{page_id}",
                headers=headers,
                json={"archived": True},
                timeout=15,
            )
            r.raise_for_status()
            print(f"[CLEANUP] 미보유 과거 행 정리 완료: {old_ticker}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump-raw", action="store_true", help="KIS API 원본 응답 확인")
    parser.add_argument("--dry-run", action="store_true", help="노션 기록 없이 콘솔 출력만")
    args = parser.parse_args()

    validate_env(dry_run=args.dry_run)
    holdings = fetch_kis_isa_holdings(dump_raw=args.dump_raw)

    agg_val: dict[str, float] = {}
    agg_src: dict[str, set[str]] = {}
    for h in holdings:
        t = h["ticker"]
        agg_val[t] = agg_val.get(t, 0.0) + h["value_krw"]
        agg_src.setdefault(t, set()).add(h["source"])

    total_krw = sum(agg_val.values())
    if total_krw <= 0:
        raise RuntimeError("한투 ISA 조회 총액이 0원입니다. API 응답을 확인하세요.")

    targets = load_target_weights()
    band = float(os.getenv("BAND_PCT", "5.0"))
    all_tickers = sorted(set(agg_val.keys()) | set(targets.keys()))

    summary_rows = []
    for t in all_tickers:
        val = agg_val.get(t, 0.0)
        cur_pct = (val / total_krw * 100.0) if total_krw > 0 else 0.0
        tgt_pct = targets.get(t, 0.0)
        diff = cur_pct - tgt_pct
        adjust_krw = (tgt_pct - cur_pct) / 100.0 * total_krw

        if abs(diff) < band:
            action = "유지 (±5%p 이내)"
        elif diff < 0:
            action = "매수 필요"
        else:
            action = "매도 필요"

        summary_rows.append(
            {
                "ticker": t,
                "sources": " + ".join(sorted(agg_src.get(t, {"미보유"}))),
                "value_krw": val,
                "cur_pct": cur_pct,
                "target_pct": tgt_pct,
                "diff_pct": diff,
                "action": action,
                "adjust_krw": adjust_krw,
            }
        )

    summary_rows.sort(key=lambda x: (-x["target_pct"], -x["value_krw"]))
    updated_str = datetime.now(TZ_KR).strftime("%Y-%m-%d %H:%M KST")

    print(f"[KIS] 한투 ISA 총 평가금: {total_krw:,.0f}원 ({updated_str})")
    print(pd.DataFrame(summary_rows).to_string(index=False))

    if not args.dry_run:
        sync_to_notion(summary_rows, updated_str)
        print("[KIS] 노션 5. 실계좌 통합 현황 동기화 완료!")


if __name__ == "__main__":
    main()
