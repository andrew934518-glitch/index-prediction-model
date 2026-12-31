"""
노션 5. 실계좌 통합 현황의 총 평가금 및 계좌·종목별 평가금액(원)을 읽어
AES-256-GCM으로 암호화해 docs/var_cap.enc.json 으로 저장하는 스크립트.
- 9번 VaR 대시보드(total_krw) 및 1번 통합 주문 대시보드(isa_krw / dbmf_krw / cta_krw) 동시 지원
- 공개 저장소 보안을 위해 평문 금액은 파일과 Actions 로그 어디에도 출력하지 않음
"""

import base64
import hashlib
import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

try:
    TZ_KR = ZoneInfo("Asia/Seoul")
except Exception:
    TZ_KR = timezone(timedelta(hours=9))

OUT_FILE = Path("docs/var_cap.enc.json")
PBKDF2_ITERATIONS = 200_000


def normalize_notion_db_id(raw: str) -> str:
    text = raw.strip().split("?")[0]
    cleaned = text.replace("-", "")
    matches = re.findall(r"[0-9a-fA-F]{32}", cleaned)
    return matches[-1] if matches else raw.strip()


def extract_text(prop: dict) -> str:
    if not prop:
        return ""
    ptype = prop.get("type")
    if ptype in ("title", "rich_text"):
        return "".join(t.get("plain_text", "") for t in prop.get(ptype, [])).strip()
    if ptype == "select":
        sel = prop.get("select")
        return sel.get("name", "").strip() if sel else ""
    if ptype == "status":
        st = prop.get("status")
        return st.get("name", "").strip() if st else ""
    return ""


def fetch_portfolio_breakdown_krw(token: str, db_id: str) -> dict:
    url = f"https://api.notion.com/v1/databases/{db_id}/query"
    headers = {
        "Authorization": f"Bearer {token}",
        "Notion-Version": "2022-06-28",
        "Content-Type": "application/json",
    }
    total_krw = 0.0
    dbmf_krw = 0.0
    cta_krw = 0.0
    cash_krw = 0.0
    isa_etf_krw = 0.0
    holdings_krw: dict[str, int] = {}

    cursor = None
    while True:
        body: dict = {"page_size": 100}
        if cursor:
            body["start_cursor"] = cursor
        resp = requests.post(url, headers=headers, json=body, timeout=30)
        resp.raise_for_status()
        data = resp.json()

        for page in data.get("results", []):
            props = page.get("properties", {})
            val = props.get("평가금액(원)", {}).get("number")
            if not isinstance(val, (int, float)):
                continue
            amt = float(val)
            if amt <= 0:
                continue

            # 티커 추출 (title 속성 우선)
            ticker_raw = ""
            for p in props.values():
                if p.get("type") == "title":
                    ticker_raw = extract_text(p)
                    break
            ticker = re.split(r"[\s(/]", ticker_raw.upper())[0] if ticker_raw else ""
            venue = extract_text(props.get("계좌구성", {}))

            total_krw += amt
            if ticker:
                holdings_krw[ticker] = holdings_krw.get(ticker, 0) + int(round(amt))

            if ticker == "DBMF":
                dbmf_krw += amt
            elif ticker == "CTA":
                cta_krw += amt
            elif ticker in ("CASH", "KRW", "USD"):
                cash_krw += amt
            elif ("한투" in venue) or ("ISA" in venue.upper()):
                isa_etf_krw += amt

        if not data.get("has_more"):
            break
        cursor = data.get("next_cursor")

    # isa_krw는 한투 ISA ETF + 소액 예수금 잔돈 포함(isa + dbmf + cta == total_krw 일치)
    isa_krw = max(0.0, total_krw - dbmf_krw - cta_krw)
    return {
        "total_krw": int(round(total_krw)),
        "isa_krw": int(round(isa_krw)),
        "isa_etf_krw": int(round(isa_etf_krw)),
        "dbmf_krw": int(round(dbmf_krw)),
        "cta_krw": int(round(cta_krw)),
        "cash_krw": int(round(cash_krw)),
        "holdings_krw": holdings_krw,
    }


def encrypt_payload(payload: dict, passphrase: str) -> dict:
    salt = os.urandom(16)
    iv = os.urandom(12)
    key = hashlib.pbkdf2_hmac(
        "sha256", passphrase.encode("utf-8"), salt, PBKDF2_ITERATIONS, dklen=32
    )
    plaintext = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    ct = AESGCM(key).encrypt(iv, plaintext, None)
    return {
        "v": 2,
        "alg": "AES-256-GCM",
        "kdf": "PBKDF2-SHA256",
        "iter": PBKDF2_ITERATIONS,
        "salt": base64.b64encode(salt).decode("ascii"),
        "iv": base64.b64encode(iv).decode("ascii"),
        "ct": base64.b64encode(ct).decode("ascii"),
    }


def main() -> None:
    token = os.getenv("NOTION_TOKEN", "").strip()
    db_id = normalize_notion_db_id(os.getenv("NOTION_DB_ID", ""))
    passphrase = os.getenv("VAR_SYNC_PASSPHRASE", "").strip()

    if not token or not db_id:
        raise RuntimeError("NOTION_TOKEN 또는 NOTION_DB_ID 환경변수가 비어 있습니다.")
    if not passphrase:
        print("[SKIP] VAR_SYNC_PASSPHRASE 미설정 — 암호화 평가금 파일 생성을 건너뜁니다.")
        return

    breakdown = fetch_portfolio_breakdown_krw(token, db_id)
    if breakdown["total_krw"] <= 0:
        raise RuntimeError("노션 평가금액(원) 합계가 0 이하로 조회되어 갱신을 중단합니다.")

    now_str = datetime.now(TZ_KR).strftime("%Y-%m-%d %H:%M KST")
    breakdown["updated_kst"] = now_str

    enc_obj = encrypt_payload(breakdown, passphrase)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(enc_obj, indent=2), encoding="utf-8")
    # 보안상 평문 금액은 로그에 출력하지 않음
    print(f"[OK] Encrypted portfolio breakdown exported -> {OUT_FILE} ({now_str}, items={len(breakdown['holdings_krw'])})")


if __name__ == "__main__":
    main()
