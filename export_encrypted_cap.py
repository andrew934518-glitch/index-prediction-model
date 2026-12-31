"""
노션 5. 실계좌 통합 현황의 평가금액(원) 합계를 읽어
AES-256-GCM으로 암호화해 docs/var_cap.enc.json 으로 저장하는 스크립트.
- 공개 저장소 보안을 위해 평문 금액은 파일과 Actions 로그 어디에도 출력하지 않음.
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


def fetch_total_valuation_krw(token: str, db_id: str) -> float:
    url = f"https://api.notion.com/v1/databases/{db_id}/query"
    headers = {
        "Authorization": f"Bearer {token}",
        "Notion-Version": "2022-06-28",
        "Content-Type": "application/json",
    }
    total = 0.0
    cursor = None
    while True:
        body: dict = {"page_size": 100}
        if cursor:
            body["start_cursor"] = cursor
        resp = requests.post(url, headers=headers, json=body, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        for page in data.get("results", []):
            prop = page.get("properties", {}).get("평가금액(원)", {})
            val = prop.get("number")
            if isinstance(val, (int, float)):
                total += float(val)
        if not data.get("has_more"):
            break
        cursor = data.get("next_cursor")
    return total


def encrypt_payload(payload: dict, passphrase: str) -> dict:
    salt = os.urandom(16)
    iv = os.urandom(12)
    key = hashlib.pbkdf2_hmac(
        "sha256", passphrase.encode("utf-8"), salt, PBKDF2_ITERATIONS, dklen=32
    )
    plaintext = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    ct = AESGCM(key).encrypt(iv, plaintext, None)
    return {
        "v": 1,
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

    total_krw = fetch_total_valuation_krw(token, db_id)
    if total_krw <= 0:
        raise RuntimeError("노션 평가금액(원) 합계가 0 이하로 조회되어 갱신을 중단합니다.")

    now_str = datetime.now(TZ_KR).strftime("%Y-%m-%d %H:%M KST")
    enc_obj = encrypt_payload(
        {"total_krw": int(round(total_krw)), "updated_kst": now_str},
        passphrase,
    )

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(enc_obj, indent=2), encoding="utf-8")
    # 보안상 평문 금액은 로그에 출력하지 않음
    print(f"[OK] Encrypted portfolio valuation exported -> {OUT_FILE} ({now_str})")


if __name__ == "__main__":
    main()
