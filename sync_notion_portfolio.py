"""
Quant Portfolio 실계좌 통합 노션 동기화 (한투 ISA + 메리츠 Super365)
- v1.0 자동 유지: 메리츠 잔고가 1만 원 미만이면 기존 한투 ISA 100% 기준 유지
- v1.1 자동 전환: 메리츠 잔고가 1만 원 이상이거나 FORCE_V11_MODE=1 이면
                  Core 80%(한투 ISA) + DBMF 10% + CTA 10%(메리츠 Super365) + 2단 ±5%p 밴드 적용
- 공개 저장소 보안: 기본 실행 시 GitHub Actions 로그에 계좌 금액·보유 수량을 출력하지 않음
"""

import argparse
import json
import os
import re
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
for env_candidate in (BASE_DIR / ".env", BASE_DIR.parent / ".env", Path(".env"), Path("config.env")):
    if env_candidate.exists():
        load_dotenv(env_candidate)
        break
else:
    load_dotenv()

TZ_KR = timezone(timedelta(hours=9))

KIS_BASE = "https://openapi.koreainvestment.com:9443"
MERITZ_BASE = "https://openapi.imeritz.com:9443"
NOTION_API = "https://api.notion.com/v1"
NOTION_VERSION = "2022-06-28"

# 국내 상장 ETF(6자리 코드) 및 동일 지수 미국 ETF -> Quant Portfolio 표준 티커 매핑
KR_ETF_TO_MODEL = {
    # S&P500 -> SPY
    "VOO": "SPY",
    "IVV": "SPY",
    "SPLG": "SPY",
    "360750": "SPY",   # TIGER 미국S&P500
    "379800": "SPY",   # KODEX 미국S&P500
    # 나스닥100 -> QQQ
    "133690": "QQQ",   # TIGER 미국나스닥100
    # 한국 -> EWY
    "069500": "EWY",   # KODEX 200
    # 선진국 -> EFA
    "251350": "EFA",   # KODEX MSCI선진국
    # 필수소비재 -> XLP
    "453630": "XLP",   # KODEX 미국S&P500필수소비재
    # 하이일드 -> HYG
    "468380": "HYG",   # KODEX iShares미국하이일드액티브
    # 금 -> GLD
    "0066W0": "GLD",   # SOL 국제금
    "411060": "GLD",   # ACE KRX금현물
    # 미국 장기채 -> TLT
    "476760": "TLT",   # ACE 미국30년국채액티브(환노출) / 구 매핑 호환
    "453850": "TLT",   # ACE 미국30년국채액티브(H)
    # 미국 중기채 -> IEF
    "0085P0": "IEF",   # ACE 미국10년국채액티브(환노출)
    "305080": "IEF",   # TIGER 미국채10년선물
    # 달러 -> UUP
    "261240": "UUP",   # KODEX 미국달러선물
    # 단기채/현금성 -> SHY
    "0046A0": "SHY",   # TIGER 미국초단기(3개월이하)국채
    "459580": "SHY",   # KODEX CD금리액티브(합성)
    "423160": "SHY",   # KODEX KOFR금리액티브(합성)
}

MF_TICKERS = ("DBMF", "CTA")
MERITZ_ACTIVE_THRESHOLD_KRW = 10_000.0

REQUIRED_NOTION_SCHEMA = {
    "계좌구성": ("rich_text", {"rich_text": {}}),
    "평가금액(원)": ("number", {"number": {"format": "won"}}),
    "현재비중(%)": ("number", {"number": {"format": "number"}}),
    "목표비중(%)": ("number", {"number": {"format": "number"}}),
    "괴리(%p)": ("number", {"number": {"format": "number"}}),
    "액션": (
        "select",
        {
            "select": {
                "options": [
                    {"name": "매수 필요", "color": "blue"},
                    {"name": "매도 필요", "color": "red"},
                    {"name": "유지 (±5%p 이내)", "color": "green"},
                ]
            }
        },
    ),
    "조정금액(원)": ("number", {"number": {"format": "won"}}),
    "업데이트": ("rich_text", {"rich_text": {}}),
}


def _to_float(val, default: float = 0.0) -> float:
    if val is None or val == "":
        return default
    try:
        return float(str(val).replace(",", "").strip())
    except ValueError:
        return default


def normalize_notion_db_id(raw: str) -> str:
    text = raw.strip().split("?")[0]
    cleaned = text.replace("-", "")
    matches = re.findall(r"[0-9a-fA-F]{32}", cleaned)
    return matches[-1] if matches else raw.strip()


def validate_env(mode: str = "sync") -> None:
    if mode == "setup_notion":
        required = ["NOTION_TOKEN", "NOTION_DB_ID"]
    elif mode == "dry_run":
        required = ["KIS_APP_KEY", "KIS_APP_SECRET", "KIS_CANO"]
    else:
        required = ["KIS_APP_KEY", "KIS_APP_SECRET", "KIS_CANO", "NOTION_TOKEN", "NOTION_DB_ID"]

    missing = [k for k in required if not os.getenv(k, "").strip()]
    if missing:
        print(f"[설정 오류] 필수 환경변수가 비어 있습니다: {', '.join(missing)}")
        sys.exit(1)


def notion_headers() -> dict:
    return {
        "Authorization": f"Bearer {os.environ['NOTION_TOKEN'].strip()}",
        "Notion-Version": NOTION_VERSION,
        "Content-Type": "application/json",
    }


def ensure_notion_schema() -> tuple[str, str]:
    db_id = normalize_notion_db_id(os.environ["NOTION_DB_ID"])
    headers = notion_headers()

    res = requests.get(f"{NOTION_API}/databases/{db_id}", headers=headers, timeout=15)
    res.raise_for_status()
    existing_props = res.json().get("properties", {})

    patch_props = {}
    current_title_name = "티커"
    for prop_name, prop_meta in existing_props.items():
        if prop_meta.get("type") == "title":
            current_title_name = prop_name
            if prop_name != "티커":
                patch_props[prop_name] = {"name": "티커"}
            break

    for col_name, (expected_type, schema_def) in REQUIRED_NOTION_SCHEMA.items():
        if col_name not in existing_props or existing_props[col_name].get("type") != expected_type:
            patch_props[col_name] = schema_def

    if patch_props:
        p_res = requests.patch(
            f"{NOTION_API}/databases/{db_id}",
            headers=headers,
            json={"properties": patch_props},
            timeout=15,
        )
        p_res.raise_for_status()
        title_col = "티커"
    else:
        title_col = current_title_name if current_title_name == "티커" else "티커"

    return db_id, title_col


def get_usdkrw_rate() -> float:
    try:
        hist = yf.Ticker("KRW=X").history(period="5d")
        if not hist.empty:
            return float(hist["Close"].dropna().iloc[-1])
    except Exception:
        pass
    return 1400.0


# ======================== 1. 한국투자증권 중개형 ISA ========================
def get_kis_token() -> str:
    cache_path = BASE_DIR / ".kis_token.json"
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
    try:
        cache_path.write_text(
            json.dumps({"access_token": token, "expires_at": now + int(data.get("expires_in", 86400))}),
            encoding="utf-8",
        )
    except Exception:
        pass
    return token


def fetch_kis_isa_holdings(dump_raw: bool = False) -> list[dict]:
    """한국투자증권 중개형 ISA(상품코드 01) 보유 ETF 및 D+2 정산 예수금 조회."""
    token = get_kis_token()
    headers = {
        "content-type": "application/json; charset=utf-8",
        "authorization": f"Bearer {token}",
        "appkey": os.environ["KIS_APP_KEY"].strip(),
        "appsecret": os.environ["KIS_APP_SECRET"].strip(),
        "tr_id": "TTTC8434R",
        "custtype": "P",
    }
    params = {
        "CANO": os.environ["KIS_CANO"].strip(),
        "ACNT_PRDT_CD": os.getenv("KIS_ACNT_PRDT_CD", "01").strip(),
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
        print(f"[KIS ISA] output1={len(data.get('output1', []))}건, output2={len(data.get('output2', []))}건")

    rows = []
    for item in data.get("output1", []):
        qty = _to_float(item.get("hldg_qty"))
        evlu = _to_float(item.get("evlu_amt"))
        if qty <= 0 or evlu <= 0:
            continue
        code = str(item.get("pdno", "")).strip()
        model_sym = KR_ETF_TO_MODEL.get(code, code)
        rows.append({"ticker": model_sym, "source": "한투ISA", "value_krw": evlu})

    # D+2 가수도정산금액(prvs_rcdl_excc_amt) 우선 사용 -> 없을 때 dnca_tot_amt 폴백
    out2 = data.get("output2", [])
    if out2:
        raw_prvs = out2[0].get("prvs_rcdl_excc_amt")
        cash_krw = _to_float(raw_prvs) if raw_prvs not in (None, "") else _to_float(out2[0].get("dnca_tot_amt"))
        if cash_krw > 0:
            rows.append({"ticker": "CASH", "source": "한투ISA", "value_krw": cash_krw})
    return rows


# ======================== 2. 메리츠증권 Super365 (해외주식 + 외화/원화 예수금) ========================
def _extract_meritz_rows(payload) -> list[dict]:
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict):
        data = payload.get("data", payload)
        if isinstance(data, list):
            return [x for x in data if isinstance(x, dict)]
        if isinstance(data, dict):
            for k in ("list", "items", "holdings", "currencies", "output", "output1", "rows"):
                if isinstance(data.get(k), list):
                    return [x for x in data[k] if isinstance(x, dict)]
            # 단일 객체 반환 API(예: deposit)
            return [data]
    return []


def get_meritz_token(app_key: str, app_secret: str) -> str:
    res = requests.post(
        f"{MERITZ_BASE}/oauth2/token",
        headers={"content-type": "application/x-www-form-urlencoded"},
        data={
            "grant_type": "client_credentials",
            "client_id": app_key,
            "client_secret": app_secret,
            "scope": "login",
        },
        timeout=15,
    )
    res.raise_for_status()
    tok = res.json().get("access_token")
    if not tok:
        raise RuntimeError(f"메리츠 토큰 발급 실패: {res.json().get('rsp_cd')}")
    return tok


def fetch_meritz_super365_holdings(usdkrw_fallback: float, dump_raw: bool = False) -> list[dict]:
    """메리츠 Super365 해외주식 잔고(ovs_holdings) · 외화잔고(ovs_currencies) · 원화예수금(deposit) 조회."""
    app_key = os.getenv("MERITZ_APP_KEY", "").strip()
    app_secret = os.getenv("MERITZ_APP_SECRET", "").strip()
    if not app_key or not app_secret:
        return []

    token = get_meritz_token(app_key, app_secret)
    headers = {
        "authorization": f"Bearer {token}",
        "mac_address": f"{uuid.getnode():012x}",
    }

    rows: list[dict] = []
    fx_rates: dict[str, float] = {"USD": usdkrw_fallback, "KRW": 1.0}
    meritz_cash_krw = 0.0

    # 1) 외화잔고 및 메리츠 평가환율 조회 (GET /accounts/v1/me/overseas/currencies)
    try:
        cur_res = requests.get(f"{MERITZ_BASE}/accounts/v1/me/overseas/currencies", headers=headers, timeout=15)
        if cur_res.ok:
            cur_items = _extract_meritz_rows(cur_res.json())
            if dump_raw:
                print(f"[MERITZ ovs_currencies] {len(cur_items)}건")
            for it in cur_items:
                crcd = str(it.get("crcd") or "").strip().upper()
                exrt = _to_float(it.get("vltn_exrt"))
                if crcd and exrt > 0:
                    fx_rates[crcd] = exrt
                # 원화 환산 외화 예수금 (excl_wncr_vltn_amt 우선)
                fx_cash_krw = _to_float(it.get("excl_wncr_vltn_amt"))
                if fx_cash_krw <= 0:
                    frcr = _to_float(it.get("estm_frcr_amt")) or _to_float(it.get("frcr_amt"))
                    if frcr > 0 and crcd:
                        fx_cash_krw = frcr * fx_rates.get(crcd, usdkrw_fallback)
                if fx_cash_krw > 0:
                    meritz_cash_krw += fx_cash_krw
    except Exception as e:
        print(f"[WARN] 메리츠 외화잔고 조회 생략: {e}")

    # 2) 해외주식 종목별 잔고 조회 (GET /accounts/v1/me/overseas/holdings)
    try:
        h_res = requests.get(f"{MERITZ_BASE}/accounts/v1/me/overseas/holdings", headers=headers, timeout=15)
        if h_res.ok:
            h_items = _extract_meritz_rows(h_res.json())
            if dump_raw:
                print(f"[MERITZ ovs_holdings] {len(h_items)}건")
            for it in h_items:
                qty = _to_float(it.get("rmnd_dqty")) or _to_float(it.get("rmnd_qty"))
                if qty <= 0:
                    continue
                sym = str(it.get("ovrs_stck_symb_iscd") or "").strip().upper()
                if not sym:
                    raw_iscd = str(it.get("iscd") or "").strip().upper()
                    sym = raw_iscd.split(".")[0] if raw_iscd else ""
                if not sym:
                    continue

                crcd = str(it.get("crcd") or "USD").strip().upper()
                exrt = fx_rates.get(crcd, usdkrw_fallback if crcd == "USD" else 1.0)

                # 원화 평가금액 필드가 있으면 우선 사용, 없으면 수량 * 현재가 * 메리츠 평가환율
                val_krw = _to_float(it.get("wncr_vltn_amt")) or _to_float(it.get("ovrs_stck_vltn_amt"))
                if val_krw <= 0:
                    prc = _to_float(it.get("psnt_prc")) or _to_float(it.get("avrg_unpr"))
                    val_krw = qty * prc * exrt

                if val_krw > 0:
                    model_sym = KR_ETF_TO_MODEL.get(sym, sym)
                    rows.append({"ticker": model_sym, "source": "메리츠Super365", "value_krw": val_krw})
        else:
            print(f"[WARN] 메리츠 해외잔고 HTTP {h_res.status_code}")
    except Exception as e:
        print(f"[WARN] 메리츠 해외잔고 조회 생략: {e}")

    # 3) 원화 예수금 상세 조회 (deposit 경로 폴백 지원)
    for dep_path in ("/accounts/v1/me/deposit", "/accounts/v1/me/deposits"):
        try:
            d_res = requests.get(f"{MERITZ_BASE}{dep_path}", headers=headers, timeout=15)
            if not d_res.ok:
                continue
            d_items = _extract_meritz_rows(d_res.json())
            if dump_raw:
                print(f"[MERITZ deposit] {dep_path} -> {len(d_items)}건")
            for it in d_items:
                for key in (
                    "prvs_rcdl_excc_amt",
                    "d2_excc_amt",
                    "d2_dnca_amt",
                    "dnca_tot_amt",
                    "wncr_dnca_amt",
                    "ord_psbl_cash",
                ):
                    val = _to_float(it.get(key))
                    if val > 0:
                        meritz_cash_krw += val
                        break
            break
        except Exception:
            continue

    if meritz_cash_krw >= 1_000.0:
        rows.append({"ticker": "CASH", "source": "메리츠Super365", "value_krw": meritz_cash_krw})

    return rows


# ======================== 3. 목표 비중 & 2단 계층형 밴드 계산 ========================
def load_core_target_weights() -> dict[str, float]:
    env_src = os.getenv("ORDERS_CSV_SOURCE", "").strip()
    if env_src:
        src = env_src
    elif (BASE_DIR / "quant_portfolio_orders.csv").exists():
        src = str(BASE_DIR / "quant_portfolio_orders.csv")
    elif Path("quant_portfolio_orders.csv").exists():
        src = "quant_portfolio_orders.csv"
    else:
        src = "https://raw.githubusercontent.com/andrew934518-glitch/index-prediction-model/main/quant_portfolio_orders.csv"

    col = os.getenv("SPLIT_COLUMN", "unified_50_50_pct").strip()
    df = pd.read_csv(src)
    return {
        str(r["ticker"]).strip().upper(): float(r[col])
        for _, r in df.iterrows()
        if float(r[col]) > 0
    }


def build_summary_rows(
    holdings: list[dict],
    core_targets_100: dict[str, float],
    band_pct: float = 5.0,
) -> tuple[list[dict], str, float]:
    agg_val: dict[str, float] = {}
    agg_src: dict[str, set[str]] = {}
    meritz_total_krw = 0.0

    for h in holdings:
        t = h["ticker"]
        v = float(h["value_krw"])
        agg_val[t] = agg_val.get(t, 0.0) + v
        agg_src.setdefault(t, set()).add(h["source"])
        if h["source"] == "메리츠Super365":
            meritz_total_krw += v

    force_v11 = os.getenv("FORCE_V11_MODE", "").strip().lower() in ("1", "true", "yes")
    has_mf_holding = any(agg_val.get(t, 0.0) >= MERITZ_ACTIVE_THRESHOLD_KRW for t in MF_TICKERS)
    is_v11 = force_v11 or has_mf_holding or (meritz_total_krw >= MERITZ_ACTIVE_THRESHOLD_KRW)

    if is_v11:
        mode_name = "v1.1 (Core 80% + DBMF 10% + CTA 10%)"
        targets = {k: v * 0.80 for k, v in core_targets_100.items()}
        targets["DBMF"] = 10.0
        targets["CTA"] = 10.0
    else:
        mode_name = "v1.0 (Core 100% · 한투 ISA)"
        targets = dict(core_targets_100)

    total_krw = sum(agg_val.values())
    mf_val = sum(agg_val.get(t, 0.0) for t in MF_TICKERS)
    core_val = max(0.0, total_krw - mf_val)
    cur_mf_pct = (mf_val / total_krw * 100.0) if total_krw > 0 else 0.0
    tier1_breach = abs(cur_mf_pct - 20.0) >= band_pct

    all_tickers = sorted(set(agg_val.keys()) | set(targets.keys()))
    summary_rows = []

    for t in all_tickers:
        val = agg_val.get(t, 0.0)
        cur_pct = (val / total_krw * 100.0) if total_krw > 0 else 0.0
        tgt_pct = targets.get(t, 0.0)
        diff = cur_pct - tgt_pct
        adjust_krw = (tgt_pct - cur_pct) / 100.0 * total_krw

        if not is_v11:
            if abs(diff) < band_pct:
                action = "유지 (±5%p 이내)"
            elif diff < 0:
                action = "매수 필요"
            else:
                action = "매도 필요"
        else:
            # v1.1 2단 계층형 밴드 판정
            if t in MF_TICKERS:
                if tier1_breach:
                    if abs(diff) < 1.0:
                        action = "유지 (±5%p 이내)"
                    else:
                        action = "매수 필요" if diff < 0 else "매도 필요"
                else:
                    # 1단 밴드(15~25%) 내 -> 토스/메리츠 내부 DBMF:CTA 50:50 ±5%p(45~55%) 체크
                    in_mf_pct = (val / mf_val * 100.0) if mf_val > 0 else 0.0
                    in_mf_diff = in_mf_pct - 50.0
                    if abs(in_mf_diff) < band_pct:
                        action = "유지 (±5%p 이내)"
                    else:
                        action = "매수 필요" if in_mf_diff < 0 else "매도 필요"
            elif t == "CASH":
                action = "유지 (±5%p 이내)" if abs(diff) < band_pct else "매도 필요"
            else:
                # Core 내부 100% 기준 ±5%p 밴드 (전체 환산 ±4%p)
                in_core_cur = (val / core_val * 100.0) if core_val > 0 else 0.0
                in_core_tgt = core_targets_100.get(t, 0.0)
                in_core_diff = in_core_cur - in_core_tgt
                if abs(in_core_diff) < band_pct and not (tier1_breach and abs(diff) >= 4.0):
                    action = "유지 (±5%p 이내)"
                else:
                    action = "매수 필요" if diff < 0 else "매도 필요"

        summary_rows.append({
            "ticker": t,
            "sources": " + ".join(sorted(agg_src.get(t, {"미보유"}))),
            "value_krw": val,
            "cur_pct": cur_pct,
            "target_pct": tgt_pct,
            "diff_pct": diff,
            "action": action,
            "adjust_krw": adjust_krw,
        })

    summary_rows.sort(key=lambda x: (-x["target_pct"], -x["value_krw"]))
    return summary_rows, mode_name, total_krw


# ======================== 4. 노션 DB 동기화 ========================
def sync_to_notion(summary_rows: list[dict], updated_str: str) -> None:
    db_id, title_col = ensure_notion_schema()
    headers = notion_headers()

    q_res = requests.post(f"{NOTION_API}/databases/{db_id}/query", headers=headers, json={}, timeout=15)
    q_res.raise_for_status()
    existing = {}
    for page in q_res.json().get("results", []):
        title_arr = page.get("properties", {}).get(title_col, {}).get("title", [])
        if title_arr:
            existing[title_arr[0]["plain_text"].strip()] = page["id"]

    active_tickers = {row["ticker"] for row in summary_rows}

    for row in summary_rows:
        props = {
            title_col: {"title": [{"text": {"content": row["ticker"]}}]},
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

    # 매도 완료·제외된 기존 행이 수익률 합산에 남지 않도록 자동 정리
    for old_ticker, page_id in existing.items():
        if old_ticker in active_tickers:
            continue
        if old_ticker in KR_ETF_TO_MODEL:
            r = requests.patch(f"{NOTION_API}/pages/{page_id}", headers=headers, json={"archived": True}, timeout=15)
        else:
            zero_props = {
                "계좌구성": {"rich_text": [{"text": {"content": "미보유"}}]},
                "평가금액(원)": {"number": 0},
                "현재비중(%)": {"number": 0.0},
                "목표비중(%)": {"number": 0.0},
                "괴리(%p)": {"number": 0.0},
                "액션": {"select": {"name": "유지 (±5%p 이내)"}},
                "조정금액(원)": {"number": 0},
                "업데이트": {"rich_text": [{"text": {"content": updated_str}}]},
            }
            r = requests.patch(
                f"{NOTION_API}/pages/{page_id}",
                headers=headers,
                json={"properties": zero_props},
                timeout=15,
            )
        r.raise_for_status()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--setup-notion", action="store_true", help="노션 DB 9개 열 자동 구성")
    parser.add_argument("--dump-raw", action="store_true", help="연동 건수 진단 출력 (금액 비공개)")
    parser.add_argument("--dry-run", action="store_true", help="노션 미전송 테스트")
    parser.add_argument("--verbose", action="store_true", help="로컬 PC 전용 상세 표 출력")
    args = parser.parse_args()

    if args.setup_notion:
        validate_env(mode="setup_notion")
        ensure_notion_schema()
        print("[OK] 노션 DB 스키마 구성 완료")
        return

    validate_env(mode="dry_run" if args.dry_run else "sync")

    usdkrw = get_usdkrw_rate()
    holdings: list[dict] = []
    kis_rows = fetch_kis_isa_holdings(dump_raw=args.dump_raw)
    holdings.extend(kis_rows)

    meritz_rows = fetch_meritz_super365_holdings(usdkrw_fallback=usdkrw, dump_raw=args.dump_raw)
    holdings.extend(meritz_rows)

    core_targets_100 = load_core_target_weights()
    band_pct = float(os.getenv("BAND_PCT", "5.0"))
    summary_rows, mode_name, total_krw = build_summary_rows(holdings, core_targets_100, band_pct=band_pct)
    updated_str = datetime.now(TZ_KR).strftime("%Y-%m-%d %H:%M KST")

    # 공개 GitHub Actions 로그에는 개인 평가금 비공개 (로컬 --verbose 실행 시만 출력)
    print(
        f"[SYNC] Mode={mode_name} | KIS_rows={len(kis_rows)} | Meritz_rows={len(meritz_rows)} | "
        f"Notion_rows={len(summary_rows)} | USD/KRW={usdkrw:,.1f} | Updated={updated_str}"
    )
    if args.verbose:
        print(f"총 통합 평가금: {total_krw:,.0f}원")
        print(pd.DataFrame(summary_rows).to_string(index=False))

    if not args.dry_run:
        sync_to_notion(summary_rows, updated_str)
        print("[OK] 노션 실계좌 통합 현황 DB 동기화 완료")


if __name__ == "__main__":
    main()
