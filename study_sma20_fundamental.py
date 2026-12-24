"""
SMA 20일선 → 50·100·200일선 돌파 + SEC EDGAR 시점별(PIT) 펀더멘털 결합 백테스트
- 입력: study_sma20_breakout.py가 생성한 sma20_breakout_events.csv
- 선행편향 0%: 각 종목의 SEC XBRL 공시일(filed) 기준으로 돌파일(t) 이전(filed <= t) 공시만 재구성
- 검증 가설 (사전 고정 4종 + 결합 + 부실 대조군):
    A. 실적 가속형: 매출 YoY >= 15% & 매출 가속(ΔYoY > 0%p)
    B. 마진·퀄리티형: (GPM 또는 OPM YoY 확장 > 0%p) & TTM OCF 흑자 & Rule of 40 >= 35
    A+B. 풀 펀더멘털 게이트 (혁신 스크리너 핵심 기준)
    C. 공시 직후 PEAD형: 10-Q/10-K 공시 후 45일(약 30거래일) 이내 돌파 & 매출 성장 & 마진 확장
    D. 병목 턴어라운드형: (매출YoY > 재고YoY + 5%p 또는 선수금YoY > 매출YoY + 5%p) & 마진 확장
- 3중 검증: vs 비신호 S&P500(월별 클러스터링 t-검정) · vs 미충족 돌파군 스프레드 · 전/후반기(2016~2021 vs 2022~2026) 일관성
"""

import bisect
import json
import math
import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

TZ_KR = timezone(timedelta(hours=9))

SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "").strip()
if not SEC_USER_AGENT:
    raise RuntimeError(
        "SEC_USER_AGENT 환경변수가 비어 있습니다. GitHub Settings → Secrets → Actions에 등록해 주세요 "
        "(예: MyQuantStudy your_email@gmail.com)."
    )

SEC_HEADERS = {"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"}

EVENTS_CSV = Path("sma20_breakout_events.csv")
CACHE_DIR = Path("cache_sec_sma20")
SNAP_CACHE_FILE = CACHE_DIR / "sec_pit_snapshots_v1.json"
OUT_HTML = Path("docs/sma20_fundamental_study.html")
OUT_CSV = Path("sma20_fundamental_events.csv")

HORIZONS = [20, 60, 120, 252]
HORIZON_LABELS = {20: "20D (1개월)", 60: "60D (3개월)", 120: "120D (6개월)", 252: "252D (1년)"}
RT_COST = 0.0030                # 왕복 30bps (1단계와 동일)
MAX_STALE_DAYS = 210            # 분기 종료일로부터 210일 초과된 노후 공시는 매칭 제외
PEAD_CAL_DAYS = 45              # 공시(filed) 후 약 30거래일(달력 45일) 이내

VALID_FORMS = ("10-Q", "10-K", "10-Q/A", "10-K/A", "20-F", "20-F/A", "6-K")

FLOW_TAGS = {
    "rev": [
        ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax"),
        ("us-gaap", "RevenueFromContractWithCustomerIncludingAssessedTax"),
        ("us-gaap", "Revenues"),
        ("us-gaap", "SalesRevenueNet"),
        ("us-gaap", "SalesRevenueGoodsNet"),
        ("ifrs-full", "Revenue"),
        ("ifrs-full", "RevenueFromContractsWithCustomers"),
    ],
    "gp": [
        ("us-gaap", "GrossProfit"),
        ("ifrs-full", "GrossProfit"),
    ],
    "cogs": [
        ("us-gaap", "CostOfGoodsAndServicesSold"),
        ("us-gaap", "CostOfRevenue"),
        ("us-gaap", "CostOfGoodsSold"),
        ("ifrs-full", "CostOfSales"),
    ],
    "opinc": [
        ("us-gaap", "OperatingIncomeLoss"),
        ("ifrs-full", "ProfitLossFromOperatingActivities"),
    ],
    "ocf": [
        ("us-gaap", "NetCashProvidedByUsedInOperatingActivities"),
        ("ifrs-full", "CashFlowsFromUsedInOperatingActivities"),
    ],
    "capex": [
        ("us-gaap", "PaymentsToAcquirePropertyPlantAndEquipment"),
        ("us-gaap", "PaymentsToAcquireProductiveAssets"),
        ("ifrs-full", "PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities"),
    ],
}

INSTANT_TAGS = {
    "inv": [
        ("us-gaap", "InventoryNet"),
        ("us-gaap", "Inventories"),
        ("us-gaap", "InventoryFinishedGoodsNetOfReserves"),
        ("ifrs-full", "Inventories"),
    ],
    "def_rev": [
        ("us-gaap", "ContractWithCustomerLiabilityCurrent"),
        ("us-gaap", "ContractWithCustomerLiability"),
        ("us-gaap", "DeferredRevenueCurrent"),
        ("us-gaap", "DeferredRevenue"),
        ("us-gaap", "DeferredRevenueAndCreditsCurrent"),
    ],
}


def _parse_date(s: str) -> date | None:
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d").date()
    except Exception:
        return None


def _pick_units(units_dict: dict) -> list[dict] | None:
    if not units_dict:
        return None
    if "USD" in units_dict and units_dict["USD"]:
        return units_dict["USD"]
    best = max(
        ((k, v) for k, v in units_dict.items() if isinstance(v, list) and k != "shares"),
        key=lambda kv: len(kv[1]),
        default=(None, None),
    )
    return best[1]


def fetch_ticker_cik_map() -> dict[str, str]:
    url = "https://www.sec.gov/files/company_tickers.json"
    r = requests.get(url, headers=SEC_HEADERS, timeout=25)
    r.raise_for_status()
    raw = r.json()
    mapping: dict[str, str] = {}
    for item in raw.values():
        t = str(item.get("ticker", "")).strip().upper()
        cik = str(item.get("cik_str", "")).zfill(10)
        if not t:
            continue
        mapping[t] = cik
        mapping[t.replace(".", "-")] = cik
        mapping[t.replace("-", ".")] = cik
    return mapping


def _extract_raw_flow(facts_root: dict, tag_candidates: list[tuple[str, str]]) -> list[tuple[date, date, str, float]]:
    """여러 회계 태그(ASC 606 전환 전/후 포함)를 병합해 (start, end, filed, val) 리스트 반환."""
    recs: list[tuple[date, date, str, float]] = []
    seen_any = False
    for taxonomy, tag in tag_candidates:
        node = facts_root.get(taxonomy, {}).get(tag)
        if not node:
            continue
        units = _pick_units(node.get("units", {}))
        if not units:
            continue
        seen_any = True
        for rec in units:
            if rec.get("form", "") not in VALID_FORMS:
                continue
            st = _parse_date(str(rec.get("start", "")))
            en = _parse_date(str(rec.get("end", "")))
            filed = str(rec.get("filed", ""))[:10]
            val = rec.get("val")
            if not st or not en or len(filed) != 10 or val is None:
                continue
            days = (en - st).days
            if 70 <= days <= 385:
                recs.append((st, en, filed, float(val)))
        # rev는 ASC 606 전환(2018년) 때문에 상위 태그 2~3개 병합 필요, 나머지는 첫 유효 태그로 충분
        if seen_any and tag_candidates is not FLOW_TAGS["rev"] and len(recs) >= 16:
            break
    return recs


def _extract_raw_instant(facts_root: dict, tag_candidates: list[tuple[str, str]]) -> list[tuple[date, str, float]]:
    recs: list[tuple[date, str, float]] = []
    for taxonomy, tag in tag_candidates:
        node = facts_root.get(taxonomy, {}).get(tag)
        if not node:
            continue
        units = _pick_units(node.get("units", {}))
        if not units:
            continue
        for rec in units:
            if rec.get("form", "") not in VALID_FORMS:
                continue
            en = _parse_date(str(rec.get("end", "")))
            filed = str(rec.get("filed", ""))[:10]
            val = rec.get("val")
            if not en or len(filed) != 10 or val is None:
                continue
            recs.append((en, filed, float(val)))
    return recs


def _build_quarterly_asof(raw_recs: list[tuple[date, date, str, float]], asof_filed: str) -> dict[date, float]:
    """공시일 filed <= asof_filed 인 레코드만 사용해 분기 단독 수치 복원 (선행편향 0%)."""
    period_map: dict[tuple[date, date], tuple[str, float]] = {}
    for st, en, filed, val in raw_recs:
        if filed > asof_filed:
            continue
        key = (st, en)
        if key not in period_map or filed > period_map[key][0]:
            period_map[key] = (filed, val)

    standalone: dict[date, tuple[str, float]] = {}
    cumulative: list[tuple[date, date, str, float]] = []
    for (st, en), (filed, val) in period_map.items():
        days = (en - st).days
        if 75 <= days <= 105:
            if en not in standalone or filed > standalone[en][0]:
                standalone[en] = (filed, val)
        elif 160 <= days <= 385:
            cumulative.append((st, en, filed, val))

    all_items = [(st, en, filed, val) for (st, en), (filed, val) in period_map.items()]
    for st2, en2, f2, v2 in cumulative:
        if en2 in standalone:
            continue
        best_prev = None
        for st1, en1, f1, v1 in all_items:
            if abs((st2 - st1).days) <= 5 and 75 <= (en2 - en1).days <= 105:
                if best_prev is None or f1 > best_prev[0]:
                    best_prev = (f1, v1)
        if best_prev is not None:
            standalone[en2] = (f2, v2 - best_prev[1])

    return {en: val for en, (_, val) in standalone.items()}


def _build_instant_asof(raw_recs: list[tuple[date, str, float]], asof_filed: str) -> dict[date, float]:
    best: dict[date, tuple[str, float]] = {}
    for en, filed, val in raw_recs:
        if filed > asof_filed:
            continue
        if en not in best or filed > best[en][0]:
            best[en] = (filed, val)
    return {en: val for en, (_, val) in best.items()}


def _find_near(series: dict[date, float], target: date, tol_days: int = 10) -> float | None:
    if target in series:
        return series[target]
    best_d = tol_days + 1
    best_v = None
    for d, v in series.items():
        diff = abs((target - d).days)
        if diff <= tol_days and diff < best_d:
            best_d = diff
            best_v = v
    return best_v


def _find_yoy(series: dict[date, float], target: date) -> float | None:
    best_diff = 999
    best_val = None
    for d, v in series.items():
        diff = (target - d).days
        if 345 <= diff <= 385 and abs(diff - 365) < best_diff:
            best_diff = abs(diff - 365)
            best_val = v
    return best_val


def build_pit_snapshots_from_facts(facts_root: dict, max_filed_cutoff: str | None = None) -> list[dict]:
    """
    기업의 전체 XBRL facts로부터 각 공시일(filed) 시점마다 당시 관측 가능했던
    펀더멘털 스냅샷 리스트를 시간순으로 생성 (선행편향 0%).
    """
    raw_flow = {k: _extract_raw_flow(facts_root, tags) for k, tags in FLOW_TAGS.items()}
    raw_inst = {k: _extract_raw_instant(facts_root, tags) for k, tags in INSTANT_TAGS.items()}

    if max_filed_cutoff is not None:
        raw_flow = {k: [r for r in v if r[2] <= max_filed_cutoff] for k, v in raw_flow.items()}
        raw_inst = {k: [r for r in v if r[1] <= max_filed_cutoff] for k, v in raw_inst.items()}

    rev_raw = raw_flow["rev"]
    if not rev_raw:
        return []

    filed_dates = sorted({r[2] for r in rev_raw if r[2] >= "2015-01-01"})
    snapshots: list[dict] = []

    for f_dt in filed_dates:
        rev = _build_quarterly_asof(rev_raw, f_dt)
        if len(rev) < 6:
            continue
        dates = sorted(rev.keys())
        q0, q1 = dates[-1], dates[-2]
        r0 = rev[q0]
        r0_yoy = _find_yoy(rev, q0)
        r1 = rev[q1]
        r1_yoy = _find_yoy(rev, q1)
        if not r0_yoy or not r1_yoy or r0_yoy <= 0 or r1_yoy <= 0 or r0 <= 0:
            continue

        rev_yoy = (r0 / r0_yoy - 1.0) * 100.0
        rev_yoy_prev = (r1 / r1_yoy - 1.0) * 100.0
        rev_accel = rev_yoy - rev_yoy_prev

        # GPM & GPM YoY 변화
        gp = _build_quarterly_asof(raw_flow["gp"], f_dt)
        if q0 not in gp:
            cogs = _build_quarterly_asof(raw_flow["cogs"], f_dt)
            for d in dates[-8:]:
                if d in rev and d in cogs:
                    gp[d] = rev[d] - cogs[d]
        gpm_now = (gp[q0] / r0 * 100.0) if (q0 in gp) else None
        gp_yoy_v = _find_yoy(gp, q0)
        gpm_delta = (gpm_now - gp_yoy_v / r0_yoy * 100.0) if (gpm_now is not None and gp_yoy_v is not None) else None

        # OPM & OPM YoY 변화
        op = _build_quarterly_asof(raw_flow["opinc"], f_dt)
        opm_now = (op[q0] / r0 * 100.0) if (q0 in op) else None
        op_yoy_v = _find_yoy(op, q0)
        opm_delta = (opm_now - op_yoy_v / r0_yoy * 100.0) if (opm_now is not None and op_yoy_v is not None) else None

        # TTM OCF / FCF 마진 / Rule of 40
        last4 = dates[-4:]
        ttm_rev = sum(rev[d] for d in last4)
        ocf = _build_quarterly_asof(raw_flow["ocf"], f_dt)
        capex = _build_quarterly_asof(raw_flow["capex"], f_dt)

        ocf_vals = [ocf[d] for d in last4 if d in ocf]
        ttm_ocf = sum(ocf_vals) if len(ocf_vals) == 4 else None
        capex_vals = [abs(capex[d]) for d in last4 if d in capex]
        ttm_fcf = (ttm_ocf - sum(capex_vals)) if (ttm_ocf is not None and len(capex_vals) >= 3) else ttm_ocf
        fcf_margin = (ttm_fcf / ttm_rev * 100.0) if (ttm_fcf is not None and ttm_rev > 0) else None
        profit_m = fcf_margin if fcf_margin is not None else (opm_now if opm_now is not None else None)
        rule_of_40 = (rev_yoy + profit_m) if profit_m is not None else None

        # 병목 지표: 재고 YoY & 선수금(Contract Liability / Deferred Revenue) YoY
        inv = _build_instant_asof(raw_inst["inv"], f_dt)
        inv0 = _find_near(inv, q0)
        inv_yoy_v = _find_yoy(inv, q0)
        inv_yoy = ((inv0 / inv_yoy_v - 1.0) * 100.0) if (inv0 is not None and inv_yoy_v is not None and inv_yoy_v > 0) else None

        drev = _build_instant_asof(raw_inst["def_rev"], f_dt)
        d0 = _find_near(drev, q0)
        d_yoy_v = _find_yoy(drev, q0)
        def_rev_yoy = ((d0 / d_yoy_v - 1.0) * 100.0) if (d0 is not None and d_yoy_v is not None and d_yoy_v > 0) else None

        snapshots.append({
            "filed": f_dt,
            "q_end": q0.isoformat(),
            "rev_yoy": round(rev_yoy, 2),
            "rev_accel": round(rev_accel, 2),
            "gpm_delta": round(gpm_delta, 2) if gpm_delta is not None else None,
            "opm_delta": round(opm_delta, 2) if opm_delta is not None else None,
            "ocf_pos": bool(ttm_ocf > 0) if ttm_ocf is not None else None,
            "rule40": round(rule_of_40, 2) if rule_of_40 is not None else None,
            "inv_yoy": round(inv_yoy, 2) if inv_yoy is not None else None,
            "def_rev_yoy": round(def_rev_yoy, 2) if def_rev_yoy is not None else None,
        })

    return snapshots


def fetch_company_facts(cik: str) -> dict | None:
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    for attempt in range(2):
        try:
            r = requests.get(url, headers=SEC_HEADERS, timeout=25)
            if r.status_code == 200:
                return r.json().get("facts", {})
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            return None
        except Exception:
            time.sleep(1.0)
    return None


def verify_pit_integrity(ticker_cik: dict[str, str], merged_df: pd.DataFrame) -> dict:
    """1) 전 이벤트 filed <= event_date 검증 + 2) AAPL 2023-12-31 절단 재구성 100% 일치 검증."""
    matched = merged_df[merged_df["sec_matched"]]
    bad_dates = int((matched["filed_date"] > matched["date"]).sum())

    trunc_ok = False
    trunc_cnt = 0
    aapl_cik = ticker_cik.get("AAPL")
    if aapl_cik:
        facts = fetch_company_facts(aapl_cik)
        if facts:
            full_snaps = [s for s in build_pit_snapshots_from_facts(facts) if s["filed"] <= "2023-12-31"]
            cut_snaps = build_pit_snapshots_from_facts(facts, max_filed_cutoff="2023-12-31")
            trunc_ok = (full_snaps == cut_snaps) and len(full_snaps) >= 20
            trunc_cnt = len(full_snaps)

    passed = (bad_dates == 0) and trunc_ok
    detail = (
        f"PASS (전건 filed≤t 위반 0건 · AAPL 절단 스냅샷 {trunc_cnt}개 100% 일치)"
        if passed
        else f"FAIL (위반 {bad_dates}건 · AAPL 절단 일치={trunc_ok})"
    )
    return {"passed": passed, "detail": detail}


def summarize_horizon(df: pd.DataFrame, h: int) -> dict | None:
    col_r = f"r_{h}"
    col_spy = f"ex_spy_{h}"
    col_u = f"ex_univ_{h}"
    sub = df.dropna(subset=[col_r])
    n = len(sub)
    if n == 0:
        return None

    r = sub[col_r].values
    r_net = r - RT_COST
    wins = r[r > 0]
    losses = r[r <= 0]
    avg_win = float(wins.mean() * 100.0) if len(wins) else 0.0
    avg_loss = float(losses.mean() * 100.0) if len(losses) else 0.0
    payoff = (avg_win / abs(avg_loss)) if avg_loss < 0 else float("inf")

    ex_spy = sub[col_spy].dropna().values
    ex_u_df = sub.dropna(subset=[col_u])

    m_means = ex_u_df.groupby("ym")[col_u].mean().values
    m_cnt = len(m_means)
    if m_cnt >= 5 and np.std(m_means, ddof=1) > 1e-12:
        t_stat = float(np.mean(m_means) / (np.std(m_means, ddof=1) / math.sqrt(m_cnt)))
        p_val = float(math.erfc(abs(t_stat) / math.sqrt(2.0)))
    else:
        t_stat, p_val = 0.0, 1.0

    return {
        "n": n,
        "months": m_cnt,
        "win_gross": float((r > 0).mean() * 100.0),
        "win_net": float((r_net > 0).mean() * 100.0),
        "mean_gross": float(r.mean() * 100.0),
        "mean_net": float(r_net.mean() * 100.0),
        "median_gross": float(np.median(r) * 100.0),
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "payoff": payoff,
        "ex_spy": float(ex_spy.mean() * 100.0) if len(ex_spy) else 0.0,
        "beat_spy": float((ex_spy > 0).mean() * 100.0) if len(ex_spy) else 0.0,
        "ex_univ": float(ex_u_df[col_u].mean() * 100.0) if len(ex_u_df) else 0.0,
        "t_univ": t_stat,
        "p_univ": p_val,
    }


def summarize_filter_spread(matched_df: pd.DataFrame, cond_mask: pd.Series, h: int = 60) -> dict | None:
    """동일 월(ym) 내 [조건 충족 돌파 - 미충족 돌파] 쌍대(paired) 초과수익 t-검정."""
    col_r = f"r_{h}"
    valid = matched_df.dropna(subset=[col_r]).copy()
    valid["_flag"] = cond_mask.reindex(valid.index).fillna(False).values

    g_yes = valid[valid["_flag"]].groupby("ym")[col_r].mean()
    g_no = valid[~valid["_flag"]].groupby("ym")[col_r].mean()
    common = g_yes.index.intersection(g_no.index)
    if len(common) < 5:
        return None
    diff = (g_yes.loc[common] - g_no.loc[common]).values
    sd = float(np.std(diff, ddof=1))
    mean_d = float(np.mean(diff) * 100.0)
    if sd > 1e-12:
        t_s = float(np.mean(diff) / (sd / math.sqrt(len(diff))))
        p_v = float(math.erfc(abs(t_s) / math.sqrt(2.0)))
    else:
        t_s, p_v = 0.0, 1.0
    return {"months": len(common), "spread": mean_d, "t": t_s, "p": p_v}


def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def verdict_badge(t_val: float, p_val: float, n: int) -> str:
    if n < 30:
        return "<span class='sub'>표본 부족</span>"
    if t_val >= 2.0 and p_val < 0.05:
        return "<span class='pos'>GO (유의한 양(+) 알파)</span>"
    if t_val <= -2.0 and p_val < 0.05:
        return "<span class='danger'>유의한 음(-) 열위</span>"
    return "<span class='warn'>유의성 없음 (노이즈)</span>"


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SMA 20 돌파 + SEC 펀더멘털 시점별(PIT) 결합 검증</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    background: #191919; color: #e6e6e6;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans KR", sans-serif;
    padding: 8px; overflow-x: hidden;
  }
  .card { max-width: 1240px; margin: 0 auto; background: #202020; border: 1px solid #2e2e2e; border-radius: 10px; padding: 12px 14px; }
  .head { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }
  .head h2 { font-size: 15px; font-weight: 700; color: #f3f3f3; }
  .meta { font-size: 11px; color: #8b949e; }
  .diag-bar { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
  .pill { font-size: 10.5px; padding: 3px 8px; border-radius: 5px; background: #191919; border: 1px solid #2e2e2e; color: #c9d1d9; }
  .pill.ok { border-color: #244a34; background: #16261d; color: #3fb950; font-weight: 600; }
  .pill.warn { border-color: #4c3f1d; background: #262115; color: #e3b341; font-weight: 600; }
  .pill.danger { border-color: #5a2626; background: #2b1818; color: #ff7b72; font-weight: 600; }
  .pill.blue { border-color: #1f4266; background: #132030; color: #58a6ff; font-weight: 600; }
  .section-title { font-size: 12px; font-weight: 700; color: #c9d1d9; margin: 12px 0 5px; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; margin-top: 8px; }
  .panel { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 8px 10px; }
  .chart-box { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 8px; height: 230px; }
  table { width: 100%; border-collapse: collapse; font-size: 11px; }
  th, td { padding: 4.5px 6px; border-bottom: 1px solid #2a2a2a; text-align: left; font-variant-numeric: tabular-nums; }
  th { color: #8b949e; font-weight: 600; background: #1a1a1a; }
  tr.hl { background: #17261d; }
  tr.base { background: #1e2228; }
  .pos { color: #3fb950; font-weight: 700; }
  .ok { color: #58a6ff; font-weight: 700; }
  .warn { color: #e3b341; font-weight: 700; }
  .danger { color: #ff7b72; font-weight: 700; }
  .sub { color: #8b949e; font-size: 10px; }
  .note { margin-top: 10px; font-size: 10.5px; color: #8b949e; line-height: 1.55; background: #181818; border: 1px solid #2b2b2b; border-radius: 6px; padding: 8px 10px; }
  @media (max-width: 900px) { .grid-2 { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="card">
  <div class="head">
    <h2>SMA 20 → 50·100·200일선 돌파 + SEC EDGAR 시점별(PIT) 펀더멘털 결합 검증</h2>
    <div class="meta">기간: __PERIOD__ | 진입: t+1 종가 | 비용: 왕복 30bps | 공시 기준: filed ≤ 돌파일(선행편향 0%) | Updated: __NOW__</div>
  </div>

  <div class="diag-bar">__BADGES__</div>

  <div class="section-title">1. 핵심 결과: 펀더멘털 조합별 60거래일(3개월) 성과 &amp; 미충족 돌파군 대비 스프레드</div>
  <table>
    <thead>
      <tr>
        <th>펀더멘털 결합 조건 (SMA20 3선 돌파 + α)</th><th>표본 (월수)</th><th>상승확률</th>
        <th>평균 (비용후)</th><th>중앙값</th><th>손익비</th><th>vs SPY (승률)</th>
        <th>vs 비신호 S&amp;P500</th><th>월별 t (p값)</th><th>충족-미충족 스프레드 (t)</th><th>판정</th>
      </tr>
    </thead>
    <tbody>__MAIN_ROWS__</tbody>
  </table>

  <div class="grid-2">
    <div class="chart-box"><canvas id="alphaChart"></canvas></div>
    <div class="chart-box"><canvas id="oosChart"></canvas></div>
  </div>

  <div class="section-title">2. 외표본(OOS) 기간 일관성 검증 (전반기 2016~2021 vs 후반기 2022~2026 · 60일 보유 기준)</div>
  <table>
    <thead>
      <tr>
        <th>펀더멘털 결합 조건</th>
        <th>전반기 표본</th><th>전반기 vs 비신호 (t)</th><th>전반기 vs SPY</th>
        <th>후반기 표본</th><th>후반기 vs 비신호 (t)</th><th>후반기 vs SPY</th><th>OOS 일관성</th>
      </tr>
    </thead>
    <tbody>__OOS_ROWS__</tbody>
  </table>

  <div class="grid-2">
    <div class="panel">
      <div class="section-title" style="margin-top:0;">3. 다중 보유기간(20D~252D) 비교 — 핵심 4개 조합 (vs 비신호 S&amp;P500 &amp; 월별 t값)</div>
      <table>
        <thead><tr><th>조건</th><th>20D (1개월)</th><th>60D (3개월)</th><th>120D (6개월)</th><th>252D (1년)</th></tr></thead>
        <tbody>__HORIZON_ROWS__</tbody>
      </table>
    </div>

    <div class="panel">
      <div class="section-title" style="margin-top:0;">4. 최근 20거래일 돌파 종목 중 펀더멘털 매칭 현황 (참고용)</div>
      <table>
        <thead><tr><th>돌파일</th><th>티커</th><th>매출YoY (가속)</th><th>GPM/OPM Δ</th><th>Rule40</th><th>통과 태그</th></tr></thead>
        <tbody>__RECENT_ROWS__</tbody>
      </table>
    </div>
  </div>

  <div class="note">
    <b>[판정 기준 (Go / No-Go)]</b><br />
    1) <b>충족-미충족 스프레드</b>: 같은 달(YYYY-MM)에 SMA20 돌파가 뜬 종목들끼리 비교했을 때, 해당 펀더멘털을 갖춘 종목이 갖추지 못한 종목보다 얼마나 더 올랐는지를 뜻합니다. 여기서 양(+)의 t값이 떠야 펀더멘털 필터의 순수 효과가 입증됩니다.<br />
    2) <b>모델화 진행(Go) 조건</b>: ① <b>vs 비신호 S&amp;P500 월별 t ≥ +2.0 (p &lt; 0.05)</b>, ② <b>vs SPY 초과수익 플러스(+)</b>, ③ <b>전반기(2016~2021)·후반기(2022~2026) 모두 양(+)의 알파 유지</b> 3가지를 동시에 통과하는 조건만 실전 포트폴리오 모델로 승격합니다.
  </div>
</div>

<script>
const d = __CHART_JSON__;
new Chart(document.getElementById('alphaChart'), {
  type: 'bar',
  data: {
    labels: d.labels,
    datasets: [
      { label: 'vs 비신호 S&P500 (%p)', data: d.ex_univ, backgroundColor: d.ex_univ.map(v => v >= 0 ? '#3fb950' : '#ff7b72') },
      { label: 'vs SPY (%p)', data: d.ex_spy, backgroundColor: '#58a6ff' }
    ]
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    plugins: {
      title: { display: true, text: '조합별 60일(3개월) 초과수익 비교 (vs 비신호 S&P500 · vs SPY)', color: '#c9d1d9', font: { size: 11 } },
      legend: { labels: { color: '#c9d1d9', font: { size: 9.5 }, boxWidth: 10 } }
    },
    scales: {
      x: { ticks: { color: '#8b949e', font: { size: 9.5 } }, grid: { color: '#262626' } },
      y: { ticks: { color: '#8b949e', font: { size: 10 }, callback: v => v + '%p' }, grid: { color: '#262626' } }
    }
  }
});

new Chart(document.getElementById('oosChart'), {
  type: 'bar',
  data: {
    labels: d.labels,
    datasets: [
      { label: '전반기 2016~2021 vs 비신호 (%p)', data: d.oos_early, backgroundColor: '#58a6ff' },
      { label: '후반기 2022~2026 vs 비신호 (%p)', data: d.oos_late, backgroundColor: '#ffa657' }
    ]
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    plugins: {
      title: { display: true, text: '전반기 vs 후반기 외표본(OOS) 알파 일관성 (60일 기준)', color: '#c9d1d9', font: { size: 11 } },
      legend: { labels: { color: '#c9d1d9', font: { size: 9.5 }, boxWidth: 10 } }
    },
    scales: {
      x: { ticks: { color: '#8b949e', font: { size: 9.5 } }, grid: { color: '#262626' } },
      y: { ticks: { color: '#8b949e', font: { size: 10 }, callback: v => v + '%p' }, grid: { color: '#262626' } }
    }
  }
});
</script>
</body>
</html>
"""


def main() -> None:
    if not EVENTS_CSV.exists():
        raise FileNotFoundError(
            f"{EVENTS_CSV} 파일이 없습니다. 먼저 study_sma20_breakout.py 워크플로우를 실행해 주세요."
        )

    ev_df = pd.read_csv(EVENTS_CSV)
    unique_tickers = sorted(ev_df["ticker"].astype(str).unique().tolist())
    print(f"[1/4] 1단계 돌파 이벤트 로드 완료: {len(ev_df):,}건 | 고유 티커 {len(unique_tickers)}개")

    ticker_cik = fetch_ticker_cik_map()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    snap_cache: dict[str, list[dict]] = {}
    if SNAP_CACHE_FILE.exists():
        try:
            snap_cache = json.loads(SNAP_CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            snap_cache = {}

    to_fetch = [t for t in unique_tickers if t not in snap_cache and t in ticker_cik]
    print(f"[2/4] SEC EDGAR PIT 스냅샷 수집 (캐시 {len(snap_cache)}개 | 신규 조회 {len(to_fetch)}개)...")

    for idx, sym in enumerate(to_fetch, start=1):
        facts = fetch_company_facts(ticker_cik[sym])
        snap_cache[sym] = build_pit_snapshots_from_facts(facts) if facts else []
        if idx % 50 == 0 or idx == len(to_fetch):
            print(f"    진행: {idx}/{len(to_fetch)}")
            SNAP_CACHE_FILE.write_text(json.dumps(snap_cache), encoding="utf-8")
        time.sleep(0.13)  # SEC 10 req/s 제한 준수

    if to_fetch:
        SNAP_CACHE_FILE.write_text(json.dumps(snap_cache), encoding="utf-8")

    # 3) 각 이벤트 날짜(t)에 대해 엄격히 filed <= t 인 최신 스냅샷 결합
    print("[3/4] 돌파일(t) 기준 시점별(filed ≤ t) 펀더멘털 매칭 중...")
    filed_index_map = {
        sym: [s["filed"] for s in snaps]
        for sym, snaps in snap_cache.items()
        if snaps
    }

    extra_rows = []
    for row in ev_df.itertuples(index=False):
        sym = str(row.ticker)
        ev_date_str = str(row.date)
        f_list = filed_index_map.get(sym)
        matched = None
        days_since_filed = np.nan

        if f_list:
            pos = bisect.bisect_right(f_list, ev_date_str) - 1
            if pos >= 0:
                cand = snap_cache[sym][pos]
                ev_dt = _parse_date(ev_date_str)
                q_dt = _parse_date(cand["q_end"])
                f_dt = _parse_date(cand["filed"])
                if ev_dt and q_dt and f_dt and (ev_dt - q_dt).days <= MAX_STALE_DAYS:
                    matched = cand
                    days_since_filed = float((ev_dt - f_dt).days)

        if matched:
            extra_rows.append({
                "sec_matched": True,
                "filed_date": matched["filed"],
                "q_end": matched["q_end"],
                "days_since_filed": days_since_filed,
                "rev_yoy": matched["rev_yoy"],
                "rev_accel": matched["rev_accel"],
                "gpm_delta": matched["gpm_delta"],
                "opm_delta": matched["opm_delta"],
                "ocf_pos": matched["ocf_pos"],
                "rule40": matched["rule40"],
                "inv_yoy": matched["inv_yoy"],
                "def_rev_yoy": matched["def_rev_yoy"],
            })
        else:
            extra_rows.append({
                "sec_matched": False,
                "filed_date": "",
                "q_end": "",
                "days_since_filed": np.nan,
                "rev_yoy": np.nan,
                "rev_accel": np.nan,
                "gpm_delta": np.nan,
                "opm_delta": np.nan,
                "ocf_pos": None,
                "rule40": np.nan,
                "inv_yoy": np.nan,
                "def_rev_yoy": np.nan,
            })

    merged = pd.concat([ev_df.reset_index(drop=True), pd.DataFrame(extra_rows)], axis=1)
    merged.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    pit_check = verify_pit_integrity(ticker_cik, merged)
    mdf = merged[merged["sec_matched"]].copy()
    match_pct = len(mdf) / max(1, len(merged)) * 100.0
    print(f"    매칭 완료: {len(mdf):,}/{len(merged):,}건 ({match_pct:.1f}%) | 선행편향 검증: {pit_check['detail']}")

    # 사전 고정된 펀더멘털 플래그 정의
    margin_exp = (mdf["gpm_delta"].fillna(-999) > 0) | (mdf["opm_delta"].fillna(-999) > 0)
    ocf_pos = mdf["ocf_pos"].fillna(False).astype(bool)

    cond_A = (mdf["rev_yoy"] >= 15.0) & (mdf["rev_accel"] > 0.0)
    cond_B = margin_exp & ocf_pos & (mdf["rule40"].fillna(-999) >= 35.0)
    cond_AB = cond_A & cond_B
    cond_C = (mdf["days_since_filed"] <= PEAD_CAL_DAYS) & (mdf["rev_yoy"] > 0.0) & margin_exp

    inv_squeeze = mdf["inv_yoy"].notna() & (mdf["rev_yoy"] > 0.0) & (mdf["rev_yoy"] > mdf["inv_yoy"] + 5.0)
    def_surge = mdf["def_rev_yoy"].notna() & (mdf["def_rev_yoy"] > 0.0) & (mdf["def_rev_yoy"] > mdf["rev_yoy"] + 5.0)
    cond_D = (inv_squeeze | def_surge) & margin_exp
    cond_D_bottom = cond_D & (~mdf["is_uptrend"].astype(bool))
    cond_weak = (mdf["rev_yoy"] < 0.0) | ((~margin_exp) & (~ocf_pos))

    groups = [
        ("기준선: SEC 매칭 전체 돌파", pd.Series(True, index=mdf.index), "base", "전체"),
        ("A. 실적 가속형 (매출YoY≥15% & 가속)", cond_A, "", "A.실적가속"),
        ("B. 마진·퀄리티형 (마진확장 & OCF+ & Rule40≥35)", cond_B, "", "B.퀄리티"),
        ("A+B. 풀 혁신 게이트 (A & B 동시 충족)", cond_AB, "hl", "A+B.풀게이트"),
        ("C. 공시 직후 PEAD형 (공시 45일내 & 성장·마진확장)", cond_C, "", "C.PEAD"),
        ("D. 병목 턴어라운드형 (재고소진/선수금↑ & 마진확장)", cond_D, "", "D.병목"),
        ("D-2. 역배열 바닥탈출(SMA50<200) + 병목", cond_D_bottom, "", "D2.바닥+병목"),
        ("대조군: 펀더멘털 부실 돌파 (역성장 또는 적자·마진악화)", cond_weak, "", "대조군(부실)"),
    ]

    # 4) 리포트 표 생성
    print("[4/4] 통계 검정 및 HTML 리포트 생성 중...")
    main_rows, oos_rows = [], []
    chart_labels, chart_ex_u, chart_ex_s, chart_early, chart_late = [], [], [], [], []

    best_tag, best_t = "없음", -99.0
    for lbl, mask, row_cls, short_lbl in groups:
        sub = mdf[mask]
        st = summarize_horizon(sub, 60)
        if not st:
            main_rows.append(f"<tr><td><b>{lbl}</b></td><td colspan='10'>표본 없음</td></tr>")
            continue

        if row_cls == "base":
            sp_html = "<span class='sub'>기준선</span>"
        else:
            sp = summarize_filter_spread(mdf, mask, 60)
            if sp:
                sp_cls = "pos" if sp["spread"] > 0 else "danger"
                sp_html = f"<span class='{sp_cls}'>{sp['spread']:+.2f}%p</span> <span class='sub'>(t={sp['t']:+.2f})</span>"
            else:
                sp_html = "<span class='sub'>표본부족</span>"

        if row_cls != "base" and "대조군" not in lbl and st["n"] >= 30 and st["t_univ"] > best_t:
            best_t = st["t_univ"]
            best_tag = f"{short_lbl} ({st['ex_univ']:+.2f}%p, t={st['t_univ']:+.2f})"

        tr_attr = f" class='{row_cls}'" if row_cls else ""
        ex_u_cls = "pos" if st["ex_univ"] > 0 else "danger"
        ex_s_cls = "pos" if st["ex_spy"] > 0 else "danger"

        main_rows.append(
            f"<tr{tr_attr}><td><b>{lbl}</b></td>"
            f"<td>{st['n']:,} <span class='sub'>({st['months']}m)</span></td>"
            f"<td><b>{st['win_gross']:.1f}%</b></td>"
            f"<td>{st['mean_gross']:+.2f}% <span class='sub'>({st['mean_net']:+.2f}%)</span></td>"
            f"<td>{st['median_gross']:+.2f}%</td>"
            f"<td>{st['payoff']:.2f}</td>"
            f"<td class='{ex_s_cls}'>{st['ex_spy']:+.2f}%p <span class='sub'>({st['beat_spy']:.1f}%)</span></td>"
            f"<td class='{ex_u_cls}'>{st['ex_univ']:+.2f}%p</td>"
            f"<td>{st['t_univ']:+.2f} <span class='sub'>({fmt_p(st['p_univ'])})</span></td>"
            f"<td>{sp_html}</td>"
            f"<td>{verdict_badge(st['t_univ'], st['p_univ'], st['n'])}</td></tr>"
        )

        # 전/후반기 OOS 일관성
        st_e = summarize_horizon(sub[sub["year"] <= 2021], 60)
        st_l = summarize_horizon(sub[sub["year"] >= 2022], 60)
        e_u = st_e["ex_univ"] if st_e else 0.0
        l_u = st_l["ex_univ"] if st_l else 0.0
        if st_e and st_l and e_u > 0 and l_u > 0:
            cons_html = "<span class='pos'>양 구간 플러스(+)</span>"
        elif st_e and st_l and e_u < 0 and l_u < 0:
            cons_html = "<span class='danger'>양 구간 열위(-)</span>"
        else:
            cons_html = "<span class='warn'>구간 불일치</span>"

        oos_rows.append(
            f"<tr{tr_attr}><td><b>{lbl}</b></td>"
            f"<td>{st_e['n'] if st_e else 0:,}</td>"
            f"<td class='{'pos' if e_u>0 else 'danger'}'>{e_u:+.2f}%p <span class='sub'>(t={st_e['t_univ']:+.2f})</span></td>"
            f"<td class='{'pos' if (st_e and st_e['ex_spy']>0) else 'danger'}'>{(st_e['ex_spy'] if st_e else 0.0):+.2f}%p</td>"
            f"<td>{st_l['n'] if st_l else 0:,}</td>"
            f"<td class='{'pos' if l_u>0 else 'danger'}'>{l_u:+.2f}%p <span class='sub'>(t={st_l['t_univ']:+.2f})</span></td>"
            f"<td class='{'pos' if (st_l and st_l['ex_spy']>0) else 'danger'}'>{(st_l['ex_spy'] if st_l else 0.0):+.2f}%p</td>"
            f"<td>{cons_html}</td></tr>"
        )

        chart_labels.append(short_lbl)
        chart_ex_u.append(round(st["ex_univ"], 2))
        chart_ex_s.append(round(st["ex_spy"], 2))
        chart_early.append(round(e_u, 2))
        chart_late.append(round(l_u, 2))

    # 다중 보유기간 표 (핵심 5개)
    horizon_rows = []
    for lbl, mask in [
        ("기준선 (전체)", pd.Series(True, index=mdf.index)),
        ("A. 실적 가속", cond_A),
        ("B. 마진·퀄리티", cond_B),
        ("A+B. 풀 게이트", cond_AB),
        ("C. 공시 직후 PEAD", cond_C),
        ("D. 병목 턴어라운드", cond_D),
    ]:
        sub = mdf[mask]
        cells = []
        for h in HORIZONS:
            sh = summarize_horizon(sub, h)
            if not sh:
                cells.append("<td>-</td>")
            else:
                cc = "pos" if sh["ex_univ"] > 0 else "danger"
                star = " ★" if (sh["t_univ"] >= 2.0 and sh["p_univ"] < 0.05) else ""
                cells.append(
                    f"<td class='{cc}'>{sh['ex_univ']:+.2f}%p <span class='sub'>(t={sh['t_univ']:+.2f}){star}</span></td>"
                )
        horizon_rows.append(f"<tr><td><b>{lbl}</b></td>{''.join(cells)}</tr>")

    # 최근 20거래일 돌파 종목 중 SEC 매칭 결과
    mdf["tag_str"] = ""
    for tag_nm, m_ser in [("A", cond_A), ("B", cond_B), ("C", cond_C), ("D", cond_D)]:
        mdf.loc[m_ser, "tag_str"] = mdf.loc[m_ser, "tag_str"].apply(lambda x: f"{x},{tag_nm}" if x else tag_nm)

    recent_dates = sorted(ev_df["date"].unique())[-20:]
    rec_sub = mdf[mdf["date"].isin(recent_dates)].sort_values(["date", "rev_yoy"], ascending=[False, False]).head(12)
    recent_rows = []
    for rr in rec_sub.itertuples(index=False):
        gd = f"{rr.gpm_delta:+.1f}" if pd.notna(rr.gpm_delta) else "-"
        od = f"{rr.opm_delta:+.1f}" if pd.notna(rr.opm_delta) else "-"
        r40 = f"{rr.rule40:.1f}" if pd.notna(rr.rule40) else "-"
        tag_html = f"<span class='pos'>{rr.tag_str}</span>" if rr.tag_str else "<span class='sub'>-</span>"
        recent_rows.append(
            f"<tr><td>{rr.date}</td><td><b>{rr.ticker}</b></td>"
            f"<td>{rr.rev_yoy:+.1f}% <span class='sub'>({rr.rev_accel:+.1f})</span></td>"
            f"<td>{gd} / {od}</td><td>{r40}</td><td>{tag_html}</td></tr>"
        )
    if not recent_rows:
        recent_rows.append("<tr><td colspan='6'>최근 20거래일 매칭 종목 없음</td></tr>")

    pit_cls = "ok" if pit_check["passed"] else "danger"
    best_cls = "ok" if best_t >= 2.0 else "warn"
    badges = "".join([
        f"<span class='pill {pit_cls}'>시점별(PIT) 무결성: {pit_check['detail']}</span>",
        f"<span class='pill blue'>SEC 매칭률: {len(mdf):,}/{len(merged):,}건 ({match_pct:.1f}%)</span>",
        f"<span class='pill {best_cls}'>최고 알파 조합(60D): {best_tag}</span>",
    ])

    period_str = f"{ev_df['date'].min()} ~ {ev_df['date'].max()}"
    now_str = datetime.now(TZ_KR).strftime("%Y-%m-%d %H:%M KST")
    chart_payload = {
        "labels": chart_labels,
        "ex_univ": chart_ex_u,
        "ex_spy": chart_ex_s,
        "oos_early": chart_early,
        "oos_late": chart_late,
    }

    html = (
        HTML_TEMPLATE
        .replace("__PERIOD__", period_str)
        .replace("__NOW__", now_str)
        .replace("__BADGES__", badges)
        .replace("__MAIN_ROWS__", "".join(main_rows))
        .replace("__OOS_ROWS__", "".join(oos_rows))
        .replace("__HORIZON_ROWS__", "".join(horizon_rows))
        .replace("__RECENT_ROWS__", "".join(recent_rows))
        .replace("__CHART_JSON__", json.dumps(chart_payload))
    )

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")

    print("\n================ SMA20 돌파 + SEC 펀더멘털 결합 요약 (60D) ================")
    print(f"PIT 검증: {pit_check['detail']} | 매칭: {len(mdf):,}/{len(merged):,}건 ({match_pct:.1f}%)")
    for lbl, mask, _, _ in groups:
        st = summarize_horizon(mdf[mask], 60)
        if st:
            print(
                f"  {lbl:<36} | N={st['n']:4d} | 승률 {st['win_gross']:5.1f}% | "
                f"평균 {st['mean_gross']:+6.2f}% | vs SPY {st['ex_spy']:+5.2f}%p | "
                f"vs 비신호 {st['ex_univ']:+5.2f}%p (t={st['t_univ']:+5.2f}, p={fmt_p(st['p_univ'])})"
            )
    print(f"HTML 저장 완료: {OUT_HTML.resolve()}")


if __name__ == "__main__":
    main()
