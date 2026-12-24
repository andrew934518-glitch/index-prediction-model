"""
SMA 20 3선 돌파 승자 vs 패자 펀더멘털 역추적 프로파일러 (1단계: 기존 CSV 기반)
- 입력: sma20_fundamental_events.csv (SEC 시점별 공시 매칭 돌파 이벤트)
- 분석 구성:
  1) 승자(초과수익 상위 20%) vs 패자(하위 20%) 비모수 분포 비교 (중앙값 · IQR · Cliff's Delta · Mann-Whitney U)
  2) 지표별 5분위(Quintile) 단조성 · Q5-Q1 월별 클러스터링 t-값 · 전/후반기 Rank IC
  3) 돌파 맥락 분리: 정배열 재돌파(SMA50 >= SMA200) vs 역배열 바닥탈출(SMA50 < SMA200)
  4) 전반기(2016~2021) 전용 얕은 의사결정나무(max_depth=2~3) & 2팩터 상호작용 규칙 탐색 → 후반기(2022~2026) 동결 검증
- 출력: docs/sma20_winner_profile.html, sma20_winner_profile_summary.csv
"""

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.tree import DecisionTreeRegressor

TZ_KR = timezone(timedelta(hours=9))

INPUT_CANDIDATES = [
    Path("sma20_fundamental_events.csv"),
    Path("docs/sma20_fundamental_events.csv"),
    Path("data/sma20_fundamental_events.csv"),
]
OUT_HTML = Path("docs/sma20_winner_profile.html")
OUT_CSV = Path("sma20_winner_profile_summary.csv")

IS_END_YEAR = 2021    # 탐색 구간 (In-Sample): ~ 2021
OOS_START_YEAR = 2022 # 동결 검증 구간 (Out-of-Sample): 2022 ~

FEATURE_META = {
    "rev_yoy": ("매출 성장률 YoY (%)", "성장"),
    "rev_accel": ("매출 가속도 ΔYoY (%p)", "성장"),
    "gpm_delta": ("매출총이익률 변화 ΔGPM (%p)", "수익성"),
    "opm_delta": ("영업이익률 변화 ΔOPM (%p)", "수익성"),
    "max_margin_delta": ("최대 마진 개선 max(ΔGPM,ΔOPM)", "수익성"),
    "rule40": ("Rule of 40 (성장+마진)", "질/복합"),
    "inv_yoy": ("재고 증가율 YoY (%)", "병목"),
    "rev_minus_inv": ("매출-재고 갭 (재고소진 %p)", "병목"),
    "def_rev_yoy": ("선수금 증가율 YoY (%)", "병목"),
    "def_minus_rev": ("선수금-매출 갭 (선행수요 %p)", "병목"),
    "days_since_filed": ("최근 10-Q/K 공시 후 경과일", "시차"),
}

BINARY_META = {
    "ocf_pos": ("영업현금흐름(OCF) 흑자", "OCF > 0", "OCF ≤ 0"),
    "margin_exp": ("마진 확장 (ΔGPM>0 or ΔOPM>0)", "확장", "비확장"),
    "post_filing_45d": ("공시 직후 45일 이내 돌파 (함정 체크)", "≤45일", ">45일"),
    "is_uptrend": ("돌파 추세 맥락 (정배열 vs 역배열)", "정배열", "역배열"),
}


def find_input_csv() -> Path:
    for p in INPUT_CANDIDATES:
        if p.exists() and p.stat().st_size > 100:
            return p
    raise FileNotFoundError(
        "sma20_fundamental_events.csv 파일을 찾을 수 없습니다. "
        "저장소 루트에 파일이 커밋되어 있는지 확인해 주세요."
    )


def pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    return None


def normalize_return_pct(s: pd.Series) -> pd.Series:
    vals = pd.to_numeric(s, errors="coerce")
    valid = vals.dropna()
    if len(valid) == 0:
        return vals
    # 소수(예: 0.038)로 저장된 경우 % 단위(3.8)로 자동 변환
    if valid.abs().quantile(0.95) <= 2.5:
        return vals * 100.0
    return vals


def load_and_prepare(csv_path: Path) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(csv_path)
    print(f"[LOAD] {csv_path} 로드 완료: {len(raw):,}행 × {len(raw.columns)}열")
    print(f"[COLS] {', '.join(raw.columns[:25])}{' ...' if len(raw.columns) > 25 else ''}")

    date_col = pick_col(raw, ["date", "signal_date", "event_date", "breakout_date"])
    ticker_col = pick_col(raw, ["ticker", "symbol"])
    if not date_col:
        raise KeyError(f"날짜 컬럼을 찾지 못했습니다. 보유 컬럼: {list(raw.columns)}")

    df = raw.copy()
    df["_date"] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=["_date"]).sort_values("_date").reset_index(drop=True)
    df["_year"] = df["_date"].dt.year
    df["_ym"] = df["_date"].dt.strftime("%Y-%m")
    df["_ticker"] = df[ticker_col].astype(str) if ticker_col else "UNK"

    # 수익률 컬럼 자동 매핑 (60D, 120D, 252D, 20D)
    ret_info = {}
    for h in (20, 60, 120, 252):
        r_col = pick_col(df, [f"r_{h}", f"ret_{h}", f"fwd_{h}", f"ret_{h}d", f"r_{h}d"])
        ex_u_col = pick_col(
            df,
            [f"ex_univ_{h}", f"excess_univ_{h}", f"ex_non_sig_{h}", f"alpha_{h}", f"ex_{h}"],
        )
        ex_spy_col = pick_col(df, [f"ex_spy_{h}", f"excess_spy_{h}"])

        if r_col:
            df[f"_r_{h}"] = normalize_return_pct(df[r_col])
        else:
            df[f"_r_{h}"] = np.nan

        if ex_u_col:
            df[f"_ex_{h}"] = normalize_return_pct(df[ex_u_col])
            ret_info[h] = ex_u_col
        elif ex_spy_col:
            df[f"_ex_{h}"] = normalize_return_pct(df[ex_spy_col])
            ret_info[h] = f"{ex_spy_col}(SPY초과대체)"
        elif r_col:
            # 초과수익 컬럼이 전혀 없으면 같은 월 평균 차감(월별 횡단면 초과수익)으로 대체
            df[f"_ex_{h}"] = df[f"_r_{h}"] - df.groupby("_ym")[f"_r_{h}"].transform("mean")
            ret_info[h] = f"{r_col}(월평균차감대체)"
        else:
            df[f"_ex_{h}"] = np.nan
            ret_info[h] = "없음"

    if df["_ex_60"].notna().sum() < 100:
        raise ValueError(f"60일 초과수익 유효 표본이 부족합니다. 감지된 매핑: {ret_info}")

    # 펀더멘털 기본 컬럼 매핑
    col_aliases = {
        "rev_yoy": ["rev_yoy", "revenue_yoy", "sales_yoy"],
        "rev_accel": ["rev_accel", "revenue_accel", "rev_yoy_delta"],
        "gpm_delta": ["gpm_delta", "gm_delta", "gross_margin_delta"],
        "opm_delta": ["opm_delta", "om_delta", "op_margin_delta"],
        "rule40": ["rule40", "rule_of_40"],
        "inv_yoy": ["inv_yoy", "inventory_yoy"],
        "def_rev_yoy": ["def_rev_yoy", "deferred_rev_yoy", "drev_yoy"],
        "days_since_filed": ["days_since_filed", "filing_age_days", "days_filed"],
    }
    for std_name, aliases in col_aliases.items():
        found = pick_col(df, aliases)
        df[std_name] = pd.to_numeric(df[found], errors="coerce") if found else np.nan

    # 극단값(XBRL 분모 근접 이상치) 클리핑용 사본 보관 (비모수 검정은 원본/클리핑 동일, 트리/평균 왜곡 방지)
    clip_bounds = {
        "rev_yoy": (-95.0, 300.0),
        "rev_accel": (-200.0, 200.0),
        "gpm_delta": (-50.0, 50.0),
        "opm_delta": (-60.0, 60.0),
        "rule40": (-100.0, 200.0),
        "inv_yoy": (-95.0, 300.0),
        "def_rev_yoy": (-95.0, 300.0),
        "days_since_filed": (0.0, 400.0),
    }
    for col, (lo, hi) in clip_bounds.items():
        if col in df.columns:
            df[col] = df[col].clip(lower=lo, upper=hi)

    # 파생 펀더멘털 지표 생성
    df["rev_minus_inv"] = (df["rev_yoy"] - df["inv_yoy"]).clip(-250.0, 250.0)
    df["def_minus_rev"] = (df["def_rev_yoy"] - df["rev_yoy"]).clip(-250.0, 250.0)
    df["max_margin_delta"] = np.fmax(df["gpm_delta"], df["opm_delta"])

    # 불리언/이진 지표 매핑
    ocf_col = pick_col(df, ["ocf_pos", "ocf_positive", "is_ocf_pos"])
    if ocf_col:
        df["ocf_pos"] = df[ocf_col].map(
            lambda x: np.nan if pd.isna(x) else (1.0 if str(x).strip().lower() in ("1", "1.0", "true", "t", "yes") else 0.0)
        )
    else:
        df["ocf_pos"] = np.nan

    up_col = pick_col(df, ["is_uptrend", "uptrend", "sma50_gt_200", "is_bull_trend"])
    bot_col = pick_col(df, ["is_bottom", "is_downtrend", "sma50_lt_200"])
    if up_col:
        df["is_uptrend"] = df[up_col].map(
            lambda x: np.nan if pd.isna(x) else (1.0 if str(x).strip().lower() in ("1", "1.0", "true", "t", "yes") else 0.0)
        )
    elif bot_col:
        df["is_uptrend"] = df[bot_col].map(
            lambda x: np.nan if pd.isna(x) else (0.0 if str(x).strip().lower() in ("1", "1.0", "true", "t", "yes") else 1.0)
        )
    else:
        df["is_uptrend"] = np.nan

    has_margin = df["gpm_delta"].notna() | df["opm_delta"].notna()
    df["margin_exp"] = np.where(
        has_margin,
        np.where((df["gpm_delta"].fillna(-999) > 0) | (df["opm_delta"].fillna(-999) > 0), 1.0, 0.0),
        np.nan,
    )
    df["post_filing_45d"] = np.where(
        df["days_since_filed"].notna(),
        np.where(df["days_since_filed"] <= 45.0, 1.0, 0.0),
        np.nan,
    )

    # SEC 매칭 완료 행 필터
    sec_col = pick_col(df, ["has_sec", "sec_matched", "has_fund"])
    total_rows = len(df)
    if sec_col:
        sec_mask = df[sec_col].map(lambda x: str(x).strip().lower() in ("1", "1.0", "true", "t", "yes"))
        df = df[sec_mask].copy()
    else:
        core_f = [c for c in ("rev_yoy", "gpm_delta", "opm_delta", "rule40", "ocf_pos") if c in df.columns]
        df = df[df[core_f].notna().any(axis=1)].copy()

    df = df[df["_ex_60"].notna()].reset_index(drop=True)
    meta = {
        "total_rows": total_rows,
        "matched_rows": len(df),
        "is_rows": int((df["_year"] <= IS_END_YEAR).sum()),
        "oos_rows": int((df["_year"] >= OOS_START_YEAR).sum()),
        "period": f"{df['_date'].min().strftime('%Y-%m-%d')} ~ {df['_date'].max().strftime('%Y-%m-%d')}",
        "ret_info": ret_info,
    }
    return df, meta


def monthly_tstat(sub: pd.DataFrame, col: str) -> tuple[float, float, int]:
    """월별 코호트 평균 기준 1-표본 t-통계량 & 양측 p-value (군집 착시 보정)."""
    g = sub.groupby("_ym")[col].mean().dropna()
    n_m = len(g)
    if n_m < 6:
        return np.nan, np.nan, n_m
    sd = float(g.std(ddof=1))
    if sd <= 1e-12:
        return np.nan, np.nan, n_m
    t_val = float(g.mean() / (sd / math.sqrt(n_m)))
    p_val = float(stats.t.sf(abs(t_val), df=n_m - 1) * 2.0)
    return t_val, p_val, n_m


def monthly_spread_tstat(df: pd.DataFrame, mask_hi: pd.Series, mask_lo: pd.Series, col: str) -> tuple[float, float, float, int]:
    """동일 월 내 (그룹 A 평균 - 그룹 B 평균)의 월별 시계열 t-검정."""
    m_hi = df.loc[mask_hi].groupby("_ym")[col].mean()
    m_lo = df.loc[mask_lo].groupby("_ym")[col].mean()
    diff = (m_hi - m_lo).dropna()
    n_m = len(diff)
    if n_m < 6:
        return float(diff.mean()) if n_m else np.nan, np.nan, np.nan, n_m
    sd = float(diff.std(ddof=1))
    mean_d = float(diff.mean())
    if sd <= 1e-12:
        return mean_d, np.nan, np.nan, n_m
    t_val = float(mean_d / (sd / math.sqrt(n_m)))
    p_val = float(stats.t.sf(abs(t_val), df=n_m - 1) * 2.0)
    return mean_d, t_val, p_val, n_m


def analyze_winners_vs_losers(df: pd.DataFrame, target_col: str = "_ex_60") -> list[dict]:
    """초과수익 상위 20%(진짜 돌파) vs 하위 20%(가짜 돌파) 비모수 분포 비교."""
    q80 = df[target_col].quantile(0.80)
    q20 = df[target_col].quantile(0.20)
    win_df = df[df[target_col] >= q80]
    los_df = df[df[target_col] <= q20]

    rows = []
    for col, (label, grp) in FEATURE_META.items():
        w = win_df[col].dropna().values
        l = los_df[col].dropna().values
        if len(w) < 30 or len(l) < 30:
            continue
        u_stat, p_val = stats.mannwhitneyu(w, l, alternative="two-sided")
        # Rank-biserial correlation (효과크기: -1 ~ +1, 양수면 승자가 더 높음)
        rbc = float((2.0 * u_stat) / (len(w) * len(l)) - 1.0)
        w_med, w_q25, w_q75 = np.percentile(w, [50, 25, 75])
        l_med, l_q25, l_q75 = np.percentile(l, [50, 25, 75])
        rows.append({
            "col": col,
            "label": label,
            "group": grp,
            "n_win": len(w),
            "n_los": len(l),
            "win_med": float(w_med),
            "win_iqr": f"{w_q25:.1f} ~ {w_q75:.1f}",
            "los_med": float(l_med),
            "los_iqr": f"{l_q25:.1f} ~ {l_q75:.1f}",
            "med_diff": float(w_med - l_med),
            "effect_rbc": rbc,
            "p_val": float(p_val),
        })
    rows.sort(key=lambda x: -abs(x["effect_rbc"]))
    return rows


def analyze_quintiles(df: pd.DataFrame, target_col: str = "_ex_60") -> list[dict]:
    """각 연속형 지표의 5분위 단조성 · Q5-Q1 스프레드(월별 t) · 전/후반기 Rank IC."""
    is_df = df[df["_year"] <= IS_END_YEAR]
    oos_df = df[df["_year"] >= OOS_START_YEAR]
    results = []

    for col, (label, grp) in FEATURE_META.items():
        sub = df.dropna(subset=[col, target_col]).copy()
        if len(sub) < 250 or sub[col].nunique() < 10:
            continue
        try:
            sub["_q"] = pd.qcut(sub[col], q=5, labels=False, duplicates="drop")
        except Exception:
            continue
        n_bins = int(sub["_q"].nunique())
        if n_bins < 4:
            continue

        q_means, q_wins, q_bounds = [], [], []
        for b in range(n_bins):
            g = sub[sub["_q"] == b]
            q_means.append(float(g[target_col].mean()))
            q_wins.append(float((g[target_col] > 0).mean() * 100.0))
            q_bounds.append((float(g[col].min()), float(g[col].max())))

        # 단조성 점수: 인접 분위 상승/하락 일치 비율
        diffs = [q_means[i + 1] - q_means[i] for i in range(n_bins - 1)]
        sign_dir = 1 if (q_means[-1] >= q_means[0]) else -1
        mono_hits = sum(1 for d in diffs if d * sign_dir > 0)
        mono_str = f"{mono_hits}/{n_bins - 1}"

        # Q_top vs Q_bot 월별 클러스터링 스프레드 t-값
        _, t_sp, p_sp, n_m = monthly_spread_tstat(
            sub, sub["_q"] == (n_bins - 1), sub["_q"] == 0, target_col
        )
        raw_spread = q_means[-1] - q_means[0]

        def calc_ic(d_sub: pd.DataFrame) -> float:
            d_clean = d_sub.dropna(subset=[col, target_col])
            if len(d_clean) < 50:
                return np.nan
            ic, _ = stats.spearmanr(d_clean[col], d_clean[target_col])
            return float(ic)

        ic_all = calc_ic(sub)
        ic_is = calc_ic(is_df)
        ic_oos = calc_ic(oos_df)

        # 120일 Q5-Q1도 병기
        if sub["_ex_120"].notna().sum() >= 200:
            sp_120 = float(sub.loc[sub["_q"] == (n_bins - 1), "_ex_120"].mean() - sub.loc[sub["_q"] == 0, "_ex_120"].mean())
        else:
            sp_120 = np.nan

        consistent_sign = (not math.isnan(ic_is)) and (not math.isnan(ic_oos)) and (ic_is * ic_oos > 0)

        results.append({
            "col": col,
            "label": label,
            "group": grp,
            "n": len(sub),
            "n_bins": n_bins,
            "q_means": q_means,
            "q_wins": q_wins,
            "q_bounds": q_bounds,
            "spread_60": raw_spread,
            "spread_120": sp_120,
            "t_spread": t_sp,
            "p_spread": p_sp,
            "n_months": n_m,
            "mono": mono_str,
            "ic_all": ic_all,
            "ic_is": ic_is,
            "ic_oos": ic_oos,
            "consistent": consistent_sign,
        })

    results.sort(key=lambda x: -(abs(x["t_spread"]) if not math.isnan(x["t_spread"]) else 0.0))
    return results


def analyze_binary_flags(df: pd.DataFrame, target_col: str = "_ex_60") -> list[dict]:
    """이진 조건 (OCF 흑자, 마진확장, 공시 45일 이내, 정배열/역배열) 비교."""
    rows = []
    for col, (label, lbl_1, lbl_0) in BINARY_META.items():
        sub = df.dropna(subset=[col, target_col])
        g1 = sub[sub[col] == 1.0]
        g0 = sub[sub[col] == 0.0]
        if len(g1) < 30 or len(g0) < 30:
            continue
        m1, m0 = float(g1[target_col].mean()), float(g0[target_col].mean())
        w1, w0 = float((g1[target_col] > 0).mean() * 100.0), float((g0[target_col] > 0).mean() * 100.0)
        _, t_sp, p_sp, n_m = monthly_spread_tstat(sub, sub[col] == 1.0, sub[col] == 0.0, target_col)

        is_sub = sub[sub["_year"] <= IS_END_YEAR]
        oos_sub = sub[sub["_year"] >= OOS_START_YEAR]
        sp_is = float(is_sub.loc[is_sub[col] == 1.0, target_col].mean() - is_sub.loc[is_sub[col] == 0.0, target_col].mean()) if len(is_sub) else np.nan
        sp_oos = float(oos_sub.loc[oos_sub[col] == 1.0, target_col].mean() - oos_sub.loc[oos_sub[col] == 0.0, target_col].mean()) if len(oos_sub) else np.nan

        rows.append({
            "col": col,
            "label": label,
            "lbl_1": lbl_1,
            "lbl_0": lbl_0,
            "n1": len(g1),
            "n0": len(g0),
            "m1": m1,
            "m0": m0,
            "w1": w1,
            "w0": w0,
            "spread": m1 - m0,
            "t_spread": t_sp,
            "p_spread": p_sp,
            "sp_is": sp_is,
            "sp_oos": sp_oos,
        })
    return rows


def analyze_context_split(df: pd.DataFrame, target_col: str = "_ex_60") -> list[dict]:
    """정배열 재돌파(is_uptrend==1) vs 역배열 바닥탈출(is_uptrend==0) 별 지표 변별력 비교."""
    sub_up = df[df["is_uptrend"] == 1.0]
    sub_dn = df[df["is_uptrend"] == 0.0]
    if len(sub_up) < 100 or len(sub_dn) < 100:
        return []

    rows = []
    for col, (label, grp) in FEATURE_META.items():
        def ctx_stats(d_ctx: pd.DataFrame) -> tuple[float, float, int]:
            c = d_ctx.dropna(subset=[col, target_col])
            if len(c) < 100 or c[col].nunique() < 8:
                return np.nan, np.nan, len(c)
            ic, _ = stats.spearmanr(c[col], c[target_col])
            q80, q20 = c[col].quantile(0.80), c[col].quantile(0.20)
            hi = c[c[col] >= q80][target_col].mean()
            lo = c[c[col] <= q20][target_col].mean()
            return float(ic), float(hi - lo), len(c)

        ic_up, sp_up, n_up = ctx_stats(sub_up)
        ic_dn, sp_dn, n_dn = ctx_stats(sub_dn)
        if math.isnan(ic_up) and math.isnan(ic_dn):
            continue
        rows.append({
            "col": col,
            "label": label,
            "group": grp,
            "n_up": n_up,
            "ic_up": ic_up,
            "sp_up": sp_up,
            "n_dn": n_dn,
            "ic_dn": ic_dn,
            "sp_dn": sp_dn,
            "diff_sp": (sp_up - sp_dn) if (not math.isnan(sp_up) and not math.isnan(sp_dn)) else np.nan,
        })
    rows.sort(key=lambda x: -max(abs(x["sp_up"]) if not math.isnan(x["sp_up"]) else 0, abs(x["sp_dn"]) if not math.isnan(x["sp_dn"]) else 0))
    return rows


def evaluate_rule_oos(df: pd.DataFrame, cond_fn, name: str, desc: str, rule_type: str) -> dict:
    """전반기 탐색 규칙을 전/후반기(2022~2026 동결)에 엄격하게 평가."""
    mask_all = cond_fn(df).fillna(False)
    is_df = df[df["_year"] <= IS_END_YEAR]
    oos_df = df[df["_year"] >= OOS_START_YEAR]
    m_is = mask_all.loc[is_df.index]
    m_oos = mask_all.loc[oos_df.index]

    def block_stats(d_blk: pd.DataFrame, m_blk: pd.Series) -> dict:
        sel = d_blk.loc[m_blk]
        n_sel = len(sel)
        if n_sel < 5:
            return {"n": n_sel, "ex60": np.nan, "ex120": np.nan, "ex252": np.nan, "win60": np.nan, "payoff60": np.nan, "sp60": np.nan, "t_sp": np.nan, "p_sp": np.nan, "t_ex": np.nan}
        ex60 = float(sel["_ex_60"].mean())
        ex120 = float(sel["_ex_120"].mean()) if sel["_ex_120"].notna().sum() >= 5 else np.nan
        ex252 = float(sel["_ex_252"].mean()) if sel["_ex_252"].notna().sum() >= 5 else np.nan
        r_for_win = sel["_r_60"] if sel["_r_60"].notna().sum() >= 5 else sel["_ex_60"]
        win60 = float((r_for_win > 0).mean() * 100.0)
        w_vals = r_for_win[r_for_win > 0]
        l_vals = r_for_win[r_for_win <= 0]
        payoff = float(w_vals.mean() / abs(l_vals.mean())) if (len(w_vals) > 0 and len(l_vals) > 0 and l_vals.mean() < 0) else np.nan

        not_sel = d_blk.loc[~m_blk]
        sp60 = float(ex60 - not_sel["_ex_60"].mean()) if len(not_sel) >= 5 else np.nan
        _, t_sp, p_sp, _ = monthly_spread_tstat(d_blk, m_blk, ~m_blk, "_ex_60")
        t_ex, _, _ = monthly_tstat(sel, "_ex_60")
        return {
            "n": n_sel, "ex60": ex60, "ex120": ex120, "ex252": ex252,
            "win60": win60, "payoff60": payoff, "sp60": sp60,
            "t_sp": t_sp, "p_sp": p_sp, "t_ex": t_ex,
        }

    st_is = block_stats(is_df, m_is)
    st_oos = block_stats(oos_df, m_oos)
    st_all = block_stats(df, mask_all)

    # OOS 재현 판정
    if rule_type == "winner":
        passed_oos = (not math.isnan(st_oos["ex60"])) and (st_oos["ex60"] > 0) and (not math.isnan(st_oos["sp60"])) and (st_oos["sp60"] > 0)
    else:
        passed_oos = (not math.isnan(st_oos["sp60"])) and (st_oos["sp60"] < 0)

    return {
        "name": name,
        "desc": desc,
        "type": rule_type,
        "is": st_is,
        "oos": st_oos,
        "all": st_all,
        "passed_oos": passed_oos,
    }


def discover_tree_and_pair_rules(df: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """
    전반기(2016~2021) 데이터만 사용해 얕은 의사결정나무(max_depth=2, 3)에서
    승자 리프(상위) & 함정 리프(하위) 규칙을 추출하고 후반기(2022~2026)에 동결 검증.
    """
    is_df = df[df["_year"] <= IS_END_YEAR].copy()
    feat_cols = [
        c for c in ["rev_yoy", "rev_accel", "gpm_delta", "opm_delta", "rule40", "ocf_pos", "rev_minus_inv", "def_minus_rev", "days_since_filed", "is_uptrend"]
        if c in is_df.columns and is_df[c].notna().sum() >= 300
    ]

    tree_rules = []
    if len(is_df) >= 500 and len(feat_cols) >= 3:
        # 전반기 중앙값으로만 결측치 대체해 트리 학습 (후반기 정보 0% 유입)
        meds = is_df[feat_cols].median()
        X_train = is_df[feat_cols].fillna(meds).values
        y_train = is_df["_ex_60"].clip(-40.0, 60.0).values  # 극단 수익치에 트리가 휘둘리지 않도록 Winsorize

        seen_descs = set()
        raw_leaves = []

        for depth, min_leaf in [(2, 120), (3, 90)]:
            dt = DecisionTreeRegressor(
                max_depth=depth,
                min_samples_leaf=min_leaf,
                random_state=42,
            )
            dt.fit(X_train, y_train)
            tree = dt.tree_

            def walk(node_id: int, conds: list[tuple[str, str, float]]):
                if tree.feature[node_id] == -2:  # leaf
                    if conds:
                        # 원시 데이터에 조건 적용 (NaN은 False 처리로 보수적 평가)
                        cond_parts = []
                        for f_name, op, thr in conds:
                            if f_name in ("ocf_pos", "is_uptrend"):
                                lbl = f"{f_name}=={1 if op == '>' else 0}"
                            else:
                                lbl = f"{f_name} {op} {thr:.1f}"
                            cond_parts.append(lbl)
                        desc = " AND ".join(cond_parts)
                        if desc not in seen_descs:
                            seen_descs.add(desc)
                            conds_copy = list(conds)

                            def make_fn(c_list):
                                def _fn(d_in: pd.DataFrame) -> pd.Series:
                                    m = pd.Series(True, index=d_in.index)
                                    for fn_col, fn_op, fn_thr in c_list:
                                        if fn_op == "<=":
                                            m &= d_in[fn_col] <= fn_thr
                                        else:
                                            m &= d_in[fn_col] > fn_thr
                                    return m
                                return _fn

                            fn = make_fn(conds_copy)
                            is_m = fn(is_df).fillna(False)
                            if is_m.sum() >= 50:
                                is_mean = float(is_df.loc[is_m, "_ex_60"].mean())
                                raw_leaves.append((is_mean, depth, desc, fn))
                    return
                f_name = feat_cols[tree.feature[node_id]]
                thr = float(tree.threshold[node_id])
                walk(tree.children_left[node_id], conds + [(f_name, "<=", thr)])
                walk(tree.children_right[node_id], conds + [(f_name, ">", thr)])

            walk(0, [])

        raw_leaves.sort(key=lambda x: -x[0])
        for idx, (_, depth, desc, fn) in enumerate(raw_leaves[:4], start=1):
            tree_rules.append(evaluate_rule_oos(df, fn, f"탐색 승자 #{idx} (D{depth})", desc, "winner"))
        for idx, (_, depth, desc, fn) in enumerate(reversed(raw_leaves[-3:]), start=1):
            tree_rules.append(evaluate_rule_oos(df, fn, f"탐색 함정 #{idx} (D{depth})", desc, "trap"))

    # 해석 가능한 대표 가설 조합(사전 정의 + 공시시차 필터 결합) 교차검증
    benchmark_defs = [
        (
            "기존 A+B (고성장·가속·마진·OCF·R40≥35)",
            "rev_yoy≥15 & rev_accel>0 & margin_exp & ocf_pos & rule40≥35",
            "winner",
            lambda d: (d["rev_yoy"] >= 15) & (d["rev_accel"] > 0) & (d["margin_exp"] == 1) & (d["ocf_pos"] == 1) & (d["rule40"] >= 35),
        ),
        (
            "A+B + 공시 45일 경과 (선반영 배제)",
            "A+B 조건 AND days_since_filed > 45",
            "winner",
            lambda d: (d["rev_yoy"] >= 15) & (d["rev_accel"] > 0) & (d["margin_exp"] == 1) & (d["ocf_pos"] == 1) & (d["rule40"] >= 35) & (d["days_since_filed"] > 45),
        ),
        (
            "Rule of 40 ≥ 40 + OCF 흑자 + 마진확장",
            "rule40≥40 & ocf_pos==1 & margin_exp==1",
            "winner",
            lambda d: (d["rule40"] >= 40) & (d["ocf_pos"] == 1) & (d["margin_exp"] == 1),
        ),
        (
            "고성장·가속(≥15%) + 재고소진(매출>재고+5%p)",
            "rev_yoy≥15 & rev_accel>0 & rev_minus_inv>5",
            "winner",
            lambda d: (d["rev_yoy"] >= 15) & (d["rev_accel"] > 0) & (d["rev_minus_inv"] > 5),
        ),
        (
            "역배열 바닥탈출 + 병목(재고/선수금) + 마진확장 (D-2)",
            "is_uptrend==0 & (rev_minus_inv>5 | def_minus_rev>5) & margin_exp==1",
            "winner",
            lambda d: (d["is_uptrend"] == 0) & ((d["rev_minus_inv"] > 5) | (d["def_minus_rev"] > 5)) & (d["margin_exp"] == 1),
        ),
        (
            "대표 함정: 공시 직후 45일 이내 + 정배열 추격",
            "days_since_filed≤45 & is_uptrend==1",
            "trap",
            lambda d: (d["days_since_filed"] <= 45) & (d["is_uptrend"] == 1),
        ),
        (
            "대표 함정: 역성장(<0%) + 마진축소/OCF적자",
            "rev_yoy<0 & (margin_exp==0 | ocf_pos==0)",
            "trap",
            lambda d: (d["rev_yoy"] < 0) & ((d["margin_exp"] == 0) | (d["ocf_pos"] == 0)),
        ),
    ]
    bench_rules = [evaluate_rule_oos(df, fn, nm, ds, rtype) for nm, ds, rtype, fn in benchmark_defs]
    return tree_rules, bench_rules


def fmt_num(v: float, fmt: str = "+.2f", suffix: str = "") -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "-"
    return f"{v:{fmt}}{suffix}"


def build_html(
    meta: dict,
    wl_60: list[dict],
    wl_120: list[dict],
    quintiles: list[dict],
    binaries: list[dict],
    ctx_rows: list[dict],
    tree_rules: list[dict],
    bench_rules: list[dict],
) -> str:
    # 자동 핵심 요약 생성
    top_q = quintiles[0] if quintiles else None
    top_wl = wl_60[0] if wl_60 else None
    oos_ok_tree = [r for r in tree_rules if r["type"] == "winner" and r["passed_oos"]]
    oos_ok_bench = [r for r in bench_rules if r["type"] == "winner" and r["passed_oos"]]

    summary_lines = []
    if top_wl:
        direction = "더 높음" if top_wl["med_diff"] > 0 else "더 낮음"
        summary_lines.append(
            f"<b>[1. 승자 vs 패자 최대 격차 지표 (60D 초과수익)]</b> "
            f"<b>{top_wl['label']}</b> — 상위 20% 승자 중앙값 <b>{top_wl['win_med']:.1f}</b> vs 하위 20% 패자 <b>{top_wl['los_med']:.1f}</b> "
            f"(승자가 {abs(top_wl['med_diff']):.1f} {direction}, 효과크기 r={top_wl['effect_rbc']:+.3f}, p={top_wl['p_val']:.4g})."
        )
    if top_q:
        cons_txt = "<span class='pos'>전·후반기 방향 일치</span>" if top_q["consistent"] else "<span class='warn'>전·후반기 방향 불일치</span>"
        summary_lines.append(
            f"<b>[2. 5분위 최강 변별력]</b> <b>{top_q['label']}</b> — Q5-Q1 60D 초과수익 스프레드 "
            f"<b>{top_q['spread_60']:+.2f}%p</b> (월별 t={fmt_num(top_q['t_spread'], '+.2f')}, 단조성 {top_q['mono']}, "
            f"IC 전반기 {fmt_num(top_q['ic_is'], '+.3f')} / 후반기 {fmt_num(top_q['ic_oos'], '+.3f')} · {cons_txt})."
        )
    summary_lines.append(
        f"<b>[3. 동결 외표본(2022~2026) 재현성]</b> 전반기(2016~2021) 자동 탐색 승자 규칙 4개 중 <b>{len(oos_ok_tree)}개</b>, "
        f"사전 정의 펀더멘털 조합 5개 중 <b>{len(oos_ok_bench)}개</b>가 후반기에도 플러스(+) 초과수익과 미충족 대비 우위를 유지했습니다."
    )
    verdict_html = "<br />".join(summary_lines)

    # 표 1: 승자 vs 패자 (60D + 120D 효과크기 병기)
    wl120_map = {r["col"]: r for r in wl_120}
    wl_rows_html = []
    for r in wl_60:
        r120 = wl120_map.get(r["col"])
        p_cls = "pos" if r["p_val"] < 0.01 else ("ok" if r["p_val"] < 0.05 else "sub")
        d_cls = "pos" if r["effect_rbc"] > 0.03 else ("danger" if r["effect_rbc"] < -0.03 else "")
        rbc120_str = fmt_num(r120["effect_rbc"], "+.3f") if r120 else "-"
        p120_str = f"{r120['p_val']:.3g}" if r120 else "-"
        wl_rows_html.append(
            f"<tr><td><b>{r['label']}</b> <span class='sub'>[{r['group']}]</span></td>"
            f"<td><b>{r['win_med']:.1f}</b> <span class='sub'>({r['win_iqr']})</span></td>"
            f"<td>{r['los_med']:.1f} <span class='sub'>({r['los_iqr']})</span></td>"
            f"<td class='{d_cls}'>{r['med_diff']:+.1f}</td>"
            f"<td class='{d_cls}'>{r['effect_rbc']:+.3f}</td>"
            f"<td class='{p_cls}'>{r['p_val']:.4g}</td>"
            f"<td>{rbc120_str} <span class='sub'>(p={p120_str})</span></td></tr>"
        )

    # 표 2: 5분위 단조성 & Rank IC
    q_rows_html = []
    for r in quintiles:
        qm = r["q_means"]
        q_cells = "".join(
            f"<td class='{'pos' if v > 0 else 'danger'}'>{v:+.2f}%</td>"
            for v in (qm if len(qm) == 5 else qm + [np.nan] * (5 - len(qm)))
        )
        t_cls = "pos" if (not math.isnan(r["t_spread"]) and abs(r["t_spread"]) >= 2.0) else ("ok" if (not math.isnan(r["t_spread"]) and abs(r["t_spread"]) >= 1.5) else "")
        c_badge = "<span class='pos'>일치</span>" if r["consistent"] else "<span class='warn'>불일치</span>"
        q_rows_html.append(
            f"<tr><td><b>{r['label']}</b></td>{q_cells}"
            f"<td class='{'pos' if r['spread_60'] > 0 else 'danger'}'>{r['spread_60']:+.2f}%p</td>"
            f"<td class='{t_cls}'>{fmt_num(r['t_spread'], '+.2f')} <span class='sub'>(p={fmt_num(r['p_spread'], '.3f')})</span></td>"
            f"<td>{fmt_num(r['spread_120'], '+.2f', '%p')}</td>"
            f"<td>{r['mono']}</td>"
            f"<td>{fmt_num(r['ic_is'], '+.3f')} / {fmt_num(r['ic_oos'], '+.3f')} {c_badge}</td></tr>"
        )

    # 표 2-B: 이진 지표 비교
    bin_rows_html = []
    for b in binaries:
        t_cls = "pos" if (not math.isnan(b["t_spread"]) and abs(b["t_spread"]) >= 2.0) else ""
        bin_rows_html.append(
            f"<tr><td><b>{b['label']}</b></td>"
            f"<td>{b['lbl_1']}: <b>{b['m1']:+.2f}%</b> <span class='sub'>(n={b['n1']:,}, 승률 {b['w1']:.1f}%)</span></td>"
            f"<td>{b['lbl_0']}: {b['m0']:+.2f}% <span class='sub'>(n={b['n0']:,}, 승률 {b['w0']:.1f}%)</span></td>"
            f"<td class='{'pos' if b['spread'] > 0 else 'danger'}'>{b['spread']:+.2f}%p</td>"
            f"<td class='{t_cls}'>{fmt_num(b['t_spread'], '+.2f')} <span class='sub'>(p={fmt_num(b['p_spread'], '.3f')})</span></td>"
            f"<td>전 {fmt_num(b['sp_is'], '+.2f')} / 후 {fmt_num(b['sp_oos'], '+.2f')}</td></tr>"
        )

    # 표 3: 정배열 vs 역배열 맥락 분리
    ctx_rows_html = []
    for c in ctx_rows:
        up_cls = "pos" if (not math.isnan(c["sp_up"]) and c["sp_up"] > 0.5) else ("danger" if (not math.isnan(c["sp_up"]) and c["sp_up"] < -0.5) else "")
        dn_cls = "pos" if (not math.isnan(c["sp_dn"]) and c["sp_dn"] > 0.5) else ("danger" if (not math.isnan(c["sp_dn"]) and c["sp_dn"] < -0.5) else "")
        ctx_rows_html.append(
            f"<tr><td><b>{c['label']}</b></td>"
            f"<td class='{up_cls}'>{fmt_num(c['sp_up'], '+.2f', '%p')} <span class='sub'>(IC {fmt_num(c['ic_up'], '+.3f')})</span></td>"
            f"<td class='{dn_cls}'>{fmt_num(c['sp_dn'], '+.2f', '%p')} <span class='sub'>(IC {fmt_num(c['ic_dn'], '+.3f')})</span></td>"
            f"<td>{fmt_num(c['diff_sp'], '+.2f', '%p')}</td></tr>"
        )

    # 표 4: 전/후반기 동결 규칙 검증 표 생성기
    def render_rule_rows(r_list: list[dict]) -> str:
        out = []
        for r in r_list:
            is_s, oos_s = r["is"], r["oos"]
            tr_cls = " class='hl'" if (r["type"] == "winner" and r["passed_oos"]) else (" class='trap'" if r["type"] == "trap" else "")
            verdict = (
                "<span class='pos'>OOS 재현</span>" if (r["type"] == "winner" and r["passed_oos"])
                else ("<span class='danger'>함정 재현</span>" if (r["type"] == "trap" and r["passed_oos"]) else "<span class='warn'>OOS 약화</span>")
            )
            out.append(
                f"<tr{tr_cls}><td><b>{r['name']}</b><br /><span class='sub'>{r['desc']}</span></td>"
                f"<td>{is_s['n']:,}건 · <b>{fmt_num(is_s['ex60'], '+.2f', '%')}</b> <span class='sub'>(스프레드 {fmt_num(is_s['sp60'], '+.2f')})</span></td>"
                f"<td>{oos_s['n']:,}건 · <b class='{'pos' if (not math.isnan(oos_s['ex60']) and oos_s['ex60']>0) else 'danger'}'>{fmt_num(oos_s['ex60'], '+.2f', '%')}</b> "
                f"<span class='sub'>(120D {fmt_num(oos_s['ex120'], '+.2f', '%')})</span></td>"
                f"<td class='{'pos' if (not math.isnan(oos_s['sp60']) and oos_s['sp60']>0) else 'danger'}'>{fmt_num(oos_s['sp60'], '+.2f', '%p')} "
                f"<span class='sub'>(t={fmt_num(oos_s['t_sp'], '+.2f')})</span></td>"
                f"<td>{fmt_num(oos_s['win60'], '.1f', '%')} / {fmt_num(oos_s['payoff60'], '.2f')}</td>"
                f"<td>{verdict}</td></tr>"
            )
        return "".join(out)

    # 차트 데이터 (1: 상위 4개 지표 5분위 프로파일, 2: 조합별 IS vs OOS 60D 초과수익)
    top4_q = quintiles[:4]
    chart_q = {
        "labels": ["Q1 (하위20%)", "Q2", "Q3", "Q4", "Q5 (상위20%)"],
        "datasets": [
            {
                "label": r["label"].split("(")[0].strip(),
                "data": [round(v, 2) for v in (r["q_means"] if len(r["q_means"]) == 5 else r["q_means"] + [0] * (5 - len(r["q_means"])))],
            }
            for r in top4_q
        ],
    }

    comb_chart_rules = bench_rules + tree_rules[:3]
    chart_oos = {
        "labels": [r["name"][:22] for r in comb_chart_rules],
        "is_vals": [round(r["is"]["ex60"], 2) if not math.isnan(r["is"]["ex60"]) else 0.0 for r in comb_chart_rules],
        "oos_vals": [round(r["oos"]["ex60"], 2) if not math.isnan(r["oos"]["ex60"]) else 0.0 for r in comb_chart_rules],
    }

    badges = "".join([
        f"<span class='pill blue'>기간: {meta['period']}</span>",
        f"<span class='pill ok'>SEC 매칭 이벤트: {meta['matched_rows']:,}건 / 전체 {meta['total_rows']:,}건</span>",
        f"<span class='pill'>전반기 탐색(~{IS_END_YEAR}): {meta['is_rows']:,}건 · 후반기 동결({OOS_START_YEAR}~): {meta['oos_rows']:,}건</span>",
        f"<span class='pill'>60D 타겟 기준: {meta['ret_info'].get(60, '-')}</span>",
    ])
    now_str = datetime.now(TZ_KR).strftime("%Y-%m-%d %H:%M KST")

    template = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SMA 20 돌파 승자 vs 패자 펀더멘털 역추적 프로파일</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { background: #191919; color: #e6e6e6; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans KR", sans-serif; padding: 8px; }
  .card { max-width: 1280px; margin: 0 auto; background: #202020; border: 1px solid #2e2e2e; border-radius: 10px; padding: 14px 16px; }
  .head { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }
  .head h2 { font-size: 15.5px; font-weight: 700; color: #f3f3f3; }
  .meta { font-size: 11px; color: #8b949e; }
  .diag-bar { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
  .pill { font-size: 10.5px; padding: 3px 8px; border-radius: 5px; background: #191919; border: 1px solid #2e2e2e; color: #c9d1d9; }
  .pill.ok { border-color: #244a34; background: #16261d; color: #3fb950; font-weight: 600; }
  .pill.blue { border-color: #1f4266; background: #132030; color: #58a6ff; font-weight: 600; }
  .verdict-box { background: #18212b; border: 1px solid #26425f; border-radius: 8px; padding: 10px 12px; margin-bottom: 12px; font-size: 11.5px; line-height: 1.6; }
  .section-title { font-size: 12.2px; font-weight: 700; color: #c9d1d9; margin: 14px 0 6px; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; margin-top: 8px; }
  .chart-box { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 8px; height: 260px; }
  table { width: 100%; border-collapse: collapse; font-size: 10.8px; }
  th, td { padding: 5px 6px; border-bottom: 1px solid #2a2a2a; text-align: left; font-variant-numeric: tabular-nums; }
  th { color: #8b949e; font-weight: 600; background: #1a1a1a; }
  tr.hl { background: #17271d; }
  tr.trap { background: #291a1a; }
  .pos { color: #3fb950; font-weight: 700; }
  .ok { color: #58a6ff; font-weight: 700; }
  .warn { color: #e3b341; font-weight: 700; }
  .danger { color: #ff7b72; font-weight: 700; }
  .sub { color: #8b949e; font-size: 9.7px; }
  .note { margin-top: 12px; font-size: 10.5px; color: #8b949e; line-height: 1.55; background: #181818; border: 1px solid #2b2b2b; border-radius: 6px; padding: 9px 11px; }
  @media (max-width: 960px) { .grid-2 { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="card">
  <div class="head">
    <h2>SMA 20 3선 돌파 — 승자(상위 20%) vs 패자(하위 20%) 펀더멘털 역추적 프로파일</h2>
    <div class="meta">Updated: __NOW__ | 타겟: 비신호 S&amp;P 500 대비 60D/120D 초과수익 | 군집 보정: 월별 코호트 t-검정</div>
  </div>

  <div class="diag-bar">__BADGES__</div>
  <div class="verdict-box">__VERDICT__</div>

  <div class="grid-2">
    <div class="chart-box"><canvas id="qChart"></canvas></div>
    <div class="chart-box"><canvas id="oosChart"></canvas></div>
  </div>

  <div class="section-title">1. 승자(60D 초과수익 상위 20%) vs 패자(하위 20%) 비모수 분포 비교</div>
  <table>
    <thead>
      <tr>
        <th>펀더멘털 지표</th><th>승자 중앙값 (IQR)</th><th>패자 중앙값 (IQR)</th>
        <th>중앙값 격차</th><th>60D 효과크기(r)</th><th>Mann-Whitney p</th><th>120D 효과크기(r)</th>
      </tr>
    </thead>
    <tbody>__WL_ROWS__</tbody>
  </table>

  <div class="section-title">2. 5분위(Quintile) 단조성 · 월별 클러스터링 Q5-Q1 t-검정 · 전/후반기 Rank IC</div>
  <table>
    <thead>
      <tr>
        <th>지표</th><th>Q1(하위)</th><th>Q2</th><th>Q3</th><th>Q4</th><th>Q5(상위)</th>
        <th>60D Q5-Q1</th><th>월별 t (p)</th><th>120D Q5-Q1</th><th>단조성</th><th>IC (전 / 후반기)</th>
      </tr>
    </thead>
    <tbody>__Q_ROWS__</tbody>
  </table>

  <div class="section-title">2-B. 핵심 이진(Yes/No) 펀더멘털·시차 조건 비교 (60D 초과수익)</div>
  <table>
    <thead>
      <tr><th>조건</th><th>충족 그룹</th><th>미충족 그룹</th><th>스프레드</th><th>월별 t (p)</th><th>전반기 / 후반기 스프레드</th></tr>
    </thead>
    <tbody>__BIN_ROWS__</tbody>
  </table>

  <div class="section-title">3. 돌파 맥락 분리: 정배열 재돌파(SMA50 ≥ SMA200) vs 역배열 바닥탈출(SMA50 &lt; SMA200)</div>
  <table>
    <thead>
      <tr><th>펀더멘털 지표</th><th>정배열 돌파 (상위20%-하위20% · IC)</th><th>역배열 바닥탈출 (상위20%-하위20% · IC)</th><th>맥락 간 격차 (정배열-역배열)</th></tr>
    </thead>
    <tbody>__CTX_ROWS__</tbody>
  </table>

  <div class="section-title">4-A. 전반기(2016~2021) 자동 탐색 규칙(얕은 트리) → 후반기(2022~2026) 동결 검증</div>
  <table>
    <thead>
      <tr><th>탐색 규칙 (전반기 데이터만 사용)</th><th>전반기 60D 초과</th><th>후반기 60D 동결</th><th>후반기 미충족 대비 스프레드</th><th>후반기 승률 / 손익비</th><th>동결 판정</th></tr>
    </thead>
    <tbody>__TREE_ROWS__</tbody>
  </table>

  <div class="section-title">4-B. 주요 펀더멘털 가설 조합 — 전반기 vs 후반기(2022~2026) 교차검증</div>
  <table>
    <thead>
      <tr><th>펀더멘털 조합</th><th>전반기 60D 초과</th><th>후반기 60D 동결</th><th>후반기 미충족 대비 스프레드</th><th>후반기 승률 / 손익비</th><th>동결 판정</th></tr>
    </thead>
    <tbody>__BENCH_ROWS__</tbody>
  </table>

  <div class="note">
    <b>[해석 가이드]</b><br />
    1) <b>효과크기(Rank-Biserial r)</b>가 양수(+)이고 p &lt; 0.05이면 돌파 후 진짜 오른 종목이 해당 지표에서 유의미하게 높았음을 뜻합니다(음수면 낮을수록 유리).<br />
    2) <b>진짜 펀더멘털 기준 판정 3원칙</b>: ① 5분위 수익률이 Q1→Q5로 계단식 증가(단조성 ≥ 3/4), ② 월별 클러스터링 |t| ≥ 2.0, ③ 전반기(2016~2021)와 후반기(2022~2026)의 Rank IC 부호 및 OOS 스프레드가 동일하게 유지될 것.
  </div>
</div>

<script>
const qData = __CHART_Q__;
const oosData = __CHART_OOS__;
const colors = ['#3fb950', '#58a6ff', '#d2a8ff', '#ffa657'];

new Chart(document.getElementById('qChart'), {
  type: 'bar',
  data: {
    labels: qData.labels,
    datasets: qData.datasets.map((ds, i) => ({
      label: ds.label,
      data: ds.data,
      backgroundColor: colors[i % colors.length] + 'bb',
      borderColor: colors[i % colors.length],
      borderWidth: 1
    }))
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    plugins: {
      title: { display: true, text: '핵심 4대 지표 5분위별 60D 초과수익률(%) — 단조성 확인', color: '#c9d1d9', font: { size: 11 } },
      legend: { labels: { color: '#c9d1d9', font: { size: 9.5 }, boxWidth: 10 } }
    },
    scales: {
      x: { ticks: { color: '#8b949e', font: { size: 9.5 } }, grid: { color: '#262626' } },
      y: { ticks: { color: '#8b949e', font: { size: 9.5 }, callback: v => v + '%' }, grid: { color: '#262626' } }
    }
  }
});

new Chart(document.getElementById('oosChart'), {
  type: 'bar',
  data: {
    labels: oosData.labels,
    datasets: [
      { label: '전반기 탐색 (2016~2021)', data: oosData.is_vals, backgroundColor: '#58a6ffaa', borderColor: '#58a6ff', borderWidth: 1 },
      { label: '후반기 동결 (2022~2026)', data: oosData.oos_vals, backgroundColor: '#3fb950cc', borderColor: '#3fb950', borderWidth: 1 }
    ]
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    plugins: {
      title: { display: true, text: '규칙별 60D 초과수익률(%) — 전반기 vs 후반기 동결 재현성', color: '#c9d1d9', font: { size: 11 } },
      legend: { labels: { color: '#c9d1d9', font: { size: 9.5 }, boxWidth: 10 } }
    },
    scales: {
      x: { ticks: { color: '#8b949e', font: { size: 8.8 } }, grid: { color: '#262626' } },
      y: { ticks: { color: '#8b949e', font: { size: 9.5 }, callback: v => v + '%' }, grid: { color: '#262626' } }
    }
  }
});
</script>
</body>
</html>
"""
    return (
        template
        .replace("__NOW__", now_str)
        .replace("__BADGES__", badges)
        .replace("__VERDICT__", verdict_html)
        .replace("__WL_ROWS__", "".join(wl_rows_html))
        .replace("__Q_ROWS__", "".join(q_rows_html))
        .replace("__BIN_ROWS__", "".join(bin_rows_html))
        .replace("__CTX_ROWS__", "".join(ctx_rows_html) if ctx_rows_html else "<tr><td colspan='4'>정배열/역배열 구분 컬럼이 CSV에 없어 생략되었습니다.</td></tr>")
        .replace("__TREE_ROWS__", render_rule_rows(tree_rules) if tree_rules else "<tr><td colspan='6'>유효 표본 부족으로 트리 규칙이 생성되지 않았습니다.</td></tr>")
        .replace("__BENCH_ROWS__", render_rule_rows(bench_rules))
        .replace("__CHART_Q__", json.dumps(chart_q, ensure_ascii=False))
        .replace("__CHART_OOS__", json.dumps(chart_oos, ensure_ascii=False))
    )


def main() -> None:
    csv_path = find_input_csv()
    df, meta = load_and_prepare(csv_path)

    print(f"[INFO] 매칭 이벤트 {meta['matched_rows']:,}건 (전반기 {meta['is_rows']:,} / 후반기 {meta['oos_rows']:,})")

    wl_60 = analyze_winners_vs_losers(df, "_ex_60")
    wl_120 = analyze_winners_vs_losers(df, "_ex_120") if df["_ex_120"].notna().sum() >= 200 else []
    quintiles = analyze_quintiles(df, "_ex_60")
    binaries = analyze_binary_flags(df, "_ex_60")
    ctx_rows = analyze_context_split(df, "_ex_60")
    tree_rules, bench_rules = discover_tree_and_pair_rules(df)

    # 요약 CSV 저장 (5분위 + 전/후반기 IC 기준표)
    summary_rows = []
    for r in quintiles:
        summary_rows.append({
            "feature": r["col"],
            "label": r["label"],
            "n": r["n"],
            "q1_ex60": round(r["q_means"][0], 3),
            "q5_ex60": round(r["q_means"][-1], 3),
            "spread_60": round(r["spread_60"], 3),
            "t_spread_60": round(r["t_spread"], 3) if not math.isnan(r["t_spread"]) else np.nan,
            "p_spread_60": round(r["p_spread"], 4) if not math.isnan(r["p_spread"]) else np.nan,
            "spread_120": round(r["spread_120"], 3) if not math.isnan(r["spread_120"]) else np.nan,
            "monotonicity": r["mono"],
            "ic_is": round(r["ic_is"], 4) if not math.isnan(r["ic_is"]) else np.nan,
            "ic_oos": round(r["ic_oos"], 4) if not math.isnan(r["ic_oos"]) else np.nan,
            "consistent_sign": r["consistent"],
        })
    pd.DataFrame(summary_rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    html = build_html(meta, wl_60, wl_120, quintiles, binaries, ctx_rows, tree_rules, bench_rules)
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")

    print("\n================ 승자 vs 패자 핵심 5분위 요약 (60D 초과수익) ================")
    for r in quintiles[:8]:
        print(
            f"  {r['col']:<18} | Q1 {r['q_means'][0]:+5.2f}% -> Q5 {r['q_means'][-1]:+5.2f}% | "
            f"Q5-Q1 {r['spread_60']:+5.2f}%p (t={fmt_num(r['t_spread'], '+.2f')}) | "
            f"단조성 {r['mono']} | IC 전 {fmt_num(r['ic_is'], '+.3f')} / 후 {fmt_num(r['ic_oos'], '+.3f')}"
        )
    print(f"\nHTML 저장 완료: {OUT_HTML.resolve()}")
    print(f"CSV  저장 완료: {OUT_CSV.resolve()}")


if __name__ == "__main__":
    main()
