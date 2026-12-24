"""
Core 80% + 2종 CTA (DBMF 10% + CTA 10%) vs 기존 3종 바스켓 (DBMF+KMLM+CTA) 정면 비교 검증
- 기존 backtest_core_cta_satellite.py 모듈을 재사용해 동일 조건(t+1 체결 · 10bps · ±5%p 밴드)으로 대결
- 실행: python compare_cta_2etf_vs_3etf.py
"""

import numpy as np
import pandas as pd

from backtest_core_cta_satellite import (
    BAND_THRESHOLD,
    COST_BPS,
    LOOKAHEAD_CUTOFF,
    build_causal_cta_basket,
    calc_corr_profile,
    calc_metrics,
    fetch_price_panel,
    simulate_blend,
    simulate_core_engine,
)


def main() -> None:
    close_df = fetch_price_panel(period="12y")
    daily_ret = close_df.pct_change(fill_method=None)

    core_res = simulate_core_engine(close_df, band_threshold=BAND_THRESHOLD, cost_bps=COST_BPS)
    core_r = core_res["core_r"].iloc[core_res["oos_start"] :]
    core_to = core_res["core_to"].iloc[core_res["oos_start"] :]
    spy_r = daily_ret["SPY"].reindex(core_r.index).fillna(0.0)

    # 1) 인과적 바스켓 생성 (상장 전 역보간 0%)
    bask_2 = build_causal_cta_basket(close_df, ["DBMF", "CTA"], cost_bps=COST_BPS)
    bask_3 = build_causal_cta_basket(close_df, ["DBMF", "KMLM", "CTA"], cost_bps=COST_BPS)
    dbmf_r = daily_ret["DBMF"].dropna()
    cta_r = daily_ret["CTA"].dropna()

    # 2) 선행편향 60거래일 절단 무결성 검증 (2종 바스켓)
    trunc_df = close_df.iloc[:-LOOKAHEAD_CUTOFF].copy()
    trunc_core = simulate_core_engine(trunc_df, band_threshold=BAND_THRESHOLD, cost_bps=COST_BPS)
    trunc_b2 = build_causal_cta_basket(trunc_df, ["DBMF", "CTA"], cost_bps=COST_BPS)
    full_2, _, _ = simulate_blend(core_r, bask_2, 0.20, BAND_THRESHOLD, COST_BPS, core_to)
    tr_2, _, _ = simulate_blend(trunc_core["core_r"], trunc_b2, 0.20, BAND_THRESHOLD, COST_BPS)
    chk_idx = tr_2.index[:-2].intersection(full_2.index)
    max_diff = float(np.max(np.abs(full_2.loc[chk_idx].values - tr_2.loc[chk_idx].values)))
    print(f"[LOOKAHEAD 60d 절단] 2종 조합 최대 오차: {max_diff:.2e} ({'PASS' if max_diff < 1e-12 else 'FAIL'})")

    def run_comparison(title: str, idx: pd.DatetimeIndex) -> None:
        c = core_r.loc[idx]
        c_to = core_to.loc[idx]
        sp = spy_r.loc[idx]
        b2 = bask_2.loc[idx]
        b3 = bask_3.loc[idx]

        r_c80_b2, to_b2, h_b2 = simulate_blend(c, b2, 0.20, BAND_THRESHOLD, COST_BPS, c_to)
        r_c80_b3, to_b3, h_b3 = simulate_blend(c, b3, 0.20, BAND_THRESHOLD, COST_BPS, c_to)
        r_c80_b2_c20, to_b2_c20, _ = simulate_blend(c, b2, 0.20, BAND_THRESHOLD, 20.0, c_to)

        rows = [
            ("Core 100% 단독", calc_metrics(c, c_to), 0, None),
            ("Core 80% + 2종(DBMF 10 + CTA 10)", calc_metrics(r_c80_b2, to_b2), h_b2, calc_corr_profile(c, b2, sp)),
            ("Core 80% + 3종(DBMF+KMLM+CTA)", calc_metrics(r_c80_b3, to_b3), h_b3, calc_corr_profile(c, b3, sp)),
            ("Core 80% + 2종 (비용 2배 20bps)", calc_metrics(r_c80_b2_c20, to_b2_c20), h_b2, None),
        ]

        print(f"\n================ {title} ({idx[0].strftime('%Y-%m-%d')} – {idx[-1].strftime('%Y-%m-%d')}) ================")
        print(f"{'구성':<34} | {'CAGR':>7} | {'샤프':>5} | {'MDD':>6} | {'최장회복':>12} | {'UI':>5} | {'칼마':>5} | {'이동':>4} | {'상관/하락월방어'}")
        print("-" * 116)
        for name, m, hits, cp in rows:
            cp_str = f"{cp['corr_all']:+.2f} / {cp['sat_pos_rate_dn_m']:.1f}%" if cp else "-"
            print(
                f"{name:<34} | {m['cagr']:+6.2f}% | {m['sharpe']:5.2f} | {m['mdd']:5.1f}% | "
                f"{m['mdd_dur_days']:3d}d ({m['mdd_dur_mo']:4.1f}m) | {m['ulcer']:5.2f} | "
                f"{m['calmar']:5.2f} | {hits:3d}회 | {cp_str}"
            )

    # A) 전체 메인 구간 (2019-06 – 현재)
    idx_main = core_r.index.intersection(bask_2.dropna().index).intersection(bask_3.dropna().index)
    run_comparison("A. 메인 구간 (2019-06 인과 편입)", idx_main)

    # B) 3종 모두 상장된 순수 동시 대결 구간 (2022-04 – 현재: 50:50 vs 33:33:33 정확 비교)
    idx_sync = idx_main.intersection(cta_r.index).intersection(dbmf_r.index)
    idx_sync = idx_sync[idx_sync >= pd.Timestamp("2022-04-01")]
    run_comparison("B. 순수 동시 대결 구간 (DBMF 10+CTA 10 vs 3종 균등)", idx_sync)


if __name__ == "__main__":
    main()
