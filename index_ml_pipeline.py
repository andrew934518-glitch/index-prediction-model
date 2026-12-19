from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

KST = timezone(timedelta(hours=9))

# 모델 핵심 하이퍼파라미터 (1=일간, 5=5영업일 스윙 권장)
HORIZON_DAYS = 1
ROLLING_TRAIN_DAYS = 504  # 약 2년 롤링 학습창
MIN_TRAIN_DAYS = 252      # 최소 1년 학습 후 추론 시작
REFIT_STEP = 20           # 20거래일마다 모델 재학습
DEADZONE = 0.03           # |P(Up) - 0.5| < 0.03 구간은 중립(현금)
TARGET_VOL = 0.10         # 연율 목표 변동성 10%
COST_BPS = 5.0            # 편도 거래비용 + 슬리피지 5bps (0.05%)

TICKERS = [
    "^GSPC", "^KS11", "^VIX", "^VIX3M", "^TNX",
    "DX-Y.NYB", "KRW=X", "HYG", "IEF", "XLY", "XLP", "EWY",
]


def fetch_ohlc(symbol: str, period: str = "6y") -> pd.DataFrame:
    hist = yf.Ticker(symbol).history(period=period, auto_adjust=True)
    if hist.empty:
        return pd.DataFrame(columns=["Open", "Close"])
    df = hist[["Open", "Close"]].copy()
    df = df.replace(0, np.nan).dropna()
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index = df.index.normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def zscore(s: pd.Series, window: int = 60) -> pd.Series:
    mean = s.rolling(window).mean()
    std = s.rolling(window).std().replace(0, np.nan)
    return (s - mean) / std


def build_us_dataset(data: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    spx = data["^GSPC"]
    idx = spx.index
    c = spx["Close"]
    o = spx["Open"]

    lr = np.log(c / c.shift(1))
    rv5 = lr.rolling(5).std() * np.sqrt(252)
    rv20 = lr.rolling(20).std() * np.sqrt(252)

    vix = data["^VIX"]["Close"].reindex(idx).ffill()
    vix3m = data["^VIX3M"]["Close"].reindex(idx).ffill()
    tnx = data["^TNX"]["Close"].reindex(idx).ffill()
    dxy = data["DX-Y.NYB"]["Close"].reindex(idx).ffill()
    hyg = data["HYG"]["Close"].reindex(idx).ffill()
    ief = data["IEF"]["Close"].reindex(idx).ffill()
    xly = data["XLY"]["Close"].reindex(idx).ffill()
    xlp = data["XLP"]["Close"].reindex(idx).ffill()

    feats = pd.DataFrame({
        "ret_1d": lr,
        "ret_5d": np.log(c / c.shift(5)),
        "ret_20d": np.log(c / c.shift(20)),
        "ma_gap_20": c / c.rolling(20).mean() - 1.0,
        "ma_gap_60": c / c.rolling(60).mean() - 1.0,
        "rv_ratio": rv5 / rv20.replace(0, np.nan),
        "vix_z60": zscore(vix, 60),
        "vix_term": vix / vix3m.replace(0, np.nan),
        "vrp": vix - (rv20 * 100.0),
        "tnx_chg_5d": tnx.diff(5),
        "hy_ratio_5d": np.log((hyg / ief) / (hyg / ief).shift(5)),
        "cyc_def_5d": np.log((xly / xlp) / (xly / xlp).shift(5)),
        "dxy_ret_5d": np.log(dxy / dxy.shift(5)),
    }, index=idx)

    # 거래 가능 수익률: 다음 영업일 시가 진입 -> H영업일 뒤 시가 청산 (선행 편향 0)
    fwd_ret = o.shift(-(1 + HORIZON_DAYS)) / o.shift(-1) - 1.0
    return feats, fwd_ret, rv20


def build_kr_dataset(data: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    ks = data["^KS11"]
    idx = ks.index
    c = ks["Close"]
    o = ks["Open"]

    lr = np.log(c / c.shift(1))
    rv5 = lr.rolling(5).std() * np.sqrt(252)
    rv20 = lr.rolling(20).std() * np.sqrt(252)

    # 07:30 KST 실행 기준: 날짜 t의 미국장 마감은 한국 t+1 시가(09:00 KST) 이전에 확정됨
    spx = data["^GSPC"]["Close"].reindex(idx).ffill()
    ewy = data["EWY"]["Close"].reindex(idx).ffill()
    vix = data["^VIX"]["Close"].reindex(idx).ffill()
    vix3m = data["^VIX3M"]["Close"].reindex(idx).ffill()
    fx = data["KRW=X"]["Close"].reindex(idx).ffill()
    tnx = data["^TNX"]["Close"].reindex(idx).ffill()
    hyg = data["HYG"]["Close"].reindex(idx).ffill()
    ief = data["IEF"]["Close"].reindex(idx).ffill()

    feats = pd.DataFrame({
        "kr_ret_1d": lr,
        "kr_ret_5d": np.log(c / c.shift(5)),
        "kr_ret_20d": np.log(c / c.shift(20)),
        "kr_ma_gap_20": c / c.rolling(20).mean() - 1.0,
        "kr_ma_gap_60": c / c.rolling(60).mean() - 1.0,
        "kr_rv_ratio": rv5 / rv20.replace(0, np.nan),
        "us_spx_ret_1d": np.log(spx / spx.shift(1)),
        "us_ewy_ret_1d": np.log(ewy / ewy.shift(1)),
        "vix_term": vix / vix3m.replace(0, np.nan),
        "fx_ret_5d": np.log(fx / fx.shift(5)),
        "tnx_chg_5d": tnx.diff(5),
        "hy_ratio_5d": np.log((hyg / ief) / (hyg / ief).shift(5)),
    }, index=idx)

    fwd_ret = o.shift(-(1 + HORIZON_DAYS)) / o.shift(-1) - 1.0
    return feats, fwd_ret, rv20


def position_from_prob(prob: float, rv20_val: float) -> tuple[str, float]:
    diff = prob - 0.5
    if abs(diff) < DEADZONE:
        return "NEUTRAL", 0.0
    direction = 1.0 if diff > 0 else -1.0
    conf_scale = min(1.0, abs(diff) / 0.12)
    vol_scale = min(1.0, TARGET_VOL / max(rv20_val, 0.08))
    pos = float(np.clip(direction * conf_scale * vol_scale, -1.0, 1.0))
    return ("LONG" if pos > 0 else "SHORT"), pos


def run_walk_forward(feats: pd.DataFrame, fwd_ret: pd.Series, rv20: pd.Series) -> dict:
    valid_X = feats.replace([np.inf, -np.inf], np.nan).dropna()
    aligned_y = fwd_ret.reindex(valid_X.index)
    aligned_rv = rv20.reindex(valid_X.index).ffill().fillna(0.18)

    probs = pd.Series(index=valid_X.index, dtype=float)
    positions = pd.Series(index=valid_X.index, dtype=float)
    last_pipe = None
    last_fit_i = -999

    n = len(valid_X)
    for i in range(MIN_TRAIN_DAYS + HORIZON_DAYS, n):
        # 퍼지 갭(Purge Gap): 시점 i(Open[i+1] 진입 직전)에서는 i - HORIZON_DAYS - 1 행까지만 타깃이 실현 완료됨
        train_end = i - HORIZON_DAYS
        train_start = max(0, train_end - ROLLING_TRAIN_DAYS)

        if (i - last_fit_i >= REFIT_STEP) or (i == n - 1) or (last_pipe is None):
            X_tr = valid_X.iloc[train_start:train_end]
            y_tr_ret = aligned_y.iloc[train_start:train_end].dropna()
            X_tr = X_tr.loc[y_tr_ret.index]
            y_tr = (y_tr_ret > 0).astype(int)

            if len(y_tr) < 100 or y_tr.nunique() < 2:
                continue

            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.2, max_iter=500)),
            ])
            pipe.fit(X_tr, y_tr)
            last_pipe = pipe
            last_fit_i = i

        prob_up = float(last_pipe.predict_proba(valid_X.iloc[[i]])[0, 1])
        _, pos = position_from_prob(prob_up, float(aligned_rv.iloc[i]))
        probs.iloc[i] = prob_up
        positions.iloc[i] = pos

    # 최신 영업일 추론 결과 및 피처 기여도 추출
    latest_date = valid_X.index[-1]
    latest_prob = float(probs.iloc[-1])
    latest_rv = float(aligned_rv.iloc[-1])
    latest_sig, latest_pos = position_from_prob(latest_prob, latest_rv)

    z_latest = last_pipe.named_steps["scaler"].transform(valid_X.iloc[[-1]])[0]
    coefs = last_pipe.named_steps["clf"].coef_[0]
    contrib = sorted(
        zip(valid_X.columns, z_latest * coefs),
        key=lambda x: abs(x[1]),
        reverse=True,
    )[:3]

    # Out-of-Sample 백테스트 성과 계산
    oos = pd.DataFrame({
        "prob": probs,
        "pos": positions,
        "ret": aligned_y,
    }).dropna()

    turnover = oos["pos"].diff().abs().fillna(oos["pos"].abs())
    gross_ret = oos["pos"] * (oos["ret"] / HORIZON_DAYS)
    net_ret = gross_ret - turnover * (COST_BPS / 10000.0)
    bh_ret = oos["ret"] / HORIZON_DAYS

    equity = (1.0 + net_ret).cumprod()
    mdd = float((equity / equity.cummax() - 1.0).min()) if len(equity) else 0.0
    sharpe = float((net_ret.mean() / net_ret.std()) * np.sqrt(252)) if net_ret.std() > 0 else 0.0
    bh_sharpe = float((bh_ret.mean() / bh_ret.std()) * np.sqrt(252)) if bh_ret.std() > 0 else 0.0
    cagr = float(equity.iloc[-1] ** (252 / len(equity)) - 1.0) if len(equity) else 0.0

    active = oos[oos["pos"] != 0]
    hit_rate = float(((active["pos"] * active["ret"]) > 0).mean()) if len(active) else 0.0
    wins = net_ret[net_ret > 0].sum()
    losses = abs(net_ret[net_ret < 0].sum())
    profit_factor = float(wins / losses) if losses > 0 else 0.0

    return {
        "signal_date": latest_date.strftime("%Y-%m-%d"),
        "prob_up": latest_prob,
        "signal": latest_sig,
        "position_pct": latest_pos * 100.0,
        "rv20_pct": latest_rv * 100.0,
        "top_drivers": contrib,
        "oos_days": len(oos),
        "active_ratio": (len(active) / len(oos) * 100.0) if len(oos) else 0.0,
        "hit_rate": hit_rate * 100.0,
        "cagr": cagr * 100.0,
        "sharpe": sharpe,
        "bh_sharpe": bh_sharpe,
        "mdd": mdd * 100.0,
        "profit_factor": profit_factor,
        "fwd_ret_series": aligned_y,
    }


def update_signal_log(log_path: Path, results: dict[str, dict], now_str: str) -> pd.DataFrame:
    cols = [
        "market", "signal_date", "horizon_days", "prob_up", "signal",
        "position_pct", "rv20_pct", "realized_ret_pct", "hit", "logged_at_kst",
    ]
    if log_path.exists():
        log_df = pd.read_csv(log_path, dtype={"signal_date": str})
    else:
        log_df = pd.DataFrame(columns=cols)

    # 1. 신규 시그널 Lock-in (이미 기록된 market + signal_date는 덮어쓰지 않음)
    new_rows = []
    for market, res in results.items():
        exists = ((log_df["market"] == market) & (log_df["signal_date"] == res["signal_date"])).any()
        if not exists:
            new_rows.append({
                "market": market,
                "signal_date": res["signal_date"],
                "horizon_days": HORIZON_DAYS,
                "prob_up": round(res["prob_up"], 4),
                "signal": res["signal"],
                "position_pct": round(res["position_pct"], 1),
                "rv20_pct": round(res["rv20_pct"], 2),
                "realized_ret_pct": np.nan,
                "hit": np.nan,
                "logged_at_kst": now_str,
            })
    if new_rows:
        log_df = pd.concat([log_df, pd.DataFrame(new_rows)], ignore_index=True)

    # 2. 과거 미확정 행 사후 실현 수익률 자동 채점 (Backfill)
    for idx_row, row in log_df.iterrows():
        if pd.notna(row["realized_ret_pct"]):
            continue
        market = row["market"]
        if market not in results:
            continue
        fwd_s = results[market]["fwd_ret_series"]
        ts = pd.Timestamp(row["signal_date"])
        if ts in fwd_s.index and pd.notna(fwd_s.loc[ts]):
            r = float(fwd_s.loc[ts])
            log_df.at[idx_row, "realized_ret_pct"] = round(r * 100.0, 3)
            if row["signal"] == "LONG":
                log_df.at[idx_row, "hit"] = 1 if r > 0 else 0
            elif row["signal"] == "SHORT":
                log_df.at[idx_row, "hit"] = 1 if r < 0 else 0

    log_df = log_df.sort_values(["signal_date", "market"], ascending=[False, True])
    log_df.to_csv(log_path, index=False, encoding="utf-8-sig")
    return log_df


def render_html(results: dict[str, dict], log_df: pd.DataFrame, now_str: str) -> str:
    def badge_cls(sig: str) -> str:
        return "ok" if sig == "LONG" else ("danger" if sig == "SHORT" else "warn")

    panels = []
    for market, title in [("US_SPX", "미국장 S&P 500 (^GSPC)"), ("KR_KOSPI", "국내장 KOSPI (^KS11)")]:
        r = results[market]
        cls = badge_cls(r["signal"])
        drivers_txt = " · ".join(
            f"{name} ({'+' if val >= 0 else ''}{val:.2f})" for name, val in r["top_drivers"]
        )
        panels.append(f"""
      <div class="panel">
        <div class="top">
          <span class="mkt">{title}</span>
          <span class="score {cls}">{r['signal']} ({r['position_pct']:+.1f}%)</span>
        </div>
        <div class="line"><span class="muted">기준 종가일:</span> {r['signal_date']} | <span class="muted">상승확률 P(Up):</span> <b>{r['prob_up']*100:.1f}%</b> | <span class="muted">RV20:</span> {r['rv20_pct']:.1f}%</div>
        <div class="line"><span class="muted">주요 기여 변수:</span> {drivers_txt}</div>
        <div class="metrics">
          <div><span>OOS 순샤프(비용차감)</span><b>{r['sharpe']:.2f}</b></div>
          <div><span>단순보유(B&H) 샤프</span><b>{r['bh_sharpe']:.2f}</b></div>
          <div><span>진입 시 승률</span><b>{r['hit_rate']:.1f}%</b></div>
          <div><span>OOS 최대낙폭(MDD)</span><b>{r['mdd']:.1f}%</b></div>
          <div><span>손익비(PF)</span><b>{r['profit_factor']:.2f}</b></div>
          <div><span>검증 표본 / 진입률</span><b>{r['oos_days']}d / {r['active_ratio']:.0f}%</b></div>
        </div>
      </div>""")

    recent_rows = []
    for _, row in log_df.head(6).iterrows():
        ret_txt = f"{row['realized_ret_pct']:+.2f}%" if pd.notna(row["realized_ret_pct"]) else "대기"
        hit_txt = "적중" if row["hit"] == 1 else ("실패" if row["hit"] == 0 else "-")
        recent_rows.append(
            f"<tr><td>{row['signal_date']}</td><td>{row['market']}</td><td>{row['signal']}</td>"
            f"<td>{row['prob_up']*100:.1f}%</td><td>{row['position_pct']:+.1f}%</td>"
            f"<td>{ret_txt}</td><td>{hit_txt}</td></tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>지수 트레이딩 워크포워드 예측 리포트</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: #191919; color: #e6e6e6; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans KR", sans-serif; padding: 12px; }}
  .card {{ background: #202020; border: 1px solid #2e2e2e; border-radius: 10px; padding: 14px 16px; }}
  .head {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }}
  .head h2 {{ font-size: 14px; font-weight: 700; color: #f3f3f3; }}
  .meta {{ font-size: 11px; color: #8b949e; }}
  .grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; margin-bottom: 14px; }}
  .panel {{ background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 12px 14px; }}
  .top {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 6px; }}
  .mkt {{ font-size: 13px; font-weight: 700; color: #f3f3f3; }}
  .score {{ font-size: 14px; font-weight: 700; font-family: ui-monospace, Menlo, monospace; }}
  .line {{ font-size: 11.5px; color: #c9d1d9; line-height: 1.5; margin-top: 4px; }}
  .muted {{ color: #8b949e; font-size: 11px; }}
  .ok {{ color: #58a6ff; }} .warn {{ color: #e3b341; }} .danger {{ color: #ff7b72; }}
  .metrics {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; margin-top: 10px; padding-top: 10px; border-top: 1px solid #2a2a2a; }}
  .metrics div {{ display: flex; flex-direction: column; gap: 2px; }}
  .metrics span {{ font-size: 10px; color: #8b949e; }}
  .metrics b {{ font-size: 12px; font-family: ui-monospace, Menlo, monospace; color: #e6e6e6; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11px; }}
  th, td {{ padding: 6px 8px; border-bottom: 1px solid #2a2a2a; text-align: left; }}
  th {{ color: #8b949e; font-weight: 600; }}
  @media (max-width: 720px) {{ .grid {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
  <div class="card">
    <div class="head">
      <h2>지수 트레이딩 워크포워드 예측 모델 (H={HORIZON_DAYS}D · 시가진입 · 비용 {COST_BPS:.0f}bps 차감)</h2>
      <div class="meta">L2 Logistic + Vol Targeting ({TARGET_VOL*100:.0f}%) | Updated: {now_str}</div>
    </div>
    <div class="grid">{''.join(panels)}</div>
    <table>
      <thead>
        <tr><th>기준일</th><th>시장</th><th>시그널</th><th>P(Up)</th><th>권장비중</th><th>실현수익률</th><th>판정</th></tr>
      </thead>
      <tbody>{''.join(recent_rows)}</tbody>
    </table>
  </div>
</body>
</html>"""


def main() -> None:
    data = {sym: fetch_ohlc(sym) for sym in TICKERS}
    us_X, us_y, us_rv = build_us_dataset(data)
    kr_X, kr_y, kr_rv = build_kr_dataset(data)

    results = {
        "US_SPX": run_walk_forward(us_X, us_y, us_rv),
        "KR_KOSPI": run_walk_forward(kr_X, kr_y, kr_rv),
    }

    now_str = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")
    log_df = update_signal_log(Path("index_signals_log.csv"), results, now_str)

    out_html = Path("docs/index_model_report.html")
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(render_html(results, log_df, now_str), encoding="utf-8")
    print(f"Generated {out_html} | US={results['US_SPX']['signal']} | KR={results['KR_KOSPI']['signal']}")


if __name__ == "__main__":
    main()
