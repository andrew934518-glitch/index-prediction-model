import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    TZ_KR = ZoneInfo("Asia/Seoul")
    TZ_US = ZoneInfo("America/New_York")
except Exception:
    TZ_KR = timezone(timedelta(hours=9))
    TZ_US = timezone(timedelta(hours=-5))

HORIZON_DAYS = 1          # 1=당일 시가진입->당일 종가청산 (마감 즉시 검증)
ROLLING_TRAIN_DAYS = 504  # 약 2년 롤링 학습창
MIN_TRAIN_DAYS = 252      # 최소 1년 학습 후 추론 시작
REFIT_STEP = 20           # 20거래일마다 모델 재학습
DEADZONE = 0.03           # |P(Up) - 0.5| < 0.03 구간은 관망(NEUTRAL)
TARGET_VOL = 0.10         # 연율 목표 변동성 10%
COST_BPS = 5.0            # 편도 거래비용 + 슬리피지 5bps (H=1 당일청산은 왕복 10bps 반영)

TICKERS = [
    "^GSPC", "^KS11", "^VIX", "^VIX3M", "^TNX",
    "DX-Y.NYB", "KRW=X", "HYG", "IEF", "XLY", "XLP", "EWY",
]
KR_TICKERS = {"^KS11"}
US_TICKERS = {"^GSPC", "^VIX", "^VIX3M", "^TNX", "HYG", "IEF", "XLY", "XLP", "EWY"}


def is_session_closed(market: str) -> tuple[bool, datetime.date]:
    if market == "KR":
        now = datetime.now(TZ_KR)
        closed = (now.hour > 15) or (now.hour == 15 and now.minute >= 40)
        return closed, now.date()
    now = datetime.now(TZ_US)
    closed = (now.hour > 16) or (now.hour == 16 and now.minute >= 15)
    return closed, now.date()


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

    # 장중 미마감 봉(Intraday Bar)이 사후 검증이나 학습에 섞이지 않도록 차단
    if symbol in KR_TICKERS:
        closed, today_d = is_session_closed("KR")
        if not closed:
            df = df[df.index.date < today_d]
    elif symbol in US_TICKERS:
        closed, today_d = is_session_closed("US")
        if not closed:
            df = df[df.index.date < today_d]
    return df


def zscore(s: pd.Series, window: int = 60) -> pd.Series:
    mean = s.rolling(window).mean()
    std = s.rolling(window).std().replace(0, np.nan)
    return (s - mean) / std


def build_us_dataset(
    data: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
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

    # 당일 시가 진입 -> H영업일 종가 청산 (H=1이면 당일 장 마감 즉시 종가로 검증 완료)
    fwd_ret = c.shift(-HORIZON_DAYS) / o.shift(-1) - 1.0
    bh_daily_ret = c.shift(-1) / c - 1.0
    return feats, fwd_ret, bh_daily_ret, rv20


def build_kr_dataset(
    data: dict[str, pd.DataFrame],
    max_date: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    ks = data["^KS11"]
    if max_date is not None:
        ks = ks.loc[ks.index <= max_date]
    idx = ks.index
    c = ks["Close"]
    o = ks["Open"]

    lr = np.log(c / c.shift(1))
    rv5 = lr.rolling(5).std() * np.sqrt(252)
    rv20 = lr.rolling(20).std() * np.sqrt(252)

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

    fwd_ret = c.shift(-HORIZON_DAYS) / o.shift(-1) - 1.0
    bh_daily_ret = c.shift(-1) / c - 1.0
    return feats, fwd_ret, bh_daily_ret, rv20


def position_from_prob(prob: float, rv20_val: float) -> tuple[str, float]:
    diff = prob - 0.5
    if abs(diff) < DEADZONE:
        return "NEUTRAL", 0.0
    direction = 1.0 if diff > 0 else -1.0
    conf_scale = min(1.0, abs(diff) / 0.12)
    vol_scale = min(1.0, TARGET_VOL / max(rv20_val, 0.08))
    pos = float(np.clip(direction * conf_scale * vol_scale, -1.0, 1.0))
    return ("LONG" if pos > 0 else "SHORT"), pos


def run_walk_forward(
    feats: pd.DataFrame,
    fwd_ret: pd.Series,
    bh_daily_ret: pd.Series,
    rv20: pd.Series,
) -> dict:
    valid_X = feats.replace([np.inf, -np.inf], np.nan).dropna()
    aligned_y = fwd_ret.reindex(valid_X.index)
    aligned_bh = bh_daily_ret.reindex(valid_X.index)
    aligned_rv = rv20.reindex(valid_X.index).ffill().fillna(0.18)

    probs = pd.Series(index=valid_X.index, dtype=float)
    positions = pd.Series(index=valid_X.index, dtype=float)
    last_pipe = None
    last_fit_i = -999

    n = len(valid_X)
    for i in range(MIN_TRAIN_DAYS + HORIZON_DAYS, n):
        # 퍼지 갭: Open[k+1]->Close[k+H]는 시점 i(Close[i] 확정) 기준 k <= i - H까지만 완료됨
        train_end = i - HORIZON_DAYS + 1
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

    oos = pd.DataFrame({
        "prob": probs,
        "pos": positions,
        "ret": aligned_y,
        "bh_ret": aligned_bh,
    }).dropna()

    # H=1 당일 시가->종가 청산은 매일 진입+청산 왕복 비용(2 * |pos|) 차감
    if HORIZON_DAYS == 1:
        turnover = 2.0 * oos["pos"].abs()
    else:
        turnover = oos["pos"].diff().abs().fillna(oos["pos"].abs())

    gross_ret = oos["pos"] * (oos["ret"] / HORIZON_DAYS)
    net_ret = gross_ret - turnover * (COST_BPS / 10000.0)
    bh_ret = oos["bh_ret"]

    equity = (1.0 + net_ret).cumprod()
    bh_equity = (1.0 + bh_ret).cumprod()
    mdd = float((equity / equity.cummax() - 1.0).min()) if len(equity) else 0.0
    bh_mdd = float((bh_equity / bh_equity.cummax() - 1.0).min()) if len(bh_equity) else 0.0
    sharpe = float((net_ret.mean() / net_ret.std()) * np.sqrt(252)) if net_ret.std() > 0 else 0.0
    bh_sharpe = float((bh_ret.mean() / bh_ret.std()) * np.sqrt(252)) if bh_ret.std() > 0 else 0.0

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
        "sharpe": sharpe,
        "bh_sharpe": bh_sharpe,
        "mdd": mdd * 100.0,
        "bh_mdd": bh_mdd * 100.0,
        "profit_factor": profit_factor,
    }


def update_signal_log(
    log_path: Path,
    results: dict[str, dict],
    ohlc_map: dict[str, pd.DataFrame],
    now_str: str,
    allow_new_signals: bool,
) -> pd.DataFrame:
    str_cols = ["market", "signal_date", "target_date", "signal", "logged_at_kst", "verified_at_kst"]
    num_cols = [
        "horizon_days", "prob_up", "position_pct", "rv20_pct",
        "close_price", "realized_ret_pct", "c2c_ret_pct", "hit",
    ]
    all_cols = [
        "market", "signal_date", "target_date", "horizon_days", "prob_up", "signal",
        "position_pct", "rv20_pct", "close_price", "realized_ret_pct", "c2c_ret_pct",
        "hit", "logged_at_kst", "verified_at_kst",
    ]

    if log_path.exists():
        log_df = pd.read_csv(log_path)
    else:
        log_df = pd.DataFrame(columns=all_cols)

    for col in str_cols:
        if col not in log_df.columns:
            log_df[col] = ""
        log_df[col] = log_df[col].fillna("").astype(str)
    for col in num_cols:
        if col not in log_df.columns:
            log_df[col] = np.nan
        log_df[col] = pd.to_numeric(log_df[col], errors="coerce")

    # 1. 신규 시그널 Lock-in (full 모드에서만 실행, 기존 signal_date는 절대 덮어쓰지 않음)
    if allow_new_signals:
        new_rows = []
        for market, res in results.items():
            exists = ((log_df["market"] == market) & (log_df["signal_date"] == res["signal_date"])).any()
            if not exists:
                new_rows.append({
                    "market": market,
                    "signal_date": res["signal_date"],
                    "target_date": "",
                    "horizon_days": HORIZON_DAYS,
                    "prob_up": round(res["prob_up"], 4),
                    "signal": res["signal"],
                    "position_pct": round(res["position_pct"], 1),
                    "rv20_pct": round(res["rv20_pct"], 2),
                    "close_price": np.nan,
                    "realized_ret_pct": np.nan,
                    "c2c_ret_pct": np.nan,
                    "hit": np.nan,
                    "logged_at_kst": now_str,
                    "verified_at_kst": "",
                })
        if new_rows:
            log_df = pd.concat([log_df, pd.DataFrame(new_rows)], ignore_index=True)

    # 2. 당일 장 마감 종가 기반 자동 사후 검증 (Backfill)
    for idx_row, row in log_df.iterrows():
        if pd.notna(row["realized_ret_pct"]):
            continue
        market = row["market"]
        if market not in ohlc_map or ohlc_map[market].empty:
            continue

        ohlc = ohlc_map[market]
        sig_ts = pd.Timestamp(row["signal_date"])
        h = int(row["horizon_days"]) if pd.notna(row["horizon_days"]) else HORIZON_DAYS

        past = ohlc.loc[ohlc.index <= sig_ts]
        future = ohlc.loc[ohlc.index > sig_ts]
        if past.empty or len(future) < h:
            continue

        prev_close = float(past["Close"].iloc[-1])
        entry_open = float(future["Open"].iloc[0])
        exit_close = float(future["Close"].iloc[h - 1])
        target_d = future.index[h - 1].strftime("%Y-%m-%d")

        o2c_ret = exit_close / entry_open - 1.0
        c2c_ret = exit_close / prev_close - 1.0

        log_df.at[idx_row, "target_date"] = target_d
        log_df.at[idx_row, "close_price"] = round(exit_close, 2)
        log_df.at[idx_row, "realized_ret_pct"] = round(o2c_ret * 100.0, 3)
        log_df.at[idx_row, "c2c_ret_pct"] = round(c2c_ret * 100.0, 3)
        log_df.at[idx_row, "verified_at_kst"] = now_str

        if row["signal"] == "LONG":
            log_df.at[idx_row, "hit"] = 1.0 if o2c_ret > 0 else 0.0
        elif row["signal"] == "SHORT":
            log_df.at[idx_row, "hit"] = 1.0 if o2c_ret < 0 else 0.0

    log_df = log_df[all_cols].sort_values(["signal_date", "market"], ascending=[False, True])
    log_df.to_csv(log_path, index=False, encoding="utf-8-sig")
    return log_df


def render_html(results: dict[str, dict], log_df: pd.DataFrame, now_str: str, mode: str) -> str:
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
          <div><span>OOS 순샤프</span><b>{r['sharpe']:.2f}</b></div>
          <div><span>단순보유(B&H) 샤프</span><b>{r['bh_sharpe']:.2f}</b></div>
          <div><span>진입 시 승률 / PF</span><b>{r['hit_rate']:.1f}% / {r['profit_factor']:.2f}</b></div>
          <div><span>OOS MDD</span><b>{r['mdd']:.1f}%</b></div>
          <div><span>B&H MDD</span><b>{r['bh_mdd']:.1f}%</b></div>
          <div><span>검증 표본 / 진입률</span><b>{r['oos_days']}d / {r['active_ratio']:.0f}%</b></div>
        </div>
      </div>""")

    verified = log_df[log_df["realized_ret_pct"].notna()]
    active_v = verified[verified["hit"].notna()]
    live_n = len(active_v)
    live_hits = int((active_v["hit"] == 1).sum())
    live_hit_txt = f"{(live_hits / live_n * 100.0):.1f}% ({live_hits}/{live_n})" if live_n > 0 else "집계 대기"

    recent_rows = []
    for _, row in log_df.head(10).iterrows():
        target_txt = row["target_date"] if row["target_date"] else "대기"
        close_txt = f"{row['close_price']:,.2f}" if pd.notna(row["close_price"]) else "-"
        o2c_txt = f"{row['realized_ret_pct']:+.2f}%" if pd.notna(row["realized_ret_pct"]) else "대기"
        c2c_txt = f"{row['c2c_ret_pct']:+.2f}%" if pd.notna(row["c2c_ret_pct"]) else "-"
        if row["signal"] == "NEUTRAL":
            hit_txt = "<span class='warn'>관망</span>" if pd.notna(row["realized_ret_pct"]) else "-"
        elif row["hit"] == 1:
            hit_txt = "<span class='ok'>적중</span>"
        elif row["hit"] == 0:
            hit_txt = "<span class='danger'>실패</span>"
        else:
            hit_txt = "-"

        recent_rows.append(
            f"<tr><td>{row['signal_date']}</td><td>{target_txt}</td><td>{row['market']}</td>"
            f"<td>{row['signal']}</td><td>{row['prob_up']*100:.1f}%</td><td>{close_txt}</td>"
            f"<td>{o2c_txt}</td><td>{c2c_txt}</td><td>{hit_txt}</td></tr>"
        )

    mode_label = "KR 마감 자동검증" if mode == "verify-kr" else "US 마감 검증 + 일일 시그널 갱신"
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
  .grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; margin-bottom: 12px; }}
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
  .livebar {{ display: flex; justify-content: space-between; align-items: center; background: #191919; border: 1px solid #2a2a2a; border-radius: 6px; padding: 7px 10px; margin-bottom: 8px; font-size: 11px; color: #c9d1d9; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11px; }}
  th, td {{ padding: 6px 8px; border-bottom: 1px solid #2a2a2a; text-align: left; font-variant-numeric: tabular-nums; }}
  th {{ color: #8b949e; font-weight: 600; }}
  @media (max-width: 720px) {{ .grid {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
  <div class="card">
    <div class="head">
      <h2>지수 트레이딩 워크포워드 예측 모델 (H={HORIZON_DAYS}D · 시가→종가 · 편도 {COST_BPS:.0f}bps)</h2>
      <div class="meta">{mode_label} | Updated: {now_str}</div>
    </div>
    <div class="grid">{''.join(panels)}</div>
    <div class="livebar">
      <span>실전 봉인 로그 누적: <b>{len(log_df)}건</b> (확정 {len(verified)}건)</span>
      <span>실전 진입 적중률 (시가→종가 기준): <b>{live_hit_txt}</b></span>
    </div>
    <table>
      <thead>
        <tr>
          <th>기준일</th><th>검증일(대상)</th><th>시장</th><th>시그널</th>
          <th>P(Up)</th><th>당일종가</th><th>시가→종가</th><th>전일종가대비</th><th>판정</th>
        </tr>
      </thead>
      <tbody>{''.join(recent_rows)}</tbody>
    </table>
  </div>
</body>
</html>"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["full", "verify-kr"], default="full")
    args = parser.parse_args()

    data = {sym: fetch_ohlc(sym) for sym in TICKERS}

    us_X, us_y, us_bh, us_rv = build_us_dataset(data)
    # verify-kr 시점(16:15 KST)에는 당일 미국장이 아직 마감 전이므로 KR 피처는 마지막 미국 마감일까지만 정렬
    kr_max_d = data["^GSPC"].index.max() if (args.mode == "verify-kr" and not data["^GSPC"].empty) else None
    kr_X, kr_y, kr_bh, kr_rv = build_kr_dataset(data, max_date=kr_max_d)

    results = {
        "US_SPX": run_walk_forward(us_X, us_y, us_bh, us_rv),
        "KR_KOSPI": run_walk_forward(kr_X, kr_y, kr_bh, kr_rv),
    }

    now_str = datetime.now(TZ_KR).strftime("%Y-%m-%d %H:%M KST")
    ohlc_map = {"US_SPX": data["^GSPC"], "KR_KOSPI": data["^KS11"]}
    log_df = update_signal_log(
        log_path=Path("index_signals_log.csv"),
        results=results,
        ohlc_map=ohlc_map,
        now_str=now_str,
        allow_new_signals=(args.mode == "full"),
    )

    out_html = Path("docs/index_model_report.html")
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(render_html(results, log_df, now_str, args.mode), encoding="utf-8")
    print(f"Generated {out_html} [mode={args.mode}] | US={results['US_SPX']['signal']} | KR={results['KR_KOSPI']['signal']}")


if __name__ == "__main__":
    main()
