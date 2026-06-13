#!/usr/bin/env python3
"""
cam_9am_strategy.py — 12:1 Camarilla with 9am + vol filter

Filters applied to base 12:1 (sm=0.25, tm=3.0):
  1. Entry hour == 9  (09:00-09:59 ET, covers NY open momentum)
  2. Prior 4h candle volume > rolling-20 median (above typical vol for that session)

Outputs:
  results/9am_equity.png   — equity curve vs baseline
  results/9am_metrics.png  — full strategy report card
  results/9am_metrics.txt  — text report
"""
import sys, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from datetime import timedelta

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "nq_amd"))
from loader import load_nq

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

SM = 0.25; TM = 3.00; RR = TM / SM   # 12.0
MNQ_PPT = 2.0    # $ per point, MNQ micro
REF_ACCOUNT = 30_000.0

TARIFF_DATES = {pd.Timestamp(d).date() for d in [
    "2025-02-01","2025-02-03","2025-04-02","2025-04-03","2025-04-04",
    "2025-04-07","2025-04-08","2025-04-09",
]}

# Prop firm rules (Lucid 25k LucidFlex)
PF_TARGET  = 1_500.0
PF_MAX_DD  = 1_000.0
PF_MIN_DAYS = 2
PF_CONSIST  = 0.50
PF_MAX_DAYS = 120
PF_N_SIM    = 2_000
PF_SEED     = 42
PF_CONTRACTS = [1, 2, 5, 10, 15, 20]

def cam(h, l, c):
    rng = h - l
    return c + rng*1.1/4, c - rng*1.1/4, c + rng*1.1/2, c - rng*1.1/2

def wilder_rsi(s, w=14):
    d  = s.diff()
    up = d.clip(lower=0).ewm(alpha=1/w, adjust=False, min_periods=w).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1/w, adjust=False, min_periods=w).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))

# ── Load ──────────────────────────────────────────────────────────────────────
_raw = load_nq(str(ROOT / "1Min_NQ.csv"))
_raw.columns = [c.lower() for c in _raw.columns]
HAS_VOL = "volume" in _raw.columns
print(f"Loaded {len(_raw):,} bars  HAS_VOL={HAS_VOL}")

# ── 4h features ───────────────────────────────────────────────────────────────
_agg = {"open":"first","high":"max","low":"min","close":"last"}
if HAS_VOL: _agg["volume"] = "sum"
d4h = _raw.resample("240min").agg(_agg).dropna()
if not HAS_VOL: d4h["volume"] = 1.0

d4h["rng"]       = d4h["high"] - d4h["low"]
d4h["rng_med20"] = d4h["rng"].rolling(20, min_periods=5).median().shift(1)
# Rolling MEDIAN avoids skew from busy NY sessions dominating the average.
# London-session prior candles (used by 9am entries) fall above median ~50% of
# the time, vs almost never above the mean → median gives proper 50/50 split.
d4h["vol_med20"] = d4h["volume"].rolling(20, min_periods=5).median().shift(1)
d4h["vol_ma20"]  = d4h["volume"].rolling(20, min_periods=5).mean().shift(1)

# ── 1-min arrays ──────────────────────────────────────────────────────────────
df    = _raw[(_raw.index >= "2019-01-01") & (_raw.index < "2026-01-01")].copy()
h_arr = df["high"].values; l_arr = df["low"].values; c_arr = df["close"].values
_hr   = df.index.hour + df.index.minute / 60.0
n_arr = np.asarray(((_hr >= 8.0) & (_hr < 9.5)) | ((_hr >= 13.75) & (_hr < 14.5)))
idx   = df.index

# ── Backtest ──────────────────────────────────────────────────────────────────
def run_backtest(apply_filter=True):
    records = []
    for i in range(1, len(d4h)):
        ps = d4h.index[i]
        if ps < pd.Timestamp("2019-01-01") or ps >= pd.Timestamp("2026-01-01"):
            continue
        prev = d4h.iloc[i - 1]
        med  = prev["rng_med20"]
        if pd.notna(med) and (med > 0) and (prev["rng"] > 1.8 * med):
            continue
        pe = d4h.index[i+1] if i+1 < len(d4h) else idx[-1] + pd.Timedelta(minutes=1)
        if any(d in TARIFF_DATES for d in pd.date_range(ps, pe, freq="D").date):
            continue
        r3, s3, r4, s4 = cam(prev.high, prev.low, prev.close)
        base = r4 - r3
        if base <= 0:
            continue
        loc  = int(idx.searchsorted(ps))
        lend = int(idx.searchsorted(pe))
        if lend - loc < 2:
            continue
        H = h_arr[loc:lend]; L = l_arr[loc:lend]
        C = c_arr[loc:lend]; N = n_arr[loc:lend]
        can  = ~N; lsig = can & (H >= r3); ssig = can & (L <= s3)
        both = lsig | ssig
        if not both.any():
            continue
        ei        = int(both.argmax())
        et        = idx[loc + ei]
        direction = 1 if lsig[ei] else -1
        ep        = r3 if direction == 1 else s3

        # ── FILTERS ──────────────────────────────────────────────────────────
        if apply_filter:
            # 1. Entry hour must be 9 (09:00-09:59 ET)
            if et.hour != 9:
                continue
            # 2. Prior 4h volume above rolling 20-period MEDIAN
            # (Using median not mean: mean skewed high by busy NY sessions)
            if HAS_VOL:
                vol_med = prev["vol_med20"]
                if pd.notna(vol_med) and vol_med > 0:
                    if prev["volume"] <= vol_med:
                        continue
                elif pd.isna(vol_med):
                    continue

        tgt = ep + TM * base if direction == 1 else ep - TM * base
        stp = ep - SM * base if direction == 1 else ep + SM * base
        stop_pts = SM * base   # points risked

        Hf = H[ei:]; Lf = L[ei:]; Cf = C[ei:]
        n_seg = len(Hf)
        win = None; exit_bar_off = 0; xp = None

        if direction == 1:
            if Lf[0] <= stp:
                win = False; exit_bar_off = 0; xp = stp
            elif Hf[0] >= tgt:
                win = True;  exit_bar_off = 0; xp = tgt
            else:
                ph = Hf[1:]; pl = Lf[1:]
                sh = bool(pl.size > 0 and (pl <= stp).any())
                th = bool(ph.size > 0 and (ph >= tgt).any())
                if not sh and not th:
                    exit_bar_off = n_seg - 1; xp = Cf[-1]
                    win = xp > ep
                else:
                    fs = int((pl<=stp).argmax()) if sh else len(pl)
                    ft = int((ph>=tgt).argmax()) if th else len(ph)
                    if fs <= ft:
                        win = False; exit_bar_off = 1 + fs; xp = stp
                    else:
                        win = True;  exit_bar_off = 1 + ft; xp = tgt
        else:
            if Hf[0] >= stp:
                win = False; exit_bar_off = 0; xp = stp
            elif Lf[0] <= tgt:
                win = True;  exit_bar_off = 0; xp = tgt
            else:
                ph = Hf[1:]; pl = Lf[1:]
                sh = bool(ph.size > 0 and (ph >= stp).any())
                th = bool(pl.size > 0 and (pl <= tgt).any())
                if not sh and not th:
                    exit_bar_off = n_seg - 1; xp = Cf[-1]
                    win = xp < ep
                else:
                    fs = int((ph>=stp).argmax()) if sh else len(ph)
                    ft = int((pl<=tgt).argmax()) if th else len(pl)
                    if fs <= ft:
                        win = False; exit_bar_off = 1 + fs; xp = stp
                    else:
                        win = True;  exit_bar_off = 1 + ft; xp = tgt

        xt = idx[min(loc + ei + exit_bar_off, len(idx)-1)]
        hold_min = (xt - et).total_seconds() / 60.0

        # PnL in R (normalized to stop = 1R)
        if xp is not None:
            raw_pts = (xp - ep) if direction == 1 else (ep - xp)
            pnl_r   = raw_pts / stop_pts
            pnl_pts = abs(raw_pts) * (1 if win else -1)
        else:
            pnl_r = 0.0; pnl_pts = 0.0

        records.append({
            "et": et, "xt": xt, "year": et.year,
            "direction": direction,
            "ep": ep, "xp": xp,
            "base_pts": base,
            "stop_pts": stop_pts,
            "tgt_pts": TM * base,
            "win": int(win),
            "pnl_r": pnl_r,
            "pnl_pts": pnl_pts,
            "hold_min": hold_min,
            "entry_hour": et.hour + et.minute / 60.0,
            "entry_dow": et.weekday(),
        })
    tdf = pd.DataFrame(records)
    if len(tdf):
        tdf = tdf.set_index("et")
    return tdf

print("Running filtered backtest...", flush=True)
tdf_f = run_backtest(apply_filter=True)
print(f"  Filtered: {len(tdf_f)} trades  WR={tdf_f['win'].mean():.1%}")

print("Running baseline backtest...", flush=True)
tdf_b = run_backtest(apply_filter=False)
print(f"  Baseline: {len(tdf_b)} trades  WR={tdf_b['win'].mean():.1%}")

# ── Prop firm Monte Carlo ──────────────────────────────────────────────────────
def daily_dollar_1mnq(tdf):
    """Daily dollar PnL series at 1 MNQ micro."""
    tdf = tdf.copy()
    tdf["dollar_1c"] = tdf["pnl_r"] * tdf["stop_pts"] * MNQ_PPT
    s = tdf["dollar_1c"]
    s.index = pd.to_datetime([d.date() for d in tdf.index])
    return s.groupby(s.index).sum()

def mc_prop(daily_1mnq, n_c):
    daily = daily_1mnq.values * n_c
    n = len(daily)
    if n < 5: return 0.0, np.nan
    rng   = np.random.default_rng(PF_SEED)
    passe = 0; dlist = []
    for _ in range(PF_N_SIM):
        samp = rng.choice(daily, size=PF_MAX_DAYS, replace=True)
        cum  = 0.0; peak = 0.0; buf = []
        for d in samp:
            cum += d; buf.append(d); peak = max(peak, cum)
            if (peak - cum) > PF_MAX_DD: break
            nd = len(buf)
            if cum >= PF_TARGET and nd >= PF_MIN_DAYS:
                pos = [p for p in buf if p > 0]
                if pos and max(pos) / cum <= PF_CONSIST:
                    passe += 1; dlist.append(nd); break
    return passe / PF_N_SIM * 100, (float(np.mean(dlist)) if dlist else np.nan)

print("Running prop firm MC...", flush=True)
d1_f = daily_dollar_1mnq(tdf_f)
d1_b = daily_dollar_1mnq(tdf_b)
pf_results_f = {}; pf_results_b = {}
for C in PF_CONTRACTS:
    pr, md = mc_prop(d1_f, C)
    pf_results_f[C] = (pr, md)
    pr2, md2 = mc_prop(d1_b, C)
    pf_results_b[C] = (pr2, md2)
    print(f"  {C:>3} MNQ  filtered={pr:.0f}%/{md:.0f}d  baseline={pr2:.0f}%/{md2:.0f}d", flush=True)

# ── Compute all metrics ────────────────────────────────────────────────────────
def compute_metrics(tdf, label):
    n = len(tdf)
    if n == 0: return {}
    wins   = tdf[tdf["win"] == 1]
    losses = tdf[tdf["win"] == 0]
    wr     = tdf["win"].mean()
    years_span = max((tdf.index[-1] - tdf.index[0]).days / 365.25, 0.1)

    # Daily R for Sharpe
    daily_r = tdf.groupby(tdf.index.date)["pnl_r"].sum()
    sr = daily_r.mean() / daily_r.std() * np.sqrt(252) if daily_r.std() > 0 else 0.0

    # Equity curve
    eq = daily_r.reindex(
        pd.date_range(tdf.index.min().date(), tdf.index.max().date(), freq="D"),
        fill_value=0.0
    ).cumsum()
    roll_max = eq.cummax()
    dd_ser   = eq - roll_max
    max_dd   = dd_ser.min()
    total_r  = tdf["pnl_r"].sum()
    annual_r = total_r / years_span
    calmar   = annual_r / abs(max_dd) if max_dd < 0 else float("inf")

    gw = tdf[tdf.pnl_r > 0]["pnl_r"].sum()
    gl = tdf[tdf.pnl_r < 0]["pnl_r"].abs().sum()
    pf = gw / gl if gl > 0 else float("inf")

    # Max consecutive wins/losses
    streak = tdf["win"].values
    max_cw = max_cl = cur_w = cur_l = 0
    for w in streak:
        if w: cur_w += 1; cur_l = 0
        else: cur_l += 1; cur_w = 0
        max_cw = max(max_cw, cur_w); max_cl = max(max_cl, cur_l)

    avg_stop  = tdf["stop_pts"].mean()
    avg_tgt   = tdf["tgt_pts"].mean()
    avg_win_pts  = wins["pnl_pts"].mean() if len(wins) else 0.0
    avg_loss_pts = losses["pnl_pts"].mean() if len(losses) else 0.0

    # Dollar metrics at key contract counts
    win_usd  = {c: avg_win_pts  * c * MNQ_PPT for c in [1, 5, 10, 20]}
    loss_usd = {c: avg_loss_pts * c * MNQ_PPT for c in [1, 5, 10, 20]}

    # Entry timing
    avg_entry_hour = tdf["entry_hour"].mean()
    mode_hour_raw  = tdf["entry_hour"].apply(lambda x: int(x)).mode()
    mode_hour      = int(mode_hour_raw.iloc[0]) if len(mode_hour_raw) else 0

    dow_wr = tdf.groupby("entry_dow")["win"].mean()
    dow_names = ["Mon","Tue","Wed","Thu","Fri"]

    return {
        "label": label,
        "n": n,
        "n_wins": len(wins),
        "n_losses": len(losses),
        "wr": wr,
        "trades_per_year": n / years_span,
        "trades_per_month": n / (years_span * 12),
        "avg_hold_min": tdf["hold_min"].mean(),
        "avg_hold_min_win": wins["hold_min"].mean() if len(wins) else 0.0,
        "avg_hold_min_loss": losses["hold_min"].mean() if len(losses) else 0.0,
        "avg_entry_hour": avg_entry_hour,
        "mode_hour": mode_hour,
        "rr": RR,
        "avg_stop_pts": avg_stop,
        "avg_tgt_pts": avg_tgt,
        "avg_win_pts": avg_win_pts,
        "avg_loss_pts": avg_loss_pts,
        "win_usd": win_usd,
        "loss_usd": loss_usd,
        "win_pct_30k_20mnq": win_usd[20] / REF_ACCOUNT * 100,
        "loss_pct_30k_20mnq": abs(loss_usd[20]) / REF_ACCOUNT * 100,
        "avg_r": tdf["pnl_r"].mean(),
        "avg_r_wins": wins["pnl_r"].mean() if len(wins) else 0.0,
        "avg_r_losses": losses["pnl_r"].mean() if len(losses) else 0.0,
        "pf": pf,
        "total_r": total_r,
        "annual_r": annual_r,
        "max_dd_r": max_dd,
        "sharpe": sr,
        "calmar": calmar,
        "max_consec_wins": max_cw,
        "max_consec_losses": max_cl,
        "equity": eq,
        "daily_r": daily_r,
        "dow_wr": dow_wr,
        "years_span": years_span,
    }

mf = compute_metrics(tdf_f, "9am+Vol Filter")
mb = compute_metrics(tdf_b, "Baseline (no filter)")

# ── Print summary ──────────────────────────────────────────────────────────────
for m in [mf, mb]:
    print(f"\n--- {m['label']} ---")
    print(f"  Trades: {m['n']}  WR: {m['wr']:.1%}  SR: {m['sharpe']:.2f}  PF: {m['pf']:.2f}")
    print(f"  Avg R: {m['avg_r']:.3f}  Total R: {m['total_r']:.0f}  Ann R: {m['annual_r']:.0f}")
    print(f"  Max DD: {m['max_dd_r']:.1f}R  Calmar: {m['calmar']:.2f}")
    print(f"  Avg hold: {m['avg_hold_min']:.0f}min  Entry hr: {m['avg_entry_hour']:.1f}h")
    print(f"  Avg stop: {m['avg_stop_pts']:.1f}pts  Avg win: {m['avg_win_pts']:.1f}pts")

# ── Write text metrics file ────────────────────────────────────────────────────
def fmt_h(minutes):
    h = int(minutes // 60); m = int(minutes % 60)
    return f"{h}h {m}m" if h > 0 else f"{m}m"

def fmt_et(h_float):
    hr = int(h_float); mn = int((h_float - hr) * 60)
    return f"{hr:02d}:{mn:02d} ET"

DOW = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]

lines = []
lines += [
    "=" * 65,
    "  12:1 CAMARILLA — 9AM + VOLUME FILTER  |  STRATEGY REPORT",
    "=" * 65,
    f"  Generated : 2026-06-13",
    f"  Data      : 2019-2025  (4h candles, NQ futures, 1m execution)",
    f"  Strategy  : Camarilla R3→R4 breakout  sm=0.25  tm=3.00  RR=12:1",
    f"  Filters   : Entry 09:00-09:59 ET  +  vol > 20-bar avg",
    f"  Ref acct  : ${REF_ACCOUNT:,.0f}  (20 MNQ max, ~0.67% risk/trade)",
    "",
]

for m, pf_r in [(mf, pf_results_f), (mb, pf_results_b)]:
    lines += [
        "-" * 65,
        f"  {m['label'].upper()}",
        "-" * 65,
        "",
        "  TRADE STATISTICS",
        f"    Total trades         : {m['n']:,}",
        f"    Wins / Losses        : {m['n_wins']} / {m['n_losses']}",
        f"    Win rate             : {m['wr']:.1%}",
        f"    Trades per year      : {m['trades_per_year']:.1f}",
        f"    Trades per month     : {m['trades_per_month']:.1f}",
        f"    Max consec wins      : {m['max_consec_wins']}",
        f"    Max consec losses    : {m['max_consec_losses']}",
        "",
        "  RETURNS (R-normalized, 1R = 1 stop distance)",
        f"    Avg R per trade      : {m['avg_r']:+.3f}R",
        f"    Avg R (wins)         : {m['avg_r_wins']:+.3f}R",
        f"    Avg R (losses)       : {m['avg_r_losses']:+.3f}R",
        f"    Risk:Reward          : 1 : {m['rr']:.0f}",
        f"    Profit factor        : {m['pf']:.2f}",
        f"    Total R (2019-2025)  : {m['total_r']:+.1f}R",
        f"    Annual R (avg)       : {m['annual_r']:+.1f}R/yr",
        f"    Max drawdown         : {m['max_dd_r']:+.1f}R",
        f"    Sharpe (daily ann.)  : {m['sharpe']:.2f}",
        f"    Calmar ratio         : {m['calmar']:.2f}",
        "",
        "  POINT METRICS (NQ price points per trade)",
        f"    Avg stop distance    : {m['avg_stop_pts']:.1f} pts",
        f"    Avg target distance  : {m['avg_tgt_pts']:.1f} pts",
        f"    Avg winning trade    : +{m['avg_win_pts']:.1f} pts",
        f"    Avg losing trade     : {m['avg_loss_pts']:.1f} pts",
        "",
        f"  DOLLAR METRICS (MNQ = ${MNQ_PPT:.0f}/pt)",
        f"    {'Contracts':>12}  {'Avg Win':>10}  {'Avg Loss':>10}  {'Win %30k':>10}  {'Loss %30k':>10}",
    ]
    for c in [1, 5, 10, 20]:
        wu = m["win_usd"][c]; lu = abs(m["loss_usd"][c])
        lines.append(
            f"    {str(c)+' MNQ':>12}  ${wu:>9,.0f}  ${lu:>9,.0f}"
            f"  {wu/REF_ACCOUNT*100:>9.2f}%  {lu/REF_ACCOUNT*100:>9.2f}%"
        )
    lines += [
        "",
        "  TIMING",
        f"    Avg entry time       : {fmt_et(m['avg_entry_hour'])}",
        f"    Most common hour     : {m['mode_hour']:02d}:00 ET",
        f"    Avg hold time        : {fmt_h(m['avg_hold_min'])} ({m['avg_hold_min']:.0f} min)",
        f"    Avg hold (wins)      : {fmt_h(m['avg_hold_min_win'])}",
        f"    Avg hold (losses)    : {fmt_h(m['avg_hold_min_loss'])}",
        "",
        "    Win rate by day of week:",
    ]
    for dow_idx, wr_val in m["dow_wr"].items():
        n_dow = (tdf_f if m["label"].startswith("9am") else tdf_b)
        n_dow = len(n_dow[n_dow["entry_dow"] == dow_idx])
        lines.append(f"      {DOW[dow_idx]:<12} : {wr_val:.1%}  (n={n_dow})")

    lines += [
        "",
        f"  PROP FIRM — Lucid 25k LucidFlex",
        f"  (Target ${PF_TARGET:,.0f}  MaxDD ${PF_MAX_DD:,.0f}  Consistency ≤50%/day)",
        f"    {'MNQ':>6}  {'Pass Rate':>10}  {'Avg Days':>10}",
    ]
    for C in PF_CONTRACTS:
        pr, md = pf_r[C]
        md_str = f"{md:.0f}" if not np.isnan(md) else "—"
        lines.append(f"    {C:>6}  {pr:>9.1f}%  {md_str:>10}")
    lines.append("")

lines += [
    "=" * 65,
    "  SIDE-BY-SIDE COMPARISON",
    "=" * 65,
    f"  {'Metric':<30} {'Filtered':>15} {'Baseline':>15}",
    f"  {'-'*30} {'-'*15} {'-'*15}",
]
comp_rows = [
    ("Trades", f"{mf['n']:,}", f"{mb['n']:,}"),
    ("Trades/year", f"{mf['trades_per_year']:.1f}", f"{mb['trades_per_year']:.1f}"),
    ("Win rate", f"{mf['wr']:.1%}", f"{mb['wr']:.1%}"),
    ("Avg R/trade", f"{mf['avg_r']:+.3f}", f"{mb['avg_r']:+.3f}"),
    ("Profit factor", f"{mf['pf']:.2f}", f"{mb['pf']:.2f}"),
    ("Total R", f"{mf['total_r']:+.0f}", f"{mb['total_r']:+.0f}"),
    ("Annual R", f"{mf['annual_r']:+.0f}", f"{mb['annual_r']:+.0f}"),
    ("Max DD (R)", f"{mf['max_dd_r']:+.1f}", f"{mb['max_dd_r']:+.1f}"),
    ("Sharpe", f"{mf['sharpe']:.2f}", f"{mb['sharpe']:.2f}"),
    ("Calmar", f"{mf['calmar']:.2f}", f"{mb['calmar']:.2f}"),
    ("Avg hold time", fmt_h(mf["avg_hold_min"]), fmt_h(mb["avg_hold_min"])),
    ("Avg stop pts", f"{mf['avg_stop_pts']:.1f}", f"{mb['avg_stop_pts']:.1f}"),
    ("Avg win pts", f"{mf['avg_win_pts']:.1f}", f"{mb['avg_win_pts']:.1f}"),
]
for label, vf, vb in comp_rows:
    lines.append(f"  {label:<30} {vf:>15} {vb:>15}")
lines.append("")

txt_path = OUT / "9am_metrics.txt"
txt_path.write_text("\n".join(lines), encoding="utf-8")
print(f"\nSaved: {txt_path}")

# ── Equity curve PNG ──────────────────────────────────────────────────────────
DATE_IDX = pd.date_range("2019-01-01", "2025-12-31", freq="D")
eq_f = mf["daily_r"].reindex(DATE_IDX, fill_value=0.0).cumsum()
eq_b = mb["daily_r"].reindex(DATE_IDX, fill_value=0.0).cumsum()
dd_f = (eq_f - eq_f.cummax())

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8),
                                gridspec_kw={"height_ratios": [3, 1]})
fig.patch.set_facecolor("#131722")
for ax in [ax1, ax2]:
    ax.set_facecolor("#131722")

ax1.plot(DATE_IDX, eq_b.values, color="#5b9cf6", lw=1.4, alpha=0.6,
         label=f"Baseline 12:1   n={mb['n']:,}  WR={mb['wr']:.0%}  SR={mb['sharpe']:.2f}"
               f"  PF={mb['pf']:.2f}  R={mb['total_r']:+.0f}")
ax1.plot(DATE_IDX, eq_f.values, color="#f5c518", lw=2.2,
         label=f"9am+Vol Filter  n={mf['n']:,}  WR={mf['wr']:.0%}  SR={mf['sharpe']:.2f}"
               f"  PF={mf['pf']:.2f}  R={mf['total_r']:+.0f}")
ax1.axhline(0, color="white", lw=0.4, alpha=0.3)
ax1.set_ylabel("Cumulative R", color="white", fontsize=9)
ax1.set_title(
    "12:1 Camarilla — 9am+Vol Filter vs Baseline  |  2019–2025 NQ\n"
    "sm=0.25  tm=3.00  RR=12:1  ·  Filter: entry 09:00-09:59 ET + prior 4h vol > avg",
    color="white", fontsize=11, fontweight="bold"
)
ax1.legend(fontsize=8.5, loc="upper left", labelcolor="white",
           facecolor="#1e2130", framealpha=0.4)
ax1.tick_params(colors="white", labelbottom=False)
for sp in ax1.spines.values(): sp.set_color("#444")

ax2.fill_between(DATE_IDX, dd_f.values, 0, color="#ef5350", alpha=0.45)
ax2.plot(DATE_IDX, dd_f.values, color="#ef5350", lw=0.8)
ax2.set_ylabel("DD (R)", color="white", fontsize=8)
ax2.tick_params(colors="white")
import matplotlib.dates as mdates
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
plt.setp(ax2.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=7)
for sp in ax2.spines.values(): sp.set_color("#444")

plt.tight_layout()
eq_path = OUT / "9am_equity.png"
plt.savefig(eq_path, dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"Saved: {eq_path}")

# ── Metrics dashboard PNG ──────────────────────────────────────────────────────
fig2 = plt.figure(figsize=(24, 16))
fig2.patch.set_facecolor("#0d1117")
gs2  = gridspec.GridSpec(3, 4, figure=fig2, hspace=0.45, wspace=0.35)

CARD_BG = "#161b22"; BORDER  = "#30363d"
C_GOLD  = "#f5c518"; C_GREEN = "#26a69a"; C_BLUE  = "#5b9cf6"; C_RED = "#ef5350"
C_TEXT  = "white";   C_DIM   = "#8b949e"

def card(ax, title, rows, title_color=C_GOLD):
    ax.set_facecolor(CARD_BG)
    for sp in ax.spines.values(): sp.set_color(BORDER); sp.set_linewidth(1.2)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, color=title_color, fontsize=10, fontweight="bold", pad=7)
    n = len(rows)
    for i, (k, vf, vb) in enumerate(rows):
        y = 1.0 - (i + 1) / (n + 1)
        ax.text(0.02, y, k,  transform=ax.transAxes, va="center",
                color=C_DIM, fontsize=8.5, fontfamily="monospace")
        ax.text(0.52, y, vf, transform=ax.transAxes, va="center",
                color=C_GREEN, fontsize=8.5, fontweight="bold", fontfamily="monospace")
        ax.text(0.78, y, vb, transform=ax.transAxes, va="center",
                color=C_BLUE, fontsize=8.5, fontfamily="monospace")

def card_header(ax, label_f, label_b):
    ax.text(0.52, 0.97, label_f, transform=ax.transAxes, va="top",
            color=C_GREEN, fontsize=7.5, fontweight="bold", ha="center")
    ax.text(0.89, 0.97, label_b, transform=ax.transAxes, va="top",
            color=C_BLUE, fontsize=7.5, ha="center")

# Title
ax_title = fig2.add_subplot(gs2[0, :])
ax_title.set_facecolor("#0d1117"); ax_title.set_xticks([]); ax_title.set_yticks([])
for sp in ax_title.spines.values(): sp.set_visible(False)
ax_title.text(0.5, 0.72, "12:1 CAMARILLA — 9AM + VOLUME FILTER",
              transform=ax_title.transAxes, ha="center", va="center",
              color=C_GOLD, fontsize=18, fontweight="bold")
ax_title.text(0.5, 0.30,
              "sm=0.25  ·  tm=3.00  ·  RR=12:1  ·  Entry 09:00-09:59 ET  ·  Prior 4h vol > avg  "
              "|  NQ Futures 2019-2025  ·  4h Camarilla levels",
              transform=ax_title.transAxes, ha="center", va="center",
              color=C_DIM, fontsize=10)

# Trade stats card
ax1c = fig2.add_subplot(gs2[1, 0])
card(ax1c, "TRADE STATISTICS", [
    ("Total trades",   f"{mf['n']:,}",               f"{mb['n']:,}"),
    ("Win rate",       f"{mf['wr']:.1%}",             f"{mb['wr']:.1%}"),
    ("Trades/year",    f"{mf['trades_per_year']:.1f}",f"{mb['trades_per_year']:.1f}"),
    ("Trades/month",   f"{mf['trades_per_month']:.1f}",f"{mb['trades_per_month']:.1f}"),
    ("Max consec W",   f"{mf['max_consec_wins']}",    f"{mb['max_consec_wins']}"),
    ("Max consec L",   f"{mf['max_consec_losses']}",  f"{mb['max_consec_losses']}"),
])
card_header(ax1c, "Filtered", "Baseline")

# Returns card
ax2c = fig2.add_subplot(gs2[1, 1])
card(ax2c, "RETURNS", [
    ("Avg R/trade",   f"{mf['avg_r']:+.3f}",         f"{mb['avg_r']:+.3f}"),
    ("Profit factor", f"{mf['pf']:.2f}",              f"{mb['pf']:.2f}"),
    ("Total R",       f"{mf['total_r']:+.0f}",        f"{mb['total_r']:+.0f}"),
    ("Annual R",      f"{mf['annual_r']:+.0f}",       f"{mb['annual_r']:+.0f}"),
    ("Max DD (R)",    f"{mf['max_dd_r']:+.1f}",       f"{mb['max_dd_r']:+.1f}"),
    ("Sharpe",        f"{mf['sharpe']:.2f}",           f"{mb['sharpe']:.2f}"),
    ("Calmar",        f"{mf['calmar']:.2f}",           f"{mb['calmar']:.2f}"),
])
card_header(ax2c, "Filtered", "Baseline")

# Timing card
ax3c = fig2.add_subplot(gs2[1, 2])
card(ax3c, "TIMING", [
    ("Avg entry time",  fmt_et(mf['avg_entry_hour']),  fmt_et(mb['avg_entry_hour'])),
    ("Most common hr",  f"{mf['mode_hour']:02d}:00 ET", f"{mb['mode_hour']:02d}:00 ET"),
    ("Avg hold time",   fmt_h(mf['avg_hold_min']),      fmt_h(mb['avg_hold_min'])),
    ("Hold (wins)",     fmt_h(mf['avg_hold_min_win']),  fmt_h(mb['avg_hold_min_win'])),
    ("Hold (losses)",   fmt_h(mf['avg_hold_min_loss']), fmt_h(mb['avg_hold_min_loss'])),
    ("RR",              f"1:{mf['rr']:.0f}",             f"1:{mb['rr']:.0f}"),
])
card_header(ax3c, "Filtered", "Baseline")

# Point/dollar card
ax4c = fig2.add_subplot(gs2[1, 3])
card(ax4c, f"POINTS & DOLLARS  (MNQ=${MNQ_PPT:.0f}/pt)", [
    ("Avg stop (pts)",     f"{mf['avg_stop_pts']:.1f}",   f"{mb['avg_stop_pts']:.1f}"),
    ("Avg win (pts)",      f"+{mf['avg_win_pts']:.1f}",   f"+{mb['avg_win_pts']:.1f}"),
    ("Avg loss (pts)",     f"{mf['avg_loss_pts']:.1f}",   f"{mb['avg_loss_pts']:.1f}"),
    ("Win  1 MNQ",         f"${mf['win_usd'][1]:,.0f}",   f"${mb['win_usd'][1]:,.0f}"),
    ("Win 10 MNQ",         f"${mf['win_usd'][10]:,.0f}",  f"${mb['win_usd'][10]:,.0f}"),
    ("Win 20 MNQ (max)",   f"${mf['win_usd'][20]:,.0f}",  f"${mb['win_usd'][20]:,.0f}"),
    (f"Win % ${REF_ACCOUNT/1000:.0f}k@20MNQ", f"{mf['win_pct_30k_20mnq']:.2f}%",  f"{mb['win_pct_30k_20mnq']:.2f}%"),
    (f"Loss % ${REF_ACCOUNT/1000:.0f}k@20MNQ",f"{mf['loss_pct_30k_20mnq']:.2f}%", f"{mb['loss_pct_30k_20mnq']:.2f}%"),
])
card_header(ax4c, "Filtered", "Baseline")

# Prop firm table (filtered)
ax5c = fig2.add_subplot(gs2[2, :2])
ax5c.set_facecolor(CARD_BG)
for sp in ax5c.spines.values(): sp.set_color(BORDER); sp.set_linewidth(1.2)
ax5c.set_xticks([]); ax5c.set_yticks([])
ax5c.set_title(
    f"PROP FIRM — Lucid 25k LucidFlex  (Target ${PF_TARGET:,.0f}  /  MaxDD ${PF_MAX_DD:,.0f}  /  No DLL  /  Consistency ≤50%/day)",
    color=C_GOLD, fontsize=10, fontweight="bold", pad=7
)
n_c = len(PF_CONTRACTS)
xs  = np.linspace(0.08, 0.92, n_c)
ax5c.text(0.01, 0.85, "MNQ →", transform=ax5c.transAxes, color=C_DIM, fontsize=8)
for xi, C in zip(xs, PF_CONTRACTS):
    ax5c.text(xi, 0.88, f"{C} MNQ", transform=ax5c.transAxes,
              ha="center", color="white", fontsize=9, fontweight="bold")
for row_y, (row_label, row_color, pf_dict) in zip(
    [0.64, 0.38],
    [("Filtered  pass%", C_GREEN, pf_results_f),
     ("Baseline  pass%", C_BLUE,  pf_results_b)]
):
    ax5c.text(0.01, row_y, row_label, transform=ax5c.transAxes,
              color=row_color, fontsize=8.5, fontweight="bold")
    for xi, C in zip(xs, PF_CONTRACTS):
        pr, _ = pf_dict[C]
        bg_c = "#1a3d1a" if pr >= 80 else "#3d2a0a" if pr >= 50 else "#3d1a1a"
        ax5c.add_patch(plt.Rectangle(
            (xi - 0.065, row_y - 0.12), 0.13, 0.22,
            transform=ax5c.transAxes, facecolor=bg_c, edgecolor=BORDER, lw=0.8
        ))
        ax5c.text(xi, row_y, f"{pr:.0f}%", transform=ax5c.transAxes,
                  ha="center", va="center", color="white", fontsize=10, fontweight="bold")
# Days row
ax5c.text(0.01, 0.14, "Filtered  avg days", transform=ax5c.transAxes,
          color=C_GREEN, fontsize=8.5, fontweight="bold")
for xi, C in zip(xs, PF_CONTRACTS):
    _, md = pf_results_f[C]
    ax5c.text(xi, 0.14, f"{md:.0f}d" if not np.isnan(md) else "—",
              transform=ax5c.transAxes, ha="center", va="center",
              color=C_DIM, fontsize=9)

# DOW win rate bars (filtered)
ax6c = fig2.add_subplot(gs2[2, 2:])
ax6c.set_facecolor(CARD_BG)
for sp in ax6c.spines.values(): sp.set_color(BORDER)
ax6c.set_title("Win Rate by Day of Week  (Filtered vs Baseline)",
               color=C_GOLD, fontsize=10, fontweight="bold", pad=7)

all_dows = sorted(set(list(mf["dow_wr"].index) + list(mb["dow_wr"].index)))
x = np.arange(len(all_dows)); w = 0.35
wr_f_vals = [mf["dow_wr"].get(d, 0) * 100 for d in all_dows]
wr_b_vals = [mb["dow_wr"].get(d, 0) * 100 for d in all_dows]
ax6c.bar(x - w/2, wr_f_vals, w, color=C_GREEN, alpha=0.85, label="Filtered")
ax6c.bar(x + w/2, wr_b_vals, w, color=C_BLUE,  alpha=0.65, label="Baseline")
ax6c.axhline(mf["wr"]*100, color=C_GREEN, lw=1.0, linestyle="--", alpha=0.5)
ax6c.axhline(mb["wr"]*100, color=C_BLUE,  lw=1.0, linestyle="--", alpha=0.5)
ax6c.set_xticks(x)
ax6c.set_xticklabels([DOW[d][:3] for d in all_dows], color="white", fontsize=9)
ax6c.set_ylabel("Win Rate %", color="white", fontsize=9)
ax6c.tick_params(colors="white")
ax6c.legend(fontsize=8, labelcolor="white", facecolor=CARD_BG, framealpha=0.4)
for xi, vf, vb in zip(x, wr_f_vals, wr_b_vals):
    ax6c.text(xi - w/2, vf + 0.5, f"{vf:.0f}%", ha="center", va="bottom",
              color=C_GREEN, fontsize=7.5, fontweight="bold")
    ax6c.text(xi + w/2, vb + 0.5, f"{vb:.0f}%", ha="center", va="bottom",
              color=C_BLUE, fontsize=7.5)

plt.suptitle("", y=1)
metrics_path = OUT / "9am_metrics.png"
plt.savefig(metrics_path, dpi=145, bbox_inches="tight", facecolor=fig2.get_facecolor())
plt.close()
print(f"Saved: {metrics_path}")
print("\nDone.")
