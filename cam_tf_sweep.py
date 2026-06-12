#!/usr/bin/env python3
"""
Camarilla pivot TF sweep — vectorized, 2023-2025 NQ
R3->R4 long / S3->S4 short, identical filters to cam3d_backtest.py
"""
import sys, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "nq_amd"))
from loader import load_nq

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

# ── Load ──────────────────────────────────────────────────────────────────────
_raw = load_nq(str(ROOT / "1Min_NQ.csv"))
_raw.columns = [c.lower() for c in _raw.columns]
df = _raw[(_raw.index >= "2023-01-01") & (_raw.index < "2026-01-01")].copy()
print(f"2023-2025 bars: {len(df):,}", flush=True)

DATE_IDX = pd.date_range("2023-01-01", "2025-12-31", freq="D")

# ── Filters ───────────────────────────────────────────────────────────────────
TARIFF_DATES = {pd.Timestamp(d).date() for d in [
    "2025-02-01","2025-02-03","2025-04-02","2025-04-03","2025-04-04",
    "2025-04-07","2025-04-08","2025-04-09",
]}

def cam(h, l, c):
    rng = h - l
    return c + rng*1.1/4, c - rng*1.1/4, c + rng*1.1/2, c - rng*1.1/2

# Pre-compute news-window mask on full df (vectorized)
_hours = df.index.hour + df.index.minute / 60.0
_news_mask = ((_hours >= 8.0) & (_hours < 9.5)) | ((_hours >= 13.75) & (_hours < 14.5))
df["_news"] = _news_mask
df["_high"]  = df["high"]
df["_low"]   = df["low"]
df["_close"] = df["close"]

# ── Vectorized backtest ───────────────────────────────────────────────────────
def run(tf_str, label):
    t0 = time.time()
    d3 = _raw.resample(tf_str).agg(
        {"open":"first","high":"max","low":"min","close":"last"}
    ).dropna()
    d3["rng"]        = d3["high"] - d3["low"]
    # shift(1): compare each candle's range against the PRIOR 20, not itself
    d3["rng_median"] = d3["rng"].rolling(20, min_periods=5).median().shift(1)

    periods = []
    for i in range(1, len(d3)):
        ps = d3.index[i]
        if ps < pd.Timestamp("2023-01-01") or ps >= pd.Timestamp("2026-01-01"):
            continue
        prev    = d3.iloc[i - 1]
        med_rng = prev["rng_median"]
        vol_spike  = pd.notna(med_rng) and (med_rng > 0) and (prev["rng"] > 1.8 * med_rng)
        pe = d3.index[i+1] if i+1 < len(d3) else df.index[-1] + pd.Timedelta(minutes=1)
        tariff_hit = any(d in TARIFF_DATES for d in pd.date_range(ps, pe, freq="D").date)
        if vol_spike or tariff_hit:
            continue
        r3, s3, r4, s4 = cam(prev.high, prev.low, prev.close)
        periods.append((ps, pe, r3, s3, r4, s4))

    records = []
    highs_all  = df["_high"].values
    lows_all   = df["_low"].values
    closes_all = df["_close"].values
    news_all   = df["_news"].values
    idx_arr    = df.index

    # Build positional index lookup
    idx_pos = {ts: i for i, ts in enumerate(idx_arr)}

    for ps, pe, r3, s3, r4, s4 in periods:
        # Slice segment by position
        i0 = idx_pos.get(ps)
        if i0 is None:
            # find first bar >= ps
            loc = idx_arr.searchsorted(ps)
            if loc >= len(idx_arr): continue
            i0 = loc
        loc_end = idx_arr.searchsorted(pe)
        i1 = loc_end  # exclusive

        if i1 - i0 < 2:
            continue

        highs  = highs_all[i0:i1]
        lows   = lows_all[i0:i1]
        closes = closes_all[i0:i1]
        news   = news_all[i0:i1]
        n      = len(highs)

        # Entry: first non-news bar hitting R3 (long) or S3 (short)
        can_enter = ~news
        long_sig  = can_enter & (highs >= r3)
        short_sig = can_enter & (lows  <= s3)
        either    = long_sig | short_sig

        if not either.any():
            continue

        ei = int(either.argmax())   # entry bar index within segment
        et = idx_arr[i0 + ei]

        if long_sig[ei]:
            ep=r3; tgt=r4; rsk=r4-r3; stp=r3-rsk
            if rsk<=0: continue
            if lows[ei]<=stp:  records.append((et,-1.0,False)); continue
            if highs[ei]>=tgt: records.append((et, 1.0,True));  continue
            ph=highs[ei+1:]; pl=lows[ei+1:]
            sh=int((pl<=stp).any()); th=int((ph>=tgt).any())
            if not sh and not th:
                pr=(closes[-1]-ep)/rsk; records.append((et,pr,pr>0))
            else:
                fs=int((pl<=stp).argmax()) if sh else len(pl)
                ft=int((ph>=tgt).argmax()) if th else len(ph)
                if fs<=ft: records.append((et,-1.0,False))
                else:      records.append((et, 1.0,True))
        else:
            ep=s3; tgt=s4; rsk=s3-s4; stp=s3+rsk
            if rsk<=0: continue
            if highs[ei]>=stp: records.append((et,-1.0,False)); continue
            if lows[ei]<=tgt:  records.append((et, 1.0,True));  continue
            ph=highs[ei+1:]; pl=lows[ei+1:]
            sh=int((ph>=stp).any()); th=int((pl<=tgt).any())
            if not sh and not th:
                pr=(ep-closes[-1])/rsk; records.append((et,pr,pr>0))
            else:
                fs=int((ph>=stp).argmax()) if sh else len(ph)
                ft=int((pl<=tgt).argmax()) if th else len(pl)
                if fs<=ft: records.append((et,-1.0,False))
                else:      records.append((et, 1.0,True))

    if not records:
        print(f"  {label}: no trades", flush=True); return None

    ets, pnls, wins = zip(*records)
    tdf = pd.DataFrame({"et": pd.to_datetime(list(ets)),
                         "pnl": list(pnls), "win": list(wins)})
    wr  = tdf["win"].mean()
    gw  = tdf[tdf.pnl > 0]["pnl"].sum()
    gl  = tdf[tdf.pnl < 0]["pnl"].abs().sum()
    pf  = gw / gl if gl > 0 else float("inf")
    daily = tdf.groupby(tdf["et"].dt.date)["pnl"].sum()
    sr  = daily.mean() / daily.std() * np.sqrt(252) if daily.std() > 0 else 0

    strat_daily = (
        tdf.set_index("et")["pnl"].resample("D").sum()
        .reindex(DATE_IDX, fill_value=0.0)
    )
    equity = (1 + strat_daily * 0.01).cumprod() * 100
    roll   = equity.cummax()
    mdd    = ((equity - roll) / roll).min()
    ret    = equity.iloc[-1] / 100 - 1

    print(f"  {label:>5s}: n={len(tdf):4d}  WR={wr:.0%}  PF={pf:.2f}"
          f"  SR={sr:.2f}  MDD={mdd:.0%}  ret={ret:+.0%}"
          f"  [{time.time()-t0:.1f}s]", flush=True)

    return dict(label=label, n=len(tdf), wr=wr, pf=pf, sr=sr, mdd=mdd,
                equity=equity, ret=ret)

# ── Run all TFs (longest first = fastest first) ───────────────────────────────
TIMEFRAMES = [
    ("2880min", "2d"),
    ("2160min", "1.5d"),
    ("1440min", "1d"),
    ("729min",  "729m"),
    ("240min",  "4h"),
    ("200min",  "200m"),
    ("180min",  "3h"),
    ("120min",  "2h"),
    ("90min",   "90m"),
    ("60min",   "1h"),
]

print("\nRunning TF sweep 2023-2025...", flush=True)
results = []
for tf_str, lbl in TIMEFRAMES:
    r = run(tf_str, lbl)
    if r:
        results.append(r)

# ── Buy & Hold (vol-matched to median strategy vol) ───────────────────────────
nq_daily = _raw["close"].resample("D").last().ffill()
nq_daily = nq_daily[(nq_daily.index >= "2023-01-01") & (nq_daily.index <= "2025-12-31")]
bh_dr    = nq_daily.pct_change().dropna()
med_vol  = np.median([r["equity"].pct_change().dropna().std() * np.sqrt(252) for r in results])
bh_vol   = bh_dr.std() * np.sqrt(252)
vol_scale = med_vol / bh_vol
bh_scaled = (1 + bh_dr * vol_scale).cumprod() * 100
bh_equity = bh_scaled.reindex(DATE_IDX, method="ffill").fillna(100)
bh_ret    = bh_equity.iloc[-1] / 100 - 1
bh_roll   = bh_equity.cummax()
bh_mdd    = ((bh_equity - bh_roll) / bh_roll).min()
bh_dr_sc  = bh_dr * vol_scale
bh_sh_vals = []
for r in results:
    match = bh_dr_sc.reindex(r["equity"].pct_change().dropna().index).dropna()
    if match.std() > 0:
        bh_sh_vals.append(match.mean() / match.std() * np.sqrt(252))
bh_sh = float(np.median(bh_sh_vals)) if bh_sh_vals else 0

print(f"\n  {'B&H':>5s} (x{vol_scale:.2f}): ret={bh_ret:+.0%}"
      f"  SR={bh_sh:.2f}  MDD={bh_mdd:.0%}", flush=True)

# ── Plot ──────────────────────────────────────────────────────────────────────
colors = [
    "#ef5350","#ff7043","#ffa726","#ffe082","#c5e1a5",
    "#26a69a","#4dd0e1","#5b9cf6","#9575cd",
]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8),
                                gridspec_kw={"height_ratios": [3, 1]})
fig.patch.set_facecolor("#131722")

ax1.set_facecolor("#131722")
for r, clr in zip(results, colors):
    ax1.plot(r["equity"].index, r["equity"].values, color=clr, linewidth=1.2, alpha=0.85,
             label=f"{r['label']:>5s}  n={r['n']:4d}  WR={r['wr']:.0%}"
                   f"  SR={r['sr']:.2f}  MDD={r['mdd']:.0%}  ret={r['ret']:+.0%}")

ax1.plot(bh_equity.index, bh_equity.values, color="white", linewidth=1.8,
         linestyle="--", alpha=0.6,
         label=f"{'B&H':>5s} (x{vol_scale:.2f})         "
               f"SR={bh_sh:.2f}  MDD={bh_mdd:.0%}  ret={bh_ret:+.0%}")

ax1.axhline(100, color="white", linewidth=0.4, alpha=0.2)
ax1.set_ylabel("Account (rebased 100, 1% risk/trade)", color="white", fontsize=8)
ax1.set_title(
    "2023–2025 NQ · Camarilla Breakout TF Sweep vs B&H (vol-matched, news/tariff filtered)",
    color="white", fontsize=10,
)
ax1.legend(fontsize=6.5, loc="upper left", framealpha=0.15,
           labelcolor="white", facecolor="#1e2130", ncol=2)
for sp in ["top","right"]: ax1.spines[sp].set_visible(False)
for sp in ["bottom","left"]: ax1.spines[sp].set_color("#444")
ax1.tick_params(colors="white", labelbottom=False)

# Sharpe bar chart
ax2.set_facecolor("#131722")
labels  = [r["label"] for r in results] + ["B&H"]
sharpes = [r["sr"]    for r in results] + [bh_sh]
bcolors = colors[:len(results)] + ["white"]
bars = ax2.bar(labels, sharpes, color=bcolors, alpha=0.8, width=0.6)
ax2.axhline(0, color="white", linewidth=0.4, alpha=0.3)
ax2.set_ylabel("Sharpe", color="white", fontsize=8)
ax2.tick_params(colors="white")
for v, b in zip(sharpes, bars):
    ax2.text(b.get_x() + b.get_width()/2, max(v, 0) + 0.03,
             f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, color="white")
for sp in ["top","right"]: ax2.spines[sp].set_visible(False)
for sp in ["bottom","left"]: ax2.spines[sp].set_color("#444")

plt.tight_layout()
plt.savefig(OUT / "equity.png", dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"\nSaved: {OUT / 'equity.png'}", flush=True)
