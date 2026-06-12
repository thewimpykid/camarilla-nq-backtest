#!/usr/bin/env python3
"""
4h vs 3D Camarilla vs B&H — 2023-2025 NQ, vol-matched, cumulative R
Leakage fixes:
  - rng_median shifted so outlier check uses PRIOR 20 candles (not self-referential)
  - B&H vol computed from daily R pnl series, not from equity pct_change (avoids NaN)
  - B&H R conversion: scale = daily_R_vol / daily_%_vol (no extra /0.01 fudge)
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

_raw = load_nq(str(ROOT / "1Min_NQ.csv"))
_raw.columns = [c.lower() for c in _raw.columns]
df = _raw[(_raw.index >= "2023-01-01") & (_raw.index < "2026-01-01")].copy()
DATE_IDX = pd.date_range("2023-01-01", "2025-12-31", freq="D")

TARIFF_DATES = {pd.Timestamp(d).date() for d in [
    "2025-02-01","2025-02-03","2025-04-02","2025-04-03","2025-04-04",
    "2025-04-07","2025-04-08","2025-04-09",
]}

def cam(h, l, c):
    rng = h - l
    return c + rng*1.1/4, c - rng*1.1/4, c + rng*1.1/2, c - rng*1.1/2

_hours    = df.index.hour + df.index.minute / 60.0
_news     = ((_hours >= 8.0) & (_hours < 9.5)) | ((_hours >= 13.75) & (_hours < 14.5))
df["_news"]  = _news
highs_all    = df["high"].values
lows_all     = df["low"].values
closes_all   = df["close"].values
news_all     = _news if isinstance(_news, np.ndarray) else _news.values
idx_arr      = df.index
idx_pos      = {ts: i for i, ts in enumerate(idx_arr)}

def run(tf_str, label):
    t0 = time.time()
    d3 = _raw.resample(tf_str).agg(
        {"open":"first","high":"max","low":"min","close":"last"}
    ).dropna()
    d3["rng"]        = d3["high"] - d3["low"]
    # LEAKAGE FIX: shift(1) so outlier check uses PRIOR 20 candles, not the candle itself
    d3["rng_median"] = d3["rng"].rolling(20, min_periods=5).median().shift(1)

    periods = []
    for i in range(1, len(d3)):
        ps = d3.index[i]
        if ps < pd.Timestamp("2023-01-01") or ps >= pd.Timestamp("2026-01-01"):
            continue
        prev = d3.iloc[i-1]
        med  = prev["rng_median"]
        # vol spike: prev candle range > 1.8× median of the 20 candles before prev
        if pd.notna(med) and (med > 0) and (prev["rng"] > 1.8 * med):
            continue
        pe = d3.index[i+1] if i+1 < len(d3) else df.index[-1] + pd.Timedelta(minutes=1)
        if any(d in TARIFF_DATES for d in pd.date_range(ps, pe, freq="D").date):
            continue
        r3, s3, r4, s4 = cam(prev.high, prev.low, prev.close)
        periods.append((ps, pe, r3, s3, r4, s4))

    records = []
    for ps, pe, r3, s3, r4, s4 in periods:
        loc  = idx_arr.searchsorted(ps)
        lend = idx_arr.searchsorted(pe)
        if lend - loc < 2: continue
        H = highs_all[loc:lend]; L = lows_all[loc:lend]
        C = closes_all[loc:lend]; N = news_all[loc:lend]

        can   = ~N
        lsig  = can & (H >= r3)
        ssig  = can & (L <= s3)
        both  = lsig | ssig
        if not both.any(): continue
        ei = int(both.argmax())
        et = idx_arr[loc + ei]

        if lsig[ei]:
            ep=r3; tgt=r4; rsk=r4-r3; stp=r3-rsk
            if rsk<=0: continue
            if L[ei]<=stp: records.append((et,-1.0,False)); continue
            if H[ei]>=tgt: records.append((et, 1.0,True));  continue
            ph=H[ei+1:]; pl=L[ei+1:]
            sh=int((pl<=stp).any()); th=int((ph>=tgt).any())
            if not sh and not th:
                pr=(C[-1]-ep)/rsk; records.append((et,pr,pr>0))
            else:
                fs=int((pl<=stp).argmax()) if sh else len(pl)
                ft=int((ph>=tgt).argmax()) if th else len(ph)
                if fs<=ft: records.append((et,-1.0,False))
                else:      records.append((et, 1.0,True))
        else:
            ep=s3; tgt=s4; rsk=s3-s4; stp=s3+rsk
            if rsk<=0: continue
            if H[ei]>=stp: records.append((et,-1.0,False)); continue
            if L[ei]<=tgt: records.append((et, 1.0,True));  continue
            ph=H[ei+1:]; pl=L[ei+1:]
            sh=int((ph>=stp).any()); th=int((pl<=tgt).any())
            if not sh and not th:
                pr=(ep-C[-1])/rsk; records.append((et,pr,pr>0))
            else:
                fs=int((ph>=stp).argmax()) if sh else len(ph)
                ft=int((pl<=tgt).argmax()) if th else len(pl)
                if fs<=ft: records.append((et,-1.0,False))
                else:      records.append((et, 1.0,True))

    ets,pnls,wins = zip(*records)
    tdf = pd.DataFrame({"et":pd.to_datetime(list(ets)),"pnl":list(pnls),"win":list(wins)})
    wr  = tdf["win"].mean()
    gw  = tdf[tdf.pnl>0]["pnl"].sum(); gl = tdf[tdf.pnl<0]["pnl"].abs().sum()
    pf  = gw/gl if gl>0 else float("inf")
    daily = tdf.groupby(tdf["et"].dt.date)["pnl"].sum()
    sr  = daily.mean()/daily.std()*np.sqrt(252) if daily.std()>0 else 0
    eq   = tdf.set_index("et")["pnl"].resample("D").sum().reindex(DATE_IDX,fill_value=0.0).cumsum()
    roll = eq.cummax(); mdd = (eq - roll).min()
    ret  = eq.iloc[-1]
    print(f"  {label:>4s}: n={len(tdf):5d}  WR={wr:.0%}  PF={pf:.2f}"
          f"  SR={sr:.2f}  MDD={mdd:+.1f}R  ret={ret:+.1f}R  [{time.time()-t0:.1f}s]", flush=True)
    return dict(label=label, n=len(tdf), wr=wr, pf=pf, sr=sr, mdd=mdd, ret=ret,
                equity=eq, daily=daily)

print("Running...", flush=True)
r4h = run("240min", "4h")
r3d = run("3D",     "3D")

# ── Buy & Hold vol-matched ────────────────────────────────────────────────────
nq_d  = _raw["close"].resample("D").last().ffill()
nq_d  = nq_d[(nq_d.index>="2023-01-01")&(nq_d.index<="2025-12-31")]
bh_dr = nq_d.pct_change().dropna()
bh_vol = bh_dr.std() * np.sqrt(252)        # annualized daily % vol (decimal)

# LEAKAGE/BUG FIX: vol from daily R pnl series, not from equity pct_change
# equity pct_change on linear cumsum near 0 → NaN
ref_vol_3d = r3d["daily"].std() * np.sqrt(252)   # annualized R vol
ref_vol_4h = r4h["daily"].std() * np.sqrt(252)

scale_3d = ref_vol_3d / bh_vol if bh_vol > 0 else 1.0
scale_4h = ref_vol_4h / bh_vol if bh_vol > 0 else 1.0

# B&H cumulative R: multiply daily % return by scale → daily R equivalent
# No /0.01 needed: scale = (R/yr) / (%/yr as decimal) already handles units
bh_eq_3d = (bh_dr * scale_3d).reindex(DATE_IDX, fill_value=0.0).cumsum()
bh_eq_4h = (bh_dr * scale_4h).reindex(DATE_IDX, fill_value=0.0).cumsum()

bh_ret_3d = bh_eq_3d.iloc[-1]
bh_ret_4h = bh_eq_4h.iloc[-1]

bh_roll_3d = bh_eq_3d.cummax(); bh_mdd_3d = (bh_eq_3d - bh_roll_3d).min()
bh_roll_4h = bh_eq_4h.cummax(); bh_mdd_4h = (bh_eq_4h - bh_roll_4h).min()

def sharpe_on_dates(bh_dr_r, active_daily):
    """Sharpe of B&H (in R units) on strategy's active trading dates only."""
    dates = pd.to_datetime(list(active_daily.index))
    match = bh_dr_r.reindex(dates).dropna()
    return match.mean()/match.std()*np.sqrt(252) if match.std()>0 else 0

bh_sh_3d = sharpe_on_dates(bh_dr * scale_3d, r3d["daily"])
bh_sh_4h = sharpe_on_dates(bh_dr * scale_4h, r4h["daily"])

print(f"  B&H@3D-vol (x{scale_3d:.2f}): ret={bh_ret_3d:+.1f}R  SR={bh_sh_3d:.2f}"
      f"  MDD={bh_mdd_3d:+.1f}R", flush=True)
print(f"  B&H@4h-vol (x{scale_4h:.2f}): ret={bh_ret_4h:+.1f}R  SR={bh_sh_4h:.2f}"
      f"  MDD={bh_mdd_4h:+.1f}R", flush=True)

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8),
                                gridspec_kw={"height_ratios": [3, 1]})
fig.patch.set_facecolor("#131722")
ax1.set_facecolor("#131722")

ax1.plot(r3d["equity"].index, r3d["equity"].values, color="#26a69a", linewidth=2.0,
         label=f"3D strategy     n={r3d['n']:3d}  WR={r3d['wr']:.0%}  SR={r3d['sr']:.2f}"
               f"  MDD={r3d['mdd']:+.1f}R  ret={r3d['ret']:+.1f}R")
ax1.plot(bh_eq_3d.index, bh_eq_3d.values, color="#26a69a", linewidth=1.0,
         linestyle="--", alpha=0.5,
         label=f"B&H @ 3D vol (x{scale_3d:.2f})          SR={bh_sh_3d:.2f}"
               f"  MDD={bh_mdd_3d:+.1f}R  ret={bh_ret_3d:+.1f}R")

ax1.plot(r4h["equity"].index, r4h["equity"].values, color="#5b9cf6", linewidth=2.0,
         label=f"4h strategy     n={r4h['n']:4d}  WR={r4h['wr']:.0%}  SR={r4h['sr']:.2f}"
               f"  MDD={r4h['mdd']:+.1f}R  ret={r4h['ret']:+.1f}R")
ax1.plot(bh_eq_4h.index, bh_eq_4h.values, color="#5b9cf6", linewidth=1.0,
         linestyle="--", alpha=0.5,
         label=f"B&H @ 4h vol (x{scale_4h:.2f})          SR={bh_sh_4h:.2f}"
               f"  MDD={bh_mdd_4h:+.1f}R  ret={bh_ret_4h:+.1f}R")

ax1.axhline(0, color="white", linewidth=0.4, alpha=0.2)
ax1.set_ylabel("Cumulative R", color="white", fontsize=8)
ax1.set_title(
    "2023–2025 NQ · 3D vs 4h Camarilla vs Vol-Matched B&H  (news/tariff filtered)",
    color="white", fontsize=11,
)
ax1.legend(fontsize=7.5, loc="upper left", framealpha=0.15,
           labelcolor="white", facecolor="#1e2130")
for sp in ["top","right"]: ax1.spines[sp].set_visible(False)
for sp in ["bottom","left"]: ax1.spines[sp].set_color("#444")
ax1.tick_params(colors="white", labelbottom=False)

ax2.set_facecolor("#131722")
cats   = ["3D\nStrategy","B&H\n@3D-vol","4h\nStrategy","B&H\n@4h-vol"]
vals   = [r3d["sr"], bh_sh_3d, r4h["sr"], bh_sh_4h]
bclrs  = ["#26a69a","#26a69a","#5b9cf6","#5b9cf6"]
alphas = [0.9, 0.4, 0.9, 0.4]
for i,(c,v,a) in enumerate(zip(cats,vals,bclrs)):
    ax2.bar(i, vals[i], color=bclrs[i], alpha=alphas[i], width=0.5)
    ax2.text(i, max(vals[i],0)+0.03, f"{vals[i]:.2f}",
             ha="center", va="bottom", fontsize=8, color="white")
ax2.set_xticks(range(4)); ax2.set_xticklabels(cats, fontsize=8, color="white")
ax2.axhline(0, color="white", linewidth=0.4, alpha=0.3)
ax2.set_ylabel("Sharpe", color="white", fontsize=8)
ax2.tick_params(colors="white")
for sp in ["top","right"]: ax2.spines[sp].set_visible(False)
for sp in ["bottom","left"]: ax2.spines[sp].set_color("#444")

plt.tight_layout()
plt.savefig(OUT / "equity.png", dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"\nSaved equity.png", flush=True)
