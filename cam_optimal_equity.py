#!/usr/bin/env python3
"""
4h Camarilla — optimal R:R equity curve 2019-2025
Step 1: sweep stop_mult x target_mult on 2023-2025 → pick best Sharpe cell
Step 2: run 2019-2025 with that optimal config + 1:1 baseline + vol-matched B&H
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

TARIFF_DATES = {pd.Timestamp(d).date() for d in [
    "2025-02-01","2025-02-03","2025-04-02","2025-04-03","2025-04-04",
    "2025-04-07","2025-04-08","2025-04-09",
]}

def cam(h, l, c):
    rng = h - l
    return c + rng*1.1/4, c - rng*1.1/4, c + rng*1.1/2, c - rng*1.1/2

def build_arrays(start, end):
    df = _raw[(_raw.index >= start) & (_raw.index < end)].copy()
    hours = df.index.hour + df.index.minute / 60.0
    news  = ((hours >= 8.0) & (hours < 9.5)) | ((hours >= 13.75) & (hours < 14.5))
    return (df,
            df["high"].values, df["low"].values, df["close"].values,
            np.asarray(news), df.index)

def build_entries(highs_all, lows_all, news_all, idx_arr, start_ts, end_ts):
    """Find all 4h entry signals in [start_ts, end_ts) using pivots from full _raw history."""
    d4h = _raw.resample("240min").agg(
        {"open":"first","high":"max","low":"min","close":"last"}
    ).dropna()
    d4h["rng"]        = d4h["high"] - d4h["low"]
    d4h["rng_median"] = d4h["rng"].rolling(20, min_periods=5).median().shift(1)

    entries = []
    for i in range(1, len(d4h)):
        ps = d4h.index[i]
        if ps < start_ts or ps >= end_ts:
            continue
        prev = d4h.iloc[i - 1]
        med  = prev["rng_median"]
        if pd.notna(med) and (med > 0) and (prev["rng"] > 1.8 * med):
            continue
        pe = d4h.index[i+1] if i+1 < len(d4h) else idx_arr[-1] + pd.Timedelta(minutes=1)
        if any(d in TARIFF_DATES for d in pd.date_range(ps, pe, freq="D").date):
            continue
        r3, s3, r4, s4 = cam(prev.high, prev.low, prev.close)
        base = r4 - r3
        if base <= 0:
            continue
        loc  = int(idx_arr.searchsorted(ps))
        lend = int(idx_arr.searchsorted(pe))
        if lend - loc < 2:
            continue
        H = highs_all[loc:lend]; L = lows_all[loc:lend]; N = news_all[loc:lend]
        can  = ~N
        lsig = can & (H >= r3)
        ssig = can & (L <= s3)
        both = lsig | ssig
        if not both.any():
            continue
        ei   = int(both.argmax())
        et   = idx_arr[loc + ei]
        direction = 1 if lsig[ei] else -1
        ep   = r3 if direction == 1 else s3
        entries.append((et, direction, ep, base, loc + ei, lend))
    return entries

def backtest(entries, highs_all, lows_all, closes_all, idx_arr, sm, tm, date_idx):
    """Run backtest for given stop_mult (sm) and target_mult (tm). Returns stats dict."""
    records = []
    for (et, direction, ep, base, ei_g, end_g) in entries:
        H      = highs_all[ei_g:end_g]
        L      = lows_all[ei_g:end_g]
        C_last = closes_all[end_g - 1]

        if direction == 1:
            tgt = ep + tm * base
            stp = ep - sm * base
            if L[0] <= stp:  records.append((et, -sm)); continue
            if H[0] >= tgt:  records.append((et,  tm)); continue
            ph = H[1:]; pl = L[1:]
            sh = bool(pl.size > 0 and (pl <= stp).any())
            th = bool(ph.size > 0 and (ph >= tgt).any())
            if not sh and not th:
                records.append((et, (C_last - ep) / (sm * base)))
            else:
                fs = int((pl <= stp).argmax()) if sh else len(pl)
                ft = int((ph >= tgt).argmax()) if th else len(ph)
                records.append((et, -sm) if fs <= ft else (et, tm))
        else:
            tgt = ep - tm * base
            stp = ep + sm * base
            if H[0] >= stp:  records.append((et, -sm)); continue
            if L[0] <= tgt:  records.append((et,  tm)); continue
            ph = H[1:]; pl = L[1:]
            sh = bool(ph.size > 0 and (ph >= stp).any())
            th = bool(pl.size > 0 and (pl <= tgt).any())
            if not sh and not th:
                records.append((et, (ep - C_last) / (sm * base)))
            else:
                fs = int((ph >= stp).argmax()) if sh else len(ph)
                ft = int((pl <= tgt).argmax()) if th else len(pl)
                records.append((et, -sm) if fs <= ft else (et, tm))

    if len(records) < 5:
        return None
    ets, pnls = zip(*records)
    tdf   = pd.DataFrame({"et": pd.to_datetime(list(ets)), "pnl": list(pnls)})
    wr    = (tdf["pnl"] > 0).mean()
    gw    = tdf[tdf.pnl > 0]["pnl"].sum()
    gl    = tdf[tdf.pnl < 0]["pnl"].abs().sum()
    pf    = gw / gl if gl > 0 else float("inf")
    daily = tdf.groupby(tdf["et"].dt.date)["pnl"].sum()
    sr    = daily.mean() / daily.std() * np.sqrt(252) if daily.std() > 0 else 0.0
    eq    = (tdf.set_index("et")["pnl"]
             .resample("D").sum()
             .reindex(date_idx, fill_value=0.0)
             .cumsum())
    mdd   = (eq - eq.cummax()).min()
    ret   = eq.iloc[-1]
    return dict(n=len(records), wr=wr, pf=pf, sr=sr, mdd=mdd, ret=ret,
                equity=eq, daily=daily)

# ── Phase 1: find optimal R:R on 2023-2025 heatmap ───────────────────────────
print("Phase 1: sweep 2023-2025 to find optimal R:R ...", flush=True)
START_SEL = "2023-01-01"; END_SEL = "2026-01-01"
df_sel, H_sel, L_sel, C_sel, N_sel, idx_sel = build_arrays(START_SEL, END_SEL)
DATE_SEL = pd.date_range("2023-01-01", "2025-12-31", freq="D")
entries_sel = build_entries(H_sel, L_sel, N_sel, idx_sel,
                            pd.Timestamp(START_SEL), pd.Timestamp(END_SEL))
print(f"  Selection entries: {len(entries_sel)}", flush=True)

STOP_MULTS = [0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00]
TGT_MULTS  = [0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 2.50, 3.00]

best_sr = -np.inf
best_sm = 1.0; best_tm = 1.0
results_sel = {}
for sm in STOP_MULTS:
    for tm in TGT_MULTS:
        r = backtest(entries_sel, H_sel, L_sel, C_sel, idx_sel, sm, tm, DATE_SEL)
        if r and r["sr"] > best_sr:
            best_sr = r["sr"]; best_sm = sm; best_tm = tm
        if r:
            results_sel[(sm, tm)] = r

print(f"  Optimal: stop_mult={best_sm}  target_mult={best_tm}  "
      f"(implied RR={best_tm/best_sm:.2f}x)  Sharpe={best_sr:.2f}", flush=True)

# Print top-5 by Sharpe for transparency
ranked = sorted([(v["sr"], k) for k, v in results_sel.items()], reverse=True)[:5]
print("  Top-5 by Sharpe:", flush=True)
for sr, (sm, tm) in ranked:
    r = results_sel[(sm, tm)]
    print(f"    stop={sm:.2f}  tgt={tm:.2f}  RR={tm/sm:.2f}x  "
          f"SR={sr:.2f}  PF={r['pf']:.2f}  ret={r['ret']:+.1f}R  MDD={r['mdd']:+.1f}R  n={r['n']}", flush=True)

# ── Phase 2: 2019-2025 backtest with optimal + 1:1 baseline ──────────────────
print("\nPhase 2: 2019-2025 full backtest ...", flush=True)
START_FULL = "2019-01-01"; END_FULL = "2026-01-01"
df_full, H_full, L_full, C_full, N_full, idx_full = build_arrays(START_FULL, END_FULL)
DATE_FULL = pd.date_range("2019-01-01", "2025-12-31", freq="D")
entries_full = build_entries(H_full, L_full, N_full, idx_full,
                             pd.Timestamp(START_FULL), pd.Timestamp(END_FULL))
print(f"  Full entries: {len(entries_full)}", flush=True)

r_opt  = backtest(entries_full, H_full, L_full, C_full, idx_full,
                  best_sm, best_tm, DATE_FULL)
r_base = backtest(entries_full, H_full, L_full, C_full, idx_full,
                  1.0, 1.0, DATE_FULL)

for label, r, sm, tm in [
    (f"Optimal ({best_sm:.2f}stop/{best_tm:.2f}tgt RR={best_tm/best_sm:.1f}x)", r_opt,  best_sm, best_tm),
    ("1:1 baseline (original)",                                                   r_base, 1.0,    1.0),
]:
    print(f"  {label}", flush=True)
    print(f"    n={r['n']}  WR={r['wr']:.0%}  PF={r['pf']:.2f}  SR={r['sr']:.2f}"
          f"  ret={r['ret']:+.1f}R  MDD={r['mdd']:+.1f}R", flush=True)

# ── B&H vol-matched to each strategy ─────────────────────────────────────────
nq_d  = _raw["close"].resample("D").last().ffill()
nq_d  = nq_d[(nq_d.index >= "2019-01-01") & (nq_d.index <= "2025-12-31")]
bh_dr = nq_d.pct_change().dropna()
bh_vol = bh_dr.std() * np.sqrt(252)

def vol_match_bh(strat_daily, label):
    rv = strat_daily.std() * np.sqrt(252)
    sc = rv / bh_vol if bh_vol > 0 else 1.0
    eq = (bh_dr * sc).reindex(DATE_FULL, fill_value=0.0).cumsum()
    match = (bh_dr * sc).reindex(pd.to_datetime(list(strat_daily.index))).dropna()
    sh = match.mean() / match.std() * np.sqrt(252) if match.std() > 0 else 0.0
    mdd = (eq - eq.cummax()).min()
    return eq, sh, mdd, eq.iloc[-1], sc

bh_eq_opt,  bh_sh_opt,  bh_mdd_opt,  bh_ret_opt,  sc_opt  = vol_match_bh(r_opt["daily"],  "opt")
bh_eq_base, bh_sh_base, bh_mdd_base, bh_ret_base, sc_base = vol_match_bh(r_base["daily"], "base")

print(f"\n  B&H @ opt-vol  (x{sc_opt:.1f}): SR={bh_sh_opt:.2f}  ret={bh_ret_opt:+.1f}R  MDD={bh_mdd_opt:+.1f}R", flush=True)
print(f"  B&H @ base-vol (x{sc_base:.1f}): SR={bh_sh_base:.2f}  ret={bh_ret_base:+.1f}R  MDD={bh_mdd_base:+.1f}R", flush=True)

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 9),
                                gridspec_kw={"height_ratios": [3, 1]})
fig.patch.set_facecolor("#131722")
ax1.set_facecolor("#131722")
ax2.set_facecolor("#131722")

OPT_COL  = "#f5c518"   # gold
BASE_COL = "#5b9cf6"   # blue
BH_ALPHA = 0.45

# Optimal
ax1.plot(r_opt["equity"].index, r_opt["equity"].values,
         color=OPT_COL, linewidth=2.2,
         label=(f"Optimal  stop={best_sm:.2f} / tgt={best_tm:.2f}  "
                f"(RR={best_tm/best_sm:.1f}x)"
                f"   n={r_opt['n']}  WR={r_opt['wr']:.0%}  SR={r_opt['sr']:.2f}"
                f"  MDD={r_opt['mdd']:+.1f}R  ret={r_opt['ret']:+.1f}R"))
ax1.plot(bh_eq_opt.index, bh_eq_opt.values,
         color=OPT_COL, linewidth=1.0, linestyle="--", alpha=BH_ALPHA,
         label=(f"B&H @ opt-vol (x{sc_opt:.1f})"
                f"              SR={bh_sh_opt:.2f}"
                f"  MDD={bh_mdd_opt:+.1f}R  ret={bh_ret_opt:+.1f}R"))

# 1:1 baseline
ax1.plot(r_base["equity"].index, r_base["equity"].values,
         color=BASE_COL, linewidth=1.8,
         label=(f"1:1 Baseline  stop=1.00 / tgt=1.00"
                f"           n={r_base['n']}  WR={r_base['wr']:.0%}  SR={r_base['sr']:.2f}"
                f"  MDD={r_base['mdd']:+.1f}R  ret={r_base['ret']:+.1f}R"))
ax1.plot(bh_eq_base.index, bh_eq_base.values,
         color=BASE_COL, linewidth=1.0, linestyle="--", alpha=BH_ALPHA,
         label=(f"B&H @ base-vol (x{sc_base:.1f})"
                f"             SR={bh_sh_base:.2f}"
                f"  MDD={bh_mdd_base:+.1f}R  ret={bh_ret_base:+.1f}R"))

# Shade 2023-2025 (in-sample for R:R selection)
ax1.axvspan(pd.Timestamp("2023-01-01"), pd.Timestamp("2025-12-31"),
            alpha=0.06, color="white", label="← OOS  |  Selection period →")
ax1.axvline(pd.Timestamp("2023-01-01"), color="white", linewidth=0.8,
            linestyle=":", alpha=0.5)
ax1.text(pd.Timestamp("2022-06-01"), ax1.get_ylim()[0] if False else 2,
         "OOS", color="#aaa", fontsize=9, alpha=0.7)
ax1.text(pd.Timestamp("2023-06-01"), 2,
         "R:R selection", color="#aaa", fontsize=9, alpha=0.7)

ax1.axhline(0, color="white", linewidth=0.4, alpha=0.2)
ax1.set_ylabel("Cumulative R", color="white", fontsize=9)
ax1.set_title(
    f"4h Camarilla 2019–2025 · Optimal R:R vs 1:1 Baseline vs Vol-Matched B&H\n"
    f"Optimal found by max Sharpe on 2023–2025 heatmap sweep  "
    f"(stop={best_sm:.2f} × target={best_tm:.2f}  →  RR={best_tm/best_sm:.1f}x)",
    color="white", fontsize=10, fontweight="bold"
)
ax1.legend(fontsize=7.2, loc="upper left", framealpha=0.15,
           labelcolor="white", facecolor="#1e2130")
for sp in ["top","right"]: ax1.spines[sp].set_visible(False)
for sp in ["bottom","left"]: ax1.spines[sp].set_color("#444")
ax1.tick_params(colors="white", labelbottom=False)

# Sharpe bar chart
cats   = [f"Optimal\n(RR={best_tm/best_sm:.1f}x)",
          f"B&H\n@opt-vol",
          "1:1 Baseline",
          "B&H\n@base-vol"]
vals   = [r_opt["sr"], bh_sh_opt, r_base["sr"], bh_sh_base]
bclrs  = [OPT_COL, OPT_COL, BASE_COL, BASE_COL]
alps   = [0.9, 0.4, 0.9, 0.4]
for i, (v, c, a) in enumerate(zip(vals, bclrs, alps)):
    ax2.bar(i, v, color=c, alpha=a, width=0.55)
    ax2.text(i, max(v, 0) + 0.04, f"{v:.2f}",
             ha="center", va="bottom", fontsize=9, color="white", fontweight="bold")
ax2.set_xticks(range(4)); ax2.set_xticklabels(cats, fontsize=8.5, color="white")
ax2.axhline(0, color="white", linewidth=0.4, alpha=0.3)
ax2.set_ylabel("Sharpe", color="white", fontsize=9)
ax2.tick_params(colors="white")
for sp in ["top","right"]: ax2.spines[sp].set_visible(False)
for sp in ["bottom","left"]: ax2.spines[sp].set_color("#444")

plt.tight_layout()
plt.savefig(OUT / "optimal_equity.png", dpi=145, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()
print("\nSaved optimal_equity.png", flush=True)
