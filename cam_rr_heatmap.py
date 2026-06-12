#!/usr/bin/env python3
"""
4h Camarilla R:R heatmap — 2023-2025 NQ
Sweeps stop_mult × target_mult → PF / Sharpe / Return(R) / MaxDD(R)
Entry signals found once; each combo just changes stop/target distances.
PnL normalized to 1R = 1 stop-distance (so results comparable across cells).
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
df   = _raw[(_raw.index >= "2023-01-01") & (_raw.index < "2026-01-01")].copy()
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
highs_all  = df["high"].values
lows_all   = df["low"].values
closes_all = df["close"].values
news_all   = np.asarray(_news)
idx_arr    = df.index

# ── Build 4h pivot periods + locate entry bar (done once) ─────────────────────
d4h = _raw.resample("240min").agg(
    {"open":"first","high":"max","low":"min","close":"last"}
).dropna()
d4h["rng"]        = d4h["high"] - d4h["low"]
d4h["rng_median"] = d4h["rng"].rolling(20, min_periods=5).median().shift(1)

# entries: (timestamp, direction +1/-1, entry_price, base_risk, global_ei, global_end)
entries = []
for i in range(1, len(d4h)):
    ps = d4h.index[i]
    if ps < pd.Timestamp("2023-01-01") or ps >= pd.Timestamp("2026-01-01"):
        continue
    prev = d4h.iloc[i - 1]
    med  = prev["rng_median"]
    if pd.notna(med) and (med > 0) and (prev["rng"] > 1.8 * med):
        continue
    pe = d4h.index[i+1] if i+1 < len(d4h) else df.index[-1] + pd.Timedelta(minutes=1)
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

print(f"Entry pool: {len(entries)} signals  ({len(entries)//12:.0f}/mo avg)", flush=True)

# ── R:R sweep grid ────────────────────────────────────────────────────────────
STOP_MULTS = [0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00]
TGT_MULTS  = [0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 2.50, 3.00]

n_s = len(STOP_MULTS)
n_t = len(TGT_MULTS)
grid_pf  = np.full((n_s, n_t), np.nan)
grid_sr  = np.full((n_s, n_t), np.nan)
grid_wr  = np.full((n_s, n_t), np.nan)
grid_ret = np.full((n_s, n_t), np.nan)
grid_mdd = np.full((n_s, n_t), np.nan)
grid_n   = np.full((n_s, n_t), 0, dtype=int)

t0 = time.time()
for si, sm in enumerate(STOP_MULTS):
    for ti, tm in enumerate(TGT_MULTS):
        records = []
        for (et, direction, ep, base, ei_g, end_g) in entries:
            H      = highs_all[ei_g:end_g]
            L      = lows_all[ei_g:end_g]
            C_last = closes_all[end_g - 1]

            if direction == 1:           # long
                tgt = ep + tm * base
                stp = ep - sm * base
                if L[0] <= stp:
                    records.append((et, -sm)); continue
                if H[0] >= tgt:
                    records.append((et,  tm)); continue
                ph = H[1:]; pl = L[1:]
                sh = bool(pl.size > 0 and (pl <= stp).any())
                th = bool(ph.size > 0 and (ph >= tgt).any())
                if not sh and not th:
                    pr = (C_last - ep) / (sm * base)
                    records.append((et, pr))
                else:
                    fs = int((pl <= stp).argmax()) if sh else len(pl)
                    ft = int((ph >= tgt).argmax()) if th else len(ph)
                    records.append((et, -sm) if fs <= ft else (et, tm))
            else:                        # short
                tgt = ep - tm * base
                stp = ep + sm * base
                if H[0] >= stp:
                    records.append((et, -sm)); continue
                if L[0] <= tgt:
                    records.append((et,  tm)); continue
                ph = H[1:]; pl = L[1:]
                sh = bool(ph.size > 0 and (ph >= stp).any())
                th = bool(pl.size > 0 and (pl <= tgt).any())
                if not sh and not th:
                    pr = (ep - C_last) / (sm * base)
                    records.append((et, pr))
                else:
                    fs = int((ph >= stp).argmax()) if sh else len(ph)
                    ft = int((pl <= tgt).argmax()) if th else len(pl)
                    records.append((et, -sm) if fs <= ft else (et, tm))

        if len(records) < 10:
            continue
        ets, pnls = zip(*records)
        tdf = pd.DataFrame({"et": pd.to_datetime(list(ets)), "pnl": list(pnls)})
        gw  = tdf[tdf.pnl > 0]["pnl"].sum()
        gl  = tdf[tdf.pnl < 0]["pnl"].abs().sum()
        pf  = gw / gl if gl > 0 else float("inf")
        wr  = (tdf["pnl"] > 0).mean()
        daily = tdf.groupby(tdf["et"].dt.date)["pnl"].sum()
        sr    = daily.mean() / daily.std() * np.sqrt(252) if daily.std() > 0 else 0.0
        eq    = (tdf.set_index("et")["pnl"]
                 .resample("D").sum()
                 .reindex(DATE_IDX, fill_value=0.0)
                 .cumsum())
        mdd = (eq - eq.cummax()).min()
        ret = eq.iloc[-1]

        grid_pf [si, ti] = pf
        grid_sr [si, ti] = sr
        grid_wr [si, ti] = wr * 100   # store as percent (e.g. 56.2)
        grid_ret[si, ti] = ret
        grid_mdd[si, ti] = mdd
        grid_n  [si, ti] = len(records)

print(f"Sweep done in {time.time()-t0:.1f}s", flush=True)

# ── Plot 2×3 grid: PF | SR | WR  /  Return | MDD | (summary) ─────────────────
fig, axes = plt.subplots(2, 3, figsize=(22, 12))
fig.patch.set_facecolor("#131722")
fig.suptitle(
    "4h Camarilla · Stop mult × Target mult Sweep  |  2023–2025 NQ  (news/tariff filtered)\n"
    "PnL normalized to 1R = 1 stop-distance  ·  white box = original 1:1  ·  WR = win rate %",
    color="white", fontsize=12, fontweight="bold", y=0.998
)

xlabels = [f"{v:.2f}" for v in TGT_MULTS]
ylabels = [f"{v:.2f}" for v in STOP_MULTS]

panels = [
    (axes[0, 0], grid_pf,  "Profit Factor",         "RdYlGn", ".2f"),
    (axes[0, 1], grid_sr,  "Sharpe Ratio",           "RdYlGn", ".2f"),
    (axes[0, 2], grid_wr,  "Win Rate (%)",           "RdYlGn", ".1f"),
    (axes[1, 0], grid_ret, "Cumulative Return (R)",  "RdYlGn", ".1f"),
    (axes[1, 1], grid_mdd, "Max Drawdown (R)",       "RdYlGn", ".1f"),
]

def draw_panel(ax, data, title, cmap, fmt):
    ax.set_facecolor("#1e2130")
    safe = data[~np.isnan(data)]
    v0, v1 = safe.min(), safe.max()
    im = ax.imshow(data, cmap=cmap, aspect="auto", interpolation="nearest",
                   vmin=v0, vmax=v1)
    cb = plt.colorbar(im, ax=ax, pad=0.02, fraction=0.046)
    cb.ax.tick_params(colors="white", labelsize=7)
    ax.set_xticks(range(n_t)); ax.set_xticklabels(xlabels, fontsize=7.5, color="white")
    ax.set_yticks(range(n_s)); ax.set_yticklabels(ylabels, fontsize=7.5, color="white")
    ax.set_xlabel("Target mult  (RR = target ÷ stop)", color="#aaa", fontsize=7.5)
    ax.set_ylabel("Stop mult", color="#aaa", fontsize=7.5)
    ax.set_title(title, color="white", fontsize=11, fontweight="bold", pad=6)
    ax.tick_params(colors="white")
    for spine in ax.spines.values(): spine.set_color("#444")

    norm     = plt.Normalize(vmin=v0, vmax=v1)
    cmap_obj = plt.get_cmap(cmap)
    for si in range(n_s):
        for ti_i in range(n_t):
            val = data[si, ti_i]
            if np.isnan(val): continue
            wr_val = grid_wr[si, ti_i]
            rr     = TGT_MULTS[ti_i] / STOP_MULTS[si]
            r, g, b, _ = cmap_obj(norm(val))
            luma = 0.299 * r + 0.587 * g + 0.114 * b
            tc   = "black" if luma > 0.55 else "white"
            line1 = format(val, fmt)
            line2 = f"RR {rr:.1f}x  WR {wr_val:.0f}%"
            ax.text(ti_i, si, f"{line1}\n{line2}",
                    ha="center", va="center", fontsize=5.5, color=tc, fontweight="bold")

    for si, sm in enumerate(STOP_MULTS):
        for ti_i, tm in enumerate(TGT_MULTS):
            if abs(tm - sm) < 1e-9:
                ax.add_patch(plt.Rectangle(
                    (ti_i - 0.5, si - 0.5), 1, 1,
                    fill=False, edgecolor="white", linewidth=2.0
                ))

for ax, data, title, cmap, fmt in panels:
    draw_panel(ax, data, title, cmap, fmt)

# 6th panel: best-cell summary text
ax6 = axes[1, 2]
ax6.set_facecolor("#1e2130")
ax6.axis("off")
for spine in ax6.spines.values(): spine.set_color("#444")

# Find best by Sharpe
best_idx = np.unravel_index(np.nanargmax(grid_sr), grid_sr.shape)
bsi, bti = best_idx
b_sm, b_tm = STOP_MULTS[bsi], TGT_MULTS[bti]
summary = (
    f"Best by Sharpe\n\n"
    f"Stop mult : {b_sm:.2f}\n"
    f"Target mult: {b_tm:.2f}\n"
    f"Implied RR : {b_tm/b_sm:.1f}x\n\n"
    f"Sharpe  : {grid_sr[bsi,bti]:.2f}\n"
    f"PF      : {grid_pf[bsi,bti]:.2f}\n"
    f"Win Rate: {grid_wr[bsi,bti]:.1f}%\n"
    f"Return  : {grid_ret[bsi,bti]:+.1f}R\n"
    f"Max DD  : {grid_mdd[bsi,bti]:+.1f}R\n"
    f"Trades  : {grid_n[bsi,bti]}"
)
ax6.text(0.5, 0.55, summary, transform=ax6.transAxes,
         ha="center", va="center", fontsize=11, color="white",
         fontfamily="monospace",
         bbox=dict(boxstyle="round,pad=0.6", facecolor="#26303d", edgecolor="#f5c518", linewidth=1.5))
ax6.set_title("Optimal Cell", color="white", fontsize=11, fontweight="bold", pad=6)

plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig(OUT / "rr_heatmap.png", dpi=150, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()
print("Saved rr_heatmap.png", flush=True)
