#!/usr/bin/env python3
"""
3-Day Camarilla breakout: R3->R4 long / S3->S4 short — 2025 NQ
Entry at level, stop = 1:1 distance, target = opposite level.
"""
import sys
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

# ── Load data ────────────────────────────────────────────────────────────────
# FIX: load full history first, compute 3D candles on full data, THEN filter
# trading to 2025. Prevents first 2025 pivot being built from a partial 3D candle.
_raw = load_nq(str(ROOT / "1Min_NQ.csv"))
_raw.columns = [c.lower() for c in _raw.columns]

# 3D candles from full history (no date filter yet)
_d3_full = _raw.resample("3D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()

# Trading universe: 2025 only
df = _raw[((_raw.index >= "2020-01-01") & (_raw.index < "2026-01-01"))].copy()
print(f"2020-2025 bars: {len(df):,}")

# ── 3-Day Camarilla levels ───────────────────────────────────────────────────
def cam(h, l, c):
    rng = h - l
    return (
        c + rng * 1.1 / 4,   # r3
        c - rng * 1.1 / 4,   # s3
        c + rng * 1.1 / 2,   # r4
        c - rng * 1.1 / 2,   # s4
    )

d3 = _d3_full

# ── News / tariff filters ─────────────────────────────────────────────────────
# Known high-impact tariff shock dates to skip (entire 3D period containing these)
TARIFF_DATES = {pd.Timestamp(d).date() for d in [
    # 2020 COVID crash
    "2020-03-09", "2020-03-12", "2020-03-16", "2020-03-18", "2020-03-20",
    # 2025 tariff events
    "2025-02-01", "2025-02-03",   # Canada/Mexico/China 25% tariff announcement
    "2025-04-02", "2025-04-03", "2025-04-04",  # Liberation Day + immediate crash
    "2025-04-07", "2025-04-08", "2025-04-09",  # escalation / reversal chaos
]}

# Vol-spike filter: if previous 3D range > 1.8× rolling-20 median → skip
# (catches tariff/shock periods not in hardcoded list)
_d3_full["rng"]        = _d3_full["high"] - _d3_full["low"]
_d3_full["rng_median"] = _d3_full["rng"].rolling(20, min_periods=5).median()

# Entry time-of-day exclusion windows (timestamps assumed ET)
def in_news_window(ts):
    h = ts.hour + ts.minute / 60.0
    return (8.0 <= h < 9.5) or (13.75 <= h < 14.5)  # 08:00-09:30 or 13:45-14:30 ET

periods = []
for i in range(1, len(d3)):
    ps = d3.index[i]
    if ps < pd.Timestamp("2020-01-01") or ps >= pd.Timestamp("2026-01-01"):
        continue

    prev      = d3.iloc[i - 1]   # fully completed prior 3D candle — no leakage
    prev_rng  = prev["rng"]
    med_rng   = prev["rng_median"]

    # Vol-spike gate: skip if prior candle was extreme-range (tariff/shock proxy)
    vol_spike = (med_rng > 0) and (prev_rng > 1.8 * med_rng)

    # Tariff date gate: skip if any hardcoded shock date falls in this period
    pe = d3.index[i + 1] if i + 1 < len(d3) else df.index[-1] + pd.Timedelta(minutes=1)
    period_dates = pd.date_range(ps, pe, freq="D").date
    tariff_hit   = any(d in TARIFF_DATES for d in period_dates)

    skip = vol_spike or tariff_hit

    r3, s3, r4, s4 = cam(prev.high, prev.low, prev.close)
    periods.append(dict(start=ps, end=pe, r3=r3, s3=s3, r4=r4, s4=s4, skip=skip))

tradeable = sum(1 for p in periods if not p["skip"])
print(f"3D periods 2020-2025: {len(periods)}  (tradeable after filters: {tradeable})")

# ── Backtest ─────────────────────────────────────────────────────────────────
records = []

for p in periods:
    if p["skip"]:
        continue
    seg = df[(df.index >= p["start"]) & (df.index < p["end"])]
    if len(seg) < 2:
        continue
    r3, s3, r4, s4 = p["r3"], p["s3"], p["r4"], p["s4"]

    in_trade = False
    traded   = False   # one trade per 3D period

    for ts, bar in seg.iterrows():
        if not in_trade and not traded:
            # Skip entry if bar falls in news/FOMC release window
            if in_news_window(ts):
                continue
            # Long: bar breaks above R3 (buy stop / breakout entry at R3)
            if bar["high"] >= r3:
                d = "long"
                ep  = r3
                tgt = r4
                rsk = r4 - r3
                stp = r3 - rsk
                et  = ts
                if rsk <= 0:
                    continue
                in_trade = True
                traded   = True
                # Same-bar: stop checked BEFORE target — can't know intrabar path,
                # conservative ordering prevents optimistic bias.
                if bar["low"] <= stp:
                    records.append(dict(et=et, xt=ts, d=d, ep=ep, xp=stp,
                                        r3=r3, s3=s3, r4=r4, s4=s4, pnl=-1.0, win=False))
                    in_trade = False
                    continue
                if bar["high"] >= tgt:
                    records.append(dict(et=et, xt=ts, d=d, ep=ep, xp=tgt,
                                        r3=r3, s3=s3, r4=r4, s4=s4, pnl=1.0, win=True))
                    in_trade = False
                    continue

            # Short: bar breaks below S3 (sell stop / breakout entry at S3)
            elif bar["low"] <= s3:
                d = "short"
                ep  = s3
                tgt = s4
                rsk = s3 - s4
                stp = s3 + rsk
                et  = ts
                if rsk <= 0:
                    continue
                in_trade = True
                traded   = True
                # Same-bar: stop checked BEFORE target (conservative)
                if bar["high"] >= stp:
                    records.append(dict(et=et, xt=ts, d=d, ep=ep, xp=stp,
                                        r3=r3, s3=s3, r4=r4, s4=s4, pnl=-1.0, win=False))
                    in_trade = False
                    continue
                if bar["low"] <= tgt:
                    records.append(dict(et=et, xt=ts, d=d, ep=ep, xp=tgt,
                                        r3=r3, s3=s3, r4=r4, s4=s4, pnl=1.0, win=True))
                    in_trade = False
                    continue

        elif in_trade:
            # Exit logic
            if d == "long":
                if bar["low"] <= stp:
                    records.append(dict(et=et, xt=ts, d=d, ep=ep, xp=stp,
                                        r3=r3, s3=s3, r4=r4, s4=s4, pnl=-1.0, win=False))
                    in_trade = False
                elif bar["high"] >= tgt:
                    records.append(dict(et=et, xt=ts, d=d, ep=ep, xp=tgt,
                                        r3=r3, s3=s3, r4=r4, s4=s4, pnl=1.0, win=True))
                    in_trade = False
                elif ts == seg.index[-1]:
                    xp = bar["close"]
                    pr = (xp - ep) / rsk if rsk > 0 else 0.0
                    records.append(dict(et=et, xt=ts, d=d, ep=ep, xp=xp,
                                        r3=r3, s3=s3, r4=r4, s4=s4, pnl=pr, win=pr > 0))
                    in_trade = False
            else:  # short
                if bar["high"] >= stp:
                    records.append(dict(et=et, xt=ts, d=d, ep=ep, xp=stp,
                                        r3=r3, s3=s3, r4=r4, s4=s4, pnl=-1.0, win=False))
                    in_trade = False
                elif bar["low"] <= tgt:
                    records.append(dict(et=et, xt=ts, d=d, ep=ep, xp=tgt,
                                        r3=r3, s3=s3, r4=r4, s4=s4, pnl=1.0, win=True))
                    in_trade = False
                elif ts == seg.index[-1]:
                    xp = bar["close"]
                    pr = (ep - xp) / rsk if rsk > 0 else 0.0
                    records.append(dict(et=et, xt=ts, d=d, ep=ep, xp=xp,
                                        r3=r3, s3=s3, r4=r4, s4=s4, pnl=pr, win=pr > 0))
                    in_trade = False

tdf = pd.DataFrame(records)
print(f"Total trades: {len(tdf)}")
if len(tdf) == 0:
    print("No trades — check data range or pivot logic")
    sys.exit(1)

tdf["et"] = pd.to_datetime(tdf["et"])
tdf["xt"] = pd.to_datetime(tdf["xt"])

# ── Stats ────────────────────────────────────────────────────────────────────
wr  = tdf["win"].mean()
gw  = tdf[tdf.pnl > 0]["pnl"].sum()
gl  = tdf[tdf.pnl < 0]["pnl"].abs().sum()
pf  = gw / gl if gl > 0 else float("inf")

tdf["date"] = tdf["et"].dt.date
daily = tdf.groupby("date")["pnl"].sum()
sr = daily.mean() / daily.std() * np.sqrt(252) if daily.std() > 0 else 0.0

print(f"\n{'='*44}")
print(f"  Trades:        {len(tdf)}")
print(f"  Win Rate:      {wr:.1%}")
print(f"  Profit Factor: {pf:.2f}")
print(f"  Sharpe:        {sr:.2f}")
print(f"  Avg R/trade:   {tdf['pnl'].mean():.3f}")
print(f"  Total R:       {tdf['pnl'].sum():.2f}")
print(f"  Longs:         {(tdf.d=='long').sum()}")
print(f"  Shorts:        {(tdf.d=='short').sum()}")
print(f"{'='*44}")

# Direction breakdown
for dd in ["long", "short"]:
    sub = tdf[tdf.d == dd]
    if len(sub):
        sg = sub[sub.pnl > 0]["pnl"].sum()
        sl = sub[sub.pnl < 0]["pnl"].abs().sum()
        sp = sg / sl if sl > 0 else float("inf")
        print(f"  {dd.upper():5s}: WR={sub['win'].mean():.1%}  PF={sp:.2f}  n={len(sub)}")

# ── Equity curve vs Buy & Hold ───────────────────────────────────────────────
# Strategy: time-indexed daily equity, 1% risk per trade (1R = 1% of account)
RISK_PCT = 0.01
strat_daily = (
    tdf.set_index("et")["pnl"]
    .resample("D").sum()
    .reindex(pd.date_range("2020-01-01", "2025-12-31", freq="D"), fill_value=0.0)
)
strat_equity = (1 + strat_daily * RISK_PCT).cumprod() * 100  # rebased to 100

# Buy & hold: NQ daily close, rebased to 100 at 2023-01-01
nq_daily = _raw["close"].resample("D").last().ffill()
nq_daily = nq_daily[(nq_daily.index >= "2020-01-01") & (nq_daily.index <= "2025-12-31")]
bh_equity = nq_daily / nq_daily.iloc[0] * 100

strat_dr = strat_equity.pct_change().dropna()
bh_dr    = bh_equity.pct_change().dropna()

# Vol-target: scale B&H position so its annualized vol == strategy's annualized vol
strat_vol = strat_dr.std() * np.sqrt(252)
bh_vol    = bh_dr.std()    * np.sqrt(252)
vol_scale = strat_vol / bh_vol          # fraction of B&H to hold for equal vol

bh_dr_scaled = bh_dr * vol_scale
bh_eq_scaled = (1 + bh_dr_scaled).cumprod() * 100
bh_eq_scaled = bh_eq_scaled.reindex(strat_equity.index, method="ffill").fillna(100)

strat_ret = strat_equity.iloc[-1]   / 100 - 1
bh_ret    = bh_eq_scaled.iloc[-1]   / 100 - 1
bh_ret_raw = bh_equity.iloc[-1]     / 100 - 1

# Max drawdown
roll_max   = strat_equity.cummax()
dd_series  = (strat_equity - roll_max) / roll_max
strat_mdd  = dd_series.min()

roll_max_bh = bh_eq_scaled.cummax()
dd_bh       = (bh_eq_scaled - roll_max_bh) / roll_max_bh
bh_mdd      = dd_bh.min()

# Sharpe — use trade-date-only daily PnL (same method as `sr` above)
# Strategy: already computed as `sr` (daily R grouped on trade dates only)
strat_sh = sr

# B&H: Sharpe on same active trade dates for apples-to-apples
active_dates = pd.to_datetime(list(daily.index))
bh_on_trade_dates = bh_dr_scaled.reindex(active_dates).dropna()
bh_sh = bh_on_trade_dates.mean() / bh_on_trade_dates.std() * np.sqrt(252) if bh_on_trade_dates.std() > 0 else 0

print(f"\n{'='*60}")
print(f"  {'':22s}  {'Strategy':>12}  {'NQ B&H (vol-matched)':>20}")
print(f"  {'Vol scale applied':22s}  {'1.0x':>12}  {vol_scale:>19.2f}x")
print(f"  {'Return (3yr)':22s}  {strat_ret:>+11.1%}  {bh_ret:>+19.1%}  (raw {bh_ret_raw:+.1%})")
print(f"  {'Max Drawdown':22s}  {strat_mdd:>+11.1%}  {bh_mdd:>+19.1%}")
print(f"  {'Sharpe (daily ann.)':22s}  {strat_sh:>12.2f}  {bh_sh:>20.2f}")
print(f"{'='*60}")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7), gridspec_kw={"height_ratios": [3, 1]})
fig.patch.set_facecolor("#131722")

# ── top: equity curves ──
ax1.set_facecolor("#131722")
ax1.plot(strat_equity.index, strat_equity.values,   color="#26a69a", linewidth=1.5,
         label=f"Strategy          {strat_ret:+.1%}  Sharpe {strat_sh:.2f}  MDD {strat_mdd:.1%}")
ax1.plot(bh_eq_scaled.index, bh_eq_scaled.values, color="#5b9cf6", linewidth=1.5,
         label=f"NQ B&H vol-match  {bh_ret:+.1%}  Sharpe {bh_sh:.2f}  MDD {bh_mdd:.1%}  (scale={vol_scale:.2f}x)")
ax1.axhline(100, color="white", linewidth=0.4, alpha=0.3)
ax1.set_ylabel("Account (rebased 100, 1% risk/trade)", color="white", fontsize=8)
ax1.set_title(
    f"2020–2025 NQ · Camarilla 3D Breakout vs Buy & Hold (news/tariff filtered)  |  "
    f"n={len(tdf)}  WR={wr:.0%}  PF={pf:.2f}",
    color="white", fontsize=10,
)
ax1.legend(fontsize=8, loc="upper left", framealpha=0.2, labelcolor="white", facecolor="#1e2130")
for sp in ["top", "right"]: ax1.spines[sp].set_visible(False)
for sp in ["bottom", "left"]: ax1.spines[sp].set_color("#444")
ax1.tick_params(colors="white", labelbottom=False)

# ── bottom: strategy drawdown ──
ax2.set_facecolor("#131722")
ax2.fill_between(dd_series.index, dd_series.values * 100, 0, color="#ef5350", alpha=0.5)
ax2.plot(dd_series.index, dd_series.values * 100, color="#ef5350", linewidth=0.8)
ax2.set_ylabel("Strat DD %", color="white", fontsize=8)
ax2.tick_params(colors="white")
import matplotlib.dates as mdates
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.setp(ax2.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=7)
for sp in ["top", "right"]: ax2.spines[sp].set_visible(False)
for sp in ["bottom", "left"]: ax2.spines[sp].set_color("#444")
ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

plt.tight_layout()
plt.savefig(OUT / "equity.png", dpi=130, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print("\nSaved: equity.png")

# ── 10 random entry charts ───────────────────────────────────────────────────
sample = tdf.sample(min(10, len(tdf)), random_state=42)

for chart_num, (ridx, t) in enumerate(sample.iterrows(), 1):
    et = pd.Timestamp(t["et"])
    xt = pd.Timestamp(t["xt"])
    r3, s3, r4, s4 = t["r3"], t["s3"], t["r4"], t["s4"]
    ep        = t["ep"]
    direction = t["d"]
    tgt_p = r4   if direction == "long"  else s4
    stp_p = r3 - (r4 - r3) if direction == "long" else s3 + (s3 - s4)

    pad   = pd.Timedelta(minutes=120)
    t_start = et - pad
    t_end   = xt + pad
    pb = df[(df.index >= t_start) & (df.index <= t_end)].copy()
    if len(pb) == 0:
        continue

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.set_facecolor("#131722")
    fig.patch.set_facecolor("#131722")

    xs       = np.arange(len(pb))
    ts_to_x  = {ts: j for j, ts in enumerate(pb.index)}

    for j, (ts, bar) in enumerate(pb.iterrows()):
        clr = "#26a69a" if bar["close"] >= bar["open"] else "#ef5350"
        bh  = max(abs(bar["close"] - bar["open"]), 0.25)
        by  = min(bar["open"], bar["close"])
        ax.plot([j, j], [bar["low"], bar["high"]], color=clr, linewidth=0.7, zorder=2)
        ax.bar(j, bh, bottom=by, color=clr, width=0.6, zorder=3)

    # Pivot levels
    ax.axhline(r4, color="#00c853", lw=1.2, ls="--", alpha=0.8, label=f"R4 {r4:.2f}")
    ax.axhline(r3, color="#66bb6a", lw=1.0, ls="-.", alpha=0.8, label=f"R3 {r3:.2f}")
    ax.axhline(s3, color="#ef9a9a", lw=1.0, ls="-.", alpha=0.8, label=f"S3 {s3:.2f}")
    ax.axhline(s4, color="#e53935", lw=1.2, ls="--", alpha=0.8, label=f"S4 {s4:.2f}")

    # Entry / target / stop
    ax.axhline(ep,    color="#ffffff", lw=1.8, ls="-",  alpha=0.95, label=f"Entry  {ep:.2f}")
    ax.axhline(tgt_p, color="#ffe082", lw=1.5, ls="-.", alpha=0.95, label=f"Target {tgt_p:.2f}")
    ax.axhline(stp_p, color="#ff7043", lw=1.5, ls=":",  alpha=0.95, label=f"Stop   {stp_p:.2f}")

    # Vertical: entry / exit bars
    if et in ts_to_x:
        ax.axvline(ts_to_x[et], color="#ffe082", lw=1.5, ls="--", alpha=0.6)
    if xt in ts_to_x:
        ax.axvline(ts_to_x[xt], color="#80cbc4", lw=1.5, ls="--", alpha=0.6)

    step = max(1, len(pb) // 10)
    ax.set_xticks(xs[::step])
    ax.set_xticklabels(
        [pb.index[j].strftime("%m/%d\n%H:%M") for j in xs[::step]],
        fontsize=7, color="white",
    )
    ax.tick_params(colors="white")
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["bottom", "left"]:
        ax.spines[sp].set_color("#444")

    outcome    = "WIN" if t["win"] else "LOSS"
    clr_title  = "#26a69a" if t["win"] else "#ef5350"
    ax.set_title(
        f"Trade {chart_num}  |  {direction.upper()}  |  {outcome}  |  {t['pnl']:+.2f}R  "
        f"|  {et.strftime('%Y-%m-%d %H:%M')}",
        color=clr_title, fontsize=11, fontweight="bold",
    )
    ax.legend(fontsize=7, loc="upper left", framealpha=0.2,
              labelcolor="white", facecolor="#1e2130", ncol=2)
    ax.set_ylabel("NQ Price", color="white")

    plt.tight_layout()
    fname = OUT / f"trade_{chart_num:02d}_{direction}_{outcome.lower()}.png"
    plt.savefig(fname, dpi=130, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  -> {fname.name}")

print(f"\nAll charts saved to: {OUT}")
