"""
Exploratory data analysis for the presentation.

Reads turkey_final_dataset.csv, egx_derivatives_log.csv, egx_spot_log.csv and
reference_inputs.xlsx. Writes charts to eda_figures/ and every number quoted
in the deck to eda_figures/eda_summary.json (plus a readable eda_summary.txt).

    python eda.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
OUT = HERE / "eda_figures"
OUT.mkdir(exist_ok=True)

# Reference palette (dataviz skill, light mode)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
SURFACE, NEUTRAL, RED = "#fcfcfb", "#f0efec", "#e34948"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 12,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "legend.frameon": False, "lines.linewidth": 2,
})
FIGSIZE = (11.5, 5.2)
S = {}  # summary numbers


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------- load Turkey
t = pd.read_csv(HERE / "turkey_final_dataset.csv", parse_dates=["trade_date", "expiry_date"])
t = t.sort_values(["contract_code", "trade_date"])
clean = t[~t["outlier"]]
front = clean[clean["contract_rank"] == 1].sort_values("trade_date").copy()
front["year"] = front["trade_date"].dt.year

REGIMES = [("2013-2021", 2013, 2021), ("2022-2023", 2022, 2023), ("2024-2026", 2024, 2026)]
REGIME_COLORS = [BLUE, ORANGE, AQUA]


def regime_of(y):
    for name, a, b in REGIMES:
        if a <= y <= b:
            return name


front["regime"] = front["year"].map(regime_of)

S["turkey"] = {
    "rows": int(len(t)), "front_days": int(len(front)),
    "start": str(t["trade_date"].min().date()), "end": str(t["trade_date"].max().date()),
    "contracts": int(t["contract_code"].nunique()),
    "outliers": int(t["outlier"].sum()), "train_ready": int(t["train_ready"].sum()),
    "front_zero_volume_pct": round(100 * (front["volume_contracts"].fillna(0) == 0).mean(), 1),
    "front_median_volume": float(front["volume_contracts"].median()),
    "front_median_trades": float(front["trades"].median()),
    "near_expiry_share_pct": round(100 * (front["days_to_expiry"] <= 5).mean(), 1),
}
S["turkey"]["by_regime"] = {
    r: {"mean": round(g["mispricing_pct"].mean(), 3),
        "mean_abs": round(g["mispricing_pct"].abs().mean(), 3),
        "std": round(g["mispricing_pct"].std(), 3), "days": int(len(g))}
    for r, g in front.groupby("regime")
}

# ------------------------------------------------- fig01 mispricing over time
fig, ax = plt.subplots(figsize=FIGSIZE)
ax.axhline(0, color=INK2, lw=1)
for (name, a, b), c in zip(REGIMES, REGIME_COLORS):
    lo = max(pd.Timestamp(f"{a}-01-01"), front["trade_date"].min())
    hi = min(pd.Timestamp(f"{b}-12-31"), front["trade_date"].max())
    ax.axvspan(lo, hi, color=c, alpha=0.07, lw=0)
    seg = front[front["regime"] == name]
    ax.text(lo + pd.Timedelta(days=40), -3.6, f"{name}\nmean {seg['mispricing_pct'].mean():+.2f}%",
            color=INK2, fontsize=11, va="bottom")
ax.plot(front["trade_date"], front["mispricing_pct"], color=BLUE, lw=0.6, alpha=0.35)
ax.plot(front["trade_date"], front["mispricing_pct"].rolling(20).mean(), color=BLUE, lw=2)
ax.set_ylim(-4, 7)
ax.set_ylabel("mispricing, % of fair value")
ax.set_title("BIST 30 front-month mispricing: three distinct regimes (daily, 20-day mean bold)")
save(fig, "fig01_turkey_mispricing_timeseries")

# ------------------------------------------- fig02 distribution per year (box)
fig, ax = plt.subplots(figsize=FIGSIZE)
years = sorted(front["year"].unique())
data = [front.loc[front["year"] == y, "mispricing_pct"] for y in years]
bp = ax.boxplot(data, tick_labels=[str(y) for y in years], showfliers=False, patch_artist=True,
                widths=0.55, medianprops=dict(color=INK, lw=2),
                whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
for patch, y in zip(bp["boxes"], years):
    patch.set_facecolor(REGIME_COLORS[[n for n, _, _ in REGIMES].index(regime_of(y))])
    patch.set_alpha(0.75)
    patch.set_edgecolor(SURFACE)
ax.axhline(0, color=INK2, lw=1)
ax.set_ylabel("mispricing, %")
ax.set_title("Distribution by year: level and spread shift with the rate regime (whiskers 1.5 IQR)")
save(fig, "fig02_turkey_distribution_by_year")

# --------------------------------------- fig03 mispricing vs days to expiry
bins = [0, 5, 10, 20, 30, 45, 60, 90]
labels = ["0-5", "6-10", "11-20", "21-30", "31-45", "46-60", "61-90"]
front["dte_bin"] = pd.cut(front["days_to_expiry"], bins=bins, labels=labels, include_lowest=True)
dte = front.groupby("dte_bin", observed=True)["mispricing_pct"].agg(
    mean_abs=lambda x: x.abs().mean(), n="size")
fig, ax = plt.subplots(figsize=FIGSIZE)
ax.bar(dte.index.astype(str), dte["mean_abs"], color=BLUE, width=0.6)
for i, (v, n) in enumerate(zip(dte["mean_abs"], dte["n"])):
    ax.text(i, v + 0.015, f"{v:.2f}%\n(n={n})", ha="center", va="bottom", fontsize=10, color=INK2)
ax.set_xlabel("calendar days to expiry")
ax.set_ylabel("mean |mispricing|, %")
ax.set_ylim(0, dte["mean_abs"].max() * 1.3)
ax.set_title("Mispricing shrinks mechanically into expiry: near-expiry rows make prediction look easier")
save(fig, "fig03_turkey_mispricing_vs_expiry")
S["turkey"]["mean_abs_by_dte"] = {k: round(v, 3) for k, v in dte["mean_abs"].items()}


# ------------------------------------------ convergence (the 5-day / 50% rule)
def halving_events(df, thr, min_dte=0, col="mispricing_pct"):
    """For each front-month day with |m| >= thr, trading days until |m| <= 0.5|m|
    within the same contract (NaN if never observed). Also the days of future
    data available, for censoring."""
    ev = []
    for _, g in df.groupby("contract_code"):
        m = g[col].to_numpy()
        d = g["days_to_expiry"].to_numpy()
        n = len(m)
        for i in range(n):
            if abs(m[i]) < thr or d[i] <= min_dte:
                continue
            hit = np.nan
            for k in range(1, n - i):
                if abs(m[i + k]) <= 0.5 * abs(m[i]):
                    hit = k
                    break
            ev.append((hit, n - 1 - i))
    return pd.DataFrame(ev, columns=["k", "avail"])


def share_converged(ev, h):
    ok = ev[(ev["k"] <= h) | (ev["avail"] >= h)]   # drop censored events
    return 100 * (ok["k"] <= h).mean(), len(ok)


H = list(range(1, 11))
# Raw mispricing ~ (rate gap) x (time to expiry), so it shrinks as expiry nears
# even if nothing is corrected. The annualised version (implied carry minus the
# benchmark rate) removes that time decay: it tests for genuine correction.
variants = [("raw %, all front-month days, |m| ≥ 0.25%", 0.25, 0, "mispricing_pct", BLUE),
            ("raw %, excluding last 10 days", 0.25, 10, "mispricing_pct", ORANGE),
            ("annualised rate gap ≥ 3 pp, excl. last 10 days", 0.03, 10, "mispricing_pa", AQUA)]
fig, ax = plt.subplots(figsize=FIGSIZE)
S["convergence"] = {}
for (label, thr, mind, col, c), nudge in zip(variants, (2.2, -2.2, 0)):
    ev = halving_events(front, thr, mind, col)
    ys = [share_converged(ev, h)[0] for h in H]
    ax.plot(H, ys, color=c, marker="o", ms=8, mec=SURFACE, mew=2, label=label)
    ax.text(10.15, ys[-1] + nudge, f"{ys[-1]:.0f}%", color=INK2, va="center", fontsize=11)
    S["convergence"][label] = {
        "events": int(len(ev)),
        "share_by_h": {h: round(y, 1) for h, y in zip(H, ys)},
        "median_days_to_halve": float(ev["k"].median()) if ev["k"].notna().any() else None,
    }
for h in (2, 5, 7):
    ax.axvline(h, color=MUTED, lw=1, ls="--")
    ax.text(h, 101, f"{h}d", ha="center", va="bottom", color=INK2, fontsize=11)
ax.set_xticks(H)
ax.set_xlim(0.7, 10.9)
ax.set_ylim(0, 108)
ax.set_xlabel("window (trading days)")
ax.set_ylabel("% of mispricings that halve within window")
ax.set_title("Speed of convergence: raw vs annualised (time decay removed)", pad=18)
ax.legend(loc="lower right")
save(fig, "fig04_turkey_convergence_curve")

# ------------------------------------- fig11 benchmark vs futures-implied rate
fr = front[front["days_to_expiry"] > 10].copy()
fr["implied_rate"] = fr["risk_free_rate"] + fr["mispricing_pa"]
mo = fr.set_index("trade_date")[["risk_free_rate", "implied_rate"]].resample("ME").median() * 100
fig, ax = plt.subplots(figsize=FIGSIZE)
ax.plot(mo.index, mo["risk_free_rate"], color=BLUE, label="benchmark rate in our formula (CBRT funding / TLREF)")
ax.plot(mo.index, mo["implied_rate"], color=ORANGE, label="rate implied by futures prices")
ax.fill_between(mo.index, mo["risk_free_rate"], mo["implied_rate"], color=MUTED, alpha=0.15, lw=0)
ax.set_ylabel("% per year (monthly median)")
ax.legend(loc="upper left")
ax.set_title("Most measured mispricing is a rate gap: futures price in a different rate than the benchmark")
save(fig, "fig11_turkey_implied_vs_benchmark_rate")
yr = fr.groupby(fr["trade_date"].dt.year).agg(benchmark=("risk_free_rate", "mean"),
                                               implied=("implied_rate", "median"))
S["implied_rate_by_year"] = (yr * 100).round(1).to_dict("index")
x = (fr["days_to_expiry"] * fr["risk_free_rate"] / 365 * 100).to_numpy()
yv = fr["mispricing_pct"].to_numpy()
A = np.column_stack([np.ones(len(x)), x])
beta, *_ = np.linalg.lstsq(A, yv, rcond=None)
S["carry_share_priced"] = round(1 + beta[1], 2)   # fraction of benchmark carry actually in futures prices

# ------------------------------------------ fig05 persistence (ACF, half-life)
def acf_within(df, lags):
    out = []
    for L in lags:
        a = df["mispricing_pct"]
        b = df.groupby("contract_code")["mispricing_pct"].shift(-L)
        ok = b.notna()
        out.append(np.corrcoef(a[ok], b[ok])[0, 1])
    return out


fc = front.sort_values(["contract_code", "trade_date"])
lags = list(range(1, 21))
acf = acf_within(fc, lags)
phi = acf[0]
half_life = np.log(0.5) / np.log(phi)
fig, ax = plt.subplots(figsize=FIGSIZE)
ax.bar(lags, acf, color=BLUE, width=0.6)
ax.plot(lags, [phi ** L for L in lags], color=ORANGE, lw=2, label=f"AR(1) decay, φ = {phi:.2f}")
ax.axhline(0.5, color=MUTED, ls="--", lw=1)
ax.text(20.4, 0.5, "0.5", color=INK2, va="center")
ax.set_xticks(lags)
ax.set_xlabel("lag (trading days, same contract)")
ax.set_ylabel("autocorrelation")
ax.set_ylim(0, 1.05)
ax.legend(loc="upper right")
ax.set_title(f"Mispricing is persistent and mean-reverting: implied half-life ≈ {half_life:.1f} trading days")
save(fig, "fig05_turkey_persistence_acf")
S["turkey"]["ar1_phi"] = round(phi, 3)
S["turkey"]["half_life_days"] = round(half_life, 1)

# --------------------------------------- fig06 liquidity vs mispricing size
clean2 = clean.copy()
clean2["liq_bin"] = pd.qcut(clean2["log_volume"].replace([np.inf, -np.inf], np.nan), 10,
                            labels=False, duplicates="drop")
liq = clean2.groupby("liq_bin")["mispricing_pct"].agg(lambda x: x.abs().mean())
vol_med = clean2.groupby("liq_bin")["volume_contracts"].median()
fig, ax = plt.subplots(figsize=FIGSIZE)
ax.bar(range(len(liq)), liq.values, color=BLUE, width=0.6)
ax.set_xticks(range(len(liq)))
ax.set_xticklabels([f"D{i+1}\n{v:,.0f}" for i, v in enumerate(vol_med.values)], fontsize=10)
ax.set_xlabel("volume decile (median contracts/day underneath), all contract ranks")
ax.set_ylabel("mean |mispricing|, %")
ax.set_title("Thinner trading goes with larger mispricing: liquidity is a key input")
save(fig, "fig06_turkey_liquidity_vs_mispricing")
S["turkey"]["mean_abs_low_vs_high_liquidity"] = [round(liq.iloc[0], 3), round(liq.iloc[-1], 3)]

# ------------------------------------------------------- fig07 correlations
feats = ["days_to_expiry", "contract_rank", "risk_free_rate", "rate_change_5d", "spot_ret_1d",
         "spot_ret_5d", "spot_vol_20d", "log_volume", "log_open_interest", "oi_change",
         "mispricing_pct", "mispricing_lag5_mean", "mispricing_change_next", "mispricing_next"]
tr = t[t["train_ready"]][feats].replace([np.inf, -np.inf], np.nan)
corr = tr.corr(method="spearman")
cmap = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#86b6ef", NEUTRAL, "#f0a3a2", "#b52f2f"])
fig, ax = plt.subplots(figsize=(10, 7))
im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
ax.set_xticks(range(len(feats)))
ax.set_yticks(range(len(feats)))
ax.set_xticklabels(feats, rotation=45, ha="right", fontsize=9)
ax.set_yticklabels(feats, fontsize=9)
ax.grid(False)
for i in range(len(feats)):
    for j in range(len(feats)):
        v = corr.values[i, j]
        if i != j and abs(v) >= 0.3:
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                    color=SURFACE if abs(v) > 0.65 else INK)
fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="Spearman ρ")
ax.set_title("Feature correlations (train-ready rows; |ρ| ≥ 0.3 labelled)")
save(fig, "fig07_turkey_feature_correlations")
S["turkey"]["corr_with_change_next"] = corr["mispricing_change_next"].drop(
    "mispricing_change_next").round(3).sort_values(key=abs, ascending=False).head(6).to_dict()

# ---------------------------------------------------- fig08 monthly pattern
front["month"] = front["trade_date"].dt.month
mon = front.groupby("month")["mispricing_pct"].mean()
fig, ax = plt.subplots(figsize=FIGSIZE)
cols = [ORANGE if m == 3 else (BLUE if m % 2 else "#86b6ef") for m in mon.index]
ax.bar(mon.index, mon.values, color=cols, width=0.6)
ax.axhline(0, color=INK2, lw=1)
ax.set_xticks(range(1, 13))
ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
ax.set_ylabel("mean mispricing, %")
ax.set_title("Odd months dip (front contract 30-60 days out); March deepest (Apr-May dividends omitted)")
save(fig, "fig08_turkey_monthly_pattern")
S["turkey"]["monthly_mean"] = mon.round(3).to_dict()

# ---------------------------------------------------- first baselines (test)
cols_x = ["days_to_expiry", "contract_rank", "risk_free_rate", "rate_change_5d", "spot_ret_1d",
          "spot_ret_5d", "spot_vol_20d", "log_volume", "mispricing_pct", "mispricing_lag1",
          "mispricing_lag5_mean"]
tt = t[t["train_ready"]].replace([np.inf, -np.inf], np.nan).dropna(subset=cols_x + ["mispricing_next"])
trn, tst = tt[tt["split"] == "train"], tt[tt["split"] == "test"]


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def ols(Xtr, ytr, Xte):
    A = np.column_stack([np.ones(len(Xtr)), Xtr])
    beta, *_ = np.linalg.lstsq(A, ytr, rcond=None)
    return np.column_stack([np.ones(len(Xte)), Xte]) @ beta


y = tst["mispricing_next"]
base = {
    "naive (tomorrow = today)": rmse(y, tst["mispricing_pct"]),
    "AR(1)": rmse(y, ols(trn[["mispricing_pct"]], trn["mispricing_next"], tst[["mispricing_pct"]])),
    "linear, all features": rmse(y, ols(trn[cols_x], trn["mispricing_next"], tst[cols_x])),
}
S["baselines_test_rmse"] = {k: round(v, 4) for k, v in base.items()}
S["baselines_rows"] = {"train": int(len(trn)), "test": int(len(tst))}

# --------------------------------------------------------------- load Egypt
e = pd.read_csv(HERE / "egx_derivatives_log.csv", parse_dates=["trade_date"])
sp = pd.read_csv(HERE / "egx_spot_log.csv", parse_dates=["date"])
tb = pd.read_excel(HERE / "reference_inputs.xlsx", sheet_name="T_Bills")
r_eg = float(tb[tb["Tenor (days)"] == 91].sort_values("Auction Date")["Avg Yield (%)"].iloc[-1]) / 100
expiry = {"2026-12": pd.Timestamp("2026-12-16"), "2027-03": pd.Timestamp("2027-03-17")}  # 3rd Wed, ESTIMATE
e["expiry"] = e["expiry_month"].map(expiry)
e["dte"] = (e["expiry"] - e["trade_date"]).dt.days
e = e.merge(sp[["date", "symbol", "close"]], left_on=["trade_date", "underlying"],
            right_on=["date", "symbol"], how="left")
e["fair"] = e["close"] * (1 + r_eg * e["dte"] / 365)
e["mispricing_pct"] = (e["settlement_price"] / e["fair"] - 1) * 100
e["tenor"] = np.where(e["expiry_month"] == "2026-12", "Dec-26", "Mar-27")

S["egypt"] = {
    "days": int(e["trade_date"].nunique()), "contracts": int(e["contract_code"].nunique()),
    "start": str(e["trade_date"].min().date()), "end": str(e["trade_date"].max().date()),
    "rate_used_pct": round(100 * r_eg, 2),
    "zero_trade_rows": int((e["trades"] == 0).sum()),
    "zero_trade_days": sorted({str(d.date()) for d in e.loc[e["trades"] == 0, "trade_date"]}),
    "trades_per_contract_day_values": sorted(e["trades"].unique().tolist()),
    "median_volume_by_contract": e.groupby("contract_code")["volume_contracts"].median().to_dict(),
    "median_value_egp": float(e.loc[e["trades"] > 0, "value_egp"].median()),
    "rows_with_bid_or_ask": int(e[["best_bid", "best_ask"]].notna().any(axis=1).sum()),
    "open_equals_prev_settlement_pct": round(100 * (e["open_price"] == e["prev_settlement"]).mean(), 1),
    "spot_missing_rows": int(e["close"].isna().sum()),
}
pv = e.pivot_table(index=["trade_date", "underlying"], columns="tenor", values="change_pct").dropna()
S["egypt"]["dec_vs_mar_change_corr"] = round(pv["Dec-26"].corr(pv["Mar-27"]), 3)
S["egypt"]["dec_vs_mar_median_abs_gap_pp"] = round((pv["Dec-26"] - pv["Mar-27"]).abs().median(), 3)
spr = e.pivot_table(index=["trade_date", "underlying"], columns="tenor", values="settlement_price").dropna()
spread = (spr["Mar-27"] / spr["Dec-26"] - 1) * 100
S["egypt"]["mar_over_dec_spread_pct"] = {"mean": round(spread.mean(), 2), "std": round(spread.std(), 3)}
S["egypt"]["mispricing_by_contract"] = e.groupby("contract_code")["mispricing_pct"].agg(
    ["mean", "std"]).round(2).to_dict("index")

# --------------------------------------------- fig09 Egypt: lockstep moves
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
ax = axes[0]
for u, c in zip(["EGX30", "COMI", "TMGH"], [BLUE, ORANGE, AQUA]):
    q = pv.xs(u, level="underlying")
    ax.scatter(q["Dec-26"], q["Mar-27"], s=60, color=c, edgecolor=SURFACE, lw=1.5, label=u, zorder=3)
lim = [-4.5, 4.5]
ax.plot(lim, lim, color=MUTED, lw=1, ls="--", zorder=2)
ax.set_xlim(lim)
ax.set_ylim(lim)
ax.set_aspect("equal")
ax.set_xlabel("Dec-26 daily change, %")
ax.set_ylabel("Mar-27 daily change, %")
ax.set_title("Dec and Mar move in lockstep")
ax.legend(loc="upper left")
ax = axes[1]
for u, c, dy in zip(["EGX30", "COMI", "TMGH"], [BLUE, ORANGE, AQUA], (-0.45, -0.45, 0.35)):
    s_ = spread.xs(u, level="underlying")
    ax.plot(s_.index, s_.values, color=c, marker="o", ms=6, mec=SURFACE, mew=1.5, label=u)
    ax.text(s_.index[-1], s_.values[-1] + dy, u, color=INK2, fontsize=10, ha="right")
ax.text(s_.index[0], 0.4, "COMI and TMGH overlap: identical ~5.6% gap", color=INK2, fontsize=10)
ax.set_ylim(0, 8)
ax.set_ylabel("Mar-26 / Dec-26 price gap, %".replace("Mar-26", "Mar-27"))
ax.set_title("Calendar spread is near-constant (~carry)")
ax.tick_params(axis="x", rotation=30, labelsize=9)
fig.suptitle("EGX futures: prices look formula-driven rather than traded", x=0.01, ha="left",
             fontsize=15, fontweight="bold", color=INK)
save(fig, "fig09_egypt_lockstep")

# ------------------------------------ fig10 liquidity comparison (log scale)
tf = front[front["trade_date"] < front["trade_date"].min() + pd.DateOffset(months=12)]
tr_recent = front[front["year"] >= 2024]
liq_cmp = pd.Series({
    "Turkey BIST30\nfirst 12 months\n(Aug 2013-Jul 2014)": tf["volume_contracts"].median(),
    "Turkey BIST30\n2024-2026": tr_recent["volume_contracts"].median(),
    "Egypt EGX30\nDec-26": e.loc[e["contract_code"] == "EGX30FDEC26", "volume_contracts"].median(),
    "Egypt COMI\nDec-26": e.loc[e["contract_code"] == "COMIFDEC26", "volume_contracts"].median(),
    "Egypt TMGH\nDec-26": e.loc[e["contract_code"] == "TMGHFDEC26", "volume_contracts"].median(),
})
fig, ax = plt.subplots(figsize=FIGSIZE)
ax.bar(range(len(liq_cmp)), liq_cmp.values, color=[BLUE, BLUE, ORANGE, ORANGE, ORANGE], width=0.6)
ax.set_yscale("log")
for i, v in enumerate(liq_cmp.values):
    ax.text(i, v * 1.25, f"{v:,.0f}", ha="center", va="bottom", fontsize=12, color=INK)
ax.set_xticks(range(len(liq_cmp)))
ax.set_xticklabels(liq_cmp.index, fontsize=10)
ax.set_ylim(1, liq_cmp.max() * 8)
ax.set_ylabel("median contracts per day (log scale)")
ax.set_title("Liquidity gap: Turkey's first year already traded ~10,000x more than EGX today")
save(fig, "fig10_liquidity_turkey_vs_egypt")
S["liquidity_compare"] = {k.replace("\n", " "): float(v) for k, v in liq_cmp.items()}

# ------------------------------------------------- similarity table numbers
def ann_vol(close):
    r = np.log(close).diff().dropna()
    return float(r.std() * np.sqrt(250) * 100)


eg30 = sp[sp["symbol"] == "EGX30"].sort_values("date")
egf = e[e["contract_code"] == "EGX30FDEC26"]
S["similarity"] = {
    "Turkey first 12m": {
        "median_contracts_day": float(tf["volume_contracts"].median()),
        "median_trades_day": float(tf["trades"].median()),
        "mean_abs_mispricing": round(tf["mispricing_pct"].abs().mean(), 2),
        "mean_mispricing": round(tf["mispricing_pct"].mean(), 2),
        "spot_vol_ann_pct": round(float(tf["spot_vol_20d"].mean() * (100 if tf["spot_vol_20d"].mean() < 1 else 1)), 1),
        "rate_pct": round(100 * tf["risk_free_rate"].mean(), 1),
    },
    "Turkey 2024-26": {
        "median_contracts_day": float(tr_recent["volume_contracts"].median()),
        "median_trades_day": float(tr_recent["trades"].median()),
        "mean_abs_mispricing": round(tr_recent["mispricing_pct"].abs().mean(), 2),
        "mean_mispricing": round(tr_recent["mispricing_pct"].mean(), 2),
        "spot_vol_ann_pct": round(float(tr_recent["spot_vol_20d"].mean() * (100 if tr_recent["spot_vol_20d"].mean() < 1 else 1)), 1),
        "rate_pct": round(100 * tr_recent["risk_free_rate"].mean(), 1),
    },
    "Egypt EGX30 Dec-26 (21 days)": {
        "median_contracts_day": float(egf["volume_contracts"].median()),
        "median_trades_day": float(egf["trades"].median()),
        "mean_abs_mispricing": round(egf["mispricing_pct"].abs().mean(), 2),
        "mean_mispricing": round(egf["mispricing_pct"].mean(), 2),
        "spot_vol_ann_pct": round(ann_vol(eg30["close"]), 1),
        "rate_pct": round(100 * r_eg, 1),
    },
}

(OUT / "eda_summary.json").write_text(json.dumps(S, indent=2, default=str), encoding="utf-8")
with open(OUT / "eda_summary.txt", "w", encoding="utf-8") as f:
    f.write(json.dumps(S, indent=2, default=str))
print(json.dumps(S, indent=2, default=str))
