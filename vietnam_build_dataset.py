"""
Final dataset for the Vietnam (HNX) VN30 index futures, the transfer-test market.

Reads vietnam_model_inputs.csv (written by vietnam_downloader.py) and adds the
mispricing target and model features with exactly the same code as Turkey
(add_target / add_features from turkey_build_dataset.py).

    python vietnam_build_dataset.py

Fair value: F* = S * (1 + r * T / 365), r = HNX government zero rate matched to
days to expiry. VN30 is a price index and no dividends are subtracted, as for
Turkey, so mispricing is biased a little negative in the dividend season.

Split: the first FINETUNE_DAYS trading days after launch (10 Aug 2017) are
"finetune" (they play the role of Egypt's short history), the rest is "test".

Writes vietnam_final_dataset.csv/.xlsx, vietnam_dataset_summary.txt and two charts.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from turkey_build_dataset import COLS, OUTLIER_PCT, add_features, add_target

HERE = Path(__file__).resolve().parent
SRC = HERE / "vietnam_model_inputs.csv"
SPOT = HERE / "vietnam_vn30_spot.csv"
OUT = "vietnam_final_dataset"
FINETUNE_DAYS = 25           # about as much history as Egypt has


def load():
    m = pd.read_csv(SRC, parse_dates=["trade_date", "expiry_date"])
    m = m[(m["underlying"] == "VN30") & m["usable_for_training"]].copy()
    return m.sort_values(["trade_date", "expiry_date"]).reset_index(drop=True)


def spot_features_from_index(m):
    """Recompute the spot features from the full VN30 series, which starts before the
    futures launch, so the first futures days are not lost to the 20-day window."""
    s = pd.read_csv(SPOT, parse_dates=["trade_date"]).set_index("trade_date")["spot_close"]
    r = np.log(s).diff()
    f = pd.DataFrame({"spot_ret_1d": r, "spot_ret_5d": np.log(s).diff(5),
                      "spot_vol_20d": r.rolling(20).std() * np.sqrt(252)})
    m = m.drop(columns=f.columns)
    return m.merge(f, left_on="trade_date", right_index=True, how="left")


def add_split(m):
    days = np.sort(m["trade_date"].unique())
    m["day_index"] = m["trade_date"].map({d: i + 1 for i, d in enumerate(days)})
    m["split"] = np.where(m["day_index"] <= FINETUNE_DAYS, "finetune", "test")
    m["train_ready"] = (~m["outlier"] & m["mispricing_next"].notna()
                        & m["mispricing_lag1"].notna() & m["spot_vol_20d"].notna())
    return m


def summary(m):
    L = []
    p = L.append
    p(f"VN30 futures final dataset: {len(m):,} contract-days, "
      f"{m['trade_date'].min():%Y-%m-%d} to {m['trade_date'].max():%Y-%m-%d}, "
      f"{m['trade_date'].nunique():,} trading days, {m['contract_code'].nunique()} contracts")
    p(f"Train-ready rows: {m['train_ready'].sum():,}  (outliers |mispricing| > {OUTLIER_PCT:g}%: "
      f"{m['outlier'].sum()})")
    for name in ("finetune", "test"):
        d = m[m["split"] == name]
        p(f"  {name:<9} {len(d):>6,} / {d['train_ready'].sum():>6,} / {d['trade_date'].nunique():>5,} days"
          f"   {d['trade_date'].min():%Y-%m-%d} to {d['trade_date'].max():%Y-%m-%d}" if len(d) else f"  {name}: none")
    f = m[m["contract_rank"] == 1]
    p("Front contract mispricing (% of fair value):")
    p(f"  mean {f['mispricing_pct'].mean():.3f}, median {f['mispricing_pct'].median():.3f}, "
      f"std {f['mispricing_pct'].std():.3f}, mean |x| {f['mispricing_pct'].abs().mean():.3f}")
    p("Front contract mispricing by year (mean / mean |x| / days):")
    for y, d in f.groupby(f["trade_date"].dt.year):
        p(f"  {y}: {d['mispricing_pct'].mean():>7.3f} / {d['mispricing_pct'].abs().mean():>6.3f} / {len(d):>4}")
    p("Mispricing by contract rank (mean / mean |x| / median days to expiry / median volume):")
    for k, d in m.groupby("contract_rank"):
        p(f"  rank {k}: {d['mispricing_pct'].mean():>7.3f} / {d['mispricing_pct'].abs().mean():>6.3f} / "
          f"{d['days_to_expiry'].median():>4.0f} / {d['volume_contracts'].median():>8,.0f}")
    p("Day-to-day persistence (corr of mispricing with next day's, same contract): "
      f"{m[['mispricing_pct', 'mispricing_next']].dropna().corr().iloc[0, 1]:.3f}")
    p("Rows per contract rank: " + ", ".join(f"{k}: {v:,}" for k, v in m["contract_rank"].value_counts().sort_index().items()))
    p("Rate source: " + ", ".join(f"{k}: {v:,}" for k, v in m["rate_source"].value_counts().items()))
    text = "\n".join(L)
    (HERE / "vietnam_dataset_summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


def charts(m):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid, blue = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": grid, "axes.labelcolor": ink2,
                         "xtick.color": ink2, "ytick.color": ink2, "axes.titlecolor": ink})
    f = m[(m["contract_rank"] == 1) & ~m["outlier"]].set_index("trade_date")["mispricing_pct"]

    fig, ax = plt.subplots(figsize=(11, 4.5), dpi=150)
    ax.plot(f.index, f.values, color=blue, lw=0.6, alpha=0.35)
    ax.plot(f.index, f.rolling(20).mean(), color=blue, lw=2)
    ax.axhline(0, color=ink2, lw=1)
    ax.set_title("VN30 front-month futures mispricing, % of fair value (daily, 20-day average bold)",
                 loc="left", fontsize=12)
    ax.set_ylabel("mispricing (%)")
    ax.grid(axis="y", color=grid, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(HERE / "vietnam_mispricing_timeseries.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    ax.hist(f.values, bins=80, color=blue, edgecolor="#fcfcfb", linewidth=0.5)
    ax.axvline(0, color=ink2, lw=1)
    ax.set_title("Distribution of VN30 front-month mispricing (%)", loc="left", fontsize=12)
    ax.set_xlabel("mispricing (%)")
    ax.set_ylabel("trading days")
    ax.grid(axis="y", color=grid, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(HERE / "vietnam_mispricing_hist.png")
    plt.close(fig)


def main():
    m = add_split(spot_features_from_index(add_features(add_target(load()))))
    m = m[COLS].sort_values(["trade_date", "contract_rank"]).reset_index(drop=True)
    m.to_csv(HERE / f"{OUT}.csv", index=False, date_format="%Y-%m-%d")
    with pd.ExcelWriter(HERE / f"{OUT}.xlsx", engine="openpyxl", datetime_format="YYYY-MM-DD") as xw:
        m.to_excel(xw, index=False, sheet_name="vn30")
        xw.sheets["vn30"].freeze_panes = "A2"
    summary(m)
    charts(m)


if __name__ == "__main__":
    main()
