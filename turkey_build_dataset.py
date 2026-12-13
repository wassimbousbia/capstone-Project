"""
Final training dataset for the Turkey (source market) BIST 30 index futures.

Reads turkey_model_inputs.csv (written by turkey_downloader.py) and adds the
mispricing target and model features. One row per contract per trading day.

    python turkey_build_dataset.py

Fair value uses cost of carry with simple interest (ACT/365, the Turkish money
market convention):  F* = S * (1 + r * T / 365).
BIST 30 is a price index and no dividend yield is subtracted, so fair value is
slightly too high and measured mispricing is biased a little negative,
mostly around the April-June dividend season.

Writes turkey_final_dataset.csv/.xlsx, turkey_dataset_summary.txt and two charts.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE / "turkey_model_inputs.csv"
OUT = "turkey_final_dataset"
OUTLIER_PCT = 10.0           # |mispricing| above this is flagged and left out of training
SPLITS = [("train", "2022-12-31"), ("validation", "2023-12-31"), ("test", "2100-01-01")]


def load():
    m = pd.read_csv(SRC, parse_dates=["trade_date", "expiry_date"])
    m = m[(m["underlying"] == "XU030") & m["usable_for_training"]].copy()
    return m.sort_values(["trade_date", "expiry_date"]).reset_index(drop=True)


def add_target(m):
    t = m["days_to_expiry"]
    m["fair_value"] = m["spot_close"] * (1 + m["risk_free_rate"] * t / 365)
    m["mispricing_pct"] = (m["settlement_price"] / m["fair_value"] - 1) * 100
    m["mispricing_pa"] = m["implied_carry_pa"] - m["risk_free_rate"]   # annualised, in decimals
    m["outlier"] = m["mispricing_pct"].abs() > OUTLIER_PCT
    # 1 = nearest expiry that day, 2 = next, ...
    m["contract_rank"] = m.groupby("trade_date")["expiry_date"].rank(method="dense").astype(int)
    return m


def add_features(m):
    # spot features, computed once per day, on the raw index level: spot_close is on the
    # futures' scale, which jumps x10 at the 27 Jul 2020 BIST 30 rescaling
    d = m.drop_duplicates("trade_date").set_index("trade_date")
    s = d["spot_close"] / d["scale_factor"]
    r = np.log(s).diff()
    spot = pd.DataFrame({
        "spot_ret_1d": r,
        "spot_ret_5d": np.log(s).diff(5),
        "spot_vol_20d": r.rolling(20).std() * np.sqrt(252),
    })
    m = m.merge(spot, left_on="trade_date", right_index=True, how="left")

    g = m.groupby("contract_code")
    m["log_volume"] = np.log1p(m["volume_contracts"])
    m["log_open_interest"] = np.log1p(m["open_interest"])
    m["oi_change"] = g["open_interest"].diff()
    m["rate_change_5d"] = g["risk_free_rate"].diff(5)
    m["mispricing_lag1"] = g["mispricing_pct"].shift(1)
    m["mispricing_lag5_mean"] = g["mispricing_pct"].transform(lambda x: x.shift(1).rolling(5).mean())
    # targets: same contract, next trading day it has a row
    m["mispricing_next"] = g["mispricing_pct"].shift(-1)
    m["mispricing_change_next"] = m["mispricing_next"] - m["mispricing_pct"]
    return m


def add_split(m):
    m["split"] = ""
    lo = pd.Timestamp.min
    for name, hi in SPLITS:
        hi = pd.Timestamp(hi)
        m.loc[(m["trade_date"] > lo) & (m["trade_date"] <= hi), "split"] = name
        lo = hi
    m["train_ready"] = (~m["outlier"] & m["mispricing_next"].notna()
                        & m["mispricing_lag1"].notna() & m["spot_vol_20d"].notna())
    return m


COLS = [
    "trade_date", "split", "train_ready", "contract_code", "contract_rank", "expiry_date",
    "days_to_expiry", "settlement_price", "spot_close", "risk_free_rate", "rate_source",
    "fair_value", "mispricing_pct", "mispricing_pa", "outlier",
    "volume_contracts", "trades", "open_interest", "log_volume", "log_open_interest", "oi_change",
    "spot_ret_1d", "spot_ret_5d", "spot_vol_20d", "rate_change_5d",
    "mispricing_lag1", "mispricing_lag5_mean",
    "mispricing_next", "mispricing_change_next",
]


def summary(m):
    L = []
    p = L.append
    p(f"BIST 30 futures final dataset: {len(m):,} contract-days, "
      f"{m['trade_date'].min():%Y-%m-%d} to {m['trade_date'].max():%Y-%m-%d}, "
      f"{m['trade_date'].nunique():,} trading days, {m['contract_code'].nunique()} contracts")
    p(f"Train-ready rows: {m['train_ready'].sum():,}  (outliers |mispricing| > {OUTLIER_PCT:g}%: "
      f"{m['outlier'].sum()})")
    p("Rows per split (all / train-ready / trading days):")
    for name, _ in SPLITS:
        d = m[m["split"] == name]
        p(f"  {name:<10} {len(d):>6,} / {d['train_ready'].sum():>6,} / {d['trade_date'].nunique():>5,}"
          f"   {d['trade_date'].min():%Y-%m-%d} to {d['trade_date'].max():%Y-%m-%d}" if len(d) else f"  {name}: none")
    f = m[m["contract_rank"] == 1]
    p("Front contract mispricing (% of fair value):")
    p(f"  mean {f['mispricing_pct'].mean():.3f}, median {f['mispricing_pct'].median():.3f}, "
      f"std {f['mispricing_pct'].std():.3f}, mean |x| {f['mispricing_pct'].abs().mean():.3f}")
    p("Front contract mispricing by year (mean / mean |x| / days):")
    for y, d in f.groupby(f["trade_date"].dt.year):
        p(f"  {y}: {d['mispricing_pct'].mean():>7.3f} / {d['mispricing_pct'].abs().mean():>6.3f} / {len(d):>4}")
    p("Rows per contract rank: " + ", ".join(f"{k}: {v:,}" for k, v in m["contract_rank"].value_counts().sort_index().items()))
    p("Rate source: " + ", ".join(f"{k}: {v:,}" for k, v in m["rate_source"].value_counts().items()))
    text = "\n".join(L)
    (HERE / "turkey_dataset_summary.txt").write_text(text + "\n", encoding="utf-8")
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
    ax.set_title("BIST 30 front-month futures mispricing, % of fair value (daily, 20-day average bold)",
                 loc="left", fontsize=12)
    ax.set_ylabel("mispricing (%)")
    ax.grid(axis="y", color=grid, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(HERE / "turkey_mispricing_timeseries.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    ax.hist(f.values, bins=80, color=blue, edgecolor="#fcfcfb", linewidth=0.5)
    ax.axvline(0, color=ink2, lw=1)
    ax.set_title("Distribution of front-month mispricing (%)", loc="left", fontsize=12)
    ax.set_xlabel("mispricing (%)")
    ax.set_ylabel("trading days")
    ax.grid(axis="y", color=grid, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(HERE / "turkey_mispricing_hist.png")
    plt.close(fig)


def main():
    m = add_split(add_features(add_target(load())))
    m = m[COLS].sort_values(["trade_date", "contract_rank"]).reset_index(drop=True)
    m.to_csv(HERE / f"{OUT}.csv", index=False, date_format="%Y-%m-%d")
    with pd.ExcelWriter(HERE / f"{OUT}.xlsx", engine="openpyxl", datetime_format="YYYY-MM-DD") as xw:
        m.to_excel(xw, index=False, sheet_name="bist30")
        xw.sheets["bist30"].freeze_panes = "A2"
    summary(m)
    charts(m)


if __name__ == "__main__":
    main()
