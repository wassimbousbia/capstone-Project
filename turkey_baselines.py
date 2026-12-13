"""
Turkey baselines: how predictable is BIST 30 futures mispricing in the source market?

Trains on the dataset's own time splits (train Aug 2013 - Dec 2022, validation 2023,
test Jan 2024 - Nov 2026) and evaluates on validation and test.

    python turkey_baselines.py

Target: mispricing_change_next (as in transfer_experiment.py); persistence predicts 0.

Models:
  persistence          no change
  AR(1)                linear in today's mispricing only (mean reversion)
  ridge shared         ridge on the features that exist in Turkey, Vietnam and Egypt
  ridge + OI           shared features plus open interest and trade count (Turkey only)
  MLP shared / + OI    2 hidden layers, numpy, 5-seed ensemble

Ridge lambda is picked on validation, then refit on train + validation for the test
score. The MLP trains on train with early stopping on validation (no refit).

Writes turkey_baselines_results.csv, turkey_baselines_results.txt and turkey_baselines.png.
"""

import math

import numpy as np
import pandas as pd

from transfer_experiment import (
    FEATURES, HERE, LAMBDAS, SEEDS, TARGET, TURKEY, MLP, Scaler, ens_pred, load,
    ridge_fit, ridge_pred, score, train_mlp,
)

OI_FEATURES = FEATURES + ["log_open_interest", "oi_change_rel", "log_trades"]
SETS = {"shared": FEATURES, "+ OI": OI_FEATURES}


def prepare():
    m = load(TURKEY, "Turkey")
    prev_oi = np.exp(m["log_open_interest"]) - m["oi_change"].fillna(0)
    m["oi_change_rel"] = (m["oi_change"] / prev_oi.where(prev_oi > 0)).fillna(0)
    m["log_trades"] = np.log1p(m["trades"])
    m["log_open_interest"] = m["log_open_interest"].fillna(m["log_open_interest"].median())
    return {s: m[m["split"] == s].reset_index(drop=True) for s in ["train", "validation", "test"]}


def mae(ev, pred):
    return float(np.mean(np.abs(pred - ev[TARGET].to_numpy())))


def run():
    sp = prepare()
    tr, va, te = sp["train"], sp["validation"], sp["test"]
    trva = pd.concat([tr, va], ignore_index=True)
    results, coefs = [], {}

    def add(model, feats, preds, **extra):
        for name, ev in [("validation", va), ("test", te)]:
            y = ev[TARGET].to_numpy()
            r, _ = score(ev, preds[name], y ** 2)
            results.append({"split": name, "model": model, "features": feats,
                            "mae": mae(ev, preds[name]), **r, **extra})

    add("persistence", "-", {"validation": np.zeros(len(va)), "test": np.zeros(len(te))})

    # AR(1): OLS of the change on today's level (lambda ~ 0)
    cols = ["mispricing_pct"]
    w = ridge_fit(tr[cols].to_numpy(), tr[TARGET].to_numpy(), 1e-8)
    w2 = ridge_fit(trva[cols].to_numpy(), trva[TARGET].to_numpy(), 1e-8)
    add("AR(1)", "mispricing_pct", {"validation": ridge_pred(w, va[cols].to_numpy()),
                                    "test": ridge_pred(w2, te[cols].to_numpy())},
        phi=1 + w2[1], half_life=math.log(0.5) / math.log(1 + w2[1]))

    for sname, cols in SETS.items():
        # ridge: lambda on validation, refit on train + validation for test
        sc = Scaler(tr[cols].to_numpy())
        X, y = sc(tr[cols].to_numpy()), tr[TARGET].to_numpy()
        Xv, yv = sc(va[cols].to_numpy()), va[TARGET].to_numpy()
        lam = min(LAMBDAS, key=lambda l: np.mean((ridge_pred(ridge_fit(X, y, l), Xv) - yv) ** 2))
        w = ridge_fit(X, y, lam)
        sc2 = Scaler(trva[cols].to_numpy())
        w2 = ridge_fit(sc2(trva[cols].to_numpy()), trva[TARGET].to_numpy(), lam)
        coefs[sname] = pd.Series(w2[1:], index=cols)
        add("ridge", sname, {"validation": ridge_pred(w, Xv),
                             "test": ridge_pred(w2, sc2(te[cols].to_numpy()))}, lam=lam)

        # MLP: train on train, early stopping on validation
        nets = [train_mlp(MLP(X.shape[1], seed=s), X, y, Xv, yv, seed=s) for s in SEEDS]
        add("MLP", sname, {"validation": ens_pred(nets, Xv),
                           "test": ens_pred(nets, sc(te[cols].to_numpy()))})
        print(f"feature set {sname} done")

    return pd.DataFrame(results), coefs, sp


def report(df, coefs, sp):
    L = []
    p = L.append
    p("Turkey baselines: BIST 30 index futures, next-day change in mispricing")
    for s, g in sp.items():
        p(f"  {s:<11}{len(g):>6,} contract-days  {g.trade_date.min():%Y-%m-%d} to {g.trade_date.max():%Y-%m-%d}")
    p(f"Target: {TARGET} (percentage points); persistence predicts 0.")
    p("r2 = 1 - SSE / SSE(persistence): above 0 beats doing nothing. hit = direction of change right")
    p("(days with |change| > 0.01 pp). p_pers = Diebold-Mariano p-value vs persistence.\n")
    for split, g in df.groupby("split", sort=False):
        p(f"=== {split}")
        p(f"  {'model':<13}{'features':<16}{'rmse':>8}{'mae':>8}{'front':>8}{'r2':>8}{'hit':>7}{'p_pers':>8}")
        for _, r in g.iterrows():
            pv = "" if r.model == "persistence" else f"{r.p_vs_persistence:>8.3f}"
            p(f"  {r.model:<13}{r.features:<16}{r.rmse:>8.4f}{r.mae:>8.4f}{r.rmse_front:>8.4f}"
              f"{r.r2_vs_persistence:>8.3f}{r.direction_hit:>7.3f}{pv}")
        p("")
    ar = df[(df.model == "AR(1)") & (df.split == "test")].iloc[0]
    p(f"AR(1) on train + validation: phi = {ar.phi:.3f}, half-life = {ar.half_life:.1f} trading days\n")
    p("Ridge coefficients (train + validation, standardised features; pp per 1 sd):")
    c = pd.DataFrame(coefs)
    for f, r in c.iterrows():
        p(f"  {f:<22}" + "".join("" if pd.isna(v) else f"{v:>9.4f}" for v in r))
    text = "\n".join(L)
    (HERE / "turkey_baselines_results.txt").write_text(text, encoding="utf-8")
    print(text)


def chart(df, path=HERE / "turkey_baselines.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid = "#0b0b0b", "#52514e", "#e4e3df"
    colors = {"validation": "#94a3b8", "test": "#2a78d6"}
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": grid, "axes.labelcolor": ink2,
                         "xtick.color": ink2, "ytick.color": ink2, "axes.titlecolor": ink})
    g = df[df.model != "persistence"].copy()
    g["label"] = g.model + np.where(g.features.isin(SETS), " " + g.features, "")
    labels = list(dict.fromkeys(g.label))
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=150)
    for i, (split, c) in enumerate(colors.items()):
        s = g[g.split == split].set_index("label").loc[labels]
        ax.bar(x + (i - 0.5) * 0.38, s.r2_vs_persistence, 0.36, color=c,
               label=f"{split} ({'2023' if split == 'validation' else '2024-26'})")
    ax.axhline(0, color=ink2, lw=1)
    ax.set_xticks(x, labels)
    ax.set_ylabel("R² vs persistence (above 0 = beats doing nothing)")
    ax.set_title("Turkey: predicting tomorrow's change in BIST 30 futures mispricing", loc="left", fontsize=12)
    ax.grid(axis="y", color=grid, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    df, coefs, sp = run()
    df.to_csv(HERE / "turkey_baselines_results.csv", index=False)
    report(df, coefs, sp)
    chart(df)


if __name__ == "__main__":
    main()
