"""
Transfer test: train on Turkey (BIST 30 futures), test on Vietnam (VN30 futures).

Vietnam plays the role of Egypt: a model may only use Vietnam's first N trading
days after the futures launch (10 Aug 2017), then it is evaluated on later days
it has never seen. If Turkey -> Vietnam transfer beats both "do nothing"
(persistence) and a model trained on the N Vietnam days alone, the method is
worth applying to Egypt.

    python transfer_experiment.py

Target: mispricing_change_next (tomorrow's mispricing minus today's, same contract);
persistence predicts 0. Features exist in all three markets (no open interest, no
trade count, which Egypt or Vietnam lack) and are scale-free.

Models (ridge = closed-form linear; MLP = 2 hidden layers, numpy, 5-seed ensemble):
  persistence          no change
  TR zero-shot         trained on Turkey only, applied to Vietnam unchanged
  VN only (N)          trained on Vietnam's first N days only
  TR->VN (N)           Turkey model adapted on the N days (ridge shrunk towards the
                       Turkey weights; MLP fine-tuned with an L2 pull to them)
  VN oracle            trained on all Vietnam days before the late window (upper bound)

Turkey source: "pre-launch" = Turkey data before 10 Aug 2017 (what was really
available at Vietnam's launch); "full" = all Turkey rows, as a sensitivity check.

Writes transfer_results.csv, transfer_results.txt and transfer_learning_curve.png.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TURKEY = HERE / "turkey_final_dataset.csv"
VIETNAM = HERE / "vietnam_final_dataset.csv"
LAUNCH = pd.Timestamp("2017-08-10")

FEATURES = [
    "mispricing_pct", "mispricing_lag1", "mispricing_lag5_mean", "dte_years", "rank_c",
    "spot_ret_1d", "spot_ret_5d", "spot_vol_20d", "rate_change_5d_pp",
    "vol_rel_front", "front_vol_surprise",
]
TARGET = "mispricing_change_next"
N_DAYS = [10, 25, 50, 100]
WINDOWS = {"early": (101, 350), "late": (351, 10**6)}   # Vietnam trading-day index, inclusive
LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1, 1, 10]
SEEDS = range(5)


# ---------------------------------------------------------------- data

def load(path, market):
    m = pd.read_csv(path, parse_dates=["trade_date", "expiry_date"])
    days = np.sort(m["trade_date"].unique())
    m["day_index"] = m["trade_date"].map({d: i + 1 for i, d in enumerate(days)})
    # volume relative to the same day's front contract, and the front contract
    # relative to its own past 20 days: scale-free across markets
    front = m[m["contract_rank"] == 1].groupby("trade_date")["log_volume"].first().sort_index()
    m["vol_rel_front"] = m["log_volume"] - m["trade_date"].map(front)
    surprise = front - front.rolling(20, min_periods=1).mean().shift(1)
    m["front_vol_surprise"] = m["trade_date"].map(surprise)
    m["dte_years"] = m["days_to_expiry"] / 365
    m["rank_c"] = m["contract_rank"].clip(upper=4)
    m["rate_change_5d_pp"] = m["rate_change_5d"] * 100
    m["mispricing_lag5_mean"] = m["mispricing_lag5_mean"].fillna(m["mispricing_lag1"])
    m[["vol_rel_front", "front_vol_surprise", "rate_change_5d_pp"]] = \
        m[["vol_rel_front", "front_vol_surprise", "rate_change_5d_pp"]].fillna(0)
    m = m[m["train_ready"]].dropna(subset=FEATURES + [TARGET]).copy()
    m["market"] = market
    return m.reset_index(drop=True)


class Scaler:
    def __init__(self, X):
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-9

    def __call__(self, X):
        return np.clip((X - self.mu) / self.sd, -5, 5)


# ---------------------------------------------------------------- ridge

def ridge_fit(X, y, lam, w0=None):
    """min |y - b - Xw|^2 + lam * n * |w - w0|^2 (intercept not penalised)."""
    Xa = np.c_[np.ones(len(X)), X]
    P = lam * len(X) * np.eye(Xa.shape[1])
    P[0, 0] = 0
    w0 = np.zeros(Xa.shape[1]) if w0 is None else w0
    return np.linalg.solve(Xa.T @ Xa + P, Xa.T @ y + P @ w0)


def ridge_pred(w, X):
    return w[0] + X @ w[1:]


def day_folds(days, k=5):
    for block in np.array_split(np.unique(days), min(k, len(np.unique(days)))):
        yield np.isin(days, block)


def ridge_cv(X, y, days, w0=None):
    """Pick lambda by blocked cross-validation over days, then refit on everything."""
    best = None
    for lam in LAMBDAS:
        sse = 0.0
        for te in day_folds(days):
            w = ridge_fit(X[~te], y[~te], lam, w0)
            sse += ((ridge_pred(w, X[te]) - y[te]) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, lam)
    return ridge_fit(X, y, best[1], w0), best[1]


# ---------------------------------------------------------------- MLP (numpy)

class MLP:
    def __init__(self, d, hidden=(32, 16), seed=0):
        rng = np.random.default_rng(seed)
        sizes = [d, *hidden, 1]
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]

    def params(self):
        return self.W + self.b

    def set_params(self, ps):
        k = len(self.W)
        self.W, self.b = [p.copy() for p in ps[:k]], [p.copy() for p in ps[k:]]

    def forward(self, X):
        acts = [X]
        h = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W + b
            if i < len(self.W) - 1:
                h = np.maximum(h, 0)
            acts.append(h)
        return h[:, 0], acts

    def predict(self, X):
        return self.forward(X)[0]

    def grads(self, X, y):
        out, acts = self.forward(X)
        g = (2 * (out - y) / len(y))[:, None]
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        for i in reversed(range(len(self.W))):
            gW[i] = acts[i].T @ g
            gb[i] = g.sum(0)
            if i > 0:
                g = (g @ self.W[i].T) * (acts[i] > 0)
        return gW + gb


def train_mlp(net, X, y, Xv, yv, lr=1e-3, wd=1e-4, anchor=None, l2sp=0.0,
              epochs=300, batch=256, patience=25, seed=0):
    """Adam with early stopping on (Xv, yv); keeps the best weights, including the start."""
    rng = np.random.default_rng(seed)
    nW = len(net.W)
    mom = [np.zeros_like(p) for p in net.params()]
    vel = [np.zeros_like(p) for p in net.params()]
    best = (np.mean((net.predict(Xv) - yv) ** 2), [p.copy() for p in net.params()])
    t, wait = 0, 0
    for _ in range(epochs):
        perm = rng.permutation(len(X))
        for s in range(0, len(X), batch):
            idx = perm[s:s + batch]
            gs = net.grads(X[idx], y[idx])
            ps = net.params()
            t += 1
            new = []
            for j, (p, g) in enumerate(zip(ps, gs)):
                if j < nW:
                    g = g + wd * p
                if anchor is not None:
                    g = g + l2sp * (p - anchor[j])
                mom[j] = 0.9 * mom[j] + 0.1 * g
                vel[j] = 0.999 * vel[j] + 0.001 * g * g
                mh, vh = mom[j] / (1 - 0.9 ** t), vel[j] / (1 - 0.999 ** t)
                new.append(p - lr * mh / (np.sqrt(vh) + 1e-8))
            net.set_params(new)
        loss = np.mean((net.predict(Xv) - yv) ** 2)
        if loss < best[0] - 1e-9:
            best, wait = (loss, [p.copy() for p in net.params()]), 0
        else:
            wait += 1
            if wait >= patience:
                break
    net.set_params(best[1])
    return net


def holdout(days, frac=0.2):
    """Last frac of the days (at least one day) as the early-stopping set."""
    u = np.unique(days)
    cut = u[max(1, int(round(len(u) * (1 - frac)))) - 1]
    return days > cut


def mlp_ensemble(X, y, days, start=None, **kw):
    va = holdout(days)
    nets = []
    for s in SEEDS:
        net = MLP(X.shape[1], seed=s)
        if start is not None:
            net.set_params(start[s].params())
            kw = {**kw, "anchor": [p.copy() for p in start[s].params()]}
        nets.append(train_mlp(net, X[~va], y[~va], X[va], y[va], seed=s, **kw))
    return nets


def ens_pred(nets, X):
    return np.mean([n.predict(X) for n in nets], axis=0)


# ---------------------------------------------------------------- evaluation

def dm_test(loss_a, loss_b, dates, lag=5):
    """Diebold-Mariano on daily mean loss differences (Newey-West). stat < 0: a better."""
    d = pd.Series(loss_a - loss_b).groupby(np.asarray(dates)).mean().to_numpy()
    n = len(d)
    u = d - d.mean()
    s = u @ u / n
    for k in range(1, lag + 1):
        s += 2 * (1 - k / (lag + 1)) * (u[k:] @ u[:-k]) / n
    stat = d.mean() / math.sqrt(s / n)
    return stat, math.erfc(abs(stat) / math.sqrt(2))


def score(ev, pred, base_loss, ref_loss=None):
    y = ev[TARGET].to_numpy()
    loss = (pred - y) ** 2
    front = ev["contract_rank"].to_numpy() == 1
    moved = np.abs(y) > 0.01
    r = {
        "rows": len(ev),
        "rmse": math.sqrt(loss.mean()),
        "rmse_front": math.sqrt(loss[front].mean()),
        "r2_vs_persistence": 1 - loss.sum() / base_loss.sum(),
        "direction_hit": np.mean(np.sign(pred[moved]) == np.sign(y[moved])),
    }
    r["dm_vs_persistence"], r["p_vs_persistence"] = dm_test(loss, base_loss, ev["trade_date"])
    if ref_loss is not None:
        r["dm_vs_vn_only"], r["p_vs_vn_only"] = dm_test(loss, ref_loss, ev["trade_date"])
    return r, loss


def run():
    tr_all = load(TURKEY, "Turkey")
    vn = load(VIETNAM, "Vietnam")
    sources = {"pre-launch": tr_all[tr_all["trade_date"] < LAUNCH], "full": tr_all}
    results = []

    for wname, (lo, hi) in WINDOWS.items():
        ev = vn[(vn["day_index"] >= lo) & (vn["day_index"] <= hi)]
        Xe_raw, ye = ev[FEATURES].to_numpy(), ev[TARGET].to_numpy()
        base_loss = ye ** 2
        res = lambda **k: results.append({"window": wname, "eval_from": ev["trade_date"].min().date(),
                                          "eval_to": ev["trade_date"].max().date(), **k})
        r, _ = score(ev, np.zeros(len(ev)), base_loss)
        res(source="-", n_days=0, model="persistence", **r)

        vn_only = {}
        for n in N_DAYS:
            if n >= lo:
                continue
            ft = vn[vn["day_index"] <= n]
            X, y, d = ft[FEATURES].to_numpy(), ft[TARGET].to_numpy(), ft["day_index"].to_numpy()
            sc = Scaler(X)
            w, lam = ridge_cv(sc(X), y, d)
            r, loss = score(ev, ridge_pred(w, sc(Xe_raw)), base_loss)
            vn_only[("ridge", n)] = loss
            res(source="-", n_days=n, model="VN only ridge", lam=lam, fit_rows=len(ft), **r)
            nets = mlp_ensemble(sc(X), y, d)
            r, loss = score(ev, ens_pred(nets, sc(Xe_raw)), base_loss)
            vn_only[("mlp", n)] = loss
            res(source="-", n_days=n, model="VN only MLP", fit_rows=len(ft), **r)

        for sname, tr in sources.items():
            X, y, d = tr[FEATURES].to_numpy(), tr[TARGET].to_numpy(), tr["day_index"].to_numpy()
            sc = Scaler(X)
            w_tr, lam = ridge_cv(sc(X), y, d)
            r, _ = score(ev, ridge_pred(w_tr, sc(Xe_raw)), base_loss)
            res(source=sname, n_days=0, model="TR zero-shot ridge", lam=lam, fit_rows=len(tr), **r)
            nets_tr = mlp_ensemble(sc(X), y, d)
            r, _ = score(ev, ens_pred(nets_tr, sc(Xe_raw)), base_loss)
            res(source=sname, n_days=0, model="TR zero-shot MLP", fit_rows=len(tr), **r)

            for n in N_DAYS:
                if n >= lo:
                    continue
                ft = vn[vn["day_index"] <= n]
                Xf, yf, df = sc(ft[FEATURES].to_numpy()), ft[TARGET].to_numpy(), ft["day_index"].to_numpy()
                w, lam = ridge_cv(Xf, yf, df, w0=w_tr)
                r, _ = score(ev, ridge_pred(w, sc(Xe_raw)), base_loss, vn_only[("ridge", n)])
                res(source=sname, n_days=n, model="TR->VN ridge", lam=lam, fit_rows=len(ft), **r)
                nets = mlp_ensemble(Xf, yf, df, start=nets_tr, lr=3e-4, l2sp=1e-2)
                r, _ = score(ev, ens_pred(nets, sc(Xe_raw)), base_loss, vn_only[("mlp", n)])
                res(source=sname, n_days=n, model="TR->VN MLP", fit_rows=len(ft), **r)

        if wname == "late":
            ft = vn[vn["day_index"] < lo]
            X, y, d = ft[FEATURES].to_numpy(), ft[TARGET].to_numpy(), ft["day_index"].to_numpy()
            sc = Scaler(X)
            w, lam = ridge_cv(sc(X), y, d)
            r, _ = score(ev, ridge_pred(w, sc(Xe_raw)), base_loss)
            res(source="-", n_days=lo - 1, model="VN oracle ridge", lam=lam, fit_rows=len(ft), **r)
            r, _ = score(ev, ens_pred(mlp_ensemble(sc(X), y, d), sc(Xe_raw)), base_loss)
            res(source="-", n_days=lo - 1, model="VN oracle MLP", fit_rows=len(ft), **r)
        print(f"window {wname} done")

    return pd.DataFrame(results), tr_all, vn


# ---------------------------------------------------------------- output

def report(df, tr, vn):
    L = []
    p = L.append
    p("Transfer test: Turkey BIST 30 futures -> Vietnam VN30 futures")
    p(f"Turkey rows: {len(tr):,} ({tr.trade_date.min():%Y-%m-%d} to {tr.trade_date.max():%Y-%m-%d}); "
      f"pre-launch: {(tr.trade_date < LAUNCH).sum():,}")
    p(f"Vietnam rows: {len(vn):,} ({vn.trade_date.min():%Y-%m-%d} to {vn.trade_date.max():%Y-%m-%d})")
    p(f"Target: {TARGET}; features: {', '.join(FEATURES)}")
    p("r2 = 1 - SSE / SSE(persistence): above 0 beats doing nothing. hit = direction of change right.")
    p("p_pers / p_vn = Diebold-Mariano p-value vs persistence / vs VN-only with the same N days.\n")
    for w, g in df.groupby("window", sort=False):
        p(f"=== {w} window: {g.eval_from.iloc[0]} to {g.eval_to.iloc[0]}, {g.rows.iloc[0]:,} contract-days")
        p(f"  {'model':<20}{'source':<12}{'N':>4}{'rmse':>8}{'front':>8}{'r2':>8}{'hit':>7}{'p_pers':>8}{'p_vn':>8}")
        for _, r in g.iterrows():
            pv = r.get("p_vs_vn_only")
            p(f"  {r.model:<20}{r.source:<12}{r.n_days:>4}{r.rmse:>8.4f}{r.rmse_front:>8.4f}"
              f"{r.r2_vs_persistence:>8.3f}{r.direction_hit:>7.3f}{r.p_vs_persistence:>8.3f}"
              f"{'' if pd.isna(pv) else f'{pv:>8.3f}'}")
        p("")
    text = "\n".join(L)
    (HERE / "transfer_results.txt").write_text(text, encoding="utf-8")
    print(text)


def chart(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid = "#0b0b0b", "#52514e", "#e4e3df"
    colors = {"VN only": "#c2410c", "TR->VN": "#2a78d6", "TR zero-shot": "#15803d"}
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": grid, "axes.labelcolor": ink2,
                         "xtick.color": ink2, "ytick.color": ink2, "axes.titlecolor": ink})
    g = df[(df.window == "early") & df.source.isin(["-", "pre-launch"])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150, sharey=True)
    for ax, kind in zip(axes, ["ridge", "MLP"]):
        for name, c in colors.items():
            s = g[g.model == f"{name} {kind}"].sort_values("n_days")
            if name == "TR zero-shot":
                ax.axhline(s.r2_vs_persistence.iloc[0], color=c, lw=1.5, ls="--", label=name)
            else:
                ax.plot(s.n_days, s.r2_vs_persistence, "o-", color=c, lw=2, label=name)
        ax.axhline(0, color=ink2, lw=1)
        ax.set_title(f"{kind}: early window, Turkey pre-launch source", loc="left", fontsize=12)
        ax.set_xlabel("Vietnam trading days available for training")
        ax.set_xticks(N_DAYS)
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("R² vs persistence (above 0 = beats doing nothing)")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "transfer_learning_curve.png")
    plt.close(fig)


def main():
    global N_DAYS
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=N_DAYS,
                    help="Vietnam training days to test, e.g. --n 100")
    N_DAYS = ap.parse_args().n
    df, tr, vn = run()
    df.to_csv(HERE / "transfer_results.csv", index=False)
    report(df, tr, vn)
    chart(df)


if __name__ == "__main__":
    main()
