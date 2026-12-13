"""
Turkey sequence models: LSTM and GRU on the last SEQ_LEN days of each contract.

Same data, splits, target and scoring as turkey_baselines.py, so the results sit in
one table with persistence, AR(1), ridge and the MLP.

    python turkey_baselines.py      # first: writes turkey_baselines_results.csv
    python turkey_rnn.py

Input: for each contract-day, the features of that contract over its last SEQ_LEN
rows (earlier history, also from before the split, is allowed: it is the past).
Contracts with shorter history are left-padded with zeros (= the training mean
after scaling). Model: 1 recurrent layer (HIDDEN units) -> dropout -> linear.
Adam with weight decay, early stopping on validation (2023), 5-seed ensemble.
No refit on train + validation, as for the MLP.

Writes turkey_rnn_results.csv, turkey_models_results.txt and turkey_models.png
(all Turkey models together).
"""

import numpy as np
import pandas as pd
import torch
from torch import nn

from transfer_experiment import HERE, SEEDS, TARGET, Scaler, score
from turkey_baselines import SETS, chart, mae, prepare

SEQ_LEN = 20
HIDDEN = 32
DROPOUT = 0.2
torch.set_num_threads(4)


def sequences(m, cols, sc):
    """(rows, SEQ_LEN, features) array: each row's contract history, oldest first."""
    X = sc(m[cols].to_numpy()).astype(np.float32)
    out = np.zeros((len(m), SEQ_LEN, len(cols)), dtype=np.float32)
    dates = m["trade_date"].to_numpy()
    for idx in m.groupby("contract_code").indices.values():
        idx = idx[np.argsort(dates[idx], kind="stable")]
        for k, i in enumerate(idx):
            h = X[idx[max(0, k - SEQ_LEN + 1):k + 1]]
            out[i, SEQ_LEN - len(h):] = h
    return out


class SeqNet(nn.Module):
    def __init__(self, d, cell):
        super().__init__()
        self.rnn = {"LSTM": nn.LSTM, "GRU": nn.GRU}[cell](d, HIDDEN, batch_first=True)
        self.drop = nn.Dropout(DROPOUT)
        self.head = nn.Linear(HIDDEN, 1)

    def forward(self, x):
        h, _ = self.rnn(x)
        return self.head(self.drop(h[:, -1]))[:, 0]


def train(cell, X, y, Xv, yv, seed, lr=1e-3, wd=1e-4, epochs=200, batch=256, patience=20):
    torch.manual_seed(seed)
    net = SeqNet(X.shape[2], cell)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    X, y, Xv, yv = map(torch.from_numpy, (X, y.astype(np.float32), Xv, yv.astype(np.float32)))
    g = torch.Generator().manual_seed(seed)

    def val_loss():
        net.eval()
        with torch.no_grad():
            return float(((net(Xv) - yv) ** 2).mean())

    best, state, wait = val_loss(), {k: v.clone() for k, v in net.state_dict().items()}, 0
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(X), generator=g).split(batch):
            opt.zero_grad()
            ((net(X[idx]) - y[idx]) ** 2).mean().backward()
            opt.step()
        loss = val_loss()
        if loss < best - 1e-9:
            best, state, wait = loss, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(state)
    net.eval()
    return net


def predict(nets, X):
    with torch.no_grad():
        return np.mean([n(torch.from_numpy(X)).numpy() for n in nets], axis=0)


def run():
    sp = prepare()
    m = pd.concat([g.assign(split=s) for s, g in sp.items()], ignore_index=True)
    results = []
    for sname, cols in SETS.items():
        sc = Scaler(sp["train"][cols].to_numpy())
        S = sequences(m, cols, sc)
        part = {s: (m["split"] == s).to_numpy() for s in sp}
        y = m[TARGET].to_numpy()
        for cell in ["LSTM", "GRU"]:
            nets = [train(cell, S[part["train"]], y[part["train"]],
                          S[part["validation"]], y[part["validation"]], seed=s) for s in SEEDS]
            for split in ["validation", "test"]:
                ev = m[part[split]].reset_index(drop=True)
                pred = predict(nets, S[part[split]])
                r, _ = score(ev, pred, ev[TARGET].to_numpy() ** 2)
                results.append({"split": split, "model": cell, "features": sname,
                                "mae": mae(ev, pred), **r})
            print(f"{cell} {sname} done")
    return pd.DataFrame(results), sp


def report(df, sp):
    L = []
    p = L.append
    p("Turkey models: BIST 30 index futures, next-day change in mispricing")
    for s, g in sp.items():
        p(f"  {s:<11}{len(g):>6,} contract-days  {g.trade_date.min():%Y-%m-%d} to {g.trade_date.max():%Y-%m-%d}")
    p(f"Target: {TARGET} (percentage points); persistence predicts 0.")
    p(f"LSTM / GRU: last {SEQ_LEN} days of the contract, {HIDDEN} hidden units, 5-seed ensemble.")
    p("r2 = 1 - SSE / SSE(persistence): above 0 beats doing nothing. hit = direction of change right")
    p("(days with |change| > 0.01 pp). p_pers = Diebold-Mariano p-value vs persistence.\n")
    for split, g in df.groupby("split", sort=False, observed=True):
        p(f"=== {split}")
        p(f"  {'model':<13}{'features':<16}{'rmse':>8}{'mae':>8}{'front':>8}{'r2':>8}{'hit':>7}{'p_pers':>8}")
        for _, r in g.iterrows():
            pv = "" if r.model == "persistence" else f"{r.p_vs_persistence:>8.3f}"
            p(f"  {r.model:<13}{r.features:<16}{r.rmse:>8.4f}{r.mae:>8.4f}{r.rmse_front:>8.4f}"
              f"{r.r2_vs_persistence:>8.3f}{r.direction_hit:>7.3f}{pv}")
        p("")
    text = "\n".join(L)
    (HERE / "turkey_models_results.txt").write_text(text, encoding="utf-8")
    print(text)


def main():
    rnn, sp = run()
    rnn.to_csv(HERE / "turkey_rnn_results.csv", index=False)
    base = pd.read_csv(HERE / "turkey_baselines_results.csv")
    df = pd.concat([base, rnn], ignore_index=True)
    df["split"] = pd.Categorical(df["split"], ["validation", "test"])
    df = df.sort_values("split", kind="stable")
    report(df, sp)
    chart(df, HERE / "turkey_models.png")


if __name__ == "__main__":
    main()
