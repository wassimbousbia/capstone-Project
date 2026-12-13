"""
Vietnam (HNX) index futures history downloader.

Second source market for the EGX transfer-learning thesis. Downloads the HNX
daily derivatives trading results for every weekday since launch (10 Aug 2017),
keeps the index futures (VN30, later VN100), adds VN30 spot (VNDirect) and the
HNX government bond zero-coupon yield curve as the risk-free rate, writes model
inputs in the same layout as turkey_model_inputs.csv and runs data quality
checks in the same spirit as turkey_checks.txt.

    python vietnam_downloader.py                        # full history, 2017-08-10 -> today
    python vietnam_downloader.py --start 2018-03-01 --end 2018-03-31
    python vietnam_downloader.py --no-download          # rebuild outputs from vietnam_raw/
    python vietnam_downloader.py --rates-only           # only fetch the yield curves

Reruns only fetch days that are not already in vietnam_raw/.
Nothing outside vietnam_raw/ and the vietnam_* outputs is written.

Risk-free rate: HNX zero-coupon government bond curve (3m, 6m, 9m, 1y tenors),
continuous rate interpolated linearly to the contract's days to expiry (flat
below 3 months), then converted to the simple ACT/365 rate used in
F* = S * (1 + r * T / 365), the same formula as for Turkey.
"""

import argparse
import html
import json
import logging
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import truststore

# hnx.vn does not send its intermediate certificate; the Windows store resolves it
truststore.inject_into_ssl()

HERE = Path(__file__).resolve().parent
RAW = HERE / "vietnam_raw"
LOG_FILE = HERE / "vietnam_download.log"

HNX_HOME = "https://www.hnx.vn/"
HNX_PAGE = "https://www.hnx.vn/vi-vn/phai-sinh/ket-qua-giao-dich.html"
HNX_DATA = "https://www.hnx.vn/ModulePhaiSinh/KetQuaGiaoDichV2/ListSearch_Datas"
PRODUCT = "HDTLCSCP"                          # index futures (HDTLTPCP = government bond futures)
YC_PAGE = "https://www.hnx.vn/vi-vn/trai-phieu/duong-cong-loi-suat.html"
YC_DATA = "https://www.hnx.vn/ModuleReportBonds/Bond_YieldCurve/SearchAndNextPageYieldCurveData"
TENORS = {"3 tháng": "3m", "6 tháng": "6m", "9 tháng": "9m", "1 năm": "1y", "2 năm": "2y",
          "3 năm": "3y", "5 năm": "5y", "7 năm": "7y", "10 năm": "10y", "15 năm": "15y", "20 năm": "20y"}
SHORT_TENORS = [("3m", 0.25), ("6m", 0.5), ("9m", 0.75), ("1y", 1.0)]   # used for the futures rate
DCHART = "https://dchart-api.vndirect.com.vn/dchart/history"
FIRST_DAY = date(2017, 8, 10)                 # VN30 futures launch
REQUEST_PAUSE = 1.0                           # seconds between requests

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/120 Safari/537.36"}

# HNX table columns, in order, after the leading arrow-icon cell
HNX_COLS = [
    "contract_code", "underlying", "contract_type", "expiry_month",
    "high", "low", "open_price", "last_price", "ceiling", "floor",
    "vol_open_auction", "val_open_auction",
    "vol_continuous", "val_continuous",
    "vol_close_auction", "val_close_auction",
    "vol_negotiated", "val_negotiated",
    "volume_contracts", "value_vnd",
    "open_interest", "settlement_price", "change_pts", "change_pct",
]
TEXT_COLS = {"contract_code", "underlying", "contract_type", "expiry_month"}

OUT_COLS = [
    "trade_date", "weekday", "contract_code", "symbol", "underlying", "expiry_month",
    "expiry_date", "expiry_source", "settlement_price", "prev_settlement",
    "open_price", "high", "low", "last_price", "vwap", "ceiling", "floor",
    "change_pts", "change_pct", "value_vnd", "volume_contracts", "trades",
    "open_interest", "multiplier",
    "vol_open_auction", "vol_continuous", "vol_close_auction", "vol_negotiated",
    "val_open_auction", "val_continuous", "val_close_auction", "val_negotiated",
    "source_file",
]

log = logging.getLogger("vietnam")


def setup_logging():
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (logging.FileHandler(LOG_FILE, encoding="utf-8"), logging.StreamHandler()):
        h.setFormatter(fmt)
        log.addHandler(h)


def raw_name(d):
    return RAW / f"hnx_{d:%Y%m%d}.json"


def yc_name(d):
    return RAW / f"yc_{d:%Y%m%d}.html"


def weekdays(start, end):
    d = start
    while d <= end:
        if d.weekday() < 5:
            yield d
        d += timedelta(days=1)


# ---------------------------------------------------------------- download

def new_session():
    s = requests.Session()
    s.headers.update(HEADERS)
    s.get(HNX_HOME, timeout=30)               # sets the session cookie
    s.get(HNX_PAGE, timeout=30)
    return s


def fetch_day(session, d, tries=3):
    form = {
        "p_date": f"{d:%d/%m/%Y}", "p_keysearch": "", "p_orderby": "MAHOPDONG",
        "p_ordertype": "ASC", "p_currentpage": 1, "p_type_sanpham": PRODUCT,
        "p_record_on_page": 100,
    }
    hdr = {"X-Requested-With": "XMLHttpRequest", "Referer": HNX_PAGE}
    for i in range(tries):
        try:
            r = session.post(HNX_DATA, data=form, headers=hdr, timeout=60)
            if r.status_code == 200:
                j = r.json()
                if isinstance(j, dict) and "Content" in j:
                    return j
            log.warning("%s: HTTP %s (try %d)", d, r.status_code, i + 1)
        except (requests.RequestException, ValueError) as e:
            log.warning("%s: %s (try %d)", d, e, i + 1)
        time.sleep(5 * (i + 1))
    return None


def download(start, end):
    RAW.mkdir(exist_ok=True)
    todo = [d for d in weekdays(start, end) if not raw_name(d).exists()]
    log.info("HNX: %d weekdays to fetch (%s -> %s)", len(todo), start, end)
    if not todo:
        return []
    session = new_session()
    failed = []
    for n, d in enumerate(todo, 1):
        j = fetch_day(session, d)
        if j is None:
            failed.append(d)
            session = new_session()
        else:
            raw_name(d).write_text(json.dumps(j, ensure_ascii=False), encoding="utf-8")
        if n % 100 == 0:
            log.info("  %d / %d done (%s), %d failed", n, len(todo), d, len(failed))
        time.sleep(REQUEST_PAUSE)
    log.info("HNX download finished: %d fetched, %d failed", len(todo) - len(failed), len(failed))
    return failed


def download_rates(start, end):
    """Zero-coupon curve per weekday; holidays come back without a table and are cached too."""
    RAW.mkdir(exist_ok=True)
    todo = [d for d in weekdays(start, end) if not yc_name(d).exists()]
    log.info("Yield curve: %d weekdays to fetch", len(todo))
    if not todo:
        return []
    session = new_session()
    session.get(YC_PAGE, timeout=30)
    hdr = {"X-Requested-With": "XMLHttpRequest", "Referer": YC_PAGE}
    failed = []
    for n, d in enumerate(todo, 1):
        for i in range(3):
            try:
                r = session.post(YC_DATA, data={"pDate": f"{d:%d/%m/%Y}"}, headers=hdr, timeout=60)
                if r.status_code == 200:
                    yc_name(d).write_text(r.text, encoding="utf-8")
                    break
                log.warning("yc %s: HTTP %s (try %d)", d, r.status_code, i + 1)
            except requests.RequestException as e:
                log.warning("yc %s: %s (try %d)", d, e, i + 1)
            time.sleep(5 * (i + 1))
        else:
            failed.append(d)
        if n % 100 == 0:
            log.info("  yc %d / %d done (%s), %d failed", n, len(todo), d, len(failed))
        time.sleep(REQUEST_PAUSE)
    log.info("Yield curve download finished: %d failed", len(failed))
    return failed


# ---------------------------------------------------------------- parse

def vn_number(s):
    """'1.684,9' -> 1684.9 ; '' or '-' -> nan"""
    s = s.strip().replace(".", "").replace(",", ".")
    if s in ("", "-"):
        return np.nan
    return float(s)


def cell_text(td):
    return html.unescape(re.sub(r"<[^>]+>", " ", td)).split()


def parse_day(path):
    j = json.loads(path.read_text(encoding="utf-8"))
    body = j.get("Content") or ""
    d = datetime.strptime(path.stem[4:], "%Y%m%d").date()
    rows = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", body, re.S):
        tds = re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)
        if len(tds) < len(HNX_COLS):          # header rows use <th>
            continue
        tds = tds[1:]                         # leading arrow icon
        vals = {}
        for col, td in zip(HNX_COLS[:-2], tds):
            parts = cell_text(td)
            txt = " ".join(parts)
            vals[col] = txt if col in TEXT_COLS else vn_number(txt)
        chg = [p for p in cell_text(tds[len(HNX_COLS) - 2]) if p != "/"]
        vals["change_pts"] = vn_number(chg[0]) if chg else np.nan
        vals["change_pct"] = vn_number(chg[1]) if len(chg) > 1 else np.nan
        vals["trade_date"] = d
        vals["source_file"] = path.name
        rows.append(vals)
    return rows


def third_thursday(yymm):
    y, m = 2000 + int(yymm[:2]), int(yymm[2:])
    d = date(y, m, 1)
    d += timedelta(days=(3 - d.weekday()) % 7)
    return d + timedelta(weeks=2)


def parse_all(start, end):
    rows, empty = [], []
    for d in weekdays(start, end):
        p = raw_name(d)
        if not p.exists():
            continue
        r = parse_day(p)
        if r:
            rows.extend(r)
        else:
            empty.append(d)
    df = pd.DataFrame(rows)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["weekday"] = df["trade_date"].dt.day_name()
    df["symbol"] = df["underlying"] + "F" + df["expiry_month"]
    df = df.sort_values(["trade_date", "underlying", "expiry_month"]).reset_index(drop=True)

    # expiry: HNX rule is the third Thursday of the expiry month (earlier trading day if a holiday)
    rule = df["expiry_month"].map(third_thursday)
    last_day = df.groupby("symbol")["trade_date"].transform("max").dt.date
    df["expiry_date"] = rule
    df["expiry_source"] = "rule (3rd Thursday)"
    moved = (last_day < rule) & (pd.to_datetime(rule) <= df["trade_date"].max())
    df.loc[moved, "expiry_date"] = last_day[moved]
    df.loc[moved, "expiry_source"] = "last trading day in data"
    df["expiry_date"] = pd.to_datetime(df["expiry_date"])

    df["prev_settlement"] = df.groupby("symbol")["settlement_price"].shift(1)
    traded = df["volume_contracts"] > 0
    df["multiplier"] = 100_000.0              # VND per index point (checked in checks())
    df["vwap"] = np.where(traded, df["value_vnd"] / (df["volume_contracts"] * df["multiplier"]), np.nan)
    df["trades"] = np.nan                     # not published by HNX
    return df[OUT_COLS], empty


# ---------------------------------------------------------------- spot

def dchart(symbol, start, end):
    frames = []
    for y in range(start.year, end.year + 1):
        a = max(start, date(y, 1, 1))
        b = min(end, date(y, 12, 31))
        r = requests.get(DCHART, headers=HEADERS, timeout=60, params={
            "resolution": "D", "symbol": symbol,
            "from": int(datetime(a.year, a.month, a.day).timestamp()) - 86400,
            "to": int(datetime(b.year, b.month, b.day).timestamp()) + 86400})
        j = r.json()
        if j.get("t"):
            frames.append(pd.DataFrame({k: j[k] for k in ("t", "o", "h", "l", "c", "v")}))
        time.sleep(REQUEST_PAUSE)
    df = pd.concat(frames).drop_duplicates("t")
    df["trade_date"] = pd.to_datetime(df["t"], unit="s").dt.normalize()
    df = df[(df["trade_date"].dt.date >= start) & (df["trade_date"].dt.date <= end)]
    return df.sort_values("trade_date").reset_index(drop=True)


def get_spot(start, end):
    s = dchart("VN30", start, end)
    out = pd.DataFrame({
        "trade_date": s["trade_date"], "weekday": s["trade_date"].dt.day_name(),
        "spot_close": s["c"], "spot_open": s["o"], "spot_high": s["h"], "spot_low": s["l"],
        "source": "VNDirect dchart VN30",
    })
    log.info("VN30 spot: %d days, %s -> %s", len(out), out.trade_date.min().date(), out.trade_date.max().date())
    return out


# ---------------------------------------------------------------- rates

def parse_rates(start, end):
    """One row per day: zc_cont_<tenor> (continuous), zc_annual_<tenor>, par_<tenor>, all in %."""
    rows = []
    for d in weekdays(start, end):
        p = yc_name(d)
        if not p.exists():
            continue
        row = {"trade_date": pd.Timestamp(d)}
        for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", p.read_text(encoding="utf-8"), re.S):
            tds = [" ".join(cell_text(x)) for x in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)]
            if len(tds) >= 4 and tds[0] in TENORS:
                k = TENORS[tds[0]]
                row[f"zc_cont_{k}"] = vn_number(tds[1].replace(".", ","))
                row[f"par_{k}"] = vn_number(tds[2].replace(".", ","))
                row[f"zc_annual_{k}"] = vn_number(tds[3].replace(".", ","))
        if len(row) > 1:
            rows.append(row)
    rates = pd.DataFrame(rows)
    log.info("Yield curve: %d days, %s -> %s", len(rates), rates.trade_date.min().date(), rates.trade_date.max().date())
    return rates


def asof(m, rates, cols):
    """Latest curve on or before the trade date (at most 5 days old)."""
    r = rates[["trade_date"] + cols].rename(columns={"trade_date": "rate_date"})
    return pd.merge_asof(m, r, left_on="trade_date", right_on="rate_date", direction="backward",
                         tolerance=pd.Timedelta(days=5))


def model_inputs(fut, spot, rates):
    m = fut.loc[fut.underlying == "VN30",
                ["trade_date", "symbol", "underlying", "expiry_date", "expiry_source",
                 "settlement_price", "last_price", "volume_contracts", "trades", "open_interest"]]
    m = m.rename(columns={"symbol": "contract_code"})
    m = m.merge(spot[["trade_date", "spot_close"]], on="trade_date", how="left")
    m["scale_factor"] = 1.0
    m = m.sort_values("trade_date")
    short = [f"zc_cont_{k}" for k, _ in SHORT_TENORS]
    m = asof(m, rates, short)
    m["days_to_expiry"] = (m["expiry_date"] - m["trade_date"]).dt.days
    m["basis_pct"] = (m["settlement_price"] / m["spot_close"] - 1) * 100

    # matched-maturity continuous zero rate, flat below 3 months -> simple ACT/365 rate
    T = m["days_to_expiry"].clip(lower=0) / 365
    xs = np.array([t for _, t in SHORT_TENORS])
    curve = m[short].to_numpy() / 100
    rc = np.array([np.interp(t, xs, c) if np.isfinite(c).all() else np.nan
                   for t, c in zip(np.maximum(T, xs[0]), curve)])
    m["risk_free_rate"] = np.where(T > 0, np.expm1(rc * T) / T.where(T > 0), rc)
    m["rate_source"] = np.where(m["risk_free_rate"].notna(), "HNX govt zero curve (interpolated)", "")
    m["gov_zero_3m_pct"] = m["zc_cont_3m"]
    t = m["days_to_expiry"].where(m["days_to_expiry"] > 0)
    m["implied_carry_pa"] = (m["settlement_price"] / m["spot_close"] - 1) * 365 / t
    # HNX publishes no trade count, so volume stands in for "traded today"
    m["usable_for_training"] = (m["spot_close"].notna() & m["risk_free_rate"].notna()
                                & (m["days_to_expiry"] > 0) & (m["volume_contracts"] > 0))
    cols = ["trade_date", "contract_code", "underlying", "settlement_price", "last_price",
            "volume_contracts", "trades", "open_interest", "expiry_date", "expiry_source",
            "days_to_expiry", "spot_close", "scale_factor", "basis_pct", "risk_free_rate",
            "rate_source", "gov_zero_3m_pct", "implied_carry_pa", "usable_for_training"]
    return m[cols].sort_values(["trade_date", "expiry_date"]).reset_index(drop=True)


# ---------------------------------------------------------------- checks

def checks(fut, empty, failed, spot, f1m, rates, mi, start, end):
    L = []
    w = L.append
    vn30 = fut[fut.underlying == "VN30"]
    days = fut.trade_date.dt.date.unique()
    w(f"Index futures: {len(fut):,} rows, {fut.trade_date.min().date()} to {fut.trade_date.max().date()}, "
      f"{len(days):,} trading days")
    for u, g in fut.groupby("underlying"):
        w(f"  {u}: {len(g):,} rows, {g.symbol.nunique()} contracts, from {g.trade_date.min().date()}")
    w("Contract code formats: " + ", ".join(
        f"{k}: {v.trade_date.min().date()} to {v.trade_date.max().date()}"
        for k, v in vn30.groupby(vn30.contract_code.str.startswith("VN30F").map({True: "VN30Fyymm", False: "ISIN"}))))

    w("\nRows per year (VN30 / VN100), trading days:")
    for y, g in fut.groupby(fut.trade_date.dt.year):
        w(f"  {y}: {(g.underlying == 'VN30').sum():6,} / {(g.underlying == 'VN100').sum():5,}   {g.trade_date.nunique()} days")

    wk = list(weekdays(start, end))
    w(f"\nWeekdays in period: {len(wk)}; with data: {len(days)}; empty table (holidays): {len(empty)}; "
      f"download failed: {len(failed)}")
    by_year = pd.Series(empty).groupby(pd.Series([d.year for d in empty])).apply(len) if empty else pd.Series()
    w("  holidays per year: " + ", ".join(f"{y}: {n}" for y, n in by_year.items()))
    if failed:
        w("  failed: " + ", ".join(str(d) for d in failed[:40]))

    w("\nVN30 contracts per trading day: " + ", ".join(
        f"{k}: {v}" for k, v in vn30.groupby("trade_date").size().value_counts().sort_index().items()))

    w("\nMissing values (VN30):")
    for c in ["settlement_price", "open_price", "high", "low", "last_price", "volume_contracts", "open_interest"]:
        w(f"  {c:18s} {vn30[c].isna().sum():6,}")
    zero = vn30.volume_contracts.fillna(0) == 0
    w(f"  zero-volume rows: {zero.sum():,} of {len(vn30):,}")
    rank = vn30.groupby("trade_date")["expiry_month"].rank(method="first").astype(int)
    for r in sorted(rank.unique()):
        m = rank == r
        w(f"    contract rank {r}: {m.sum():,} rows, zero volume {(zero & m).sum():,}, "
          f"median volume {vn30.loc[m, 'volume_contracts'].median():,.0f}, median OI {vn30.loc[m, 'open_interest'].median():,.0f}")

    t = vn30[~zero]
    bad_hl = (t.low > t[["open_price", "last_price"]].min(axis=1) + 1e-9) | (t.high < t[["open_price", "last_price"]].max(axis=1) - 1e-9)
    w(f"\nPrice sanity (traded VN30 rows): low<=open,close<=high violated: {bad_hl.sum()}")
    out_band = (vn30.settlement_price > vn30.ceiling + 1e-9) | (vn30.settlement_price < vn30.floor - 1e-9)
    w(f"  settlement outside ceiling/floor: {out_band.sum()}")
    sess = vn30[["vol_open_auction", "vol_continuous", "vol_close_auction", "vol_negotiated"]].sum(axis=1)
    w(f"  session volumes != total: {(sess != vn30.volume_contracts).sum()}")
    w(f"  settlement != close on traded days: {(t.settlement_price != t.last_price).sum():,} of {len(t):,}")

    m = t.value_vnd / (t.volume_contracts * t.last_price)
    w("\nMultiplier (value / (volume x close)), yearly median: " + ", ".join(
        f"{y}: {v:,.0f}" for y, v in m.groupby(t.trade_date.dt.year).median().items()))
    w(f"  vwap outside [low, high]: {((t.vwap < t.low - 0.05) | (t.vwap > t.high + 0.05)).sum()} (with multiplier 100,000)")

    # previous-day reference: is change = settlement - previous settlement?
    c = vn30.dropna(subset=["prev_settlement", "change_pts"])
    for name, ref in [("settlement - change", c.settlement_price - c.change_pts),
                      ("close - change", c.last_price - c.change_pts)]:
        ok = (ref - c.prev_settlement).abs() < 0.051
        w(f"Continuity: prev settlement == {name}: {ok.sum():,} of {len(c):,}")
    gap = c[((c.settlement_price - c.change_pts) - c.prev_settlement).abs() >= 0.051]
    for _, r in gap.head(10).iterrows():
        w(f"  {r.trade_date.date()} {r.symbol}: settle {r.settlement_price} change {r.change_pts} prev settle {r.prev_settlement}")

    exp = vn30.groupby("symbol").agg(last=("trade_date", "max"), rule=("expiry_date", "first"),
                                     src=("expiry_source", "first"), month=("expiry_month", "first"))
    exp = exp[exp["last"] < vn30.trade_date.max()]
    rule = exp.month.map(third_thursday)
    w(f"\nExpiry: {len(exp)} expired VN30 contracts; last trading day == 3rd Thursday: "
      f"{(exp['last'].dt.date == rule).sum()}")
    for s, r in exp[exp["last"].dt.date != rule].iterrows():
        w(f"  {s}: last trading day {r['last'].date()} vs rule {rule[s]}")

    sp = spot.set_index("trade_date").spot_close
    has = pd.Series(days).map(lambda d: pd.Timestamp(d) in sp.index)
    miss = [d for d, h in zip(days, has) if not h]
    w(f"\nFutures days with a VN30 spot close: {has.sum()} of {len(days)}")
    if miss:
        w("  without spot: " + ", ".join(str(d) for d in miss[:30]))
    ex = vn30[vn30.trade_date == vn30.expiry_date].copy()
    ex["spot"] = ex.trade_date.map(sp)
    ex["diff"] = ex.settlement_price - ex.spot
    w(f"Final settlement vs VN30 close on expiry day ({len(ex)} contracts): "
      f"|diff| <= 0.05 (tick rounding): {(ex['diff'].abs() <= 0.05).sum()}, median |diff| {ex['diff'].abs().median():.2f}")
    for _, r in ex[ex["diff"].abs() > 0.05].head(10).iterrows():
        w(f"  {r.trade_date.date()} {r.symbol}: settle {r.settlement_price} spot {r.spot}")

    front = vn30[rank == 1].copy()
    front["spot"] = front.trade_date.map(sp)
    front["basis_pct"] = (front.settlement_price / front.spot - 1) * 100
    front["dte"] = (front.expiry_date - front.trade_date).dt.days
    w("\nFront contract basis (settlement / spot - 1, %), no carry adjustment:")
    w(f"  mean {front.basis_pct.mean():.3f}, median {front.basis_pct.median():.3f}, std {front.basis_pct.std():.3f}, "
      f"|x| > 3%: {(front.basis_pct.abs() > 3).sum()}")
    for y, g in front.groupby(front.trade_date.dt.year):
        w(f"  {y}: mean {g.basis_pct.mean():7.3f}  mean|x| {g.basis_pct.abs().mean():6.3f}  min {g.basis_pct.min():7.2f}  max {g.basis_pct.max():6.2f}")
    for _, r in front.loc[front.basis_pct.abs().nlargest(8).index].iterrows():
        w(f"  extreme {r.trade_date.date()} {r.symbol}: settle {r.settlement_price} spot {r.spot} basis {r.basis_pct:.2f}% dte {r.dte}")

    if f1m is not None:
        x = front.merge(f1m[["trade_date", "c"]], on="trade_date", how="inner")
        d = (x.last_price - x.c).abs()
        w(f"\nCross-source: HNX front close vs VNDirect VN30F1M close: {len(x)} days, "
          f"equal (<=0.05): {(d <= 0.05).sum()}, median |diff| {d.median():.2f}")
        for _, r in x[d > 0.05].head(8).iterrows():
            w(f"  {r.trade_date.date()} {r.symbol}: HNX {r.last_price} VNDirect {r.c}")

    rd = set(rates.trade_date.dt.date)
    w(f"\nYield curve: {len(rates):,} days, {rates.trade_date.min().date()} to {rates.trade_date.max().date()}; "
      f"futures days with a same-day curve: {sum(d in rd for d in days)} of {len(days)}")
    w("  missing on: " + ", ".join(str(d) for d in days if d not in rd)[:600])
    for k, _ in SHORT_TENORS:
        s = rates[f"zc_annual_{k}"]
        w(f"  {k}: missing {s.isna().sum()}, min {s.min():.3f}, max {s.max():.3f}, "
          f"largest 1-day move {s.diff().abs().max():.3f} pp")
    w("  3m zero rate by year (mean %): " + ", ".join(
        f"{y}: {v:.2f}" for y, v in rates.groupby(rates.trade_date.dt.year).zc_annual_3m.mean().items()))
    inv = (rates.zc_cont_3m > rates.zc_cont_1y + 1e-9).sum()
    w(f"  days with 3m above 1y (inverted short end): {inv}")

    u = mi.usable_for_training
    w(f"\nModel inputs (VN30): {len(mi):,} rows, usable for training {u.sum():,}")
    w(f"  not usable: no spot {mi.spot_close.isna().sum()}, no rate {mi.risk_free_rate.isna().sum()}, "
      f"expiry day {(mi.days_to_expiry <= 0).sum()}, zero volume {(mi.volume_contracts.fillna(0) == 0).sum()}")
    w(f"  risk-free rate (simple, %): median {mi.risk_free_rate.median() * 100:.2f}, "
      f"min {mi.risk_free_rate.min() * 100:.2f}, max {mi.risk_free_rate.max() * 100:.2f}")
    return "\n".join(L)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=date.fromisoformat, default=FIRST_DAY)
    ap.add_argument("--end", type=date.fromisoformat, default=date.today() - timedelta(days=1))
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--rates-only", action="store_true", help="only fetch the yield curves")
    a = ap.parse_args()
    setup_logging()

    if a.rates_only:
        download_rates(a.start, a.end)
        return
    failed = [] if a.no_download else download(a.start, a.end) + download_rates(a.start, a.end)
    fut, empty = parse_all(a.start, a.end)
    log.info("parsed %d rows, %d trading days, %d empty days", len(fut), fut.trade_date.nunique(), len(empty))
    # spot from before launch so 20-day spot features exist from the first futures day
    spot = get_spot(a.start - timedelta(days=60), a.end)
    try:
        f1m = dchart("VN30F1M", a.start, a.end)
    except Exception as e:                    # cross-check only
        log.warning("VN30F1M cross-check unavailable: %s", e)
        f1m = None

    fut.assign(trade_date=fut.trade_date.dt.date, expiry_date=fut.expiry_date.dt.date) \
       .to_csv(HERE / "vietnam_index_futures.csv", index=False)
    spot.assign(trade_date=spot.trade_date.dt.date).to_csv(HERE / "vietnam_vn30_spot.csv", index=False)
    rates = parse_rates(a.start, a.end)
    rates.to_csv(HERE / "vietnam_rates.csv", index=False, date_format="%Y-%m-%d")
    mi = model_inputs(fut, spot, rates)
    mi.to_csv(HERE / "vietnam_model_inputs.csv", index=False, date_format="%Y-%m-%d")
    report = checks(fut, empty, failed, spot, f1m, rates, mi, a.start, a.end)
    (HERE / "vietnam_checks.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
