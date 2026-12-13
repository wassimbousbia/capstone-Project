"""
Turkey (Borsa Istanbul VIOP) futures history downloader.

Source market for the EGX transfer-learning thesis. Downloads the daily
derivatives bulletin for every weekday, keeps BIST 30 index futures and
single-stock futures, adds BIST 30 spot (Yahoo XU030.IS) and TLREF, and writes
tables in the same layout as the EGX log.

    python turkey_downloader.py                       # full history, 2013-01-02 -> today
    python turkey_downloader.py --start 2017-03-01 --end 2017-03-31   # one month
    python turkey_downloader.py --no-download         # rebuild outputs from turkey_raw/

Reruns only fetch days that are not already in turkey_raw/.
Nothing outside turkey_raw/ and the turkey_* outputs is written.
"""

import argparse
import calendar
import io
import logging
import math
import re
import time
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
RAW = HERE / "turkey_raw"
LOG_FILE = HERE / "turkey_download.log"
NO_DATA_FILE = RAW / "_no_data_days.txt"     # weekdays confirmed to have no bulletin

BASE = "https://www.borsaistanbul.com"
FIRST_DAY = date(2013, 1, 2)
CSV_FROM = date(2017, 3, 6)                   # first day of viop_YYYYMMDD.csv
TLREF_URL = BASE + "/datum/TLREFORANI_D.zip"
SPOT_TICKER = "XU030.IS"
# CBRT weighted average funding cost: the rate before TLREF starts (28 Dec 2018).
# Over 2019-2026 it tracks TLREF closely (mean diff -0.11 pp, corr 0.998).
EVDS_URL = "https://evds3.tcmb.gov.tr/igmevdsms-dis/"
EVDS_SERIES = "TP.APIFON4"
EVDS_KEY_FILE = HERE / "turkey_evds_key.txt"  # or set the EVDS_API_KEY environment variable
REQUEST_PAUSE = 1.0                           # seconds between requests
EXCEL_MAX_ROWS = 1_048_575

HEADERS = {"User-Agent": "Mozilla/5.0 (EGX thesis research downloader)"}

OUT_COLS = [
    "trade_date", "weekday", "contract_code", "contract_name", "underlying",
    "expiry_date", "expiry_source", "settlement_price", "prev_settlement",
    "open_price", "high", "low", "last_price", "vwap", "value_try",
    "volume_contracts", "trades", "open_interest", "multiplier", "source_file",
]

# new CSV (English header line) -> EGX-style names
CSV_MAP = {
    "TRADE DATE": "trade_date",
    "INSTRUMENT SERIES": "contract_code",
    "INSTRUMENT NAME": "contract_name",
    "EXPIRATION DATE": "expiry_date",
    "SETTLEMENT PRICE": "settlement_price",
    "PREVIOUS SETTLEMENT PRICE": "prev_settlement",
    "OPENING PRICE": "open_price",
    "HIGHEST PRICE": "high",
    "LOWEST PRICE": "low",
    "CLOSING PRICE": "last_price",
    "VWAP": "vwap",
    "TRADED VALUE": "value_try",
    "TRADE VOLUME": "volume_contracts",
    "TRADE COUNT": "trades",
    "OPEN POSITION": "open_interest",
}

# old XLS (two Turkish header rows joined) -> EGX-style names
XLS_MAP = {
    "SÖZLEŞME KODU": "contract_code",
    "AÇILIŞ FİYATI": "open_price",
    "EN DÜŞÜK FİYAT": "low",
    "EN YÜKSEK FİYAT": "high",
    "KAPANIŞ FİYATI": "last_price",
    "AĞIRLIKLI ORTALAMA FİYAT": "vwap",
    "UZLAŞMA FİYATI": "settlement_price",
    "ÖNCEKİ UZLAŞMA FİYATI": "prev_settlement",
    "İŞLEM SAYISI": "trades",
    "İŞLEM MİKTARI": "volume_contracts",
    "İŞLEM HACMİ": "value_try",
    "SEANS SONU AÇIK POZİSYON": "open_interest",
}
XLS_INDEX_SHEET = "ENDEKS VADELİ İŞLEM PAZARLARI"
XLS_STOCK_SHEET = "PAY VADELİ İŞLEM PAZARLARI"

PRICE_COLS = ["open_price", "high", "low", "last_price", "vwap"]
NUM_COLS = ["settlement_price", "prev_settlement", *PRICE_COLS,
            "value_try", "volume_contracts", "trades", "open_interest"]

CODE_RE = re.compile(r"^F_([A-Z0-9]+)(\d{2})(\d{2})$")   # F_XU0300226 -> XU030, 02, 26

log = logging.getLogger("turkey")


def setup_logging():
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(fh)
    log.addHandler(sh)


# ----------------------------------------------------------------------------
# 1. Download
# ----------------------------------------------------------------------------

def raw_name(d):
    if d < CSV_FROM:
        return f"tviop_{d:%d%m%Y}.xls"
    return f"viop_{d:%Y%m%d}.csv"


def weekdays(start, end):
    d = start
    while d <= end:
        if d.weekday() < 5:
            yield d
        d += timedelta(days=1)


def load_no_data():
    if not NO_DATA_FILE.exists():
        return set()
    return {date.fromisoformat(s.strip()) for s in NO_DATA_FILE.read_text().split() if s.strip()}


def save_no_data(days):
    NO_DATA_FILE.write_text("\n".join(sorted(d.isoformat() for d in days)) + "\n")


def looks_like_data(name, body, content_type):
    if "html" in (content_type or "").lower() or body.lstrip()[:1] == b"<":
        return False
    if name.endswith(".xls"):
        return body[:4] in (b"\xd0\xcf\x11\xe0", b"PK\x03\x04")
    return b";" in body[:2000]


def fetch(session, url, tries=3):
    for i in range(tries):
        try:
            return session.get(url, timeout=60)
        except requests.RequestException as e:
            if i == tries - 1:
                raise
            log.warning("retry %s after error: %s", url, e)
            time.sleep(5 * (i + 1))


def download(start, end):
    RAW.mkdir(exist_ok=True)
    no_data = load_no_data()
    recent = date.today() - timedelta(days=5)   # don't cache "no data" for days that may still be published
    session = requests.Session()
    session.headers.update(HEADERS)
    got = skipped = empty = failed = 0
    for d in weekdays(start, end):
        name = raw_name(d)
        if (RAW / name).exists():
            skipped += 1
            continue
        if d in no_data:
            empty += 1
            continue
        url = f"{BASE}/data/vadeli/{name}"
        try:
            r = fetch(session, url)
        except requests.RequestException as e:
            log.error("FAILED %s %s", d, e)
            failed += 1
            time.sleep(REQUEST_PAUSE)
            continue
        ctype = r.headers.get("Content-Type", "")
        if r.status_code == 200 and looks_like_data(name, r.content, ctype):
            tmp = RAW / (name + ".part")
            tmp.write_bytes(r.content)
            tmp.replace(RAW / name)
            got += 1
            log.info("saved %s (%d KB)", name, len(r.content) // 1024)
        elif r.status_code in (200, 404) and "html" in ctype.lower():
            empty += 1
            log.info("no bulletin %s (HTML page, status %s) - holiday?", d, r.status_code)
            if d < recent:
                no_data.add(d)
                save_no_data(no_data)   # saved as we go so an interrupted run keeps it
        else:
            failed += 1
            log.error("FAILED %s status=%s type=%s size=%d", url, r.status_code, ctype, len(r.content))
        time.sleep(REQUEST_PAUSE)
    save_no_data(no_data)
    log.info("download done: %d new, %d already on disk, %d no-bulletin days, %d failures",
             got, skipped, empty, failed)


# ----------------------------------------------------------------------------
# 2. Parse
# ----------------------------------------------------------------------------

def file_date(path):
    s = re.search(r"(\d{8})", path.name).group(1)
    if path.name.startswith("tviop_"):
        return datetime.strptime(s, "%d%m%Y").date()
    return datetime.strptime(s, "%Y%m%d").date()


def read_text(path):
    b = path.read_bytes()
    for enc in ("utf-8-sig", "cp1254"):
        try:
            return b.decode(enc)
        except UnicodeDecodeError:
            pass
    return b.decode("latin-1")


def parse_csv(path):
    lines = read_text(path).splitlines()
    hdr = next(i for i, l in enumerate(lines[:5]) if l.upper().startswith("TRADE DATE"))
    df = pd.read_csv(io.StringIO("\n".join(lines[hdr:])), sep=";", dtype=str)
    df.columns = [c.strip().upper() for c in df.columns]
    seg = df["MARKET SEGMENT"].str.strip()
    series = df["INSTRUMENT SERIES"].str.strip()
    idx = df["INSTRUMENT CLASS"].str.strip() == "DE_BIST30_FUT"
    stk = (seg == "SSF") & series.str.startswith("F_")
    df = df[list(CSV_MAP)].rename(columns=CSV_MAP)
    df["kind"] = np.where(idx, "index", np.where(stk, "stock", ""))
    df = df[df["kind"] != ""].copy()
    df["expiry_source"] = "bulletin"
    return df


def xls_header(raw):
    """Find the two header rows and return (first data row, {col position: name})."""
    for i in range(min(15, len(raw))):
        if str(raw.iat[i, 0]).strip() == "SÖZLEŞME":
            top, bottom = raw.iloc[i], raw.iloc[i + 1]
            names = {}
            for j in range(raw.shape[1]):
                label = " ".join(str(x).strip() for x in (top.iat[j], bottom.iat[j])
                                 if pd.notna(x)).upper()
                if label in XLS_MAP:
                    names[j] = XLS_MAP[label]
            return i + 2, names
    raise ValueError("header row not found")


def parse_xls(path):
    book = pd.read_excel(path, sheet_name=None, header=None)
    parts = []
    for sheet, kind in ((XLS_INDEX_SHEET, "index"), (XLS_STOCK_SHEET, "stock")):
        raw = book.get(sheet)
        if raw is None:
            log.warning("%s: sheet %r missing", path.name, sheet)
            continue
        first, names = xls_header(raw)
        missing = set(XLS_MAP.values()) - set(names.values())
        if missing:
            log.warning("%s/%s: columns not found %s", path.name, sheet, sorted(missing))
        df = raw.iloc[first:, list(names)].rename(columns=names)
        df = df[df["contract_code"].astype(str).str.startswith("F_")].copy()
        df["contract_code"] = df["contract_code"].str.strip().str.replace(r"S\d$", "", regex=True)
        if kind == "index":
            df = df[df["contract_code"].str.startswith("F_XU030")]
        df["kind"] = kind
        parts.append(df)
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    df["trade_date"] = file_date(path).isoformat()
    df["contract_name"] = None
    df["expiry_date"] = None
    df["expiry_source"] = None
    return df


def parse_all(start, end):
    frames, bad = [], []
    files = sorted(RAW.glob("*viop_*.*"))
    files = [f for f in files if f.suffix in (".csv", ".xls") and start <= file_date(f) <= end]
    for n, f in enumerate(files, 1):
        try:
            df = parse_csv(f) if f.suffix == ".csv" else parse_xls(f)
            df["source_file"] = f.name
            frames.append(df)
        except Exception as e:  # keep going; report at the end
            log.error("PARSE FAILED %s: %s", f.name, e)
            bad.append(f.name)
        if n % 250 == 0:
            log.info("parsed %d / %d files", n, len(files))
    if not frames:
        raise SystemExit("no bulletin files found in turkey_raw/ for that period")
    df = pd.concat(frames, ignore_index=True)
    for c in NUM_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.normalize()
    df["expiry_date"] = pd.to_datetime(df["expiry_date"], errors="coerce")
    df["contract_code"] = df["contract_code"].str.strip()
    # no trades -> the bulletin shows 0 for prices; those are not real prices
    no_trade = df["volume_contracts"].fillna(0) == 0
    for c in PRICE_COLS:
        df.loc[no_trade & (df[c] == 0), c] = np.nan
    df = df.drop_duplicates(["trade_date", "contract_code"], keep="last")
    return df, bad


def fill_contract_fields(df):
    parts = df["contract_code"].str.extract(CODE_RE)
    df["underlying"] = parts[0]
    mm = pd.to_numeric(parts[1], errors="coerce")
    yy = pd.to_numeric(parts[2], errors="coerce") + 2000

    # name like the new bulletin: "BIST 30_02/2020" / "AKBNK_03/2017"
    und_label = df["underlying"].replace({"XU030": "BIST 30"})
    made_name = und_label + "_" + parts[1] + "/" + yy.astype("Int64").astype(str)
    df["contract_name"] = df["contract_name"].fillna(made_name)

    # expiry for old rows: the bulletin date if the expiry also appears in a
    # later CSV, else the last day the contract traded (if in its expiry month),
    # else the last weekday of the expiry month (estimated)
    known = df.dropna(subset=["expiry_date"]).groupby("contract_code")["expiry_date"].first()
    last_seen = df.groupby("contract_code")["trade_date"].max()
    data_end = df["trade_date"].max()
    need = df["expiry_date"].isna()
    for code in df.loc[need, "contract_code"].unique():
        rows = need & (df["contract_code"] == code)
        if code in known.index:
            df.loc[rows, ["expiry_date", "expiry_source"]] = [known[code], "bulletin (later file)"]
            continue
        r0 = df.index[rows][0]
        if pd.isna(mm[r0]):
            continue
        y, m = int(yy[r0]), int(mm[r0])
        ls = last_seen[code]
        if ls < data_end and ls.year == y and ls.month == m:
            df.loc[rows, ["expiry_date", "expiry_source"]] = [ls, "last trading day in data"]
        else:
            d = date(y, m, calendar.monthrange(y, m)[1])
            while d.weekday() >= 5:
                d -= timedelta(days=1)
            df.loc[rows, ["expiry_date", "expiry_source"]] = [pd.Timestamp(d), "estimated (last weekday of month)"]
    df["weekday"] = df["trade_date"].dt.day_name()
    return df


def add_multiplier(df):
    """Implied multiplier = value / (volume * vwap); the monthly median per kind is used."""
    ok = (df["volume_contracts"] > 0) & (df["vwap"] > 0) & (df["value_try"] > 0)
    df["implied_mult"] = np.where(ok, df["value_try"] / (df["volume_contracts"] * df["vwap"]), np.nan)
    month = df["trade_date"].dt.to_period("M")
    med = df.groupby([df["kind"], month])["implied_mult"].transform("median")
    df["multiplier"] = med.map(lambda v: float(f"{v:.3g}") if pd.notna(v) else np.nan)
    return df


# ----------------------------------------------------------------------------
# 4. Spot and 5. rates
# ----------------------------------------------------------------------------

def get_spot(start, end, futures):
    import yfinance as yf
    # a start date returns nothing for this ticker; period="max" works
    h = yf.Ticker(SPOT_TICKER).history(period="max", auto_adjust=False)
    if h.empty:
        log.error("spot: Yahoo returned no data for %s", SPOT_TICKER)
        return pd.DataFrame(columns=["trade_date"])
    h.index = pd.to_datetime(h.index.date)
    h.to_csv(RAW / "XU030_yahoo.csv")
    h = h.loc[str(start):str(end)].dropna(subset=["Close"])
    spot = pd.DataFrame({"trade_date": h.index, "spot_open_raw": h["Open"].values,
                         "spot_high_raw": h["High"].values, "spot_low_raw": h["Low"].values,
                         "spot_close_raw": h["Close"].values})

    # scale: power of 10 that puts Yahoo's level on the futures quote, from the nearest contract
    fut = futures[futures["expiry_date"] >= futures["trade_date"]].sort_values("expiry_date")
    near = fut.groupby("trade_date").first()["settlement_price"]
    spot = spot.merge(near.rename("near_settle"), left_on="trade_date", right_index=True, how="left")
    ratio = spot["near_settle"] / spot["spot_close_raw"]
    spot["scale_factor"] = (10.0 ** np.round(np.log10(ratio))).ffill().bfill()
    for c in ("open", "high", "low", "close"):
        spot[f"spot_{c}"] = spot[f"spot_{c}_raw"] * spot["scale_factor"]
    spot["weekday"] = spot["trade_date"].dt.day_name()
    spot["source"] = f"Yahoo Finance {SPOT_TICKER}"
    return spot[["trade_date", "weekday", "spot_close", "spot_open", "spot_high", "spot_low",
                 "scale_factor", "spot_close_raw", "source"]]


def get_tlref():
    try:
        r = requests.get(TLREF_URL, headers=HEADERS, timeout=60)
        r.raise_for_status()
        (RAW / "TLREFORANI_D.zip").write_bytes(r.content)
    except requests.RequestException as e:
        log.error("TLREF download failed: %s (using cached copy if any)", e)
    path = RAW / "TLREFORANI_D.zip"
    if not path.exists():
        return pd.DataFrame(columns=["trade_date", "tlref_pct"])
    z = zipfile.ZipFile(path)
    text = z.read(z.namelist()[0]).decode("utf-16")
    df = pd.read_csv(io.StringIO(text), sep=";", dtype=str)
    df = df.iloc[:, [0, 5]]
    df.columns = ["trade_date", "tlref_pct"]
    df["trade_date"] = pd.to_datetime(df["trade_date"], format="%d/%m/%Y", errors="coerce")
    df["tlref_pct"] = pd.to_numeric(df["tlref_pct"], errors="coerce")
    return df.dropna().drop_duplicates("trade_date").sort_values("trade_date")


def evds_key():
    import os
    key = os.environ.get("EVDS_API_KEY", "").strip()
    if not key and EVDS_KEY_FILE.exists():
        key = EVDS_KEY_FILE.read_text().strip().split("=")[-1].strip()
    return key


def get_cbrt_funding(start, end):
    """CBRT weighted average funding cost (% p.a.) from EVDS, one request per year (API caps at 1000 rows)."""
    cache = RAW / f"evds_{EVDS_SERIES}.csv"
    key = evds_key()
    if not key:
        log.warning("no EVDS key (set EVDS_API_KEY or create %s); rates before 2019 left blank",
                    EVDS_KEY_FILE.name)
    else:
        frames = []
        try:
            for y in range(start.year, end.year + 1):
                url = (f"{EVDS_URL}series={EVDS_SERIES}&startDate=01-01-{y}"
                       f"&endDate=31-12-{y}&type=json")
                r = requests.get(url, headers={"key": key, **HEADERS}, timeout=60)
                r.raise_for_status()
                frames.append(pd.DataFrame(r.json()["items"]))
                time.sleep(REQUEST_PAUSE)
            df = pd.concat(frames, ignore_index=True)
            col = EVDS_SERIES.replace(".", "_")
            df = pd.DataFrame({"trade_date": pd.to_datetime(df["Tarih"], format="%d-%m-%Y"),
                               "cbrt_funding_pct": pd.to_numeric(df[col], errors="coerce")})
            df.dropna().to_csv(cache, index=False, date_format="%Y-%m-%d")
        except (requests.RequestException, ValueError, KeyError) as e:
            log.error("EVDS download failed: %s (using cached copy if any)", e)
    if not cache.exists():
        return pd.DataFrame(columns=["trade_date", "cbrt_funding_pct"])
    df = pd.read_csv(cache, parse_dates=["trade_date"])
    return df.dropna().drop_duplicates("trade_date").sort_values("trade_date")


# ----------------------------------------------------------------------------
# 6. Model inputs
# ----------------------------------------------------------------------------

def asof(m, rates, col):
    """Latest rate on or before the trade date (at most 5 days old)."""
    if not len(rates):
        m[col] = np.nan
        return m
    return pd.merge_asof(m, rates[["trade_date", col]].rename(columns={"trade_date": f"{col}_date"}),
                         left_on="trade_date", right_on=f"{col}_date", direction="backward",
                         tolerance=pd.Timedelta(days=5)).drop(columns=f"{col}_date")


def model_inputs(fut, spot, tlref, cbrt):
    m = fut[["trade_date", "contract_code", "underlying", "expiry_date", "expiry_source",
             "settlement_price", "last_price", "volume_contracts", "trades", "open_interest"]].copy()
    m = m.merge(spot[["trade_date", "spot_close", "scale_factor"]], on="trade_date", how="left")
    m = m.sort_values("trade_date")
    m = asof(m, tlref, "tlref_pct")
    m = asof(m, cbrt, "cbrt_funding_pct")
    m["days_to_expiry"] = (m["expiry_date"] - m["trade_date"]).dt.days
    m["basis_pct"] = (m["settlement_price"] / m["spot_close"] - 1) * 100
    # TLREF where it exists (from 28 Dec 2018), CBRT funding cost before that
    m["risk_free_rate"] = m["tlref_pct"].fillna(m["cbrt_funding_pct"]) / 100
    m["rate_source"] = np.select([m["tlref_pct"].notna(), m["cbrt_funding_pct"].notna()],
                                 ["TLREF", f"CBRT funding cost (EVDS {EVDS_SERIES})"], "")
    t = m["days_to_expiry"].where(m["days_to_expiry"] > 0)
    m["implied_carry_pa"] = (m["settlement_price"] / m["spot_close"] - 1) * 365 / t
    m["usable_for_training"] = (m["spot_close"].notna() & m["risk_free_rate"].notna()
                                & (m["days_to_expiry"] > 0) & (m["trades"] > 0))
    cols = ["trade_date", "contract_code", "underlying", "settlement_price", "last_price",
            "volume_contracts", "trades", "open_interest", "expiry_date", "expiry_source",
            "days_to_expiry", "spot_close", "scale_factor", "basis_pct", "risk_free_rate",
            "rate_source", "tlref_pct", "cbrt_funding_pct", "implied_carry_pa",
            "usable_for_training"]
    return m[cols].sort_values(["trade_date", "expiry_date"]).reset_index(drop=True)


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------

def save(df, stem):
    csv = HERE / f"{stem}.csv"
    df.to_csv(csv, index=False, date_format="%Y-%m-%d")
    if len(df) > EXCEL_MAX_ROWS:
        log.warning("%s: %d rows is too many for Excel, CSV only", stem, len(df))
        return
    from openpyxl.utils import get_column_letter
    xlsx = HERE / f"{stem}.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl", date_format="YYYY-MM-DD",
                        datetime_format="YYYY-MM-DD") as xw:
        df.to_excel(xw, index=False, sheet_name=stem[:31])
        ws = xw.sheets[stem[:31]]
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for i, c in enumerate(df.columns, 1):
            ws.column_dimensions[get_column_letter(i)].width = max(11, min(32, len(c) + 3))
            if pd.api.types.is_datetime64_any_dtype(df[c]):
                for (cell,) in ws.iter_rows(min_row=2, min_col=i, max_col=i):
                    cell.number_format = "yyyy-mm-dd"
    log.info("wrote %s.csv and %s.xlsx (%d rows)", stem, stem, len(df))


# ----------------------------------------------------------------------------
# Checks
# ----------------------------------------------------------------------------

def regimes(series_by_date):
    """Collapse a date-indexed series into (from, to, value) runs."""
    out, prev = [], None
    for d, v in series_by_date.items():
        if prev is None or v != prev[2]:
            if prev:
                out.append(prev)
            prev = [d, d, v]
        else:
            prev[1] = d
    if prev:
        out.append(prev)
    return out


def checks(fut, stk, spot, tlref, cbrt, mi, start, end, bad_files):
    L = []
    p = L.append
    days = fut["trade_date"]
    p(f"BIST 30 futures: {len(fut):,} rows, {days.min():%Y-%m-%d} to {days.max():%Y-%m-%d}, "
      f"{days.nunique():,} trading days, {fut['contract_code'].nunique()} contracts")
    p(f"Single-stock futures: {len(stk):,} rows, {stk['underlying'].nunique()} underlyings, "
      f"{stk['contract_code'].nunique():,} contracts")
    p("Rows per year (index / stock):")
    yi = fut.groupby(fut["trade_date"].dt.year).size()
    ys = stk.groupby(stk["trade_date"].dt.year).size()
    for y in sorted(set(yi.index) | set(ys.index)):
        p(f"  {y}: {yi.get(y, 0):>7,} / {ys.get(y, 0):>9,}")

    # missing days
    no_data = load_no_data()
    have = set(days.dt.date)
    wd = list(weekdays(start, min(end, date.today())))
    holidays = [d for d in wd if d in no_data]
    missing = [d for d in wd if d not in have and d not in no_data]
    p(f"Weekdays in period: {len(wd)}; with BIST 30 data: {len(have)}; "
      f"no bulletin (holidays): {len(holidays)}; missing/unexplained: {len(missing)}")
    if missing:
        p("  missing: " + ", ".join(d.isoformat() for d in missing[:40]) + (" ..." if len(missing) > 40 else ""))
    if bad_files:
        p(f"  files that failed to parse: {len(bad_files)} (see turkey_download.log)")

    # settlement continuity: prev_settlement today == settlement on the previous trading day
    f = fut.sort_values(["contract_code", "trade_date"])
    prev = f.groupby("contract_code")["settlement_price"].shift()
    both = prev.notna() & f["prev_settlement"].notna()
    diff = (f["prev_settlement"] - prev).abs() > 1e-6 * prev.abs().clip(lower=1)
    bad = f[both & diff]
    p(f"Settlement continuity: {both.sum():,} day pairs checked, {len(bad)} where prev_settlement "
      f"!= previous day's settlement")
    for _, r in bad.head(10).iterrows():
        p(f"  {r.trade_date:%Y-%m-%d} {r.contract_code}: prev_settlement {r.prev_settlement} "
          f"vs previous settlement {prev[_]}")

    # multiplier and price scale
    for name, d in (("BIST 30", fut), ("single-stock", stk)):
        mon = d.groupby(d["trade_date"].dt.to_period("M"))["multiplier"].first().dropna()
        p(f"{name} multiplier (value / (volume x vwap), monthly median):")
        for a, b, v in regimes(mon):
            p(f"  {a} to {b}: {v:g}")
    if len(spot):
        p("Spot scale (futures price = Yahoo close x factor):")
        for a, b, v in regimes(spot.set_index("trade_date")["scale_factor"]):
            p(f"  {a:%Y-%m-%d} to {b:%Y-%m-%d}: x{v:g}")

    # value check
    for name, d in (("BIST 30", fut), ("single-stock", stk)):
        ok = d["implied_mult"].notna() & d["multiplier"].notna()
        r = d.loc[ok, "implied_mult"] / d.loc[ok, "multiplier"]
        off = d.loc[ok][(r - 1).abs() > 0.10]
        p(f"Value check {name}: {ok.sum():,} rows with trades, {len(off)} off by more than 10%")
        if len(off):
            off = off.assign(ratio=r[off.index])
            off.to_csv(HERE / f"turkey_check_value_{'bist30' if name == 'BIST 30' else 'stock'}.csv",
                       index=False, date_format="%Y-%m-%d")
            for _, x in off.head(10).iterrows():
                p(f"  {x.trade_date:%Y-%m-%d} {x.contract_code}: value {x.value_try:,.0f}, "
                  f"vol {x.volume_contracts:g}, vwap {x.vwap}, ratio {x.ratio:.3f}")

    # spot coverage
    sd = set(spot["trade_date"].dt.date) if len(spot) else set()
    p(f"Futures days with a spot close: {len(have & sd)} of {len(have)}")
    if have - sd:
        p("  without spot: " + ", ".join(sorted(d.isoformat() for d in have - sd)[:30]))
    if len(tlref):
        td = set(tlref["trade_date"].dt.date)
        p(f"TLREF available from {tlref['trade_date'].min():%Y-%m-%d}; futures days with TLREF "
          f"(same day): {len(have & td)} of {len(have)}")
    if len(cbrt):
        p(f"CBRT funding cost available from {cbrt['trade_date'].min():%Y-%m-%d}")
    src = mi.drop_duplicates("trade_date")["rate_source"].replace("", "none").value_counts()
    p("Risk-free rate source per futures day: " + ", ".join(f"{k}: {v}" for k, v in src.items()))

    exp = fut.drop_duplicates("contract_code")["expiry_source"].value_counts()
    p("BIST 30 expiry source per contract: " + ", ".join(f"{k}: {v}" for k, v in exp.items()))
    text = "\n".join(L)
    (HERE / "turkey_checks.txt").write_text(text + "\n", encoding="utf-8")
    log.info("\n===== CHECKS =====\n%s", text)


# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=date.fromisoformat, default=FIRST_DAY)
    ap.add_argument("--end", type=date.fromisoformat, default=date.today())
    ap.add_argument("--no-download", action="store_true", help="only rebuild outputs from turkey_raw/")
    a = ap.parse_args()
    setup_logging()
    log.info("=== run %s: %s to %s ===", datetime.now().strftime("%Y-%m-%d %H:%M"), a.start, a.end)

    if not a.no_download:
        download(a.start, a.end)

    df, bad = parse_all(a.start, a.end)
    df = fill_contract_fields(df)
    df = add_multiplier(df)
    df = df.sort_values(["trade_date", "kind", "expiry_date", "contract_code"])
    fut = df[df["kind"] == "index"].reset_index(drop=True)
    stk = df[df["kind"] == "stock"].reset_index(drop=True)

    spot = get_spot(a.start, a.end, fut)
    tlref = get_tlref()
    cbrt = get_cbrt_funding(a.start, a.end)
    mi = model_inputs(fut, spot, tlref, cbrt)

    save(fut[OUT_COLS], "turkey_bist30_futures")
    save(stk[OUT_COLS], "turkey_stock_futures")
    save(spot, "turkey_bist30_spot")
    save(mi, "turkey_model_inputs")
    checks(fut, stk, spot, tlref, cbrt, mi, a.start, a.end, bad)


if __name__ == "__main__":
    main()
