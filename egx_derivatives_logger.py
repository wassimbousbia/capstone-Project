"""
EGX Derivatives Daily Logger  -  version 2
==========================================
Every trading day this script saves:
  1. FUTURES  - the EGX "Today's Market Watch - Derivatives" table (all live contracts)
  2. SPOT     - EGX30 index close (Indices page) + CIB and TMG closing prices (company pages)
  3. FX       - USD/EGP daily rate (optional, via yfinance if installed)
...and rebuilds EGX_Derivatives_Daily_Log.xlsx, which joins everything with your hand-kept
reference_inputs.xlsx (T-bill yields, dividends, contract expiry dates, policy rate) and
computes fair value and mispricing for every contract-day.

Outputs (same folder as this script unless --out is given):
  egx_derivatives_log.csv          futures master dataset  (one row per contract per session)
  egx_spot_log.csv                 spot/FX master dataset  (one row per symbol per session)
  reference_inputs.xlsx            YOUR file - edit it weekly (created on first run if missing)
  EGX_Derivatives_Daily_Log.xlsx   rebuilt every run - do not type in it
  raw_html/                        raw pages saved every day (audit trail)
  logger.log                       run history

Usage:
  python egx_derivatives_logger.py                       # normal daily run
  python egx_derivatives_logger.py --from-file page.html --date 2026-10-19
                                                          # parse a derivatives page you saved
  python egx_derivatives_logger.py --rebuild-only         # just rebuild the Excel (after editing references)

Run once per trading day after the close (16:00 Cairo, Sun-Thu). Safe to run late: on Fri/Sat, or before
10:00, futures data is filed under the previous session's date. Spot rows always use the date EGX prints.
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

try:
    from zoneinfo import ZoneInfo
    CAIRO = ZoneInfo("Africa/Cairo")          # on Windows this needs: pip install tzdata
except Exception:                              # pragma: no cover
    CAIRO = None

import requests
from bs4 import BeautifulSoup

BASE = "https://www.egx.com.eg/en/"
DERIV_URL = BASE + "Derivatives.aspx"
INDEX_URL = BASE + "Indices.aspx"
COMPANY_URL = BASE + "CompanyDetails.aspx?ISIN={isin}"
GRID_ID = "ctl00_C_MarketDerivativesControl_GridView1"

# Underlying stocks of the single-stock futures: symbol -> ISIN.  Add a line when EGX lists a new one.
STOCKS = {
    "COMI": "EGS60121C018",   # Commercial International Bank (CIB)
    "TMGH": "EGS691S1C011",   # T M G Holding (Talaat Moustafa)
}
FX_TICKERS = {"USDEGP": "EGP=X"}  # Yahoo Finance ticker for USD/EGP

USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/126.0 Safari/537.36 "
              "(AUC senior-project research logger; a few requests/day)")
END_OF_DAY_HOUR = 15          # futures snapshots before 15:00 Cairo are flagged "intraday"
MARKET_OPEN_HOUR = 10         # before 10:00 Cairo the page still shows the previous session
PAUSE_BETWEEN_PAGES = 4       # seconds - be polite to EGX's server

CSV_NAME = "egx_derivatives_log.csv"
SPOT_CSV_NAME = "egx_spot_log.csv"
XLSX_NAME = "EGX_Derivatives_Daily_Log.xlsx"
REF_NAME = "reference_inputs.xlsx"

FIELDS = [
    "trade_date", "weekday", "capture_time_cairo", "snapshot_type",
    "group", "contract_code", "contract_name", "underlying", "expiry_month",
    "initial_margin", "open_price", "prev_settlement",
    "bid_qty", "best_bid", "ask_qty", "best_ask",
    "last_price", "settlement_price", "change_pct",
    "value_egp", "volume_contracts", "trades",
    "multiplier", "flags",
]
SPOT_FIELDS = [
    "date", "symbol", "close", "open", "high", "low", "change_pct",
    "volume", "value_egp", "last_coupon_date", "last_cash_dividend", "dividend_yield_pct",
    "source", "captured_at",
]

MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}

log = logging.getLogger("egx")


# =========================================================================== fetching
_session = None


def session() -> requests.Session:
    global _session
    if _session is None:
        _session = requests.Session()
        _session.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9",
                                 "Accept": "text/html,application/xhtml+xml"})
    return _session


def fetch_with_requests(url: str, must_contain: str) -> str:
    for attempt in range(3):
        r = session().get(url, timeout=45)
        if must_contain in r.text:
            return r.text
        time.sleep(5)          # EGX's firewall sometimes needs a second hit with cookies
    raise RuntimeError(f"Page fetched but expected content not found: {url}")


def fetch_with_playwright(url: str, must_contain: str) -> str:
    from playwright.sync_api import sync_playwright   # optional dependency
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(user_agent=USER_AGENT)
        page.goto(url, timeout=90_000)
        page.wait_for_selector(f"#{must_contain}", timeout=90_000)
        html = page.content()
        browser.close()
        return html


class RealChrome:
    """EGX's F5 bot check blocks plain requests and Playwright-launched browsers, but lets an ordinary
    Chrome through. So we start normal Chrome ourselves (own profile, so the bot-check cookie is kept
    between runs), attach to it over the DevTools port, and reuse that one window for every page."""
    PORT = 9333

    def __init__(self, profile_dir: Path):
        self.profile_dir = profile_dir
        self.proc = self.pw = self.page = None

    def _start(self):
        import socket, subprocess
        from playwright.sync_api import sync_playwright   # optional dependency
        exe = next((p for p in CHROME_PATHS if Path(p).exists()), None)
        if not exe:
            raise RuntimeError("Google Chrome not found")
        self.proc = subprocess.Popen([exe, f"--remote-debugging-port={self.PORT}",
                                      f"--user-data-dir={self.profile_dir}", "--no-first-run",
                                      "--no-default-browser-check", "--window-size=1200,800",
                                      "--window-position=-2000,0",       # off-screen, still renders
                                      "about:blank"])
        for _ in range(60):
            try:
                socket.create_connection(("127.0.0.1", self.PORT), 1).close()
                break
            except OSError:
                time.sleep(0.5)
        self.pw = sync_playwright().start()
        ctx = self.pw.chromium.connect_over_cdp(f"http://127.0.0.1:{self.PORT}").contexts[0]
        self.page = ctx.pages[0] if ctx.pages else ctx.new_page()

    def get(self, url: str, must_contain: str) -> str:
        if self.page is None:
            self._start()
        for attempt in range(2):
            try:
                self.page.goto(url, timeout=90_000)
                self.page.wait_for_selector(f"#{must_contain}", timeout=90_000)
                return self.page.content()
            except Exception as e:
                log.warning("Chrome attempt %d failed for %s: %s", attempt + 1, url, str(e).splitlines()[0])
        raise RuntimeError(f"Chrome could not load the real page: {url}")

    def close(self):
        try:
            if self.pw:
                self.pw.stop()
        finally:
            if self.proc:
                self.proc.terminate()


CHROME_PATHS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
                str(Path.home() / r"AppData\Local\Google\Chrome\Application\chrome.exe")]
_chrome: RealChrome | None = None


def fetch(url: str, must_contain: str) -> str:
    """must_contain = an element id that only exists when the real page (not a bot check) loaded."""
    if _chrome is not None:
        try:
            return _chrome.get(url, must_contain)
        except Exception as e:
            log.warning("Real-Chrome fetch failed (%s). Trying a plain request...", e)
    try:
        return fetch_with_requests(url, must_contain)
    except Exception as e:
        log.warning("Plain request failed for %s (%s). Trying a headless browser...", url, e)
    try:
        return fetch_with_playwright(url, must_contain)
    except ImportError:
        raise RuntimeError(
            "Could not get the page with a plain request, and Playwright is not installed.\n"
            "Fix: pip install playwright  then  python -m playwright install chromium\n"
            "Or open the page in your browser, press Ctrl+S, and run with --from-file.")


# =========================================================================== dates
def now_cairo() -> datetime:
    return datetime.now(CAIRO) if CAIRO else datetime.now()


def previous_business_day(d: date) -> date:
    d -= timedelta(days=1)
    while d.weekday() in (4, 5):            # Egypt weekend: Friday=4, Saturday=5
        d -= timedelta(days=1)
    return d


def effective_trade_date(now: datetime):
    """Which futures session is the Derivatives page showing right now?
    Fri/Sat -> last Thursday; Sun-Thu before 10:00 -> previous business day; else today.
    Returns (date, captured_after_that_session_closed)."""
    d = now.date()
    if d.weekday() in (4, 5) or now.hour < MARKET_OPEN_HOUR:
        return previous_business_day(d), True
    return d, False


def egx_date(text: str):
    m = re.search(r"(\d{1,2})/(\d{1,2})/(\d{4})", text or "")
    return date(int(m.group(3)), int(m.group(2)), int(m.group(1))) if m else None


# =========================================================================== parsing helpers
def num(text):
    if text is None:
        return None
    t = str(text).replace("\xa0", " ").replace(",", "").replace("%", "").strip()
    if t in ("", "-", "--"):
        return None
    try:
        return float(t)
    except ValueError:
        return None


def direct_rows(table):
    rows = []
    for child in table.children:
        if getattr(child, "name", None) == "tr":
            rows.append(child)
        elif getattr(child, "name", None) in ("tbody", "thead", "tfoot"):
            rows.extend(c for c in child.children if getattr(c, "name", None) == "tr")
    return rows


def contract_meta(code: str, name: str):
    """EGX30FDEC26 -> ('EGX30', '2026-12'); COMIFMAR27 -> ('COMI', '2027-03')."""
    m = re.match(r"^([A-Z0-9]+?)F([A-Z]{3})(\d{2})$", code or "")
    if m and m.group(2) in MONTHS:
        return m.group(1), f"20{m.group(3)}-{MONTHS[m.group(2)]:02d}"
    m2 = re.search(r"(January|February|March|April|May|June|July|August|September|October|"
                   r"November|December)\s*(\d{4})", name or "", re.I)
    exp = f"{m2.group(2)}-{MONTHS[m2.group(1)[:3].upper()]:02d}" if m2 else ""
    return (code or name.split()[0]), exp


# =========================================================================== futures
def parse_derivatives(html: str):
    soup = BeautifulSoup(html, "html.parser")
    grid = soup.find("table", id=GRID_ID)
    if grid is None:
        raise RuntimeError("Derivatives table not found in the HTML.")
    out, group = [], ""
    for tr in direct_rows(grid):
        title = tr.find("div", class_="drv-group-title")
        if title:
            group = title.get_text(strip=True)
            continue
        if "RowStyle" not in " ".join(tr.get("class") or []):
            continue
        tds = [c for c in tr.children if getattr(c, "name", None) == "td"]
        if len(tds) < 14:
            log.warning("Skipping a row with %d cells (layout change?)", len(tds))
            continue
        name_el = tds[0].find("span", id=re.compile(r"_lblName$"))
        name = name_el.get_text(" ", strip=True) if name_el else tds[0].get_text(" ", strip=True)
        name = re.sub(r"\s+", " ", name.replace("–", "-")).strip()
        link = tds[0].find("a", href=re.compile(r"ISIN=", re.I))
        code = ""
        if link:
            mm = re.search(r"ISIN=([A-Za-z0-9]+)", link["href"])
            code = mm.group(1).upper() if mm else ""
        underlying, expiry = contract_meta(code, name)
        v = [c.get_text(" ", strip=True) for c in tds[1:14]]
        is_index = "index" in group.lower() or "index" in name.lower()
        out.append({
            "group": group or ("Index Futures" if is_index else "Single Stock Futures"),
            "contract_code": code or name, "contract_name": name,
            "underlying": underlying, "expiry_month": expiry,
            "initial_margin": num(v[0]), "open_price": num(v[1]), "prev_settlement": num(v[2]),
            "bid_qty": num(v[3]), "best_bid": num(v[4]), "ask_qty": num(v[5]), "best_ask": num(v[6]),
            "last_price": num(v[7]), "settlement_price": num(v[8]), "change_pct": num(v[9]),
            "value_egp": num(v[10]), "volume_contracts": num(v[11]), "trades": num(v[12]),
            # EGX30 futures: 1 EGP per index point; single-stock futures: 100 shares per contract.
            "multiplier": 1 if is_index else 100,
        })
    if not out:
        raise RuntimeError("Table found but no contract rows parsed.")
    return out


def add_flags(new_rows, history):
    prev = {}
    cur = new_rows[0]["trade_date"] if new_rows else ""
    for r in sorted(history, key=lambda h: h["trade_date"]):
        if r["trade_date"] < cur:
            prev[r["contract_code"]] = r
    for r in new_rows:
        flags = []
        vol, trades = r.get("volume_contracts") or 0, r.get("trades") or 0
        if vol == 0 or trades == 0:
            flags.append("NO_TRADES")
        price = r.get("last_price") or r.get("settlement_price")
        if vol and price and r.get("value_egp"):
            ratio = r["value_egp"] / (vol * price * r["multiplier"])
            if not 0.9 <= ratio <= 1.1:
                flags.append("VALUE_CHECK_FAIL")
        p = prev.get(r["contract_code"])
        if p:
            same = all(num(p.get(k, "")) == r.get(k)
                       for k in ("settlement_price", "value_egp", "volume_contracts", "trades"))
            if same and vol:
                flags.append("SAME_AS_PREV_DAY?")
        if r["snapshot_type"] == "intraday":
            flags.append("INTRADAY")
        r["flags"] = ";".join(flags)
    return new_rows


# =========================================================================== spot
def parse_index_page(html: str, captured_at: str):
    soup = BeautifulSoup(html, "html.parser")

    def g(i):
        el = soup.find(id=f"ctl00_C_M_{i}")
        return el.get_text(strip=True) if el else ""

    d = egx_date(g("lbldateIndex"))
    close = num(g("lblvalueIndex"))
    if not d or close is None:
        raise RuntimeError("EGX30 value/date not found on Indices page.")
    return {"date": d.isoformat(), "symbol": "EGX30", "close": close, "open": num(g("lblOpen")),
            "high": num(g("lblHigh")), "low": num(g("lblLow")), "change_pct": num(g("lblchangeIndex")),
            "source": "EGX Indices.aspx", "captured_at": captured_at}


def parse_company_page(html: str, symbol: str, captured_at: str):
    """Reads the 'Additional Information as of Last Trading Date' block by its labels."""
    soup = BeautifulSoup(html, "html.parser")
    kv = {}
    for td in soup.find_all("td"):
        strong = td.find("strong")
        nxt = td.find_next_sibling("td")
        if strong and nxt is not None:
            kv[strong.get_text(" ", strip=True).rstrip(":").strip()] = nxt.get_text(" ", strip=True)
    hdr = soup.find(string=re.compile(r"as of Last Trading Date", re.I))
    d = egx_date(hdr.find_parent("td").get_text(" ", strip=True)) if hdr else None
    close = num(kv.get("Closing Price"))
    if not d or close is None:
        raise RuntimeError(f"Closing price/date not found on {symbol} company page.")
    coupon = egx_date(kv.get("Coupon Payment Date", ""))
    return {"date": d.isoformat(), "symbol": symbol, "close": close,
            "volume": num(kv.get("Traded Volume")), "value_egp": num(kv.get("Traded Value")),
            "last_coupon_date": coupon.isoformat() if coupon else "",
            "last_cash_dividend": num(kv.get("Cash Dividends L.E./$")),
            "dividend_yield_pct": num(kv.get("Dividend Yield")),
            "source": "EGX CompanyDetails.aspx", "captured_at": captured_at}


def fetch_spot(out: Path, captured_at: str, stamp: str):
    rows = []
    try:
        html = fetch(INDEX_URL, "ctl00_C_M_lblvalueIndex")
        (out / "raw_html" / f"{stamp}_EGX30.html").write_text(html, encoding="utf-8")
        rows.append(parse_index_page(html, captured_at))
    except Exception as e:
        log.warning("EGX30 spot not captured: %s", e)
    for sym, isin in STOCKS.items():
        time.sleep(PAUSE_BETWEEN_PAGES)
        try:
            html = fetch(COMPANY_URL.format(isin=isin), "ctl00_C_C_Label15")
            (out / "raw_html" / f"{stamp}_{sym}.html").write_text(html, encoding="utf-8")
            rows.append(parse_company_page(html, sym, captured_at))
        except Exception as e:
            log.warning("%s spot not captured: %s", sym, e)
    return rows


def fetch_fx(captured_at: str, start: str | None = None):
    """USD/EGP from Yahoo Finance (optional). Returns [] if yfinance isn't installed or fails."""
    try:
        import yfinance as yf
    except ImportError:
        log.info("yfinance not installed - skipping USD/EGP (pip install yfinance to enable).")
        return []
    rows = []
    for sym, ticker in FX_TICKERS.items():
        try:
            df = yf.download(ticker, start=start, period=None if start else "1mo",
                             progress=False, auto_adjust=False)
            if df is None or df.empty:
                continue
            close = df["Close"]
            if hasattr(close, "columns"):          # newer yfinance returns a 1-column frame
                close = close.iloc[:, 0]
            for ts, val in close.dropna().items():
                rows.append({"date": ts.date().isoformat(), "symbol": sym, "close": round(float(val), 4),
                             "source": f"Yahoo Finance {ticker}", "captured_at": captured_at})
        except Exception as e:
            log.warning("FX %s not captured: %s", sym, e)
    return rows


def upsert_spot(path: Path, new_rows):
    """Insert/replace by (date, symbol). EGX rows always win over Yahoo rows for the same key."""
    existing = {(r["date"], r["symbol"]): r for r in read_csv(path)}
    for r in new_rows:
        key = (r["date"], r["symbol"])
        old = existing.get(key)
        if old and old.get("source", "").startswith("EGX") and not r.get("source", "").startswith("EGX"):
            continue
        existing[key] = r
    rows = sorted(existing.values(), key=lambda r: (r["date"], r["symbol"]))
    write_csv(path, rows, SPOT_FIELDS)
    return len(rows)


# =========================================================================== storage
def read_csv(path: Path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fmt_cell(v):
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def write_csv(path: Path, rows, fields):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt_cell(r.get(k)) for k in fields})
    tmp.replace(path)


def merge_seed_data(out: Path):
    """Adds the rows shipped in seed_data/ (e.g. 19 Oct 2026) if they are not in your data yet.
    Never overwrites or deletes anything you already logged."""
    seed = Path(__file__).resolve().parent / "seed_data"
    for name, fields, key in ((CSV_NAME, FIELDS, ("trade_date", "contract_code")),
                              (SPOT_CSV_NAME, SPOT_FIELDS, ("date", "symbol"))):
        src = seed / name
        if not src.exists():
            continue
        mine = read_csv(out / name)
        have = {tuple(r[k] for k in key) for r in mine}
        add = [r for r in read_csv(src) if tuple(r[k] for k in key) not in have]
        if add:
            rows = sorted(mine + add, key=lambda r: tuple(r[k] for k in key))
            write_csv(out / name, rows, fields)
            log.info("Added %d seed rows to %s.", len(add), name)


# =========================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent), help="output folder")
    ap.add_argument("--from-file", help="parse a saved Derivatives page instead of downloading")
    ap.add_argument("--date", help="trade date YYYY-MM-DD for --from-file (default: today in Cairo)")
    ap.add_argument("--capture-time", help="with --from-file: 'YYYY-MM-DD HH:MM' Cairo time the page was saved")
    ap.add_argument("--no-spot", action="store_true", help="skip spot prices and FX")
    ap.add_argument("--no-excel", action="store_true", help="only update the CSV files")
    ap.add_argument("--rebuild-only", action="store_true", help="only rebuild the Excel workbook")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "raw_html").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(out / "logger.log", encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)])

    from build_excel import build_workbook, ensure_reference_file
    ensure_reference_file(out / REF_NAME)
    merge_seed_data(out)

    global _chrome
    if not args.rebuild_only and not args.from_file:
        _chrome = RealChrome(out / "chrome_profile")
    try:
        run_capture(args, out)
    finally:
        if _chrome is not None:
            _chrome.close()

    # ---- 4. Excel
    if not args.no_excel:
        try:
            build_workbook(out / CSV_NAME, out / SPOT_CSV_NAME, out / REF_NAME, out / XLSX_NAME)
            log.info("Excel updated: %s", out / XLSX_NAME)
        except PermissionError:
            log.warning("Excel file is open - close it. CSVs were saved; Excel will update next run.")
    return 0


def run_capture(args, out: Path):
    if not args.rebuild_only:
        now = now_cairo()
        late_capture = False
        if args.date:
            tdate = date.fromisoformat(args.date)
        else:
            tdate, late_capture = effective_trade_date(now)
            if late_capture:
                log.info("Outside market days/hours: the Derivatives page still shows %s's session, "
                         "so futures data is filed under %s.", tdate.strftime("%A"), tdate)

        # ---- 1. futures
        if args.from_file:
            html = Path(args.from_file).read_text(encoding="utf-8", errors="ignore")
            ct = (datetime.strptime(args.capture_time, "%Y-%m-%d %H:%M") if args.capture_time
                  else (None if args.date else now))
            capture_time = ct.strftime("%Y-%m-%d %H:%M") if ct else ""
            snapshot = "end_of_day" if (ct is None or ct.hour >= END_OF_DAY_HOUR) else "intraday"
        else:
            html = fetch(DERIV_URL, GRID_ID)
            capture_time = now.strftime("%Y-%m-%d %H:%M")
            snapshot = "end_of_day" if (late_capture or now.hour >= END_OF_DAY_HOUR) else "intraday"

        (out / "raw_html" / f"{tdate.isoformat()}.html").write_text(html, encoding="utf-8")
        parsed = parse_derivatives(html)
        for r in parsed:
            r.update(trade_date=tdate.isoformat(), weekday=tdate.strftime("%A"),
                     capture_time_cairo=capture_time, snapshot_type=snapshot)
        csv_path = out / CSV_NAME
        history = [h for h in read_csv(csv_path) if h["trade_date"] != tdate.isoformat()]
        parsed = add_flags(parsed, history)
        all_rows = sorted(history + parsed, key=lambda r: (r["trade_date"], r["group"], r["contract_code"]))
        write_csv(csv_path, all_rows, FIELDS)
        log.info("FUTURES: logged %d contracts for %s (%s). Dataset: %d rows.",
                 len(parsed), tdate, snapshot, len(all_rows))
        for r in parsed:
            log.info("  %-14s settle=%-10s vol=%-5s trades=%-3s %s", r["contract_code"],
                     r["settlement_price"], r["volume_contracts"], r["trades"], r["flags"])

        # ---- 2. spot + 3. FX  (live runs only; a failure here never loses the futures data)
        if not args.from_file and not args.no_spot:
            stamp = now.strftime("%Y-%m-%d")
            spot = fetch_spot(out, capture_time, stamp) + fetch_fx(capture_time)
            n = upsert_spot(out / SPOT_CSV_NAME, spot)
            for r in spot:
                if r["source"].startswith("EGX"):
                    log.info("SPOT: %-6s %s close=%s", r["symbol"], r["date"], r["close"])
            log.info("SPOT/FX dataset: %d rows.", n)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        log.exception("FAILED: %s", e)
        sys.exit(1)
