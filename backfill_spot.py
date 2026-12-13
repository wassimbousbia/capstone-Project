"""
One-time backfill of spot and FX history from Yahoo Finance (run on your laptop).

Fills egx_spot_log.csv with daily closes since the futures market opened, so the Model Inputs sheet
has a spot price for every futures day you log or reconstruct.  Rows that already came from EGX are
never overwritten (EGX is the primary source; Yahoo only fills gaps).

    pip install yfinance
    python backfill_spot.py                      # from 2026-03-01
    python backfill_spot.py --start 2025-01-01   # longer history (e.g. for volatility features)

Tickers: ^CASE30 (EGX30), COMI.CA (CIB), TMGH.CA (TMG), EGP=X (USD/EGP).
Yahoo's Egyptian data can have gaps or late corrections - spot-check a few dates against EGX.
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

from egx_derivatives_logger import SPOT_CSV_NAME, upsert_spot

TICKERS = {"EGX30": "^CASE30", "COMI": "COMI.CA", "TMGH": "TMGH.CA", "USDEGP": "EGP=X"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-03-01")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent))
    args = ap.parse_args()
    try:
        import yfinance as yf
    except ImportError:
        sys.exit("Install it first:  pip install yfinance")

    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    rows = []
    for sym, ticker in TICKERS.items():
        df = yf.download(ticker, start=args.start, progress=False, auto_adjust=False)
        if df is None or df.empty:
            print(f"{sym:7s} {ticker:9s} -> no data returned")
            continue

        def col(name):
            s = df[name]
            return s.iloc[:, 0] if hasattr(s, "columns") else s

        o, h, l, c = col("Open"), col("High"), col("Low"), col("Close")
        v = col("Volume") if "Volume" in df else None
        n = 0
        for ts in c.dropna().index:
            rows.append({"date": ts.date().isoformat(), "symbol": sym, "close": round(float(c[ts]), 4),
                         "open": round(float(o[ts]), 4), "high": round(float(h[ts]), 4),
                         "low": round(float(l[ts]), 4),
                         "volume": int(v[ts]) if v is not None and v[ts] == v[ts] and sym != "USDEGP" else "",
                         "source": f"Yahoo Finance {ticker}", "captured_at": stamp})
            n += 1
        print(f"{sym:7s} {ticker:9s} -> {n} days ({c.index.min().date()} to {c.index.max().date()})")

    total = upsert_spot(Path(args.out) / SPOT_CSV_NAME, rows)
    print(f"Spot log now has {total} rows. Run:  python egx_derivatives_logger.py --rebuild-only")


if __name__ == "__main__":
    main()
