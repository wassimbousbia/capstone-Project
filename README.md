# EGX Derivatives Daily Logger — v2

Every trading day the logger saves:

- **Futures:** EGX derivatives data for all live contracts.
- **Spot:** EGX30, CIB and TMG closing prices.
- **USD/EGP:** optional, only if yfinance is installed.

It then rebuilds one Excel workbook. That workbook calculates **fair value and mispricing for every contract-day**, using the T-bill yields, dividends and expiry dates you keep in `reference_inputs.xlsx`.

## Upgrading from v1 (you already have the logger running)

Copy every file and folder from this zip **into your existing logger folder** and overwrite when Windows asks. The zip contains no data files, so your `egx_derivatives_log.csv` is never replaced. The 19 Oct seed rows sit in `seed_data/` and are only *added* if you don't have them yet. Then run once:

```
pip install -r requirements.txt
python egx_derivatives_logger.py
```

## New setup (first time)

1. Unzip the folder somewhere permanent, e.g. `Documents\EGX_Derivatives_Logger` (not Downloads).
2. Open **Anaconda Prompt** in that folder and run:
   ```
   pip install -r requirements.txt
   python egx_derivatives_logger.py
   ```
   If you get a "table not found" error, EGX's bot protection blocked the plain request. Run:
   `pip install playwright` and then `python -m playwright install chromium`.
3. Double-click `setup_daily_task.bat`. It schedules the logger for Sun–Thu at 16:00 and catches up if the laptop was off.
4. Optional, but do it once: run `python backfill_spot.py`. It fills spot and USD/EGP history since 1 March 2026 from Yahoo Finance.

## Your weekly 5 minutes: `reference_inputs.xlsx`

| Tab | When to update | What to enter |
|---|---|---|
| T_Bills | Weekly, after the CBE auction | Auction date, tenor (91/182/364), weighted-average yield % |
| Dividends | When CIB/TMG announce | Underlying, **ex**-dividend date, EGP per share |
| Contract_Specs | Each quarter, when new contracts list | Code, underlying, exact expiry date, multiplier. Set "Expiry Confirmed?" to Yes once checked. |
| Policy_Rate | After each CBE MPC meeting | Date, overnight deposit %, lending % |
| Index_Div_Yield | When you have an estimate | EGX30 annual dividend yield %. **Currently a 0% placeholder.** |

Save and close the file, then run `python egx_derivatives_logger.py --rebuild-only`.

Items to check now, marked in the file:
1. **Expiry dates:** estimated as the 3rd Wednesday of the month. Confirm them in EGX's *Futures Contract Specifications*.
2. **EGX30 dividend yield:** the 0% placeholder pushes the index fair value up.
3. **Dividend dates:** the pre-filled ones are *payment* dates. Replace them with ex-dates.
4. **Policy rate:** add the result of the 29 Oct MPC meeting.

## Files

| File | What it is |
|---|---|
| `egx_derivatives_log.csv` | Futures master data. Back it up. |
| `egx_spot_log.csv` | Spot and FX master data. Back it up. |
| `reference_inputs.xlsx` | **The only file you edit.** |
| `EGX_Derivatives_Daily_Log.xlsx` | Rebuilt on every run. Main tab: **Model Inputs**. Don't type in it. |
| `raw_html/` | The raw EGX pages, saved every day as an audit trail. |
| `logger.log` | Run history. |

## Good to know
- **Stock closes arrive one day late.** EGX's company pages show the previous session, so the newest row of CIB/TMG futures shows a blank spot price until the next run.
- **Use the "Usable for Training? = Yes" rows.** On no-trade days the settlement price is set by EGX, not by a real trade.
- **Rows marked Yahoo are backups.** The `source` column in the Spot Log shows where each spot price came from. EGX data is always kept over Yahoo data.
