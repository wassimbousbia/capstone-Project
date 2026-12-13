"""Builds EGX_Derivatives_Daily_Log.xlsx from the CSV datasets + reference_inputs.xlsx.
Called by the logger on every run. Also creates reference_inputs.xlsx the first time."""

import csv
from datetime import date, datetime
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.comments import Comment
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

FONT = "Arial"
HDR_FILL = PatternFill("solid", fgColor="1F3864")
REF_HDR_FILL = PatternFill("solid", fgColor="375623")
CALC_HDR_FILL = PatternFill("solid", fgColor="7F6000")
HDR_FONT = Font(name=FONT, bold=True, color="FFFFFF", size=10)
BODY = Font(name=FONT, size=10)
INPUT = Font(name=FONT, size=10, color="0000FF")        # blue = values you type
BOLD = Font(name=FONT, size=10, bold=True)
TITLE = Font(name=FONT, size=14, bold=True, color="1F3864")
NOTE = Font(name=FONT, size=9, italic=True, color="595959")
FLAG_FILL = PatternFill("solid", fgColor="FFF2CC")
EST_FILL = PatternFill("solid", fgColor="FCE4D6")
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
DATE_FMT = "yyyy-mm-dd"


# =============================================================================== helpers
def _hdr(ws, row, headers, fill=HDR_FILL, height=32):
    for j, h in enumerate(headers, 1):
        c = ws.cell(row=row, column=j, value=h)
        c.font, c.fill, c.border = HDR_FONT, fill, BORDER
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[row].height = height


def _cell(ws, r, c, v, fmt=None, font=BODY):
    cell = ws.cell(row=r, column=c, value=v)
    cell.font, cell.border = font, BORDER
    if fmt:
        cell.number_format = fmt
    return cell


def _widths(ws, widths):
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(j)].width = w


def _to_date(v):
    if v in (None, ""):
        return None
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    s = str(v).strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            pass
    return None


def _to_num(v):
    if v in (None, ""):
        return None
    try:
        return float(str(v).replace(",", "").replace("%", ""))
    except ValueError:
        return None


def _read_csv(path):
    p = Path(path)
    if not p.exists():
        return []
    with p.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# =============================================================================== reference file
REF_TABS = {
    # tab: (headers, column kinds, widths)
    "T_Bills": (["Auction Date", "Tenor (days)", "Avg Yield (%)", "Source"],
                ["date", "num", "num", "text"], [14, 12, 14, 70]),
    "Dividends": (["Underlying", "Ex-Dividend Date", "Amount (EGP/share)", "Status", "Source / Notes"],
                  ["text", "date", "num", "text", "text"], [12, 16, 18, 12, 80]),
    "Contract_Specs": (["Contract Code", "Underlying", "Expiry Date", "Multiplier", "Expiry Confirmed?", "Notes"],
                       ["text", "text", "date", "num", "text", "text"], [16, 12, 14, 11, 16, 80]),
    "Policy_Rate": (["Decision Date", "Overnight Deposit (%)", "Overnight Lending (%)", "Source"],
                    ["date", "num", "num", "text"], [14, 18, 18, 80]),
    "Index_Div_Yield": (["Effective From", "EGX30 Dividend Yield (% p.a.)", "Source / Notes"],
                        ["date", "num", "text"], [14, 22, 90]),
}

_TB_SRC = "CBE auction results via Afronomics (afronomicsfeed.com/markets/tbills/egypt) - verify at cbe.org.eg/en/auctions/egp-t-bills"
_TB = [  # auction date, 91d, 182d, 364d   (weighted average accepted yields)
    ("2026-09-01", 24.127, 25.461, 24.992), ("2026-09-08", 24.331, 25.532, 25.117),
    ("2026-09-15", 24.547, 25.657, 25.275), ("2026-09-22", 24.629, 25.685, 25.457),
    ("2026-09-29", 24.561, 25.506, 25.671), ("2026-10-06", 24.247, 25.184, 25.671),
    ("2026-10-13", 23.827, 24.955, 25.670), ("2026-10-20", 23.956, 24.870, 25.705),
    ("2026-10-27", 24.316, 25.166, 25.912),
]


def _third_wed(y, m):
    d = date(y, m, 1)
    return date(y, m, 1 + (2 - d.weekday()) % 7 + 14)


SEED = {
    "T_Bills": [(d, t, y, _TB_SRC) for d, a, b, c in _TB for t, y in ((91, a), (182, b), (364, c))],
    "Dividends": [
        ("COMI", "2026-04-09", 6.00, "Paid", "EGX company page: last coupon payment date 09/04/2026, cash dividend 6 EGP. "
                                              "PAYMENT date shown - replace with the ex-date if you find it."),
        ("TMGH", "2026-05-21", 0.30, "Paid", "EGX company page: last coupon payment date 21/05/2026, cash dividend 0.30 EGP. "
                                              "PAYMENT date shown - replace with the ex-date if you find it."),
    ],
    "Contract_Specs": [
        (code, und, _third_wed(y, m).isoformat(), mult, "No",
         "ESTIMATE: third Wednesday of the expiry month (matches the Sep-2026 expiry on 16 Sep). "
         "Confirm in EGX 'Futures Contract Specifications'.")
        for und, mult in (("EGX30", 1), ("COMI", 100), ("TMGH", 100))
        for code_m, y, m in (("JUN26", 2026, 6), ("SEP26", 2026, 9), ("DEC26", 2026, 12), ("MAR27", 2027, 3))
        for code in [f"{und}F{code_m}"]
        if not (und != "EGX30" and code_m == "JUN26")
    ],
    "Policy_Rate": [
        ("2026-08-20", 19.00, 20.00, "CBE MPC hold - via Regxplora (platform.intelligence.regxelerator.com)"),
        ("2026-09-24", 19.00, 20.00, "CBE MPC hold - via Regxplora. Next meeting reported for 29 Oct 2026: add the result."),
    ],
    "Index_Div_Yield": [
        ("2026-01-01", 0.0, "PLACEHOLDER - fill in! EGX30 is a price index, so its dividend yield lowers the fair futures price. "
                            "Estimate it from EGX30 TR vs EGX30 returns, or from market reports."),
    ],
}


def ensure_reference_file(path: Path):
    path = Path(path)
    if path.exists():
        return
    wb = Workbook()
    ins = wb.active
    ins.title = "Instructions"
    lines = [
        ("Reference Inputs — the values that change weekly or a few times a year", TITLE),
        ("", BODY),
        ("This is YOUR file. The logger never writes to it; it only reads it on every run.", BOLD),
        ("Type only in the coloured tabs, one row per item, no blank rows in the middle. Blue text = values you entered.", BODY),
        ("After editing, save and close, then run:  python egx_derivatives_logger.py --rebuild-only", BODY),
        ("", BODY),
        ("T_Bills — weekly (≈2 min): add each CBE auction's weighted-average yield per tenor (91 / 182 / 364 days).", BODY),
        ("Dividends — when a company announces: Underlying (COMI, TMGH), EX-dividend date, EGP per share.", BODY),
        ("Contract_Specs — when EGX lists new contracts (each quarter): code, underlying, exact expiry date, multiplier.", BODY),
        ("Policy_Rate — after each CBE MPC meeting: decision date and the overnight deposit / lending rates.", BODY),
        ("Index_Div_Yield — EGX30 annual dividend yield assumption; add a row when you update the estimate.", BODY),
        ("", BODY),
        ("Rows pre-filled on 27 Oct 2026 carry their source in the last column. Rows marked ESTIMATE/PLACEHOLDER must be checked.", NOTE),
    ]
    for i, (t, f) in enumerate(lines, 1):
        ins.cell(row=i, column=1, value=t).font = f
    ins.column_dimensions["A"].width = 120

    for tab, (headers, kinds, widths) in REF_TABS.items():
        ws = wb.create_sheet(tab)
        _hdr(ws, 1, headers, fill=REF_HDR_FILL)
        for i, row in enumerate(SEED[tab], start=2):
            for j, (v, k) in enumerate(zip(row, kinds), 1):
                val = _to_date(v) if k == "date" else v
                _cell(ws, i, j, val, DATE_FMT if k == "date" else ("0.000" if k == "num" else None),
                      font=INPUT if k != "text" else BODY)
        _widths(ws, widths)
        ws.freeze_panes = "A2"
    dv = DataValidation(type="list", formula1='"Yes,No"', allow_blank=True)
    wb["Contract_Specs"].add_data_validation(dv)
    dv.add("E2:E500")
    dv2 = DataValidation(type="list", formula1='"Announced,Paid,Expected"', allow_blank=True)
    wb["Dividends"].add_data_validation(dv2)
    dv2.add("D2:D500")
    wb.save(path)


def read_reference(path: Path):
    wb = load_workbook(path, data_only=True, read_only=True)
    out = {}
    for tab, (headers, kinds, _) in REF_TABS.items():
        rows = []
        if tab in wb.sheetnames:
            for r in wb[tab].iter_rows(min_row=2, values_only=True):
                if r is None or r[0] in (None, ""):
                    continue
                vals = []
                for v, k in zip(list(r) + [None] * len(kinds), kinds):
                    vals.append(_to_date(v) if k == "date" else _to_num(v) if k == "num" else (v or ""))
                rows.append(vals)
        out[tab] = rows
    wb.close()
    return out


# =============================================================================== Daily Log (futures)
FUT_COLS = [
    ("trade_date", "Trade Date", 12, DATE_FMT), ("weekday", "Weekday", 11, None),
    ("capture_time_cairo", "Captured (Cairo)", 17, None), ("snapshot_type", "Snapshot", 11, None),
    ("group", "Group", 19, None), ("contract_code", "Contract Code", 15, None),
    ("contract_name", "Contract Name", 44, None), ("underlying", "Underlying", 11, None),
    ("expiry_month", "Expiry Month", 12, None), ("initial_margin", "Initial Margin (EGP)", 13, "#,##0"),
    ("open_price", "Open", 11, "#,##0.000"), ("prev_settlement", "Prev. Settlement", 13, "#,##0.000"),
    ("bid_qty", "Bid Qty", 9, "#,##0"), ("best_bid", "Best Bid", 11, "#,##0.000"),
    ("ask_qty", "Ask Qty", 9, "#,##0"), ("best_ask", "Best Ask", 11, "#,##0.000"),
    ("last_price", "Last", 11, "#,##0.000"), ("settlement_price", "Settlement", 12, "#,##0.000"),
    ("change_pct", "Change %", 10, '0.00"%"'), ("value_egp", "Value (EGP)", 13, "#,##0"),
    ("volume_contracts", "Volume (contracts)", 12, "#,##0"), ("trades", "Trades", 8, "#,##0"),
    ("multiplier", "Multiplier", 10, "#,##0"), ("flags", "Quality Flags", 22, None),
]
SPOT_COLS = [
    ("date", "Date", 12, DATE_FMT), ("symbol", "Symbol", 10, None), ("close", "Close", 12, "#,##0.000"),
    ("open", "Open", 12, "#,##0.000"), ("high", "High", 12, "#,##0.000"), ("low", "Low", 12, "#,##0.000"),
    ("change_pct", "Change %", 10, '0.00"%"'), ("volume", "Volume (shares)", 15, "#,##0"),
    ("value_egp", "Value (EGP)", 16, "#,##0"), ("last_coupon_date", "Last Coupon Date", 15, DATE_FMT),
    ("last_cash_dividend", "Last Cash Dividend (EGP)", 14, "#,##0.00"),
    ("dividend_yield_pct", "Dividend Yield %", 11, "0.00"), ("source", "Source", 24, None),
    ("captured_at", "Captured (Cairo)", 17, None),
]


def _letter(cols, field):
    return get_column_letter([c[0] for c in cols].index(field) + 1)


def _write_table(ws, cols, rows):
    _hdr(ws, 1, [c[1] for c in cols])
    for i, r in enumerate(rows, start=2):
        for j, (field, _, _, fmt) in enumerate(cols, 1):
            raw = r.get(field, "")
            if fmt == DATE_FMT:
                val = _to_date(raw)
            elif fmt:
                val = _to_num(raw)
            else:
                val = raw if raw != "" else None
            _cell(ws, i, j, val, fmt)
    _widths(ws, [c[2] for c in cols])
    return max(2, len(rows) + 1)


# =============================================================================== main builder
def build_workbook(fut_csv, spot_csv, ref_xlsx, xlsx_path):
    fut = _read_csv(fut_csv)
    spot = _read_csv(spot_csv)
    ref = read_reference(ref_xlsx)
    wb = Workbook()

    # ---------------------------------------------------------------- sheets with raw data
    mi = wb.active
    mi.title = "Model Inputs"
    dl = wb.create_sheet("Daily Log")
    fut_last = _write_table(dl, FUT_COLS, fut)
    chk = get_column_letter(len(FUT_COLS) + 1)
    _cell(dl, 1, len(FUT_COLS) + 1, "Value Check (≈1.00)").font = HDR_FONT
    dl.cell(row=1, column=len(FUT_COLS) + 1).fill = HDR_FILL
    V, Q, L, M = (_letter(FUT_COLS, f) for f in ("value_egp", "volume_contracts", "last_price", "multiplier"))
    for i in range(2, len(fut) + 2):
        _cell(dl, i, len(FUT_COLS) + 1, f'=IFERROR({V}{i}/({Q}{i}*{L}{i}*{M}{i}),"")', "0.000")
    dl.column_dimensions[chk].width = 14
    dl.freeze_panes = "G2"
    dl.auto_filter.ref = f"A1:{chk}{fut_last}"
    F = _letter(FUT_COLS, "flags")
    dl.conditional_formatting.add(f"A2:{chk}{fut_last}", FormulaRule(formula=[f"LEN(${F}2)>0"], fill=FLAG_FILL))

    sl = wb.create_sheet("Spot Log")
    spot_last = _write_table(sl, SPOT_COLS, spot)
    sl.freeze_panes = "C2"
    sl.auto_filter.ref = f"A1:{get_column_letter(len(SPOT_COLS))}{spot_last}"

    # ---------------------------------------------------------------- reference copies (values)
    ref_last = {}
    for tab, (headers, kinds, widths) in REF_TABS.items():
        ws = wb.create_sheet("Ref " + tab.replace("_", " "))
        _hdr(ws, 1, headers, fill=REF_HDR_FILL)
        rows = ref[tab]
        if kinds[0] == "date":
            rows = sorted(rows, key=lambda r: r[0] or date.min)     # LOOKUP needs ascending dates
        for i, row in enumerate(rows, start=2):
            for j, (v, k) in enumerate(zip(row, kinds), 1):
                _cell(ws, i, j, v, DATE_FMT if k == "date" else ("0.000" if k == "num" else None))
        _widths(ws, widths)
        ws.cell(row=len(rows) + 3, column=1,
                value="Copied from reference_inputs.xlsx on each run — edit there, not here.").font = NOTE
        ref_last[tab] = max(2, len(rows) + 1)

    def R(tab, col):
        n = ref_last[tab]
        return f"'Ref {tab.replace('_', ' ')}'!${col}$2:${col}${n}"

    def S(field):
        c = _letter(SPOT_COLS, field)
        return f"'Spot Log'!${c}$2:${c}${spot_last}"

    # ---------------------------------------------------------------- Model Inputs (formulas)
    mi["A1"] = "Model Inputs — fair value & mispricing per contract-day"
    mi["A1"].font = TITLE
    mi["A2"] = ("Every cell below is a formula over the Daily Log, Spot Log and Ref tabs. "
                "Fair value: index F* = S×(1+(r−q)×T/365);  stock F* = (S−D)×(1+r×T/365), simple (money-market) interest. "
                "Orange expiry = estimated date.")
    mi["A2"].font = NOTE
    heads = ["Trade Date", "Contract Code", "Underlying", "Futures Settlement", "Trades",
             "Expiry Date", "Expiry Source", "Days to Expiry", "Spot Close (S)",
             "T-Bill Tenor Used", "T-Bill Auction Date", "Risk-free Rate (r)",
             "Dividends to Expiry (D, EGP)", "Index Div. Yield (q)", "Fair Value (F*)",
             "Mispricing (F − F*)", "Mispricing %", "Basis % (F/S − 1)", "Implied Carry (p.a.)",
             "CBE Deposit Rate", "USD/EGP", "Usable for Training?"]
    HR = 4
    _hdr(mi, HR, heads, fill=CALC_HDR_FILL, height=44)
    dA, dF, dH, dI, dR, dV = (_letter(FUT_COLS, f) for f in
                              ("trade_date", "contract_code", "underlying", "expiry_month",
                               "settlement_price", "trades"))
    codes, exps, conf = R("Contract_Specs", "A"), R("Contract_Specs", "C"), R("Contract_Specs", "E")
    tb_d, tb_t, tb_y = R("T_Bills", "A"), R("T_Bills", "B"), R("T_Bills", "C")
    dv_u, dv_d, dv_a = R("Dividends", "A"), R("Dividends", "B"), R("Dividends", "C")
    pr_d, pr_r = R("Policy_Rate", "A"), R("Policy_Rate", "B")
    iy_d, iy_y = R("Index_Div_Yield", "A"), R("Index_Div_Yield", "B")
    sd, ss, sc = S("date"), S("symbol"), S("close")

    fmts = [DATE_FMT, None, None, "#,##0.000", "#,##0", DATE_FMT, None, "#,##0", "#,##0.000",
            "0", DATE_FMT, "0.00%", "#,##0.00", "0.00%", "#,##0.000", "#,##0.000", "0.00%", "0.00%",
            "0.00%", "0.00%", "#,##0.0000", None]
    for k in range(len(fut)):
        i, d = HR + 1 + k, k + 2
        em = f"'Daily Log'!{dI}{d}"
        third_wed = (f"DATE(LEFT({em},4),RIGHT({em},2),1)"
                     f"+MOD(4-WEEKDAY(DATE(LEFT({em},4),RIGHT({em},2),1)),7)+14")
        f = [
            f"='Daily Log'!{dA}{d}",
            f"='Daily Log'!{dF}{d}",
            f"='Daily Log'!{dH}{d}",
            f"=IF('Daily Log'!{dR}{d}=\"\",\"\",'Daily Log'!{dR}{d})",   # blank, not 0, when EGX has no price
            f"='Daily Log'!{dV}{d}",
            f"=IFERROR(INDEX({exps},MATCH(B{i},{codes},0)),{third_wed})",
            f'=IF(ISNUMBER(MATCH(B{i},{codes},0)),IF(INDEX({conf},MATCH(B{i},{codes},0))="Yes",'
            f'"Confirmed","Estimate (Ref tab)"),"Estimate (3rd-Wed rule)")',
            f"=F{i}-A{i}",
            f'=IF(COUNTIFS({sd},A{i},{ss},C{i})=0,"",SUMIFS({sc},{sd},A{i},{ss},C{i}))',
            f"=IF(H{i}<=91,91,IF(H{i}<=182,182,364))",
            f'=IF(_xlfn.MAXIFS({tb_d},{tb_t},J{i},{tb_d},"<="&A{i})=0,"",'
            f'_xlfn.MAXIFS({tb_d},{tb_t},J{i},{tb_d},"<="&A{i}))',
            f'=IF(K{i}="","",SUMIFS({tb_y},{tb_d},K{i},{tb_t},J{i})/100)',
            f'=IF(C{i}="EGX30",0,SUMIFS({dv_a},{dv_u},C{i},{dv_d},">"&A{i},{dv_d},"<="&F{i}))',
            f'=IF(C{i}="EGX30",IFERROR(LOOKUP(A{i},{iy_d},{iy_y})/100,0),0)',
            f'=IF(OR(I{i}="",L{i}=""),"",IF(C{i}="EGX30",I{i}*(1+(L{i}-N{i})*H{i}/365),'
            f'(I{i}-M{i})*(1+L{i}*H{i}/365)))',
            f'=IF(OR(D{i}="",O{i}=""),"",D{i}-O{i})',
            f'=IF(OR(D{i}="",O{i}=""),"",D{i}/O{i}-1)',
            f'=IF(OR(D{i}="",I{i}=""),"",D{i}/I{i}-1)',
            f'=IF(OR(D{i}="",I{i}="",H{i}<=0),"",(D{i}/(I{i}-M{i})-1)*365/H{i})',
            f'=IFERROR(LOOKUP(A{i},{pr_d},{pr_r})/100,"")',
            f'=IF(COUNTIFS({sd},A{i},{ss},"USDEGP")=0,"",SUMIFS({sc},{sd},A{i},{ss},"USDEGP"))',
            f'=IF(AND(E{i}>0,D{i}<>"",O{i}<>""),"Yes","No")',
        ]
        for j, (v, fmt) in enumerate(zip(f, fmts), 1):
            _cell(mi, i, j, v, fmt)
    mi_last = max(HR + 1, HR + len(fut))
    _widths(mi, [12, 15, 11, 13, 8, 12, 19, 9, 12, 9, 12, 11, 13, 11, 13, 13, 11, 11, 11, 10, 10, 11])
    mi.freeze_panes = f"C{HR + 1}"
    mi.auto_filter.ref = f"A{HR}:V{mi_last}"
    mi.conditional_formatting.add(f"F{HR + 1}:G{mi_last}",
                                  FormulaRule(formula=[f'LEFT($G{HR + 1},8)="Estimate"'], fill=EST_FILL))
    mi.conditional_formatting.add(f"V{HR + 1}:V{mi_last}",
                                  FormulaRule(formula=[f'$V{HR + 1}="No"'], fill=FLAG_FILL))
    notes = {
        "I": "Same-day close from the Spot Log. Stock closes appear one run later (EGX company pages show the previous session), so the newest row may be blank until tomorrow.",
        "J": "Nearest T-bill tenor to the days left: ≤91 → 91-day, ≤182 → 182-day, else 364-day.",
        "L": "Latest auction yield for that tenor on or before the trade date (carried forward between auctions).",
        "M": "Sum of dividends with ex-date after the trade date and on/before expiry (Ref Dividends). Undiscounted.",
        "N": "EGX30 dividend yield from Ref Index Div Yield. PLACEHOLDER 0% until you fill it in.",
        "V": "Yes = the contract actually traded (Trades > 0) and fair value could be computed. Train on these rows.",
    }
    for col, txt in notes.items():
        mi[f"{col}{HR}"].comment = Comment(txt, "logger")

    # ---------------------------------------------------------------- Summary
    sm = wb.create_sheet("Summary")
    sm["A1"] = "Coverage Summary"
    sm["A1"].font = TITLE
    sm["A2"] = "Live formulas over the Daily Log and Model Inputs sheets."
    sm["A2"].font = NOTE
    _hdr(sm, 4, ["Contract Code", "Underlying", "Expiry Month", "First Day Logged", "Last Day Logged",
                 "Days Logged", "Days With Trades", "Usable Rows", "Total Volume", "Total Value (EGP)"])
    seen = {}
    for r in fut:
        seen.setdefault(r["contract_code"], (r["underlying"], r["expiry_month"]))
    contracts = sorted(seen.items(), key=lambda kv: (kv[1][1], kv[1][0]))
    rng = lambda fld: f"'Daily Log'!${_letter(FUT_COLS, fld)}$2:${_letter(FUT_COLS, fld)}${fut_last}"
    c_r, d_r, v_r, val_r, t_r = (rng(x) for x in ("contract_code", "trade_date", "volume_contracts", "value_egp", "trades"))
    mi_b, mi_v = f"'Model Inputs'!$B${HR + 1}:$B${mi_last}", f"'Model Inputs'!$V${HR + 1}:$V${mi_last}"
    for k, (code, (und, exp)) in enumerate(contracts):
        i = 5 + k
        vals = [code, und, exp, f"=_xlfn.MINIFS({d_r},{c_r},A{i})", f"=_xlfn.MAXIFS({d_r},{c_r},A{i})",
                f"=COUNTIF({c_r},A{i})", f'=COUNTIFS({c_r},A{i},{t_r},">0")',
                f'=COUNTIFS({mi_b},A{i},{mi_v},"Yes")',
                f"=SUMIF({c_r},A{i},{v_r})", f"=SUMIF({c_r},A{i},{val_r})"]
        for j, (v, fmt) in enumerate(zip(vals, [None, None, None, DATE_FMT, DATE_FMT] + ["#,##0"] * 5), 1):
            _cell(sm, i, j, v, fmt)
    tot = 5 + len(contracts)
    sm.cell(row=tot, column=1, value="TOTAL").font = BOLD
    for j in range(6, 11):
        L_ = get_column_letter(j)
        _cell(sm, tot, j, f"=SUM({L_}5:{L_}{tot - 1})" if contracts else 0, "#,##0", BOLD)
    sm.cell(row=tot + 2, column=1, value="Distinct trading days logged:").font = BOLD
    _cell(sm, tot + 2, 4, f'=SUMPRODUCT(({d_r}<>"")/COUNTIF({d_r},{d_r}&""))' if fut else 0, "#,##0", BOLD)
    _widths(sm, [16, 12, 13, 15, 15, 11, 13, 11, 14, 16])

    # ---------------------------------------------------------------- README
    rd = wb.create_sheet("README")
    lines = [
        ("EGX Derivatives Daily Log — v2", TITLE), ("", BODY),
        ("Tabs", BOLD),
        ("• Model Inputs — one row per contract per day with fair value, mispricing, basis, carry, rates. This is what you model on.", BODY),
        ("• Daily Log — raw futures data from EGX (Derivatives market watch).", BODY),
        ("• Spot Log — EGX30 close (Indices page), CIB/TMG closes (company pages), USD/EGP (Yahoo, optional).", BODY),
        ("• Ref … tabs — copies of reference_inputs.xlsx (T-bills, dividends, contract expiries, policy rate, EGX30 yield).", BODY),
        ("• Summary — coverage per contract.", BODY), ("", BODY),
        ("Rules", BOLD),
        ("• This workbook is rebuilt on every run from the CSVs + reference_inputs.xlsx. Never type here — edit reference_inputs.xlsx.", BODY),
        ("• Do your own analysis in a separate workbook or in Python (pandas.read_csv on the two CSV files).", BODY), ("", BODY),
        ("Formulas and assumptions", BOLD),
        ("• Index fair value F* = S × (1 + (r − q) × T/365). Stock fair value F* = (S − D) × (1 + r × T/365). Simple interest, calendar days.", BODY),
        ("• r = latest CBE T-bill auction yield (tenor nearest to days-to-expiry) on or before the trade date.", BODY),
        ("• Multiplier: EGX30 futures 1 EGP/point; stock futures 100 shares (verified: value = volume × price × multiplier).", BODY),
        ("• Expiry dates not confirmed in Ref Contract Specs are estimated as the 3rd Wednesday of the expiry month (orange).", BODY),
        ("• Settlement on a no-trade day is set by EGX, not traded → those rows are 'Usable for Training? = No'.", BODY),
        ("• Stock spot closes arrive one run late (EGX company pages show the previous session).", BODY), ("", BODY),
        ("Quality flags (Daily Log, yellow)", BOLD),
        ("NO_TRADES · VALUE_CHECK_FAIL (value ≠ volume×price×multiplier ±10%) · SAME_AS_PREV_DAY? (likely holiday) · INTRADAY", BODY),
    ]
    for i, (t, f) in enumerate(lines, 1):
        rd.cell(row=i, column=1, value=t).font = f
    rd.column_dimensions["A"].width = 140

    wb.save(xlsx_path)
