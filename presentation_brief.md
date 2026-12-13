# Presentation brief: Transfer learning for futures mispricing (Turkey -> Egypt)

Status as of 14 Nov 2026, after the full Turkey build.

---

## 1. The project in one sentence

We train a deep learning model to predict futures **mispricing** on a mature emerging market
(Turkey, Borsa Istanbul) and **transfer** it to a new, thin market (Egypt, EGX), where there is
not enough history to train a model from scratch.

## 2. Why this matters (motivation)

- EGX launched its derivatives market only recently: **6 listed contracts**
  (EGX30 index futures + single-stock futures on COMI and TMGH, Dec-26 and Mar-27 expiries).
- Trading is very thin: median **23 contracts/day, about 2 trades per contract per day**;
  EGX30 index futures trade about **6 contracts/day**.
- In a thin, new market prices can drift away from fair value (mispricing), creating risk for
  hedgers and opportunity for arbitrageurs. Nobody can study it statistically yet because there is
  no history.
- Turkey is a good teacher market: emerging market, high and volatile interest rates, inflation,
  currency stress, and an index futures market with 10+ years of daily data.

## 3. What we are calculating

### Fair (theoretical) futures price: cost of carry

    F* = S x (1 + r x T / 365)

| Symbol | Meaning | Source |
|---|---|---|
| S | spot index level (close) | BIST 30 (Yahoo XU030.IS) / EGX30 |
| r | annual risk-free rate (simple, ACT/365) | TLREF (from 28 Dec 2018), CBRT funding cost before that |
| T | calendar days to expiry | contract expiry date |
| F | actual futures settlement price | exchange daily bulletin |

(Full form: F* = S x (1 + r x T/365) - expected dividends. Dividends are not yet included; see limitations.)

### Mispricing (the thing we study)

    mispricing_% = (F / F* - 1) x 100

- Positive = futures **too expensive** (sell futures, buy spot).
- Negative = futures **too cheap** (buy futures, sell spot).
- Annualised version: implied carry - r, where implied carry = (F/S - 1) x 365 / T.

### Model target (what the model predicts)

**Tomorrow's mispricing of the same contract** (`mispricing_next`), given today's information.
Also available: the change in mispricing (`mispricing_change_next`).

## 4. Why transfer learning

- Deep learning needs thousands of observations. Egypt has 11 trading days (66 contract-days).
- Transfer learning: **pre-train** on the data-rich source market (Turkey), then **fine-tune**
  on the small target market (Egypt).
- The mispricing mechanics (cost of carry, rates, time to expiry, liquidity, volatility) are the
  same everywhere; only the levels differ. That is what makes transfer plausible.

## 5. Data

### 5.1 Source market: Turkey (Borsa Istanbul derivatives market, VIOP)

- Daily derivatives bulletins downloaded for every trading day **2 Jan 2013 to Nov 2026**
  (3,482 files: old Turkish .xls format to Mar 2017, English .csv after).
- Instruments kept: **BIST 30 index futures** (main) and **single-stock futures** (later).
- BIST 30 index futures are in the bulletins from **5 Aug 2013** (earlier 2013 files have no
  XU030 futures). Interest rate available for every day, so the whole period is usable.
- **11,605 BIST 30 futures contract-days, 3,331 trading days, 83 contracts (Aug 2013 - Nov 2026).**
- **335,549 single-stock futures rows, 63 stocks, 5,296 contracts** (for later pooling).
- Quality checks, full period:
  - 0 missing trading days since Aug 2013 (136 exchange holidays identified, 0 download failures).
  - Settlement continuity: 11,348 day pairs, only 3 breaks, all on 27 Jul 2020 when the index
    and contract were rescaled (x10 price, multiplier 100 -> 10). Detected and handled.
  - Traded value = volume x price x multiplier: 11,441 of 11,453 rows; the 12 exceptions are the
    same rescaling week.
  - Spot matched for 3,311 of 3,331 days (20 days missing in Yahoo; dropped).

**Attributes per contract per day (raw tables):**

| Attribute | Meaning |
|---|---|
| trade_date | trading day |
| contract_code | e.g. F_XU0300226 = BIST 30, Feb 2026 expiry |
| underlying | XU030 (BIST 30) or the stock ticker |
| expiry_date | contract expiry (from bulletin; estimated for some pre-2017 contracts, flagged) |
| settlement_price | official daily settlement price (used as F) |
| prev_settlement | previous day's settlement |
| open / high / low / last_price / vwap | intraday prices |
| volume_contracts | number of contracts traded |
| trades | number of trades |
| value_try | traded value in Turkish lira |
| open_interest | open positions at end of day |
| multiplier | contract size (implied from value / volume / price) |

### 5.2 Target market: Egypt (EGX)

- Automated logger capturing the EGX derivatives page every trading day since **19 Oct 2026**.
- **6 contracts:** EGX30 futures Dec-26 / Mar-27; COMI futures Dec-26 / Mar-27; TMGH futures Dec-26 / Mar-27.
- Attributes: trade_date, contract_code, underlying, expiry_month, **initial_margin**
  (5,500 EGP index, 1,500-1,600 EGP stocks), open, prev_settlement, bid/ask and quantities,
  last, settlement, change %, value EGP, volume, trades, multiplier (1 for index, 100 for stocks).
- Spot log: EGX30, COMI, TMGH closes plus dividend fields; USD/EGP rate.
- Same column layout as the Turkey tables, so one model can read both.

### 5.3 Interest rates

| Market | Rate | Coverage |
|---|---|---|
| Turkey | TLREF (Turkish lira overnight reference rate) | 28 Dec 2018 onward |
| Turkey | CBRT weighted average funding cost (EVDS TP.APIFON4) | 2013 onward, used before TLREF; tracks TLREF closely (corr 0.998) |
| Egypt | to be added (CBE overnight rate / T-bill yield) | pending |

## 6. Final training dataset (Turkey, BIST 30 index futures)

One row per contract per trading day. File: `turkey_final_dataset.csv`.

**Features (inputs):**

| Feature | Why it matters |
|---|---|
| days_to_expiry | mispricing converges to 0 at expiry |
| contract_rank | front month vs. deferred contracts behave differently |
| risk_free_rate, rate_change_5d | carry cost; Turkish rates moved a lot |
| spot_ret_1d, spot_ret_5d | futures lag/lead spot after big moves |
| spot_vol_20d | volatility widens mispricing (arbitrage is riskier) |
| log_volume, trades, log_open_interest, oi_change | liquidity: thin contracts misprice more |
| mispricing_pct (today), mispricing_lag1, mispricing_lag5_mean | mispricing is persistent |

**Target:** mispricing_next (tomorrow's mispricing, %).

**Size: 11,319 contract-days (3,310 trading days, Aug 2013 - Nov 2026), 10,868 train-ready.**
(233 rows with |mispricing| > 10% are flagged and excluded: all are illiquid 3rd/4th contracts in 2022-23.)

**Split by time (no look-ahead):**

| Split | Period | Rows (train-ready) | Trading days |
|---|---|---|---|
| Train | Aug 2013 - Dec 2022 | 7,755 | 2,348 |
| Validation | 2023 | 663 | 247 |
| Test | Jan 2024 - Nov 2026 | 2,450 | 715 |

### Attribute availability in both markets (transfer uses only the shared ones)

| Attribute | Turkey | Egypt | In transfer model |
|---|---|---|---|
| settlement price, spot, expiry | yes | yes | (used for target) |
| risk-free rate | yes | to add (CBE rate, public) | yes |
| mispricing today / lags | yes | yes | yes |
| days to expiry, contract rank | yes | yes | yes |
| spot return, spot volatility | yes | yes | yes |
| volume, trades | yes | yes | yes |
| open interest | yes | **no** (EGX does not publish) | no (Turkey-only experiments) |
| dividends | to add | partly (spot log) | target correction |

## 6b. First results (Turkey, front-month BIST 30 futures)

Chart: `turkey_mispricing_timeseries.png`, histogram: `turkey_mispricing_hist.png`.

- Average mispricing **-0.24%**, median -0.18%, std 1.10%, average absolute size **0.71%**.
- Mispricing is **persistent and mean-reverting**: it drifts around zero rather than jumping randomly,
  which is exactly what makes it predictable.
- **Three regimes are visible:**
  - **2013-2021: small**, mostly within +-0.5%. Average |mispricing| 0.25-0.70%.
  - **2022-2023: large positive** (futures above fair value, average +1.2%, spikes to +6% around
    May-June 2023). In this period official rates were held far below inflation, so the rate in
    the formula likely understated the market's true funding cost.
  - **2024-2026: steady negative** (about -1%), after rates were raised sharply.
- **Recurring dips every spring** (about -1% to -2%): the dividend season. This is the
  missing-dividend effect predicted in the limitations, visible in the data.
- Takeaway: mispricing depends on the **rate regime and liquidity**, which is why the model gets
  rate, volatility and liquidity attributes, and why validation (2023) and test (2024+) fall in
  different regimes, a hard and honest test.

## 7. Approach (pipeline)

1. **Collect:** automated downloaders for Turkey (history) and Egypt (daily live logger). Done.
2. **Clean and align:** parse two bulletin formats, fix price scale changes, match spot and rate
   by date, derive expiries and multipliers, run quality checks. Done.
3. **Compute fair value and mispricing.** Done (see section 6b).
4. **Baselines on Turkey:** naive (tomorrow = today), AR(1), linear regression, gradient boosting.
5. **Deep model on Turkey (pre-training):** small network (MLP, or LSTM over the last ~20 days of
   features), sized to the data. Must beat the baselines on the test years.
6. **Transfer to Egypt:** freeze early layers, fine-tune the last layers on Egyptian data.
7. **Compare:** (a) Egypt-only model, (b) Turkey model applied to Egypt with no retraining
   (zero-shot), (c) Turkey model fine-tuned on Egypt. Transfer works if (c) beats (a).

## 8. Evaluation

- Error: RMSE and MAE of predicted vs. actual next-day mispricing.
- Direction: % of days where the predicted sign of the change is correct.
- Always against the naive baseline (hard to beat, because mispricing is persistent).
- Optional economic test: profit of a simple arbitrage rule after transaction costs.

## 9. Where we are (progress)

| Step | Status |
|---|---|
| Egypt daily logger | running since 19 Oct 2026 (11 days, 66 rows) |
| Turkey bulletins 2013-2026 | downloaded (3,482 files, 0 failures) |
| Turkey tables rebuilt | done: 11,605 index + 335,549 single-stock rows, checks passed |
| Mispricing + features dataset | done: 11,319 contract-days, 10,868 train-ready |
| Baselines and deep model | next |
| Transfer to Egypt | after enough Egyptian data accumulates |

## 10. Limitations and open issues (say these yourself)

- **Dividends not yet subtracted.** BIST 30 is a price index, so fair value is slightly too high
  and mispricing is biased negative, mainly in the April-June dividend season.
- **Policy-rate distortion 2022-23:** the official rate was below market funding costs, which
  shows up as positive mispricing. Option: add a market rate (e.g. T-bill yield) as a robustness check.
- **Egypt data is very small and illiquid.** Settlement prices on days with 2 trades may not be
  true market prices. Transfer tests need months of logging.
- **Market differences:** different rate levels, currency, trading rules, margins. Features are
  in % and log terms to make the markets comparable.
- **Spot timing:** spot close and futures settlement are not at exactly the same minute.

## 11. Next steps

1. Add dividend yield for BIST 30, and dividends for single-stock futures.
2. Train baselines + deep model on Turkey; report test-year results.
3. Add Egyptian risk-free rate; build the Egyptian dataset in the same format.
4. Keep logging Egypt; run the transfer experiments once there are a few months.
5. Optional: pool Turkish single-stock futures for more pre-training data.

## 12. Likely questions and short answers

- **Why Turkey?** Closest comparable: emerging market, high rates and inflation, liquid index
  futures, long free daily history.
- **Why not train on Egypt directly?** 11 days. Any model would just memorise.
- **Why deep learning and not just regression?** We compare both. Deep learning is only kept if
  it beats the baselines; the transfer step (pre-train / fine-tune) is natural for neural nets.
- **Is the BIST 30 data enough for deep learning?** About 3,300 trading days (10,868 contract-days) is small for deep learning, so the network is
  small and regularised; pooling single-stock futures adds much more data.
- **What counts as success?** The fine-tuned model beats an Egypt-only model and the naive
  baseline on Egyptian data.
- **How do you avoid look-ahead bias?** Split by time; all features use only information up to
  the prediction day.

## 13. Suggested slides

1. Title
2. Problem: new, thin EGX derivatives market; no history
3. What is mispricing (formula + one picture)
4. Idea: transfer learning, Turkey -> Egypt
5. Data: Turkey (2013-2026, attributes) and Egypt (live logger, 6 contracts)
6. Pipeline diagram (collect -> clean -> mispricing -> model -> transfer)
7. First results: Turkey mispricing chart + summary numbers (`turkey_mispricing_timeseries.png`)
8. Model and evaluation plan
9. Progress table
10. Limitations and next steps
