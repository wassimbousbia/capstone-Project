# Findings so far

Transfer learning for futures mispricing: Turkey (source) -> Vietnam (test of the method) -> Egypt (target).
Last updated 14 Dec 2026. Background and definitions: `presentation_brief.md`.

## Definitions

- Fair value (cost of carry): `F* = S * (1 + r * T / 365)`
- Mispricing: `(F / F* - 1) * 100`, with F the exchange settlement price.
- Model target: **tomorrow's change in mispricing** of the same contract. The benchmark is
  "persistence" (predict no change), which is hard to beat because mispricing is very persistent.
- R² vs persistence = 1 - SSE(model) / SSE(persistence): above 0 means the model beats "no change".
  Significance: Diebold-Mariano test vs persistence.

## 1. Mispricing in Turkey is systematic (EDA, `eda_figures/`)

BIST 30 index futures, Aug 2013 - Nov 2026, 11,319 contract-days.

- Average size **0.7%** of fair value; mean -0.24%.
- **Shrinks toward expiry:** about 0.2% in the last 5 days vs 1.2% at 2-3 months.
- **Larger in thin contracts:** about 3.1% in low-liquidity contracts vs 0.9% in liquid ones.
- **Three rate regimes:** small 2013-21 (mean |x| 0.46%), large positive 2022-23 (+1.16%, official
  rates held below inflation), steady negative 2024-26 (-0.98%).
- **Spring dips** (dividend season; dividends not yet subtracted from fair value).
- Very persistent: front-month AR(1) phi 0.93, half-life about 9 trading days.

## 2. Turkey models: modestly predictable, simple models win (`turkey_models_results.txt`)

Train Aug 2013 - Dec 2022, validation 2023, **test Jan 2024 - Nov 2026** (2,450 contract-days, never seen in training).
"Shared" features exist in Turkey, Vietnam and Egypt; "+ OI" adds open interest and trades (Turkey only).

| Model (test 2024-26) | RMSE | RMSE front month | R² vs persistence | Direction right | p vs persistence |
|---|---|---|---|---|---|
| Persistence (no change) | 0.531 | 0.361 | 0 | - | - |
| AR(1) | 0.527 | 0.354 | 1.9% | 56% | 0.010 |
| Ridge, shared | 0.523 | 0.356 | 3.1% | 56% | 0.002 |
| **Ridge + OI** | **0.518** | 0.343 | **5.0%** | **59%** | 0.006 |
| MLP, shared | 0.531 | 0.347 | 0.1% | 57% | 0.98 |
| LSTM, shared (20-day sequences) | 0.533 | 0.343 | -0.7% | 57% | 0.68 |
| GRU, shared (20-day sequences) | 0.531 | **0.342** | 0.3% | 58% | 0.95 |

On validation (2023) the neural networks were best: MLP, LSTM and GRU all beat persistence
significantly (R² 8-10%), ridge only 2-3%.

What this says:

1. **Mispricing is predictable, but only a little:** 3-5% better than "no change", direction right
   56-59% of the time, statistically significant. Normal for a next-day financial target.
2. **Mean reversion drives it:** the largest ridge weight is today's mispricing (negative = large gaps shrink).
3. **Neural networks don't beat ridge on the test years.** They win on 2023 and fall back to "no change"
   in 2024-26, after the rate regime flipped. They learn the old regime too specifically.
4. **Exception:** on liquid front-month contracts, GRU and LSTM have the lowest error of all models.
5. **Open interest helps** (3.1% -> 5.0%), but Egypt does not publish it, so the transfer model can't use it.

## 3. Vietnam data is complete (Aug 2017 - Dec 2026)

VN30 index futures (HNX), the stand-in for Egypt because it launched in 2017: we can pretend it only
has its first N days of history and check on later years.

- 9,171 contract-days (8,866 train-ready), 2,321 trading days, 115 contracts. 0 download failures;
  risk-free rate (HNX government zero curve) on every day; prices match VNDirect on 2,332 of 2,332 days.
- Front-month mispricing: mean -0.30%, mean |x| 0.54%. Similar size to Turkey.
- Shrinks over time as the market matures: mean |x| 0.6-1.0% in 2018-2020, 0.25-0.40% in 2023-2026.
- Day-to-day persistence about 0.9, as in Turkey, so the same kind of problem.

## 4. Transfer test: Turkey -> Vietnam with 100 days

`transfer_results.txt`. Vietnam gets only its **first 100 trading days** (Aug 2017 - Jan 2018) as training data.
Evaluated on days it never saw: **early** window Jan 2018 - Jan 2019 (963 contract-days) and
**late** window Jan 2019 - Dec 2026 (7,594 contract-days). Turkey source "pre-launch" = only Turkish
data from before Vietnam's launch (what really existed then); this is the honest setup.

| Model (pre-launch Turkey source) | Early: R² vs persistence | Early: direction | Late: R² vs persistence | Late: direction |
|---|---|---|---|---|
| Persistence (no change) | 0 | - | 0 | - |
| Vietnam only, ridge (100 days) | **-15%** | 49% | **-41%** | 54% |
| Vietnam only, MLP (100 days) | **-33%** | 52% | **-63%** | 49% |
| **Turkey zero-shot, ridge** (no Vietnam data at all) | **+21%** (p=0.004) | **64%** | +15% (p=0.001) | **64%** |
| **Turkey zero-shot, MLP** | +18% (p=0.006) | 62% | **+16%** (p<0.001) | **64%** |
| Turkey -> Vietnam fine-tuned, ridge (100 days) | +9% | 58% | -10% | 60% |
| Turkey -> Vietnam fine-tuned, MLP (100 days) | +11% | 61% | -7% | 59% |
| Vietnam "oracle" ridge (350 Vietnam days, upper reference) | - | - | +9% | 59% |

What this says:

1. **100 days of the new market alone is worse than doing nothing.** Vietnam-only models lose to
   "no change" by 15-63%: they memorise the first 100 days. This is exactly Egypt's situation.
2. **A model trained only on Turkey works in Vietnam without seeing any Vietnamese data.** It beats
   "no change" by 15-21% and gets the direction right 62-64% of the time, significantly, over
   nine years (2018-2026), including the recent, calmer period. The
   mispricing dynamics (mean reversion, expiry convergence, liquidity) carry over between markets.
3. **Turkey zero-shot beats a model trained on 350 Vietnamese days** (late window: +15-16% vs
   oracle ridge +9%, oracle MLP -7%).
4. **Fine-tuning on the 100 days hurts compared to zero-shot** (but is still far better than Vietnam-only,
   p < 0.001 vs Vietnam-only in every case). The 100 days are too noisy to adjust the Turkish model
   safely; the current fine-tuning is too aggressive. Next step: gentler adaptation (stronger pull to
   the Turkish weights, adapt only the intercept / output layer, freeze recurrent layers for LSTM/GRU).
5. Vietnam is more predictable than Turkey's 2024-26 test (R² 15-21% vs 3-5%): a young market has
   more exploitable mean reversion. Relevant for Egypt, which is younger and thinner still.

**Implication for Egypt:** don't train on Egypt's few weeks; apply the Turkish model (zero-shot or very
lightly adapted). Caveat: one source and one target market so far; the "full" Turkey source (which
includes data from after Vietnam's launch) gives similar numbers, so the result is not driven by overlap.

## 5. Egypt status

- Logger running since 19 Oct 2026: 28 trading days, 6 contracts, about 2 trades per contract per day.
- Far too little to train on, which is the reason for the transfer design.
- Pre-launch fair values can be computed (spot, rate and expiry exist), but **mispricing needs real
  traded futures prices**, so the target only exists since launch. Pre-launch data is still useful for
  spot-side features (volatility, returns, rate changes).

## How to reproduce

```
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
python turkey_baselines.py               # persistence, AR(1), ridge, MLP
python turkey_rnn.py                     # LSTM, GRU (+ combined table and chart)
python transfer_experiment.py --n 100    # Turkey -> Vietnam with 100 Vietnam days
```

Raw downloads (`turkey_raw/`, `vietnam_raw/`) are not in the repo (too large); the final datasets are.
