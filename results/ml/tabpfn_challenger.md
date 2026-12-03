# TabPFN challenger vs the frozen CEO/CFO rule — pre-registered walk-forward (2026-12-03)

## Verdict

**Rule stands.** None of the 6 pre-registered configs meets the success criterion. The best is TabPFN P2, the model used as a filter on the rule: OOS Sharpe 1.196 vs the rule's 1.192, so ΔSR is +0.004 against the required +0.20. Its shuffled-label placebo does *better*: median 1.29, max 1.44. Dropping 30% of the rule's events at random is as good as dropping them by TabPFN score.

TabPFN does learn real signal across the broad universe. TabPFN P1 scores 0.91 against a placebo median of 0.33, with AUC 0.544 and rank-IC 0.074. The signal is mostly a rediscovery of the CEO/CFO effect, though: 49% of its picks are CEO/CFO versus 21% of U1. Its extra non-CEO/CFO picks earn only about +14 bps, so they dilute the rule and do not add to it. The hold-out was **not** run (pre-registered: only a successful config is evaluated there). The 141 U1 and 35 RULE hold-out events were never scored.

## 1. Environment, version, license

| item | choice |
|---|---|
| Model | **TabPFN-3.5** (`tabpfn-v3.5-20260909.safetensors`, HF `Prior-Labs/tabpfn_3_5`), the release the user's key/license covers. "TabPFN 4" is not on PyPI; newest package is `tabpfn 10.3.0` (2026-11-26), which ships v2/2.5/2.6/3/3.5/3.5-fast loaders, default v3.5. |
| Package | `tabpfn==10.3.0` (code Apache-2.0) installed with `pip --target` into a git-ignored overlay `.venv/tabpfn10_overlay` (+ `safetensors`, `skrub 0.10.1`, `cloudpickle`, `pydot`, `matplotlib`; duplicated base libs removed so the main venv's numpy etc. are used). The main venv keeps `tabpfn 8.0.3` used by `src/training`, untouched. Loader: `src/research/ml/tabpfn_env.py::activate()`. |
| Hardware | Local GPU, GTX 1080 Ti (sm_61) with the main venv's `torch 2.6.0+cu124` (tabpfn 10.3 needs torch>=2.5, so no CUDA 12.8 wheel / Pascal problem arose). Peak ~4.7 GB; ~15–40 s per walk-forward period incl. 5 inner fits. Python 3.13.1. |
| Auth | key read from `tabpfn_key.txt` into `TABPFN_TOKEN` in-process (never printed/logged); `TABPFN_NO_BROWSER=1`. Weights cached at `%APPDATA%\tabpfn\`. Models are fit→predict in memory, nothing pickled. |
| Settings | `TabPFNClassifier/Regressor.create_default_for_version(V3_5, device="cuda", random_state=0)`, all defaults (n_estimators="auto"), no tuning. |

**License of the TabPFN-3.5 weights** ("TABPFN-3.5 License v1.0 / Non-Commercial License", Prior Labs GmbH, rev. 2026-09-09; read from the HF model card + LICENSE file):
- Grant is "solely for your Non-Commercial Purposes" = "testing, evaluation, or research not tied to commercial gain, production deployment, or revenue generation", and results must "not [be] used in commercial decision-making". Outputs (predictions/scores) "may be used only for Non-Commercial Purposes"; production/business-process use needs a separate commercial license (§2(b), §2(d), §4(a)(i)).
- "This License is not available to consumers within the meaning of Section 13 of the German Civil Code (BGB)"; acceptance confirms acting for professional purposes (§14 BGB). German law, Berlin courts.
- **Trading a private individual's own account:** the license does not mention personal investing, but (a) a private individual trading their own account is most naturally a *consumer*, to whom the license is expressly not available, and (b) using predictions to make profit-seeking trading decisions is at best ambiguous against "not tied to commercial gain" and is not an expressly authorised purpose. Reading: **not permitted as written** for live/paper-to-live trading decisions; this offline research evaluation is the kind of use the license targets. A definitive answer needs Prior Labs (a commercial license) — not legal advice. Consequence: even a winning TabPFN config could not be deployed without a commercial license; LR/LGBM have no such restriction.

## 2. Design (pre-registered; deviations listed in §7)

- **Universe U1**: liquid (raw close ≥ $10 and 20d median $vol ≥ $5M before the acceptance date), non-amended open-market purchase filings ≥ $10k, any role, RTH acceptance, issuer cooldown 5 trading days (PIT; applied over all liquid filings, then RTH — mirrors the rule's construction). Entry window must lie inside RTH.
- **RULE**: reproduced exactly from the skeptic's `s7_rth_nogate.py` (d5 no-gate): IS 2016-01-04→2026-05-22 n=895, +63.95 bps net excess, cluster-t 4.83, hit 59.3%, portfolio Sharpe 1.23, CAGR 6.2%, MaxDD −10.8% — identical to the pre-registration numbers.
- **Label**: per-event net excess vs SPY under the frozen execution (VWAP of minute bars [acc+5, +10) min, TP +5%/SL −5% within 5 trading days, conservative fills, 7 bps each way, factor guard). Classifier target net_ex > 0; regressor target net_ex winsorized at the training 1/99%.
- **Features** (33, all ≤ acceptance time; timestamp logic documented in `src/research/ml/features.py`): role flags (CEO, CFO, President, other officer, Director, 10% owner, CEO/CFO), log value, log shares, ΔOwn (shares bought / shares owned before, cap 10), log shares owned after, insider price vs prior close, filing lag, distinct insiders 30d, same-insider filings prior 365d, intraday open→acceptance, last-5/30-minute returns (only minute bars complete by acceptance), 1/5/20/60d returns, 20d vol, log ADV, log price, distance to 52w high/low, SPY 1/5/20d return + 20d vol, minutes since open, weekday. No fundamentals.
- **Leakage test**: unit test (synthetic) deletes / perturbs every daily bar dated ≥ acceptance date, every minute bar not complete by acceptance and every later filing → features identical; perturbing the last pre-acceptance day changes them. Real-data check on 300 random events: **0 mismatches** (`leakcheck.json`).
- **Models**: LR (median impute, standardize, L2 C=1), LightGBM (300 trees, lr 0.03, 15 leaves, min_child 50, 0.8 row/col subsample), TabPFN-3.5 classifier; TabPFN-3.5 regressor as supplementary. Same features.
- **Walk-forward**: expanding window, test years 2018…2025 + 2026-01-01→2026-05-22; training = labelled U1 events with entry > 5 trading days before and exit before the test start. Largest training set 3,441 rows → no subsampling needed.
- **Thresholds**: inner 5-block (contiguous time) cross-fit over the training set with a 5-trading-day purge; P1 = 70th pct of OOF training scores (U1); P2 = 30th pct of OOF scores of training CEO/CFO events; applied to test scores of the model fit on the full training set.
- **Policies**: P1 = U1 events with score ≥ P1 threshold; P2 = RULE events with score ≥ P2 threshold (model as a filter on the rule).
- **Portfolio**: frozen sizing (10%/name, gross ≤ 100%), skeptic `run_port` logic, OOS window 2018-01-01→2026-05-22 for every config.

## 3. Sample sizes

| set | n |
|---|---|
| U1 + RULE events (in-sample + hold-out) | 4,243 rows: U1 4,068, RULE 994, overlap 819. Of these, 3,861 have a valid frozen-execution label. |
| U1 labelled, in-sample 2016-01-04 → 2026-05-22 | 3,556 (+14.6 bps net excess, t_cl 1.8) |
| RULE labelled, in-sample | 895 (reproduces pre-registration) |
| OOS 2018-01-01 → 2026-05-22: U1 / RULE | 2,791 / 717 |
| Training set size per test period | 761 (for 2018) → 3,441 (for 2026H1). No subsampling. |
| Hold-out (untouched): U1 / RULE | 141 / 35 |

## 4. Main OOS comparison (pooled 2018-01 → 2026-05-22, frozen sizing)

Per-event columns are net excess vs SPY. `t_cl` is clustered by entry week. Alpha is annualised and regressed on daily SPY, with Newey-West t (5 lags). "Trades" = selected labelled events.

| config | n | mean bps | median bps | t_cl | hit | Sharpe | CAGR | vol | MaxDD | avg pos | trades/mo | alpha (t_NW) | beta | SR 18-20 / 21-23 / 24-26 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **RULE (CEO/CFO)** | 717 | +73.7 | +140 | 4.88 | 60.1% | **1.19** | 6.3% | 5.2% | −10.8% | 1.02 | 7.1 | 4.3% (2.51) | 0.13 | 1.14 / 1.02 / 1.64 |
| LR P1 | 1019 | +48.2 | +97 | 3.27 | 56.5% | 1.03 | 7.0% | 6.8% | −13.5% | 1.39 | 10.1 | 4.3% (1.93) | 0.18 | 0.95 / 1.13 / 1.14 |
| LR P2 | 551 | +84.3 | +162 | 5.09 | 62.1% | 1.11 | 4.9% | 4.4% | −10.2% | 0.81 | 5.5 | 3.5% (2.36) | 0.09 | 1.15 / 0.73 / 1.71 |
| LGBM P1 | 982 | +22.3 | +46 | 1.39 | 53.4% | 0.53 | 3.6% | 7.2% | −16.3% | 1.35 | 9.8 | 1.0% (0.42) | 0.19 | 0.20 / 0.78 / 1.18 |
| LGBM P2 | 563 | +81.4 | +157 | 4.70 | 61.3% | 1.13 | 5.2% | 4.6% | −11.5% | 0.79 | 5.6 | 3.7% (2.32) | 0.10 | 0.84 / 1.37 / 1.61 |
| TabPFN P1 | 1057 | +49.3 | +98 | 3.55 | 56.7% | 0.91 | 6.7% | 7.4% | −16.8% | 1.42 | 10.5 | 3.7% (1.54) | 0.20 | 0.65 / 1.21 / 1.22 |
| TabPFN P2 | 592 | +82.9 | +171 | 4.88 | 61.3% | 1.20 | 5.6% | 4.7% | −10.6% | 0.82 | 5.9 | 4.0% (2.57) | 0.10 | 1.19 / 1.04 / 1.57 |
| *TabPFN-reg P1 (supp.)* | 1110 | +44.8 | +121 | 2.77 | 56.2% | 0.83 | 6.4% | 7.9% | −21.1% | 1.32 | 11.0 | 3.2% (1.17) | 0.22 | 0.66 / 1.04 / 1.18 |
| *TabPFN-reg P2 (supp.)* | 578 | +88.5 | +186 | 5.00 | 62.1% | 1.14 | 5.4% | 4.7% | −10.8% | 0.75 | 5.7 | 3.7% (2.36) | 0.11 | 0.98 / 1.05 / 1.76 |
| *U1 all (reference)* | 2791 | +16.2 | +16 | 1.68 | 51.7% | 0.81 | 9.0% | 11.6% | −22.6% | 3.82 | 27.7 | 3.5% (1.05) | 0.38 | 0.75 / 1.02 / 0.61 |

### Success criterion (fixed before results)

| config | ΔSR vs rule | sub-periods beating rule | count ratio (P1 needs ≥1.3) | own placebo median / max SR | placebo fails | SUCCESS |
|---|---|---|---|---|---|---|
| LR P1 | −0.16 | 1/3 | 1.42 | 0.55 / 0.67 | yes | no |
| LR P2 | −0.08 | 2/3 | 0.77 (n/a) | 1.13 / 1.16 | no | no |
| LGBM P1 | −0.66 | 0/3 | 1.37 | 0.56 / 0.76 | no | no |
| LGBM P2 | −0.06 | 1/3 | 0.79 (n/a) | 1.01 / 1.17 | no | no |
| TabPFN P1 | −0.28 | 1/3 | 1.47 | 0.33 / 0.70 | yes | no |
| TabPFN P2 | +0.004 | 2/3 | 0.83 (n/a) | 1.29 / 1.44 | no | no |

Every config fails the Sharpe leg (ΔSR ≥ 0.20). In absolute terms all 6 have a positive Sharpe in every sub-period.

### Selection rates (realised share of eligible OOS events, mean over 9 periods)
P1 averages 0.34 / 0.35 / 0.36 (LGBM / LR / TabPFN), against a target of 0.30. P2 keeps 0.78 / 0.76 / 0.82, against a target of 0.70. The OOF-calibrated thresholds land close to their targets (`selection_fraction.csv`).

## 5. Per-year portfolio Sharpe (OOS)

| year | RULE | LR P1 | LR P2 | LGBM P1 | LGBM P2 | TabPFN P1 | TabPFN P2 |
|---|---|---|---|---|---|---|---|
| 2018 | 2.69 | 1.12 | 2.51 | −0.57 | 2.18 | 0.68 | 2.59 |
| 2019 | 1.20 | 1.27 | 1.26 | 0.90 | 1.00 | 1.59 | 1.35 |
| 2020 | 0.09 | 0.77 | −0.06 | 0.21 | −0.12 | 0.15 | 0.07 |
| 2021 | 0.33 | 0.20 | −0.04 | 0.23 | 0.43 | 0.10 | −0.05 |
| 2022 | 1.55 | 1.94 | 1.71 | 1.36 | 2.10 | 1.95 | 1.85 |
| 2023 | 1.12 | 1.30 | 0.58 | 0.73 | 1.53 | 1.45 | 1.20 |
| 2024 | 1.49 | 1.39 | 1.74 | 0.60 | 1.09 | 1.17 | 1.64 |
| 2025 | 1.21 | 1.10 | 1.16 | 1.12 | 1.36 | 1.45 | 1.01 |
| 2026H1 | 3.57 | 1.58 | 3.27 | 2.78 | 3.38 | 0.79 | 3.17 |

Event counts and mean bps by year are in `per_year.csv`.

## 6. Ranking skill, placebo, DSR

**AUC / rank-IC of OOS scores vs realised net excess:**

| model | U1 AUC | U1 rank-IC | within RULE AUC | within RULE rank-IC | U1 rank-IC < 0 years |
|---|---|---|---|---|---|
| LR | 0.549 | 0.087 | 0.567 | 0.129 | 0 of 9 |
| LGBM | 0.516 | 0.028 | 0.524 | 0.017 | 3 of 9 |
| TabPFN | 0.544 | 0.074 | 0.520 | 0.063 | 1 of 9 (2021) |
| TabPFN-reg | 0.546 | 0.084 | 0.529 | 0.099 | 1 of 9 (2021) |

The per-year breakdown is in `rank_metrics.csv`.

**Interpretation:**
- On U1, TabPFN ranks clearly better than chance and better than LightGBM, but no better than a plain logistic regression.
- Within the rule set, LR has the most skill. Even so, its P2 filter loses Sharpe, because dropping trades reduces diversification while the gain per trade is small (+84 vs +74 bps).
- The P1 picks are 49% (TabPFN) and 47% (LR) CEO/CFO, against 21% in U1. Their non-CEO/CFO picks average +14 bps, against −0.1 bps for all non-CEO/CFO U1 events. That is real but small, and below the rule's +74 bps.

**Placebo** (labels shuffled within each training year, also inside the inner cross-fit; seeds 1–5; `placebo.csv`):
- Pre-registered TabPFN P1: the placebo Sharpes are 0.33 / 0.15 / 0.31 / 0.38 / 0.70 (median 0.33), with AUC 0.49–0.51 and rank-IC about 0. The placebo **fails** as required, and the real TabPFN P1 (0.91) beats every seed.
- The placebo P1 runs select fewer events (188–484). Shuffled-label score scales differ between the inner and full fits, as flagged in review.
- P2 placebos land at Sharpe 1.0–1.44 for every model. That is the rule's own range, because P2 is "rule minus about 25% random events". No P2 config separates from its placebo.

**Deflated Sharpe**: 10 non-placebo configs were evaluated (rule, U1 reference, 6 main, 2 supplementary). The expected max null Sharpe is 0.34 annualised.
- DSR probabilities: rule 0.990, TabPFN P2 0.989, LR P2 0.983, LGBM P2 0.981, LR P1 0.978, TabPFN P1 0.943, LGBM P1 0.707 (`dsr.csv`).
- Caveat: these trials are highly correlated, and the count ignores the rule's own 1,470-config search (its DSR there was 0.93–0.98). The DSR is not part of the success rule.

## 7. Deviations / implementation choices (minimal, documented)

1. **Placebo and success logic were tightened after an independent code review and before any result was viewed:**
   - The shuffled-label placebo was run for all 6 main configs, not only TabPFN P1. LR and LGBM placebos are cheap, and TabPFN P2 reuses the TabPFN placebo scores.
   - "Placebo fails" = own-placebo median Sharpe below rule + 0.20 **and** the config's Sharpe above every placebo seed.
   - "Positive in ≥ 2 of 3 periods" is evaluated as "sub-period Sharpe above the rule's". This is stricter: the rule's sub-period Sharpes are all positive, and every config is also positive in absolute terms in all 3 periods.
   - None of this changes the verdict, which fails on the ΔSR leg for every config.
2. **U1 cooldown:** applied over all liquid filings in all sessions, then restricted to RTH. This mirrors the rule ("any qualifying filing blocks").
3. **P2:** applied to the exact RULE event set. That set includes 175 rule events that are not in U1 because the two cooldowns differ. Models are trained on U1 only.
4. **ΔOwn:** computed from shares owned after and shares bought. OpenInsider's ΔOwn column is NaN for "New" holdings and has corrupt values. "Other officer" is a regex flag (COO/CTO/GC/EVP/SVP/VP/Chief…, not CEO/CFO/President).
5. **Dropped events:** events without a valid frozen-execution fill (382 of 4,243) are excluded from training and evaluation, exactly as in the rule backtest.
6. **TabPFN regressor:** reported as supplementary, not eligible for success. It is counted in the DSR.
7. **Placebo shuffle seed:** = seed + test-start index (deterministic).
8. **Trade counts:** these are selected events, not fills after the 10%/100% caps. Treated the same way for the rule.

## 8. Files

- **Code:**
  - `src/research/ml/{tabpfn_env,features,dataset,models,walkforward,evaluate}.py`
  - `scripts/research/ml/{build_ml_dataset,run_tabpfn_challenger}.py`
- **Tests:** `tests/research/ml/{test_features,test_walkforward}.py` (11 tests, synthetic data, about 2 s, including the leakage test).
- **Results:** `results/ml/`:
  - `oos_comparison.csv`, `verdict.csv`, `verdict.json`
  - `per_year.csv`, `rank_metrics.csv`, `placebo.csv`, `dsr.csv`
  - `selection_fraction.csv`, `leakcheck.json`, `eval_output.txt`, `run_log.txt`
  - `scores/*.parquet`: OOS scores and thresholds per model, plus placebo seeds
- **Data (git-ignored):** `data/research/ml/challenger_dataset.parquet`
- **Reproduce:**
  1. `python scripts/research/ml/build_ml_dataset.py`
  2. `python scripts/research/ml/run_tabpfn_challenger.py scores`
  3. `python scripts/research/ml/run_tabpfn_challenger.py placebo`
  4. `python scripts/research/ml/run_tabpfn_challenger.py leakcheck`
  5. `python scripts/research/ml/run_tabpfn_challenger.py eval`
  6. `holdout` refuses to run unless `verdict.json` says it was triggered.
