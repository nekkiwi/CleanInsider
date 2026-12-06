# Schedule 13D events: outcome-free counts

Built by `scripts/research/13d/build_events_13d.py` from the EDGAR index,
fetched submissions, PIT tickers and pre-event daily bars. No returns, price
moves or reactions were computed. Definitions: `src/research/events_13d.py`.

Sample window: acceptance 2016-01-04 .. 2026-11-24; train < 2022-01-01 <= holdout.

## Exclusions waterfall (accessions)

| stage | initial 13D | amendment |
|---|---:|---:|
| index, date_filed 2016-01-04..2026-12-03 | 13554 | 46460 |
| candidates (PREFILTER liquid; amendments: activist any tier) | 2390 | 2136 |
| fetched + header form is a 13D type | 2389 | 2136 |
| header ok (acceptance + subject CIK) | 2389 | 2136 |
| in sample window | 2387 | 2135 |
| PIT ticker for subject | 2224 | 2135 |
| liquid (PRIMARY) | 1343 | 1534 |
| issuer dedupe (5 trading days) | 1207 | 1395 |

Fetch: 4526 listed, 4525 cached, 0 SEC 404. Dropped non-13D header forms: 0 {}. Candidates not fetched: 1. Parsed-but-header-incomplete: 0.

## N per hypothesis x split x session

Session from acceptance (XNYS calendar, `src/live/market_calendar.py`):
pre 04:00-09:30, rth 09:30-close, ah close-20:00, night = otherwise
(incl. non-trading days). `rth_ok` = accepted 09:30 .. close-10 min
(last minute 15:49 / 12:49 early close).

| F | split | pre | rth | ah | night | total | rth_ok |
|---|---|---:|---:|---:|---:|---:|---:|
| F0 | train | 107 | 142 | 467 | 34 | 750 | 140 |
| F0 | holdout | 62 | 63 | 277 | 55 | 457 | 59 |
| F1 | train | 19 | 15 | 44 | 4 | 82 | 15 |
| F1 | holdout | 10 | 1 | 23 | 3 | 37 | 1 |
| F2 | train | 44 | 40 | 115 | 12 | 211 | 40 |
| F2 | holdout | 26 | 10 | 73 | 17 | 126 | 10 |
| F3 | train | 20 | 36 | 182 | 15 | 253 | 35 |
| F3 | holdout | 13 | 19 | 111 | 24 | 167 | 19 |
| F5 | train | 14 | 14 | 15 | 2 | 45 | 14 |
| F5 | holdout | 4 | 0 | 11 | 2 | 17 | 0 |
| F4 | train | 29 | 25 | 63 | 1 | 118 | 23 |
| F4 | holdout | 8 | 6 | 39 | 6 | 59 | 5 |

F0 initial 13D; F1 F0 & activist_primary; F2 F0 & purpose_kw; F3 F0 & stake>=10%; F5 F1 & purpose_kw; F4 amendment & activist_primary & Item 4 present & purpose_kw. All: ticker & liquid & dedupe in stream.

## Flag counts (eligible = in sample & ticker & liquid, pre-dedupe)

| flag | initial | amendment |
|---|---:|---:|
| activist_primary | 120 / 1343 | 884 / 1534 |
| activist_any | 208 / 1343 | 1534 / 1534 |
| purpose_kw | 372 / 1343 | 281 / 1534 |
| stake_ge10 | 479 / 1343 | 354 / 1534 |
| pct_nan | 14 / 1343 | 81 / 1534 |
| repeat_filer | 306 / 1343 | 1211 / 1534 |
| item4_present | 1318 / 1343 | 777 / 1534 |
| rth_entry_ok | 212 / 1343 | 178 / 1534 |
| dedupe_keep | 1207 / 1343 | 1395 / 1534 |

Purpose patterns matched (eligible initial, pre-dedupe):

- `strategic_alternative`: 144
- `nominate`: 161
- `proxy`: 67
- `board_seats`: 32
- `sale_of_company`: 52
- `letter_to_board`: 55
- initial: purpose_kw only via `nominat\w*` inside 'denominat*' or a 'Nominating ... Committee' name (not tuned away): 0 of 372
- amendment: purpose_kw only via `nominat\w*` inside 'denominat*' or a 'Nominating ... Committee' name (not tuned away): 0 of 281

## Timestamp flooring check

Acceptance seconds != 0: 4422 / 4525 = 97.7% (all header-ok filings); in-sample eligible: 97.7%. Uniform seconds would give ~98.3%.

## Parse rates (fetched filings with a 13D header form)

| field | initial | amendment |
|---|---:|---:|
| acceptance_dt | 100.0% | 100.0% |
| subject_cik | 100.0% | 100.0% |
| filer names | 100.0% | 100.0% |
| Item 4 text | 98.3% | 48.0% |
| Item 4 heading seen | 98.8% | 49.0% |
| percent of class | 99.2% | 95.3% |
| CUSIP | 97.5% | 99.7% |
| amendment no. | 2.2% | 98.3% |
| structured XML | 14.3% | 13.0% |

Item 4 present but empty-ish (< 50 chars): 78.
