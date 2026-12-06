# Red team: is FI's `Publiceringsdatum` a valid signal time?

Red-team worker, 2026-12-04 (Friday). Question: is the second-precision
`Publiceringsdatum` (Stockholm time) of Finansinspektionen's insynsregister (a) the
time the row actually became publicly visible, and (b) the first public moment of
a Swedish PDMR purchase? There are three possible cases for a backtest that uses the
stamp as signal time:

* stamp **later** than the first public release (an issuer press release came out
  first): we are late; the backtest is **conservative**;
* stamp **equal** to visibility: **safe**;
* stamp **earlier** than visibility (stamp = receipt / approval, row shown later):
  **look-ahead in our favour**.

No names in this file: events are identified by issuer and date. Local caches
(git-ignored, they hold names): `data/research_eu_mar/redteam_ts/` (live poll logs
`live_20261204/`, `live_20261204b/`, MFN feed pages `web/mfn/`, FI guides `web/fi_docs/`, the 2018
third-party export `ext/`, scripts `scripts/`). No stock returns were computed.

## Verdict

**LOOK-AHEAD RISK (small, minutes) for intraday use; otherwise CONSERVATIVE-BIAS.**

1. **Visibility lag (look-ahead risk, minutes).** In live polling (Friday
   evening, n = 4 notifications), every new row became visible only **after**
   its stamp: not visible 34-112 s after the stamp, visible by 49-228 s (about
   0.5-4 min; see live table). Consistent with the stamp being the reporter's
   approval time and an asynchronous copy to the public client. An intraday backtest that
   trades at the stamp has a few minutes of look-ahead. Fix: signal time =
   `Publiceringsdatum` + a buffer (use >= 5 min until a business-day sample
   gives a better p99), or treat the first bar after stamp + 5 min as the
   earliest fill. For daily/next-open designs this is irrelevant.
2. **Stamps are stable (safe).** 20,128 (row, stamp) pairs exported by a third party in
   March 2018 still carry the *identical* second-level stamp in today's export
   (100 % after ISIN case normalisation); no row was inserted later with an old
   stamp in that window, and a same-day re-export was byte-identical. Revisions
   are new rows with their own later stamp; originals keep theirs.
3. **Earlier issuer press releases are rare (conservative).** In 158 issuers' MFN
   feeds (MFN mirrors Cision, MFN, BEQ, ONE, EQS releases), only 12 of 2,010
   covered CEO/CFO buy events (0.6 %; 5 of 1,211 = 0.4 % since 2023) had a
   voluntary press release *before* the FI stamp (median 2.0 h earlier, range
   9 min to 3.9 days). A random sample of 40 events had none. Where it
   happens we are late, which biases the study against us.

## 1. Live latency test

**Method.** Two pollers on 2026-12-04 from 17:17 UTC (18:17 Stockholm, *after*
the Stockholm close; a Friday evening, so the flow is thin):

* main poller, every 120 s: CSV export for `Publiceringsdatum` today..tomorrow,
  then HTML result grid pages 1-2 (newest first). 2 h + 1 h extension.
* fast poller, every 15 s: HTML grid page 1 only; first-seen time per
  notification id (the grid links each row to `Rapportsammanställning/Index/<id>`).

Per new row: `lag_notseen` = (last poll that completed *without* the row) -
stamp, `lag_seen` = (first poll that *started* and showed the row) - stamp; true
visibility lag lies between the two. Local clock checked against FI's and
Google's HTTP `Date` headers (offset < 1 s). FI responses carry
`Cache-Control: private` (no shared cache). Rate: <= 5.5 requests/min to
marknadssok.fi.se, generic research UA.

**Coverage.** 17:17-20:18 UTC (18:17-21:18 Stockholm): 89 main cycles, 662 fast
polls (fast poller from 17:30 UTC), no request errors. Only **4 new notifications
(7 rows)** were published in that Friday-evening window, so n is small.

| id | stamp (Stockholm) | rows | not visible at (s after stamp) | visible at (s after stamp) | resolution |
|---|---|---|---|---|---|
| `A004E348-1` | 18:24:26 | 1 | 104 (CSV), 105 (HTML) | 201 | main poller only (2 min) |
| `A004E349-1` | 18:25:59 | 1 | 112 | 228 | main poller only |
| `A004E350-1` | 19:24:36 | 2 | 48 | 63 | fast poller (15 s) |
| `A004E351-1` | 21:05:49 | 3 | 34 | 49 | fast poller (15 s) |

All four rows became visible **after** their stamp: the lag is bounded below by
34-112 s and above by 49-228 s, i.e. roughly **0.5 to 4 minutes**. None was
visible within 34 s of its stamp. With n = 4 this is an order-of-magnitude
measurement, not a distribution; a business-hours run is needed for a p99.

**CSV vs HTML.** CSV export and HTML grid showed each new row in the same poll
cycle (the HTML request runs ~1-20 s after the CSV request); no case of one
showing a row the other did not. The HTML grid shows the date only; the CSV has
the second.

**Interpretation.** The stamp precedes public visibility by a few minutes. The
Swedish guide says rows are published "löpande efter att de godkänts för
publicering av rapportören" (continuously after the reporter approves them), and
the English page says e-ID notifications are "published immediately": both
consistent with a stamp at approval and an asynchronous copy to the public
client. Not a manual review queue (no hours-long delays, publications into the
night, FI states "The data is not reviewed prior to publication").

## 2. Prior-release check (press releases before FI)

**Source.** MFN.se company feeds (`https://mfn.se/all/a/<slug>?limit=500`; robots
allow HTML, disallow `*.json`/`*.rss`, honoured). MFN mirrors other wires: of
67,559 feed items fetched (176 feeds), 42,675 were Cision (`/cis/`), 18,980 MFN,
2,453 BEQ, 2,314 ONE, 485 OB, 393 CNS, the rest NGM/NIR/EQS, so one feed per
issuer covers Cision and MFN releases.
Timestamps are Stockholm local (interim reports show at 07:00 / 07:30 / 08:00).
Rate 1 req / 1.2 s.

**(a) Random sample, 40 events.** CEO/CFO own-account share buys, SEK, >= 100k,
Nasdaq Stockholm (30, sampled with weight sqrt(value)) or First North (10),
published 2023-2026 (seed 20261204). All 40 issuers found on MFN; every feed
reached back before the event. Window [trade date - 1 day, FI stamp + 3 days]:
**0 / 40** had any insider-trade release (the window held only reports, AGM
notices, buy-back updates). Issuers in the sample include Investor, Securitas,
Telia Company, Peab, AFRY, Fabege, Truecaller, Clas Ohlson, Alimak, Bulten.

**(b) Wide scan, 158 issuers.** The 39 sample issuers plus 150 random issuers with a
qualifying event since 2023 (seed 42); 177 feeds found, 158 kept after checking
the feed title matches the issuer (renamed companies dropped). Headlines matched
by a keyword rule (insynshandel / insiderköp / [köper|förvärvar|buys|acquires|
...] + [aktier|shares|innehav|...] + [VD|CEO|CFO|ledning|styrelse|...]), then a
recall pass over all headlines within -3/+1 days of every 2023+ event (found 3
more: two "has acquired shares", one "changes in management's shareholdings").
Events: CEO/CFO buys >= SEK 100k incl. holding companies, point-in-time, published
after the feed's oldest item: **2,010 events (1,211 since 2023)**. A release is
matched to an event when it lies within [stamp - 7 d, stamp + 2 d] and is not
dated before the trade (3 such mismatches removed).

| | all years | 2023-2026 |
|---|---|---|
| covered events | 2,010 | 1,211 |
| events with any insider-trade press release | 33 (1.6 %) | 11 (0.9 %) |
| press release **before** FI stamp | **12 (0.6 %)** | **5 (0.4 %)** |
| FI stamp before press release | 21 | 6 |

Press release before FI (delta = FI stamp - release):

| issuer | FI stamp (Stockholm) | delta |
|---|---|---|
| Vitec Software Group | 2018-01-05 14:00 | 21.6 h |
| PiezoMotor Uppsala | 2021-05-25 16:21 | 0.45 h |
| PiezoMotor Uppsala | 2021-05-25 21:40 | 5.8 h |
| ADDvise Group | 2021-03-08 12:33 | 93.1 h (PDMR filed with FI 4 days after the trade) |
| PILA Pharma | 2021-11-16 10:59 | 2.7 h |
| Vitec Software Group | 2021-12-15 11:48 | 0.15 h |
| Intellego Technologies | 2022-07-19 16:09 | 7.7 h |
| VO2 Cap Holding | 2023-12-11 16:36 | 0.28 h |
| VO2 Cap Holding | 2023-12-22 09:43 | 0.73 h |
| Tellusgruppen | 2025-02-28 15:42 | 1.2 h |
| Axolot Solutions | 2026-09-04 09:16 | 1.3 h |
| SynAct Pharma | 2026-11-18 11:01 | 42.6 h |

Median 2.0 h, range 9 min - 3.9 days. When FI came first, the release followed by
a median 4.6 h (5 of 21 within 20 min, i.e. issuer and PDMR file together).
Voluntary insider-buy releases come mostly from small caps (First North /
Small Cap) and a few repeat issuers; none in the large-cap sample.

Caveats: keyword recall is not perfect (the recall pass covered 2023+ only); MFN
feeds were capped at 500 items (all covered events were after the oldest item);
other channels (company IR pages without a wire, LinkedIn, Twitter/X) were not
searched.

**(c) Swedish news services.** Placera (lists such as "Vd:arna som har
insynsköpt", built on Holdings / Modular Finance data), Affärsvärlden
("Insiderkollen" columns), Börskollen ("Insynskollen" per-stock pages) and the
Holdings database all republish FI register data, hours to weeks later in
compiled articles; Nyhetsbyrån Direkt flashes are paywalled and were not
measured. None is an independent earlier source: they derive from FI or from the
issuer releases counted above.

## 3. How FI publication works (documentation)

* FI English page "PDMR transactions register" (last reviewed 2026-11-30): "Data
  in the register is published automatically upon receipt of a notification to
  FI. The data is not reviewed prior to publication." ... "Notifications that are
  received via e-ID are published immediately." ... "a notification is regarded
  as having been received by FI only once it is complete."
* FI guide "Lathund: Transaktionsregistrering i Insynsregistret" (2026-06-08):
  the reporter fills in the form, reviews a summary, presses *Godkänn*; a receipt
  with a reference number follows. "På FI:s webbplats www.fi.se publiceras
  inrapporterade insynstransaktioner löpande efter att de godkänts för
  publicering av rapportören."
* Swedish register page (2026-11-25): "Registret uppdateras löpande vartefter ny
  rapportering kommer in till FI." Also: FI may block users whose usage threatens
  availability and limits the number of searches per user and period (relevant
  to a live poller; keep polling sparse).
* Legal basis: Lag 2016:1306, 2 kap. 4 §, FI publishes notified data under MAR
  Art. 19(3) first and third subparagraphs, so Swedish issuers have no duty to
  issue a press release per PDMR deal (which explains 2.).
* **Notification ids.** Grid ids (`A004E260-1` ... `A004E349-1`) are a dense
  decimal counter (2026-12-02..03: 62 of the 63 ids E260-E322 published; E281
  missing, presumably never approved) and increase with the stamp among
  original notifications, with one telling exception:
  on 2026-12-03 a correction notification got id `...E300` between notifications
  stamped 10:27 and 11:00, but was stamped 16:25. So the id is assigned when a
  notification is *created* and the stamp at *approval*, not at creation; the
  `-N` suffix is the version (a correction of an earlier notification can also
  reuse its id with `-2`).
* **Re-stamping.** A third-party Java library (github.com/w3stling/insynsregistret)
  committed FI exports as test fixtures in March 2018 (20,310 rows, stamps
  2016-07-04 14:04:11 to 2018-03-18 21:38:15). Joined with today's register on
  (LEI, PDMR, ISIN, trade date, volume, price): 19,969 of 20,128 (row, stamp) pairs
  match exactly; for the other 159 every (LEI, trade date, stamp) exists in
  today's register with the *same second* (they differ only by ISIN letter case:
  the 2018 file has `se...` / `Se...` ISINs that are upper-case today). Conversely,
  all 158 rows of today's register in that window without an exact match pair
  with a 2018 row at the identical stamp: no row was added later with an old
  stamp. A re-export of 2026-11-29..30 made 1 h 47 min after the cached one was
  byte-identical.

## Recommendations for the study

* Intraday signal time = `Publiceringsdatum` + 5 min (conservative buffer)
  until a business-hours poll (planned: a full trading day, 15 s HTML polling,
  >= 50 notifications) gives a lag distribution; then use its p99.
* Keep the stamp as the event time for daily / next-open designs.
* Optionally flag events with an earlier issuer release (0.4-0.6 %); dropping or
  keeping them changes little, and keeping them is the conservative choice.
* Live detection: poll the HTML grid page 1 (fast, ~1 s) and read the stamp from
  the CSV export only for new ids; FI rate-limits heavy users.
