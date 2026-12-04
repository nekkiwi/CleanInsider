# Sweden: Finansinspektionen insynsregister as a PDMR-signal source

Feasibility probe, 2026-12-04. Aggregate statistics only (no names, no returns).
Code: `src/research/eu_mar/fi_se.py`, `scripts/research/eu_mar/fetch_fi_se.py`,
`scripts/research/eu_mar/fi_se_summary.py`, tests `tests/research/eu_mar/test_fi_se.py`.
Local cache (git-ignored, holds personal names): `data/research_eu_mar/fi_se/raw/*.csv`,
parsed `data/research_eu_mar/fi_se/transactions.parquet`.

## Access

| Item | Finding |
|---|---|
| Endpoint | `GET https://marknadssok.fi.se/Publiceringsklient/sv-SE/Search/Search?SearchFunctionType=Insyn&Publiceringsdatum.From=YYYY-MM-DD&Publiceringsdatum.To=YYYY-MM-DD&button=export` (optional `Transaktionsdatum.From/To`, `Utgivare`, `PersonILedandeStällningNamn`). Bounds are inclusive calendar days. No login, no token, no cookie. |
| robots.txt | none (404). No terms-of-use page on marknadssok.fi.se. The register is public by law (Lag 2016:1306, 2 kap. 3 §: "Registret ska vara offentligt"); FI disclaims completeness/correctness. |
| Row cap | **export silently truncates at 1000 rows** (a full month returned exactly 1000; its weeks summed to 1290). The loader uses adaptive windows (~650 rows) and halves capped ones; a single capped day would be split by transaction date (never needed). |
| Speed | 2-40 s per export request regardless of size (server-side). Full history = 337 requests, ~80 min at <= 1 req/s, sporadic TCP resets (all recovered on retry). |
| Format | UTF-16-LE without BOM, `;` separator, trailing `;` on every line, decimal comma, no thousands separator in the CSV (the HTML view uses NBSP thousands). |
| Columns | Publiceringsdatum, Emittent, LEI-kod, Anmälningsskyldig, Person i ledande ställning, Befattning, Närstående, Korrigering, Beskrivning av korrigering, Är förstagångsrapportering, Är kopplad till aktieprogram, Karaktär, Instrumenttyp, Instrumentnamn, ISIN, Transaktionsdatum, Volym, Volymsenhet, Pris, Valuta, Handelsplats, Status (22; `Anmälningsskyldig` = the notifying person/entity, e.g. a PDMR's holding company). |
| History | **2016-07-04 14:04 onwards** (MAR go-live). No pre-MAR data in this client. `Instrumenttyp` is empty before 2018-09-18 (16 % of rows); the loader falls back to the instrument name. |

## Timestamp

* `Publiceringsdatum` = `YYYY-MM-DD HH:MM:SS`, **second precision** (only 1.6 % of
  stamps have ss = 00, 0.02 % are exactly on the hour: real clock stamps, not dates).
  The HTML result grid shows the date only; the CSV has the time.
* Timezone = **Europe/Stockholm local wall time** (naive). Evidence: (1) a fetch at
  17:09 UTC returned a newest stamp of 17:45:20, impossible if UTC, 24 min before the
  local fetch time; (2) the hour-of-day profile is identical in summer and winter
  months, including the 12:00 lunch dip (a UTC series would shift by one hour
  across DST). Parsed to tz-aware `published_at` (Stockholm) + `published_at_utc`;
  the ambiguous DST fall-back hour resolves to summer time.

## Is FI the first public release?

* Legally yes, by design: Sweden uses the MAR Art. 19(3) option that the competent
  authority publishes. Lag 2016:1306, 2 kap. 4 §: "Finansinspektionen ska, i enlighet
  med artikel 19.3 första och tredje styckena, offentliggöra uppgifter som anmäls till
  insynsregistret". Swedish issuers therefore usually do not issue a press release per
  PDMR deal.
* FI (English site): transactions reported in the system "are automatically published
  immediately after FI has received the notification" (the Swedish page says
  "after the reporter has approved them for publication": i.e. publication is on the
  reporter's submit, no FI review queue).
* The data agree: publications follow office hours with a lunch dip and continue into
  the evening (22 % after the 17:30 close, 6.6 % on non-trading days, 1-2 % between
  00:00 and 07:00). That is human submission + automatic publication, not a batch.
* Open risk (not measured here): an issuer may still publish a voluntary press release
  (MFN/Cision) before the PDMR files with FI, mainly for large CEO buys. Needs a
  sample cross-match against MFN/Cision timestamps before any pre-registration.

## Summary statistics (full history to 2026-12-04 17:45; 2026 is partial)

Rows: **170,949** total, **155,645** point-in-time (see dedupe). 5,915 ISINs,
2,071 issuer LEIs. Currency: SEK 95.4 %, CAD 1.9 % (dual-listed miners), EUR 1.0 %,
USD 0.9 %, CHF/NOK/DKK/GBP the rest.

Rows per publication year: 2016 (H2) 5,355; 2017 12,458; 2018 13,897; 2019 14,178;
2020 17,045; 2021 19,805; 2022 19,684; 2023 19,376; 2024 18,093; 2025 16,523;
2026 14,535.

### CEO/CFO open-market share buys (descriptive filter, not a rule)

`Karaktär = Förvärv`, ordinary share (`Instrumenttyp = Aktie`, or name fallback),
not linked to a share programme, unit `Antal`, currency SEK, row value
volume x price >= 100,000 SEK, CEO or CFO by the classifier below, point-in-time
rows. "Event" = issuer x PDMR x publication timestamp (a multi-fill notification is
several rows published together).

| year | rows incl. related parties | rows own account | events incl. related | distinct issuers |
|---|---|---|---|---|
| 2016 (H2) | 227 | 187 | 187 | 34 |
| 2017 | 590 | 480 | 524 | 172 |
| 2018 | 653 | 551 | 592 | 278 |
| 2019 | 587 | 454 | 528 | 264 |
| 2020 | 738 | 565 | 646 | 296 |
| 2021 | 886 | 714 | 789 | 375 |
| 2022 | 1020 | 784 | 876 | 368 |
| 2023 | 887 | 704 | 775 | 352 |
| 2024 | 876 | 678 | 773 | 309 |
| 2025 | 1022 | 790 | 903 | 342 |
| 2026 (to 12-04) | 1037 | 773 | 872 | 334 |

~7,465 events in 10.4 years (~750-900/yr recently); 6,702 CEO rows vs 1,836 CFO rows.
Event value (summed rows): median ~381k SEK, p75 ~1.0M, p90 ~3.9M; 1,826 events
>= 1M SEK. Venue of the event rows: Nasdaq Stockholm ~60 %, outside a venue ~19 %,
First North ~13 %, Spotlight/NGM/AktieTorget ~5 %. No liquidity filter applied yet
(many are small caps).

### Timing

| bucket (XSTO calendar, 09:00-17:30, half days 13:00) | all PIT rows | CEO/CFO buy events |
|---|---|---|
| in session | 64.1 % | **72.7 %** |
| after close, trading day | 22.3 % | 16.0 % |
| before open, trading day | 7.0 % | 7.2 % |
| non-trading day | 6.6 % | 4.1 % |

Publication hour (Stockholm), CEO/CFO buy events, share: 07h 1.7 %, 08h 4.8 %,
09h 11.1 %, 10h 10.4 %, 11h 10.2 %, 12h 6.7 %, 13h 8.2 %, 14h 8.6 %, 15h 8.4 %,
16h 8.2 %, 17h 6.5 %, 18h 3.8 %, 19-23h 10.4 %, 00-06h 1.1 %.
Weekday: Mon-Fri ~96 %, Sat ~1.7 %, Sun ~2.2 %.

Trade date -> publication date, weekdays (Swedish holidays not removed):

| lag | 0 | 1 | 2 | 3 | 4-5 | 6-10 | 11-30 | >30 | median / p90 | share <= 3 |
|---|---|---|---|---|---|---|---|---|---|---|
| all PIT rows | 45,921 | 48,592 | 33,437 | 16,830 | 4,588 | 1,976 | 1,739 | 2,562 | 1 / 3 | 93.0 % |
| CEO/CFO buy events | 3,601 | 2,156 | 1,038 | 488 | 78 | 36 | 35 | 33 | 1 / 2 | 97.6 % |

Half of CEO/CFO buy events are published the same day as the trade, so the
filing -> next-trade window is often intraday, as in the US Form 4 setup.

## Corrections, revisions and point-in-time dedupe

* `Status` is CURRENT state: Aktuell 155,662, Reviderad 11,579 (a later correction
  exists), Makulerad 3,708 (withdrawn). Originals keep their first `Publiceringsdatum`.
* A correction is a new row with `Korrigering = Ja` (13,405 rows) and its own later
  timestamp; 8,324 match an earlier original on (LEI, PDMR, ISIN, trade date), median
  0.5 days later, p90 9.3 days. The rest change one of those key fields.
* **Rule** (`fi_se.point_in_time`): drop `Korrigering = Ja` rows; drop a transaction
  re-published later with identical issuer/PDMR/ISIN/nature/trade date/volume/price
  (1,899 such rows); keep equal fills inside the first publication; never filter on
  `Status` (a later revision or withdrawal must not leak into the signal). A rule
  could later add "skip if a correction/withdrawal arrives before entry", using only
  rows timestamped before the decision time.

## Role classifier (`fi_se.classify_role`)

`Befattning` mixes FI's picklist ("VD", "Verkställande direktör (VD)",
"Ekonomi/finanschef", "Ekonomichef/finanschef/finansdirektör", "Vice VD", ...) with
free text, often comma-joined. Rules: CEO = VD / verkställande direktör / CEO / chief
executive / koncernchef / managing director; CFO = CFO / chief financial / finanschef /
finansdirektör / ekonomichef / ekonomidirektör / finance director. Deputies excluded
("vice VD", "vVD", "vice koncernchef", "ställföreträdande", "deputy CEO";
"Vice VD och CFO" is a CFO). Interim/acting (tf VD, interim CFO) included. Segments
naming a subsidiary, region, brand or country ("VD dotterbolag", "VD Norge",
"Regional Managing Director") are skipped. Separate `is_ceo` / `is_cfo` flags.
Residual noise ~1 % of events (e.g. "VD i <another company>", a board member
who is CEO elsewhere).

## Verdict for the feasibility study

Strong source: free, complete since MAR start, second-precision stamps in a known
timezone, published automatically on submission (legally the official disclosure),
~73 % of qualifying CEO/CFO buys published during the trading session, about
800-900 qualifying events a year. Gaps before a pre-registration: (1) cross-check
voluntary press releases (MFN/Cision) for earlier release; (2) liquidity filter with
real price data; (3) live polling design: the export is slow (2-40 s) and capped, so
live detection would poll a short `Publiceringsdatum = today` window (or the HTML
grid, newest first) every ~60 s.
