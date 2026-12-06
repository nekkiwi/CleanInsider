# EU / UK MAR Art. 19 (PDMR) notifications — source matrix

Feasibility study, 2026-12-04. Question: which sources give **public-release timestamps**
precise enough to trade a CleanInsider-style rule (enter minutes after the first public
release, liquid names only), both for back-tests and live?

Legend: **[P]** = verified by probing the source on 2026-12-04 (a handful of polite
requests, generic research User-Agent, robots.txt checked, ≤ 1 req/s; raw responses cached
under `data/research_eu_mar/<source>/` in the main checkout, git-ignored, not committed).
**[D]** = desk research / secondary sources only. Sweden is covered in depth by a separate
worker; one desk row here.

## Regulatory frame (applies everywhere)

- PDMR → issuer + NCA: "promptly and no later than 3 business days" after the trade
  (Art. 19(1)). **[D]**
- Issuer → public: since the EU Listing Act (Reg. 2024/2809), "promptly and no later than
  2 business days after receipt of the notification" (was 3 business days after the
  trade). Worst case is therefore ~5 business days trade → public. Member states may
  instead have the NCA publish (Art. 19(3)); France does. **[D]**
  ([FIN-FSA](https://www.finanssivalvonta.fi/en/regulation/regulatory-framework/market-abuse-regulation/managers-transactions/))
- Threshold: EUR 20k/yr by default. **BaFin raised it to EUR 50k from 2026-01-01**, so
  German small trades disappear from 2026. **[D]**
  ([Heuking](https://www.heuking.de/en/news-events/newsletter-articles/detail/listing-act-simplification-of-directors-dealings-bafin-raises-threshold-for-notifications-of-transactions.html))
- UK MAR (post-Brexit) keeps the 3-business-day regime; the Listing Act does not apply.
  **[D]**
- No EU-wide aggregation exists. ESMA's ESAP picks up MAR information only from ~2028
  (phase 2). **[D]** ([ESMA ESAP](https://esma.europa.eu/esmas-activities/data/european-single-access-point-esap))

## Source matrix

"Release ts" = the timestamp of the **public release** (not trade date, not
notification-to-NCA date).

| # | Source | First public release? | History (free) | Machine-readable | Release ts precision / tz | Fields | robots / ToS | Live detection path | Cost |
|---|---|---|---|---|---|---|---|---|---|
| DE-1 | **EQS News** (eqs-news.com, ex-DGAP) "EQS-DD" | **Yes**: issuer's Art. 19(3) release; EQS is the dominant German distributor | Per-item pages verified back to 2024-02 [P]. No listing is reachable within robots beyond ~20 recent items per company page [P]. Deeper DGAP-era (2002+) item pages unverified | HTML only. **No RSS** (`/feed/` redirects to the homepage) [P]. Listing "load more" goes through `/wp/wp-admin/admin-ajax.php`, which robots disallows (`Disallow: /wp/`) [P] | **Minute**, "04.12.2026 / 13:30 CET/CEST" [P] | Full MAR template, parseable: name, position, initial/amendment, issuer + LEI, instrument + ISIN, nature (Acquisition/Disposal), price(s) + volume(s), aggregated price/volume, trade date + UTC offset, venue + MIC [P] | robots allows `/` and `/news/...` for generic UAs. It **blocks a long list of AI/scraper UAs** (incl. ClaudeBot, anthropic-ai, ApifyBot), plus `/wp/`, `/wp-json/`, `/search/` [P] | Poll the homepage real-time list (server-rendered, contains DD items) [P]; or use EQS's paid feed/API [D] | Free (HTML); feed paid, price n/a |
| DE-2 | **BaFin** managers'-transactions DB (portal.mvp.bafin.de) | No. BaFin states inclusion can take "several days or weeks" [D] | **12 months** rolling display window [D] | HTML search | Date (notification/publication date) [D] | MAR fields [D] | **robots.txt `Disallow: /` for all UAs** [P] | Unsuitable | Free |
| DE-3 | **Unternehmensregister** (official storage, OAM) | No (storage after the release) | Long [D] | HTML | Date [D] | Copy of the release | robots **disallows** `/de/suche`, `/de/veroeffentlichung`, `/en/search`, `/en/publication` [P] | Unsuitable | Free |
| DE-4 | Mirrors of EQS: **Deutsche Börse live** (live.deutsche-boerse.com/news), **Investegate** (EQS source), MarketScreener, finanzen.net, wallstreet-online | No (mirror, seconds to minutes later) | Investegate: EQS items from ~2023 and only for issuers with an LSE code (DEUTZ: from 2023-05) [P]. DB live: per-item pages, listing API not probed | HTML | DB live: **second**, "13/05/26 15:27:42" [P]. Investegate: minute, London time [P] | Full EQS text [P] | DB live robots has no rules [P]. Investegate robots allows announcement/category/company pages [P]. Redistribution ToS not checked | Polling | Free |
| FR | **AMF BDIF** (bdif.amf-france.org) | **Yes**: AMF publishes (Art. 19(3) option); issuers are not required to | **API returns DD from 2022 only**: 2022: 4,919; 2023: 4,767; 2024: 5,129; 2025: 4,891; 2026 YTD: 4,234. 2017 and 2020 return 0 [P] | **Undocumented JSON API** [P]: `GET /back/api/v1/informations?TypesInformation=DD&DateDebut=<ISO>&DateFin=<ISO>&From=&Size=` (Elasticsearch, `total` capped at 10000) | **Sub-second**, Paris local: `dateMiseEnLigne` (put online) and `datePublication` (+01:00) [P]. **Published in a daily batch at ~18:00–18:15 Paris, after the 17:30 Euronext close**: 199/200 in a June-2025 sample, 18:02–18:14 in the Dec-2026 week [P] | JSON has only issuer (`societes`), number and dates. Trade fields sit in the attached **PDF** (AMF form: declarant, function, instrument, nature, date, venue, price, volume) [D/P: PDF path seen, not parsed] | robots.txt is not served (SPA returns HTML), so no stated restriction. ToS not reviewed | Poll the JSON (cheap). Nothing appears intraday, so the trigger is the next open | Free |
| UK-1 | **LSE RNS** and other RIS (EQS, GlobeNewswire, PR Newswire); headline "Director/PDMR Shareholding" | **Yes** | Long (2000s+) [D] | Licensed feed. Free web pages are licensed for private use only [D] | Minute, London [D] | MAR template as free text/table [D] | **Real-time redistribution or automated use needs an LSEG RNS licence**; LLM/derived use restricted [D] | Licensed push feed | Paid, price n/a |
| UK-2 | **Investegate** (investegate.co.uk/category/directors-dealings) | No (mirror of RNS + EQS etc.) | Long (RNS archive) [D]. Company pages paginate [P] | HTML, paginated | **Minute**, London time ("04 Dec 2026 03:30 PM") [P] | Full announcement text [P] | robots allows category/company/announcement pages; blocks `/search-company`, `/callback` [P]. ToS: content supplied by the source, use rights unclear | Polling the category page | Free |
| UK-3 | **FCA NSM** (data.fca.org.uk) | No. The FCA says the NSM "is not a real-time provision of information" [D] | Long [D] | Web search + CSV export of results. No public bulk API yet [D] | Date/time of NSM receipt, not release [D] | Copy of the release | NSM Terms of Use PDF not reviewed | Unsuitable | Free |
| NO | **Oslo Børs / Euronext Newsweb**, category 1102 "MANAGERS' TRANSACTION" ("Meldepliktig handel for primærinnsidere") | **Yes** | **Verified ≥ 2010-03** (123 items in 2010-03-01..10; 47 in 2016-07-04..15) [P] | **Undocumented JSON API**, POST [P]: `api3.oslo.oslobors.no/v1/newsreader/list?category=1102[&fromDate=YYYY-MM-DD&toDate=...]` (~600 items per call plus an `overflow` flag, so page by date), `.../v1/newsreader/message?messageId=` (body), `.../attachment?messageId=&attachmentId=` | **Millisecond, UTC** (`publishedTime` "2026-12-04T13:30:07.495Z") [P] | Metadata: issuer, ticker, market (XOSL / MERK = Euronext Growth), correction links. Trade fields are in the **free-text body and/or a PDF notification form**; role is often only in free text [P] | api3 has no robots.txt (404); newsweb host has none (SPA) [P]. Euronext ToS for automated use not reviewed: grey | Poll the list endpoint every few seconds (≤ 1 req/s) | Free |
| DK / FI (/SE) | **Nasdaq Nordic company news** (api.news.eu.nasdaq.com), category "Managers' Transactions" (id 66) | **Yes** for FI and DK (issuer release to the exchange/OAM); for SE often in parallel with FI | Unverified (`count` capped at 10000) [D, sub-worker probe] | **Undocumented JSON API**, GET: `query.action?type=json&globalGroup=exchangeNotice&globalName=NordicAllMarkets&cnscategory=Managers' Transactions&timeZone=CET&dateMask=yyyy-MM-dd HH:mm:ss&limit=&start=` | **Second**, tz selectable (CET) [sub-worker P] | Metadata: company, market, headline, URL, attachment. MAR template in the body [sub-worker P] | robots 404; no published ToS for the endpoint: grey [sub-worker P] | Poll the JSON | Free |
| SE | **Finansinspektionen insynsregister** (marknadssok.fi.se) | **Yes** (FI publishes; issuers often do not) | MAR data 2016-07+, older to ~1995 [D] | HTML + **CSV/Excel export** [D] | **Second** (`HH:MM:SS`, naive Europe/Stockholm) in the CSV export — **corrected after verification**; the earlier desk note "date only" was wrong (see `fi_se_data.md`) | Very complete: position, nature, ISIN, volume, price, currency, venue, trade date, amendment flags [D] | robots 404 [D] | Poll and stamp detection time yourself (IDs sequential) [D]. See the Sweden worker's report | Free |
| NL | **AFM register "Transacties leidinggevenden MAR 19"** | **Yes** (AFM publishes) [D] | 2005-12+ in the CSV, but sparse before 2017: 9,663 rows total, ~1,400–1,550/yr in 2023–26 [P] | **Free CSV/XML export of the whole register** [P]: `afm.nl/export.aspx?type=0ee836dc-5520-459d-bcf4-a4a689de6614&format=csv` | **No publication timestamp at all**: CSV has only the *transaction* date ("2026-12-02 00:00:00") [P]. Detail page also shows only the transaction date [P] | CSV: transaction date, issuer, notifier. Detail page: + LEI, position, instrument, ISIN, category (buy/sell), type, option-program flag, venue, price, quantity, currency [P] | robots allows all except `/sitecore` [P] | Poll the register; detection time must be self-stamped | Free |
| IT | Issuer release via **SDIR** (eMarket SDIR / 1INFO / NIS); CONSOB has no working public table | Yes (SDIR) | eMarket Storage / Borsa Italiana PDFs [D] | HTML/PDF | Minute on SDIR releases [D] | MAR template (PDF) | not reviewed | SDIR polling | Free web / paid feeds |
| ES | **CNMV** "Notificaciones de operaciones de directivos" | Yes (CNMV) [D] | Long [D] | HTML search form [D] | Not verified (form searches by notification date) [D] | MAR fields [D] | Reportedly 403 to datacentre IPs [D] | Polling | Free |
| — | **Commercial**: 2iQ (via FactSet/WRDS/LSEG), Smart Insider, FinancialReports/FinancialFilings, InsiderScreener, MarketScreener | — | 2iQ: ~50 countries, avg ~12 y (WRDS from 1988). Smart Insider: EU from ~2010. FinancialFilings: DD dataset | API / feeds | **FinancialFilings: `release_datetime` UTC, date-only markets stored at 00:00, median ~5 min after publication** [sub-worker P]. 2iQ: precision undocumented. InsiderScreener: date only | Normalised | Licensed | API / webhooks | All "price on request" / institutional; InsiderScreener has paid retail tiers |

## Per-source notes

### Germany (the key market)

- **EQS News is the first public release and has everything an intraday rule needs**
  [P]: minute release time with explicit "CET/CEST", and a fully structured MAR table.
  Probed examples:
  - KION, trade 2026-12-02 (UTC−5, i.e. a US-hours trade), published 2026-12-04 13:30.
  - DEUTZ, trade 2025-11-06 on Tradegate, published 2025-11-06 11:31 (same day).
  - Elmos, trade 2026-05-11, published 2026-05-13 15:27 (DB live shows 15:27:42).

  Venue + MIC and the trade-date UTC offset come with each item, which is useful for
  filtering out off-market grants.
- **Backfill problem.** EQS does not expose a robots-compliant archive listing:
  - No RSS.
  - Company pages show only ~20 recent items.
  - Pagination and the homepage filters go through `admin-ajax.php` under `/wp/`, which
    robots disallows.
  - The 2-file sitemap has no news URLs.

  Individual item URLs are fetchable (verified back to 2024-02 on eqs.com/eqs-news, the
  2025 items via mirrors). A back-test would need item URLs discovered elsewhere, e.g.
  issuer IR "directors' dealings" pages that list EQS links per year (Deutsche Wohnen,
  MTU, Telekom, Aurubis keep such archives [D]), or a vendor.
- **Official channels are out:**
  - BaFin DB: robots `Disallow: /`, 12-month window, lag of days to weeks, date only.
  - Unternehmensregister: search and publication paths disallowed.
- **Mirrors:**
  - Deutsche Börse live news carries EQS-DD with **second** precision and no robots rules
    [P]. Its listing/news API was not probed, so it is the best next probe for a German
    backfill.
  - Investegate carries EQS items only for LSE-coded German issuers, and only since ~2023
    [P].
  - Other German distributors exist and EQS does not have 100 % coverage [D]: news aktuell
    (ots/presseportal), pressetext, Business Wire / GlobeNewswire for some issuers; APA-OTS
    "EANS-DD" for Austria (second precision, e.g. "09.10.2017, 14:11:08").
- **Live:** polling the EQS homepage real-time list is robots-compliant (`/` allowed). It
  gives minute-level release times and item URLs that link straight to the structured
  table. A licensed EQS/dpa-AFX feed would be the production path (cost unknown).
- **Answer to the key question:** **No free, robots-compliant, back-fillable,
  minute-timestamped archive of German PDMR announcements was found.** The data exists with
  minute precision (EQS item pages, ~2002+ via DGAP lineage [D]), but no permitted way to
  enumerate it was verified. Options:
  1. Forward-collect from now.
  2. Harvest item URLs from issuer IR archives.
  3. Probe the Deutsche Börse news API.
  4. Buy 2iQ / FinancialReports history.

### France

- The BDIF JSON API works anonymously, but **pre-2022 DD are not in its index** (0
  results for 2017/2020, even though the site advertises 1997+ for other document types).
  The AMF's older DD archive is out of reach here.
- **Fatal for an intraday rule.** The AMF publishes DD in an **evening batch (~18:00–18:15
  Paris), after the Euronext close** (199/200 items in a June-2025 sample). The first
  tradable moment is therefore the next open, which is the overnight-gap version of the
  edge, not the intraday one.
- Issuers may additionally publish themselves (some do via Les Echos / Actusnews / Business
  Wire), which could precede the AMF batch [D], but it is not systematic.
- `dateInformation` (date only) equals the online date for all 200 sampled. So the AMF puts
  a declaration online the same day it is received (assuming `dateInformation` = receipt
  date); trade-to-receipt lag is only in the PDF.

### UK

- RNS is the first release and the real-time feed is licensed.
- Investegate's DD category page gives minute release times for RNS + EQS + other RIS, has
  a long archive, and robots allows the relevant pages. It is the cheapest research
  backfill, though redistribution/automation ToS are unclear.
- NSM is storage only and not real-time.

### Norway

- The best free research source found. Newsweb's SPA backend
  (`api3.oslo.oslobors.no/v1/newsreader/*`, POST) returns category-1102 items with
  **millisecond UTC** `publishedTime` back to at least 2010, filterable by date range.
- Trade details must be parsed from free text or PDF attachments: many recent notices put
  the MAR form only in the PDF.
- MAR took effect in Norway on 2021-03-01. Before that, primary insiders had to notify Oslo
  Børs immediately, at the latest by the next trading day's open [D, recall, unverified].
  That is a much shorter lag, and a regime break to handle in any back-test.
- The liquid universe is small (Oslo has few names clearing a liquidity filter).

### Denmark / Finland (/Sweden releases)

- The Nasdaq Nordic news JSON gives **second**-precision release times by category
  [sub-worker P]; it is the first and only release for FI and DK issuers. History depth was
  not verified.
- FIN-FSA has no public database. Danish OAM search for PDMR items was not confirmed [D].

### Netherlands

- The AFM register is the first public release and has a free whole-register CSV, but
  **carries no publication date or time**, only the transaction date. It works for
  event-day studies with an assumed release lag, not for intraday. Volume is small
  (~1.4k notifications/yr, many grants).

### Italy / Spain

- Italy: CONSOB has no working public table, and the first release goes through SDIR
  circuits as PDFs [D].
- Spain: the CNMV form is searchable by notification date; result timestamps were not
  verified, and it reportedly blocks datacentre IPs [D].
- Low priority for both.

### Commercial

- FinancialReports / FinancialFilings is the only vendor seen that documents a UTC
  `release_datetime` (date-only markets stored at 00:00), with webhooks.
- 2iQ / Smart Insider have the depth but publication-timestamp precision is undocumented.
  Ask for it explicitly before buying.
- All are price-on-request. Nothing was signed up for.

## Which release comes first, per country

| Country | First public release | Regulator DB |
|---|---|---|
| Germany / Austria | Issuer release via EQS (DE) / APA-OTS EANS (AT) | BaFin DB later (days–weeks), 12 months only |
| France | AMF BDIF itself, evening batch ~18:00 Paris | same |
| UK | RNS / other RIS | NSM later, not real-time |
| Norway | Newsweb (issuer release) | — |
| Denmark, Finland | Nasdaq company announcement | FIN-FSA: none; DK OAM unclear |
| Sweden | FI insynsregister (issuers sometimes also release) | same |
| Netherlands | AFM register | same |
| Spain | CNMV | same |
| Italy | SDIR issuer release | — |

## Lag from trade to publication (evidence is thin)

- Legal maximum: about 3 business days (UK, pre-Listing-Act EU), about 5 business days
  after the Listing Act.
- Germany, EQS examples [P, n=3, anecdotal]: 0, 2 and 2 business days.
- Sweden: FI micro-sample [sub-worker P, n=13]: 9 same day, 3 at +1 day, 1 at +2 days.
- France: AMF online date = receipt date for 200/200 [P]. Trade → receipt is not in the
  JSON.
- Literature: Betzer & Theissen (2010, JBFA 37:130) report "substantial reporting delays"
  under the pre-2004 German regime, with abnormal returns unrelated to the delay. No numbers
  were extracted and no post-MAR lag-distribution study was found. This remains open.
- A lag distribution can be measured directly from structured data: EQS (trade date + UTC
  offset vs minute release), Sweden FI (trade vs publication date), Norway / Nasdaq
  (parse the body).

## Rankings

**(a) Back-tested research (free, intraday-precise release time, history):**

1. **Norway Newsweb API**: ms UTC, ≥ 2010, free JSON. Costs: text/PDF parsing, small
   liquid universe, 2021 regime break.
2. **Nasdaq Nordic API (DK/FI, SE releases)**: second precision, JSON. Costs: history depth
   unverified, body parsing.
3. **UK via Investegate**: minute, long archive. Costs: HTML scraping, ToS grey, LSE IOB
   price data needed.
4. **Germany EQS item pages** via harvested URLs or the Deutsche Börse news API (to probe).
   Otherwise vendor history (FinancialReports / 2iQ).
5. **Sweden FI**: best fields AND second-precision stamps since 2016-07 (corrected; see `fi_se_data.md`) — in fact the best research source; used for the study.
6. **France BDIF**: second precision but 2022+ only and after-close batch, so it only tests
   the overnight version.
7. **Netherlands AFM**: no release time at all.

**(b) Live trading (first release, fast detection, permitted):**

1. **Germany EQS homepage polling**: first release, minute time, structured table, Xetra
   liquidity. robots-compliant for `/`; a paid feed is preferable in production.
2. **Nasdaq Nordic JSON**.
3. **Norway Newsweb JSON**.
4. **Sweden FI register polling** (self-stamped detection).
5. **UK**: needs an RNS licence (Investegate polling is a stopgap).
6. **France**: after-close batch, next-open entry only.
7. **Netherlands AFM**: poll, self-stamped.

## Fatal blockers / red flags

1. **Germany: no free, robots-compliant, back-fillable minute-level archive.**
   - BaFin and Unternehmensregister are robots-blocked.
   - EQS pagination sits behind a disallowed path.
   - The best market for liquidity cannot be back-tested for free without a workaround
     (IR-page URL harvesting / Deutsche Börse API) or a vendor.
   - From 2026 the EUR 50k threshold also thins the event count.
2. **France: the AMF releases after the close.** There is no intraday window; the US-style
   "filing → next open" edge can only be tested as an overnight gap.
3. **UK: automated use of RNS needs an LSEG licence.**
4. **Netherlands: no intraday release time** in the official data (Sweden does have one — corrected).
5. **The three free JSON APIs (Newsweb, Nasdaq Nordic, BDIF) are undocumented SPA
   back-ends.** None has a robots.txt or a published API ToS, so they are usable for
   research at low rates but are a grey area for production. Get written confirmation or
   a licensed feed before live use.
