# News sources for CleanInsider — quantified matrix

Checked 2026-12-04. Goal: historical financial news whose timestamp is a real
**publication** time (minute or better, timezone known), so it can be aligned with
Alpaca SIP minute bars (2016+) without look-ahead, plus a real-time path for the
daemon. Alpaca News and SEC 8-K were measured by separate workers of this track
(rows 26–27, code in `src/research/news/alpaca_news.py` and `sec_8k.py`); 13D, EU MAR
and extended-hours Form 4 belong to other tracks and are left out.

**How each fact was checked**
- **[V]** = verified on downloaded bytes (sample or full file, measured with scripts).
- **[D]** = read in docs, README, dataset card or pricing page.
- **[S]** = secondary source or memory; treat as unverified.

## Matrix

"Date-only" = share of rows stamped exactly 00:00:00. Spans and rows are for the whole
dataset unless marked "sample".

| # | Source | Span | Rows | Tickers | Timestamp: precision / meaning / tz | Date-only | License / ToS | Live path | Cost | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **Benzinga headlines, Kaggle "Massive Stock News Analysis DB" (miguelaenlle), normalized copy in HF `Scottswi/fenrix-financial-news-lake`** | 2009-02-14 → 2020-06-11 [V] | 1,449,012 unique timed rows; 145k–156k/yr in 2016–2019 [V] | `stock`, 6,213 symbols incl. delisted (YHOO, LNKD, MON, ESRX, SHLD) [V] | minute, seconds zeroed (96 %); Benzinga publication time; correct ET DST offsets → UTC [V] | 0 % in timed set; the Kaggle **raw** files are 96–100 % date-only [V] | Kaggle card CC0, but content © Benzinga; research only [D] | none (Benzinga is paid) | free | **Best free intraday set, but it stops at 2020-06 and each ticker's history is capped** (see notes) |
| 2 | Same, HF mirror `starve/ticker` `analyst_ratings_processed.csv` | 2009 → 2020-06 | 1.06M, **cut off at ticker QURE** (R–Z missing) [V] | `stock` | `YYYY-MM-DD HH:MM:00-04:00/-05:00` ET with correct DST [V] | 0.05 % [V] | as #1 | – | free | Use #1 instead |
| 3 | **FNSPID** `Zihan1004/FNSPID` `All_external.csv` (5.7 GB) | 1999 → 2020-06 [V] | 15.7M total across both files [D]; sample 269k [V] | `Stock_symbol` filled on 25 % only [V] | labelled "UTC", but **wrong**: Benzinga rows = true UTC − 8 h (1,062 matched rows: ET − stored = 4 h in DST, 3 h in EST) [V]. Reuters 2007-06 → 2016-03 has minute stamps; tz unclear (probably ET wall clock) | 34 % overall; **87–99 % for 2016–2019** [V] | CC BY-NC 4.0 on HF card; GitHub README contradicts itself [D] | none | free | **Unusable for 2016+ intraday** |
| 4 | **FNSPID** `nasdaq_exteral_data.csv` (23 GB, nasdaq.com) | 2009 → 2023-12 [V sample] | sample 21k [V] | 100 % [V] | **98.9 % exactly 00:00:00**; the rest (2023 only) are rounded to the hour [V] | 98.9 % [V] | as #3 | none | free | **Date-only: daily features at most** |
| 5 | **Yahoo Finance archive** `edaschau/financial_news` `yfin.csv` (24 GB) | 2004 → 2024-09 (87 % is 2016+) [V sample] | ~5M (rough estimate from sample density) [V sample] | `ticker_symbols` filled on **1.1 %** only [V] | second precision, `+00:00` UTC. Yahoo posting time: wire press releases land on 16:05 / 08:00 / 09:00 ET, so these are real release times [V] | 0.04 % [V] | `bigscience-openrail-m` card; content © Yahoo and partners [D] | Yahoo RSS / yfinance (recent items only) | free | Real 2016+ second-level stamps, **but needs entity→ticker mapping**; scrape-time survivorship (only articles still online) |
| 6 | GDELT GKG 2.1 (15-min files) | 2015-02-18 → now [D, probed by sub-worker] | 1.5k–4.7k docs per 15 min, of which 2–7 % are financial domains [V, 4 files] | none; `V1Organizations` names on 73–78 % [V] | `DATE` = crawl batch (1 value per file) [V]; `PAGE_PRECISEPUBTIMESTAMP` (page's own publication time) on 46–58 % of rows; median crawl − pub = 72–114 min, p90 5–14 h, some negative (page tz errors) [V] | n/a | free incl. commercial, cite GDELT [D] | `lastupdate.txt` every 15 min → 15–30 min lag [D] | free | Coarse "news before T" control only; no tickers |
| 7 | Finnhub news dump `sehyun66/Finnhub-News` | 2018-04 → 2023-08 (99.99 % in 2023) [V] | 316,086 [V] | `related` [V] | Unix ms, **100 % midnight** [V] | 100 % [V] | none stated | – | free | Useless (date-only, one year) |
| 8 | `AlphaDojo/dojo_stock_news` | to 2026 | ~2.52M [D] | `symbol` [D] | `publish_date` is `YYYY-MM-DD` or "Jun 19, 2026"; also a relative "ago" field [D] | ~100 % [D] | Apache-2.0 [D] | – | free | Date-only |
| 9 | `oliverwang15/us_stock_news_with_price` | – | ~0.1M [D] | `stock` | `date` is a date32 type [D] | 100 % [D] | none | – | free | Date-only |
| 10 | FMP RSS dump `NickyNicky/...-stock-news-sentiments-rss-feed` | ~2023-10 (first rows) [D] | 142k [D] | `symbol` | `publishedDate` ISO `Z`, seconds [D] | ? | none | – | free | Too short |
| 11 | Reuters 2017–2018 `viethq1906/temporal-reuters-news-2016-2019` | 2017-01-01 → 2018-09-12 [D stats] | 61k train (plus val/test) [D] | none | `date_publish` seconds, no tz (probably UTC) [D] | ? | none | – | free | Short, no tickers |
| 12 | Drinkall Yahoo/CommonCrawl (`felixdrinkall/financial-news-dataset`) | 2017 → 2023 [D] | 51,272 [D] | `mentioned_companies` tickers [D] | `date_publish` (stated UTC, no offset) plus `date_download` crawl time [D] | ? | CC BY-NC-SA 4.0 [D] | – | free | Small; good schema |
| 13 | Ding et al. Reuters/Bloomberg (`philipperemy/financial-news-dataset`, HF `danidanou/*`) | 2006 → 2013 | 109k + 450k [D] | none | Reuters `3:16am EST`; Bloomberg ISO UTC (minute) [D, bytes via sub-worker] | – | **withdrawn for copyright** [D] | – | – | Pre-2016; legally doubtful |
| 14 | notlucasp CNBC/Guardian/Reuters headlines | 2017-12 → 2020-07 | ~54k [D] | none | CNBC minute ET, but it is the "last updated" time; Reuters and Guardian date-only [D, bytes via sub-worker] | mostly | CC0 [D] | – | free | No |
| 15 | jeet2016 US Financial News (Webhose) | 2018-01 → 05 | 306k [D] | none | `published` with offset [S]; HF mirrors drop or truncate it | – | unknown | – | free | Short |
| 16 | Two Sigma / Thomson Reuters Kaggle competition | 2007 → 2016 | ~9M [S] | `assetCodes` | `firstCreated` UTC [S] | – | competition only; not downloadable | – | – | Not available |
| 17 | Sentiment corpora: Financial PhraseBank, FiQA, `zeroshot/twitter-financial-news-sentiment`, FinBERT sets | – | 4.8k / ~1k / 12k | none | **no timestamps** | – | CC BY-NC-SA / MIT | – | free | Labels only (for classifiers) |
| 18 | Common Crawl CC-NEWS (WARC) | 2016-08 → now, daily files [D] | very large | none | WARC-Date is crawl time; publication time only via HTML meta (`article:published_time`), extraction needed [D] | – | CC terms; content © publishers | daily | free | Possible DIY source; not verified |
| 19 | Webz.io free financial news (GitHub) | 2024-12 → now [D] | ~1k per week [D] | none | `published` [D] | – | Webz terms, research [D] | weekly zip | free | Too recent |
| 20 | Scrapers: finvizfinance (1.8k★), finviz (1.4k★), yfinance (26k★), pygooglenews / GNews (Google RSS) | recent items only | ~100 per ticker (Finviz), 10–20 (Yahoo) | yes | Finviz `Dec-04-26 09:31AM` ET, but parsed **naive**; Yahoo UTC; Google RSS pubDate GMT [D, code read by sub-worker] | – | Finviz is said to forbid scraping [S] | poll | free | Live helpers only, no history |
| 21 | Massive (ex-Polygon) `/v2/reference/news` | **2016-06-22** → now [D] | – | `tickers[]` [D] | `published_utc` RFC3339, seconds; meaning not documented; **updated hourly** [D] | – | individual-use plans [D] | REST, hourly → not live | Basic free = 2 yr (needs signup); Starter $29 [D/S] | Cheapest 2016+ paid backfill |
| 22 | Massive × **Benzinga** add-on | **2009** → now [D] | – | `tickers` [D] | `published` + `last_updated` UTC, seconds [D] | – | individual use only [D] | "real-time" REST; websocket not confirmed [D] | **$99/mo** [D] | **Best paid option** for backtest and live |
| 23 | Finnhub company-news | free: 1 yr [D] | – | `related` [D] | `datetime` Unix seconds, "published time" [D] | – | – | REST poll free; websocket premium [D] | free key (signup) | Live poll candidate |
| 24 | Tiingo News | Enterprise: 1995+, 70M+ articles [D] | – | `tickers` [D] | `publishedDate` (falls back to crawl time) + `crawlDate`, UTC [D] | – | internal use only below Enterprise [D] | REST poll [D] | free = no history; $30/$50 = 3 months [D] | Only Enterprise has history |
| 25 | Others: Marketaux, EODHD, NewsAPI, Alpha Vantage, FMP, Stocknewsapi, Intrinio, Benzinga direct, RavenPack | see paid table | | | | | | | | None free with 2016+ minute history |
| 26 | **Alpaca News API** (`v1beta1/news`, existing paper account) | **2026-04-29** → now; nothing earlier (the old Benzinga history is no longer served) [V] | 306,601 to 2026-12-03, ~1.8k per weekday [V] | exactly 1 symbol per article, 11,917 symbols, 70.8 % US-listed; 98.8 % of our liquid tickers tagged at least once [V] | second precision UTC, but **batched**: 82 % of `created_at` in minutes 0–2 / 30–32 of the hour; `updated_at` = `created_at`. Lag vs source: insider-buy headlines median 984 min after the Form 4 (1.4 % within 30 min); PR Newswire releases median 156 min after `datePublished` [V] | 0 % | Alpaca market-data terms; source fiscal.ai (summaries) [D] | REST / websocket, but 30-min batches, hours behind the news | free with account | **Unusable for intraday timing**; at most a coarse daily "news exists" flag from 2026-05 |
| 27 | **SEC EDGAR 8-K** (bulk `submissions.zip`, original 8-K and items) | 2001 → now (built 2015-06+) [V] | 68–76k 8-Ks/yr, 17–19k Item 2.02 [V] | issuer CIK; mapped to our events through the Form 4 accession (5,941/5,941 liquid CEO/CFO events) [V] | acceptance to the second; `acceptanceDateTime` "Z" is **true UTC** (105,241/105,241 Form 4 accessions match `events.parquet` exactly) [V]. Meaning: filing time, often **after** the wire press release | 0 % | public domain; SEC fair-access ≤ 10 req/s [D] | EDGAR atom/RSS feed, seconds (the daemon already polls it) | free | **Best PIT company-event calendar for the H1 filter; not a price-timing clock** |

## Notes on the important sources

### 1. Benzinga headlines (Kaggle via fenrix normalized shards): the only free 2016+ minute set with tickers
- **Where it comes from.** Source shards are
  `Scottswi/fenrix-financial-news-lake/normalized_shards/source_id=kaggle_massive_stock_news/*`.
  There are 25 parquet files, ~190 MB, with 5.05M rows. Those rows mix the three Kaggle
  files.
  - 63 % are date-only. They come from `raw_partner_headlines` / `raw_analyst_ratings`,
    and I dropped them.
  - The rest are the minute-stamped `analyst_ratings_processed` rows, plus the few raw
    rows that carry seconds (2020).
  - fenrix's `published_at_utc` correctly converts the Kaggle ET wall time to UTC:
    `2020-06-05 10:30-04:00` becomes `14:30Z` [V].
- **Is the timezone right? Yes [V].**
  - The offset is −04:00 April–October, −05:00 December–February, and mixed in March and
    November.
  - Earnings-like headlines (`Reports Q…` / `EPS`, n = 98k) peak at **16:01–16:08 ET**
    and 06:00–08:00 ET. The shape is the same under DST and EST.
  - So the stamps are real ET publication times with correct DST. They are not crawl
    times, and they are not a fixed offset.
  - Benzinga posts EPS headlines within minutes of the wire, so the stamp is close to the
    first publication. It is not a later update, since updates would smear the 16:0x peak.
- **Precision.** 1 minute; seconds are zeroed in the processed file. Treat a headline
  stamped at minute *m* as known at *m*+1 min.
- **Coverage is capped per ticker (big caveat) [V].**
  - The Kaggle scraper seems to have paged back a fixed depth per ticker: at most 3,335
    rows per ticker, median 118.
  - Heavily covered names are therefore cut to their most recent stories:
    - AAPL starts 2020-03-09; AMZN 2020-04-27; AMD 2019-12-21.
    - JPM and WMT have 20 rows each.
    - MSFT and GE are **absent**.
  - Lightly covered names reach back to 2009.
  - Any "news in prior 24 h" filter must use a **per-ticker coverage-start date**. Before
    that date the right label is "unknown", not "no news". Otherwise the filter is biased
    toward large caps.
- **Syndication and roundups.** 47 % of titles repeat. 14 % of distinct titles sit on
  more than one ticker ("Stocks Moving In … Session", "52-Week Highs"). Flag roundup
  headlines before treating them as stock-specific news.
- **Survivorship.** Delisted names are present (YHOO to 2017-06, LNKD to 2017-08, MON,
  ESRX, SHLD, RAI). 2,287 of 6,213 tickers end before 2019-06.
- **Legal.** The Kaggle card says CC0, but the headlines are Benzinga's. Use for internal
  research only and do not redistribute.

### 3–4. FNSPID: a big name but wrong for this use [V]
- **Mislabelled timezone.** The Benzinga part of `All_external.csv` is labelled "UTC" but
  sits a constant **8 h behind true UTC**. Using it as UTC would put news 8 h early, which
  is look-ahead in reverse.
- **Mostly date-only after 2015.** The minute-stamped bulk is Reuters 2007–2016-03. From
  2016 on, 87–99 % of rows are midnight.
- **Nasdaq file.** `nasdaq_exteral_data.csv` is 98.9 % date-only.
- **Tickers.** Only 25 % of All_external rows have a ticker; Reuters rows usually do not.
- **What remains.** Daily-resolution features at most.

### 5. Yahoo Finance archive (`edaschau/financial_news`) [V sample]
- **Timestamps.** Second precision in UTC; 0.04 % midnight.
  - Wire press releases cluster at their scheduled release minutes: GlobeNewswire 16:05
    and 08:00 ET; Business Wire 09:00 and 16:05 ET; PR Newswire 09:00 ET.
  - So the stamp is the real release or posting time. Syndicated partner pieces
    (Reuters, Zacks, Benzinga, AP) carry Yahoo's posting time, which may lag the
    original by minutes.
- **Tickers.** Only 1.1 % of rows have `ticker_symbols`. Use needs entity→ticker mapping,
  e.g. issuer name in wire press releases, or company-name matching against the SEC
  ticker file.
- **Coverage.** The scrape date is unknown, and only articles still online were captured.
  Coverage is uneven by year: the sample is 4–8k rows/yr in 2020–2022 versus ~1–2k in
  2016–2018.
- **Legal.** The licence label is dubious and the content is © Yahoo and partners.
- **What it is good for.** The best free *second-level, multi-source* stamps for 2016+.
  It is worth a second look if the Benzinga ticker caps are a problem.

### 6. GDELT [V]
- **Timestamps.** Every row in a 15-min file shares one `DATE`, which is the crawl batch.
  Using it as event time adds a median lag of ~1.5 h, often several hours.
  `PAGE_PRECISEPUBTIMESTAMP` exists on about half the rows. Negative lags down to −8 h
  show that publishers' page timezones are sometimes misparsed.
- **Tickers.** None, and financial domains are only 2–7 % of volume. Usable only as a
  conservative "public news existed before T" flag, with a ≥ 30 min buffer.

### 21–22. Massive (Polygon) news and Benzinga add-on [D, not probed — needs signup]
- **Base news feed.** Starts 2016-06-22, which neatly matches our bar history. The
  meaning of `published_utc` is undocumented, and the feed is batched hourly, so it is
  backtest-only.
- **Benzinga add-on ($99/mo).** Benzinga's own `published` plus `last_updated` back to
  2009, delivered real-time.
  - It is the one product that fixes #1's ticker caps and covers 2020-06 → now with the
    same publisher.
  - Use `published` only. Bodies and `last_updated` can be revised.
  - Pricing page conflict: Starter is "5 years history" on the pricing page but "all
    history" in the news doc.

## Paid options (not used; for the user)

Prices as read on 2026-12-04; [S] = third-party or unverified.

| Product | Price | History | Timestamp | Real-time | Use terms |
|---|---|---|---|---|---|
| Massive Benzinga add-on | $99/mo (−20 % annual) | 2009 → now | `published` / `last_updated` UTC, seconds | yes (REST; websocket unconfirmed) | individual only |
| Massive Stocks Starter / Developer / Advanced | $29 / $79 / $199 per month [D/S] | news from 2016-06-22 (Basic free: 2 yr) | `published_utc` seconds | hourly batches | individual |
| Tiingo News Power / Commercial | $30 / $50 per month | 3 months | `publishedDate` + `crawlDate` | REST poll | internal use |
| Tiingo News Enterprise | quote | 1995+, 70M+ articles | same | REST + bulk | redistribution allowed |
| Benzinga direct (Newsfeed API / websocket / TCP) | quote; AWS Data Exchange "Basic" headline feed is free but needs an AWS account | – | `created` (fixed) / `updated` RFC2822 | websocket, TCP push | EULA |
| Stocknewsapi Premium | $49.99/mo | 2019-03 → now | ET labelled "GMT −0400" (DST-ambiguous) | poll, `last5min` | Basic non-commercial |
| NewsAPI.org Business | $449/mo | 5 years (no 2016) | `publishedAt` | yes | – |
| Alpha Vantage premium | $49.99+/mo | start not stated | `time_published` | poll | personal |
| EODHD | €19.99–€99.99/mo | depth not stated | ISO UTC | poll | personal |
| Marketaux | $29–$199/mo | not stated | `published_at` UTC | poll | – |
| Finnhub premium (news / press-release websocket) | not public | – | Unix s; press releases have no tz | websocket | – |
| FMP | not verified | "up to 5 yr" [S] | no tz [S] | poll | – |
| RavenPack / Dow Jones / Refinitiv / Intrinio | enterprise quote | decades | high quality | yes | enterprise |

## Shortlist

### (a) Multi-year intraday backtest
1. **Benzinga Kaggle headlines (fenrix normalized), free.**
   - 2016-01 → 2020-06-11; 1.45M timed rows; 6.2k tickers including delisted.
   - Minute precision, ET→UTC verified internally.
   - Must apply per-ticker coverage-start dates; mega-caps are truncated. Only about 4.5
     years overlap our bars.
2. **Massive Benzinga add-on, $99/mo (paid).** Same publisher with no ticker cap,
   2009 → now. Fills 2020-06 → 2026 and can cross-check #1.
3. **Yahoo archive `edaschau`, free.** Second-level real release times for 2016–2024,
   but ~99 % of rows lack tickers, so it needs NER or name mapping first. Best for wire
   press releases.
4. **GDELT GKG, free.** 2015+, crawl-time 15-min buckets, no tickers. Use only as a
   conservative control with ≥ 30 min buffer.
- **Rejected for intraday:** FNSPID (date-only after 2015, and a mislabelled tz), the
  Finnhub, AlphaDojo and oliverwang15 dumps (date-only), Ding (pre-2016, withdrawn),
  and the sentiment corpora (no timestamps).

### (b) Live real-time path
1. **Massive Benzinga add-on ($99/mo).** Real-time REST with `published` stamps; check
   whether a websocket exists.
2. **Finnhub company-news, free key.** REST poll per ticker; the websocket is premium.
   Latency is unmeasured.
3. **Issuer wire RSS feeds** (GlobeNewswire, PR Newswire, Business Wire, ACCESSWIRE),
   free. Their pubDate is the release time, as the Yahoo archive shows. Latency and ToS
   still need checking.
4. **GDELT `lastupdate.txt`.** A 15–30 min backstop only.
- Alpaca News now carries only `fiscal.ai` from 2026-04-29 (other worker).
- NewsAPI free has a 24 h delay, so it is useless here.

## Saved samples (git-ignored, under `CleanInsider/data/research_news/samples/`)

| Path | Rows | Schema | Notes |
|---|---|---|---|
| `benzinga_kaggle/benzinga_timed_headlines.parquet` | 1,449,012 | `published_utc` timestamp[ns, UTC], `stock` str, `title` str | deduped on (title, ts, stock); date-only rows removed; **main reusable sample** |
| `benzinga_kaggle/analyst_ratings_processed.csv` | 1.06M | `,title,date,stock`; date like `2020-06-05 10:30:00-04:00` | HF mirror, cut off at ticker QURE |
| `fnspid/all_external_meta_sample.parquet` | 269,075 | `Date` str (`… UTC`, mislabelled), `Article_title`, `Stock_symbol`, `Url`, `Publisher`, `Author`, `chunk`, `offset_frac` | 120 × 1 MB range chunks; no article text |
| `fnspid/nasdaq_external_meta_sample.parquet` | 21,433 | same + `idx` | 200 × 1 MB range chunks |
| `yahoo_edaschau/yfin_meta_sample.parquet` | 31,961 | `url`, `date_time` str (`+00:00`), `ticker_symbols` str list, `author`, `source`, `source_url`, `title`, `chunk`, `offset_frac` | 150 × 1 MB range chunks |
| `finnhub_sehyun66/finnhub_meta.parquet` | 316,086 | `datetime` int64 ms, `related`, `source`, `category`, `headline`, `id` | date-only |
| `gdelt_gkg/*.gkg.csv.zip` | 4 files | raw GKG 2.1, tab-separated | 2017, 2019, 2023, 2026 |
| `fenrix_probe/kaggle_massive_2016_p0.parquet` | 407,634 | fenrix normalized subset | probe only |

Scripts are in the session scratchpad (`news_w1/`): `range_sample.py`, `remote_parquet.py`,
`analyze.py`, `bz_cross.py`, `fenrix_an.py`, `gdelt_probe.py`.

## Timestamp spot-check vs SIP minute bars

Method (same for all three sources; `src/research/news/spotcheck.py`): fixed-seed
samples of single-ticker items stamped in regular hours, liquid tickers; 1-min SIP raw
bars over [t−60, t+60] min; abnormal return = stock − SPY. Placebo = same symbol,
same clock time, a random trading day without news. All statistics are **unsigned**
(absolute moves), so they say nothing about direction or sentiment. Minute k is the
bar [t+k, t+k+1); stamps with zeroed seconds are floored to the minute.

| source | n (placebo) | share 30-min move before > after (placebo) | median abs abn 30 min before / after, bps (placebo) | per-minute mean abs abn: baseline → peak | verdict |
|---|---|---|---|---|---|
| Alpaca / fiscal.ai 2026-05..11 | 389 (384) | 0.494 (0.539) | 23.1 / 22.7 (20.3 / 20.3) | flat; no peak anywhere in ±60 min | stamp carries no price information: news was priced hours earlier |
| SEC 8-K Item 2.02, 09:45–15:30, 2018–26 | 180 | max-30-min window before / straddle / after = 0.48 / 0.26 / 0.26 (uniform 0.34 / 0.32 / 0.35) | 42 / 39 | flat 13–15 bps; no peak at acceptance | filed after the wire release; acceptance is not the price clock |
| SEC 8-K other items (control) | 200 | 0.46 / 0.24 / 0.30 | 24 / 28 | flat 8–10 bps | same |
| **Benzinga 2016–2020-06, all headlines** | 492 (460) | 0.575 (0.552) | 36.8 / 29.9 (19.2 / 16.7) | ~12 bps at −60..−4 → **17.5 at −2, 18.7 at −1** → 13.3 at 0, ~12 at +1..+10, ~9 at +30..+60 (placebo 5–7 flat) | **real publication minute**: the price jump sits 1–3 min before the stamp, nothing after |
| Benzinga "hard news" (earnings, guidance, FDA, M&A, ratings, offerings) | 493 (457) | 0.558 (0.512) | 35.7 / 30.9 (19.8 / 16.5) | ~11 → **15.6 at −2, 17.6 at −1** → 12.5 at 0 | same |

Reading:
- **Benzinga stamps are usable without look-ahead.** The reaction peaks in the 1–3
  minutes before the stamp, then decays; there is no spike after the stamp. So the
  stamp is at or slightly after the moment the market learned the news (typical for a
  headline written off a wire release), never before it. An entry at stamp + 5 min is
  therefore conservative. News names are also about twice as volatile as placebo over
  the whole ±60-min window (selection on active names).
- **Alpaca/fiscal.ai and 8-K acceptance are not price clocks.** Alpaca stamps are
  30-minute batches hours behind the news; 8-K acceptances follow the press release.
  The 8-K calendar is still fine for slow filters (24 h / 72 h windows), where a few
  minutes or hours of lag do not matter.

Files: `results/news/alpaca_spot_*.csv`, `sec8k_spotcheck_*.csv`, `benzinga_spot_*.csv`.
