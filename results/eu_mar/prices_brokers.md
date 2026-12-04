# EU MAR feasibility: price data and broker options

Date: 2026-12-04. Scope: free or affordable price data for EU listings, ISIN-to-ticker
mapping, retail API brokers reachable from Germany, and spread/cost assumptions for a
backtest of EU director dealings (MAR Art. 19).

Legend: **[E]** = empirically verified in this session (scripts against live endpoints,
raw outputs cached under `data/research_eu_mar/prices/` in the main checkout, never
committed). **[D]** = desk research (URL given). **[A]** = our own assumption.

## TL;DR

- **Daily prices: yfinance is enough for Sweden and Germany** [E]. History goes back to
  2000 for large caps and to the listing date for First North names. The daily open
  equals the opening-auction print. Two problems:
  - Delisted tickers return nothing, so a Yahoo-only sample has survivorship bias.
  - `Close` is split-adjusted, not raw.
- **Intraday: free history is short** [E]. 1m bars go back 30 days, 2m/5m/15m 60 days,
  60m about 730 trading days. An intraday backtest over years needs either a paid source
  or our own forward collection of 1m bars (pull 7 days at a time, every day).
- **Paid:**
  - EODHD "EOD + Intraday" at €29.99/mo: global EOD, 5m/1h bars for non-US exchanges
    since Oct 2020, delisted-ticker product [D].
  - IBKR historical bars: need an account plus L1 data subscriptions [D].
  - Bulk Nasdaq Nordic HistoricalView costs €1,144/mo, not worth it [D].
- **ISIN to ticker:** use OpenFIGI without a key (25 req/min, 10 ISINs/request) [E].
  It maps delisted ISINs too. Use Yahoo search as a cross-check; it maps only live listings.
- **Broker:** Interactive Brokers (IBKR Pro, IE entity) is the only realistic retail API
  broker that reaches both Xetra and Stockholm/First North. Costs [D]:
  - Xetra: about €3–5 per €5–10k order.
  - Stockholm: about SEK 49–55 per order.
  - Data: Nordic L1 about €2/mo, German L1 about €16/mo.
  - Paper account is free once the live account is funded.

## Task A — Price data

### A1. yfinance: empirical tests [E]

The scripts were run on 2026-12-04 with yfinance 0.2.65 and `auto_adjust=False`, sleeping
1.1 s between requests.

**Daily history (`period="max"`, `interval="1d"`)**

| Ticker | Market | First bar | Rows | Index tz | Dividends / splits | Zero-volume days |
|---|---|---|---|---|---|---|
| VOLV-B.ST | Stockholm Large | 2000-01-03 | 6833 | Europe/Stockholm | 26 / 1 | 1.8 % |
| ERIC-B.ST | Stockholm Large | 2000-01-03 | 6833 | Europe/Stockholm | 31 / 2 | 1.8 % |
| SEZI.ST (Senzime) | Stockholm small (ex-First North) | 2008-06-18 | 4642 | Europe/Stockholm | 0 / 0 | 15.9 % |
| FREEM.ST (Freemelt) | First North | 2021-07-07 (IPO) | 1365 | Europe/Stockholm | 0 / 0 | 0.2 % |
| KEBNI-B.ST | First North | 2020-08-25 | 1582 | Europe/Stockholm | 0 / 0 | 0 % |
| SAP.DE | Xetra (DAX) | 1998-04-09 | 7334 | Europe/Berlin | 28 / 1 | 1.3 % |
| NOEJ.DE (Norma) | Xetra (SDAX) | 2011-04-11 | 3976 | Europe/Berlin | 15 / 0 | 0.2 % |
| MBQ.DE (Mobotix) | Xetra micro | 2007-10-10 | 4865 | Europe/Berlin | 13 / 1 | 11.5 % |
| EQNR.OL | Oslo | 2000-01-03 | 6828 | Europe/Oslo | 63 / 0 | 1.6 % |
| NOVO-B.CO | Copenhagen | 2001-01-08 | 6527 | Europe/Copenhagen | 37 / 3 | 2.1 % |
| NOKIA.HE | Helsinki | 2000-01-03 | 6835 | Europe/Helsinki | 39 / 0 | 1.7 % |
| MC.PA | Euronext Paris | 2000-01-03 | 6919 | Europe/Paris | 55 / 1 | 0.6 % |
| ASML.AS | Euronext Amsterdam | 1998-07-20 | 7304 | Europe/Amsterdam | 37 / 3 | 0.6 % |
| VOD.L | LSE | 1988-10-25 | 9772 | Europe/London | 69 / 4 | 11.1 % |
| SWMA.ST (Swedish Match, delisted 2023) | — | **none** | 0 | — | — | — |
| LUN.ST (delisted) | — | **none** | 0 | — | — | — |
| OSR.DE (Osram, delisted) | — | **none** | 0 | — | — | — |
| WDI.DE (Wirecard) | — | **none** | 0 | — | — | — |

Observations:

- **Adjustment.**
  - With `auto_adjust=False` you get both `Close` and `Adj Close`.
  - `Close` is **split-adjusted but not dividend-adjusted**. Example: ERIC-B had a 1:5
    reverse split on 2008-06-02, and `Close` runs 81.6 → 80.0 across it with no jump.
  - `Adj Close` is adjusted for both splits and dividends. On the ERIC-B ex-date
    2026-09-28, `Adj Close` equals `Close` from that date on and is scaled down before it.
  - **There is no truly raw price.** For "raw price ≥ X" filters (CleanInsider's $10 rule
    in local currency), multiply back by the cumulative future split factor taken from
    the `Stock Splits` column.
- **Timestamps.** The daily index is local-exchange midnight, tz-aware.
- **Zero-volume days** appear in illiquid names: SEZI 16 %, MBQ 12 %, VOD 11 % (the
  latter mostly early history). They need a liquidity filter.
- **Survivorship.** Delisted tickers return "possibly delisted; no timezone found".
  **Yahoo has no history for delisted EU stocks.** A Yahoo-only backtest drops every
  acquired or bankrupt name. This matters most for First North small caps, which carry
  the highest delisting rate. Mitigations:
  - (a) Run the event study forward only.
  - (b) Buy delisted coverage (EODHD delisted product, Börsdata — coverage unverified).
  - (c) Report the share of events that are unpriceable as a bias diagnostic.

**Intraday limits (`start`/`end` probes on VOLV-B.ST and SAP.DE)**

| Interval | Window that works | Error beyond it |
|---|---|---|
| 1m | last **30 days** (max 7 days per request; a 6-day window ending day −24 worked, one ending day −29 did not) | "The requested range must be within the last 30 days." |
| 2m / 5m / 15m | last **60 days** | "...within the last 60 days." |
| 60m / 1h | last **730 days** with start/end; `period="730d"` returned bars from 2024-01-09, i.e. ~730 *trading* days | "...within the last 730 days." |
| 1d | full history | — |

**Intraday bar structure (1m, completed days 2026-12-01 to 12-03)**

| Ticker | Bars/day | First / last bar | 09:00 1m open vs daily open | Last 1m close vs daily close | Sum of 1m volume / daily volume |
|---|---|---|---|---|---|
| VOLV-B.ST | ~500 | 09:00 / 17:29 | equal (opening auction) | **equal**; the 17:29 bar carries the closing auction (~1.4M shares) | 0.56–0.96 (on 12-02 the auction volume was missing) |
| ERIC-B.ST | ~390 | 09:00 / 17:29 | equal | equal | 0.42–0.96 |
| FREEM.ST (First North) | 45–91 | 09:00 / 17:29 | equal | equal | 0.91–1.0 |
| SAP.DE | ~508 | 09:00 / 17:29 | equal | **not equal** (186.28 vs 186.02): Xetra closing auction (17:30–17:35) missing from 1m | 0.53–0.67 |
| NOEJ.DE (SDAX) | 59–109 | 09:00 / ~17:27 | equal | not equal | 0.52–0.72 |
| MBQ.DE (micro) | 2–5 | sparse | equal | stale | 1.0 |

Notes:

- Intraday timestamps are tz-aware exchange-local time (`Europe/Stockholm`,
  `Europe/Berlin`) and mark bar **start**.
- Bars exist only for minutes with trades. Illiquid names have big gaps, so forward-fill
  carefully and never treat a gap as a fill opportunity.
- Opens are usable as **opening-auction prices** for Stockholm and Xetra.
- For Xetra, the 1m feed omits the closing auction. Use the daily `Close` for the close.
- yfinance `.DE` is Xetra. `.F` is the Frankfurt floor.
- Yahoo ToS treats the data as personal use. It is fine for research and should not be
  redistributed. Keep raw data out of the public repo.

### A2. Other sources

| Source | EU coverage | Daily depth | Intraday depth | Delisted | Cost | Status / notes |
|---|---|---|---|---|---|---|
| **yfinance** | All EU (suffixes `.ST .DE .OL .CO .HE .PA .AS .L`) | 1998/2000 or listing date [E] | 1m: 30 d, 5m: 60 d, 1h: ~730 d [E] | **No** [E] | free | See A1 |
| **Stooq** | DE, and others (country sets) | long | none (daily, plus some 5m/hourly in bulk sets) | partial | free | **[E] Scripted CSV endpoint now returns a JS/captcha wall.** Since ~Mar 2026 it needs an API key obtained via captcha, with a daily hit limit [D: [pandas-datareader #1012](https://github.com/pydata/pandas-datareader/issues/1012), [apis.io](https://apis.io/providers/stooq/)]. Bulk ZIPs at stooq.com/db/h/ are manual, behind a captcha. Not suitable for automation |
| **Nasdaq Nordic site** (nasdaq.com/european-market-activity) | Nasdaq Stockholm, Helsinki, Copenhagen, Iceland, Baltics, First North | per-instrument "Historical prices" table (OHLC, average price, turnover), one instrument at a time | none | delisted pages often vanish | free, manual | No documented public API. Our probe of the undocumented JSON backend was **not run** (blocked by the session's permission policy; not attempted further). Bulk path is paid: **Nordic HistoricalView €1,144/mo** [D: [Nasdaq price list Oct 2026](https://www.nasdaq.com/docs/data/Nasdaq-European-Other-Markets-Data-Products-Price-List-October-2026), [HistoricalView](https://www.nasdaq.com/solutions/data/nasdaq-nordic-baltic-historicalview)] |
| **Deutsche Börse PDS (AWS)** | Xetra + Eurex, 1-min aggregates | 2017–~2022 | 1m | yes | was free | **[E] The S3 bucket `deutsche-boerse-xetra-pds` returns AccessDenied.** The registry marks it "no longer maintained" [D: [AWS registry](https://registry.opendata.aws/deutsche-boerse-pds/)]. Dead |
| **Deutsche Börse Data Shop** | Xetra tick/EOD | long | tick | yes | paid per dataset (quote on request) | [D: [Data Shop](https://mds.deutsche-boerse.com/mds-en/historical-data/deutsche-boerse-data-shop)] |
| **Börse Frankfurt website** | Frankfurt/Xetra | per-instrument history table | none | — | free, manual | No API; scraping is ToS-grey [A] |
| **EODHD** | "Global", incl. `.XETRA` (official Deutsche Börse distributor), `.ST`, Nordic | 30+ yrs | non-US: 5m and 1h since **Oct 2020**; 1m "may be available, not guaranteed"; per request 120 d (1m), 600 d (5m) | separate delisted-data product | Free: 20 calls/day, 1 yr EOD. **EOD €19.99/mo; EOD + Intraday €29.99/mo**; All-in-one €99.99 | Best value paid option; verify Stockholm intraday depth on a trial [D: [pricing](https://eodhd.com/pricing), [intraday API](https://eodhd.com/financial-apis/intraday-historical-data-api)] |
| **Börsdata** (SE) | Nordic, about 16k companies | up to 20 yrs | none | unverified | Pro / Pro+ about 25 / 59 per month (currency not confirmed); REST API **Pro+ only since Feb 2025** | **ToS: no commercial or profit-making use** — a grey area for trading [D: [pricetable](https://borsdata.se/en/pricetable), [API GitHub](https://github.com/Borsdata-Sweden/API), [terms](https://borsdata.se/en/terms)] |
| **Twelve Data** | EU real-time via Cboe Europe (UK/NL); EOD global | long | 1m+ | unclear | Grow $29–79, Pro $99–229 /mo | Stockholm/Xetra primary-venue coverage unconfirmed [D: [pricing](https://twelvedata.com/pricing), [EU equities](https://support.twelvedata.com/en/articles/12656239-european-equities-market-data)] |
| **Alpha Vantage** | "global" daily (raw, as-traded); intraday examples are US-only | 20+ yrs | US only (documented) | no | free 25/day; premium from ~$50/mo | EU intraday not documented [D: [docs](https://www.alphavantage.co/documentation/)] |
| **Tiingo** | EOD mostly US/China; EU not documented | — | US (IEX) | — | — | Not useful [D, unverified] |
| **Massive (ex-Polygon)** | **US only** | — | — | — | — | [D: [KB](https://massive.com/knowledge-base/article/does-massive-offer-international-data)] |
| **Databento** | Eurex (XEUR.EOBI) derivatives; **no Xetra cash-equity dataset found** | — | — | — | from $199/mo | [D: [Eurex launch](https://databento.com/blog/eurex-now-available)] |
| **IBKR historical (TWS API)** | All IBKR venues | years (daily) | 1m bars: no hard pacing for bars ≥ 1 min (only "be reasonable"); bars ≤ 30 s limited to 6 months; max EU depth unverified | **no** (expired/delisted stocks not served) | needs funded account + L1 subscription per exchange (Nordic ~€2/mo, German ~€16/mo) | Good for forward collection and verifying recent fills [D: [historical limitations](https://interactivebrokers.github.io/tws-api/historical_limitations.html), [market-data limits](https://www.interactivebrokers.com/docs/tws-api/doc/md/market-data-limitations)] |
| Refinitiv / Bloomberg | full | full | full | yes | 4–5 figures/yr | Out of scope |

### A3. Which questions daily data can answer

| Question | Daily enough? | Why |
|---|---|---|
| Notification published **after close or before open** (evening, overnight, weekend) → enter at next open | **Yes** | Next-day open = opening-auction print, verified equal to the first 1m bar for `.ST` and `.DE` [E] |
| Drift from next open to day +1 … +20 closes, time exits, ± % barriers | **Mostly** | Close-to-close is exact. OHLC-based barrier hits are ambiguous when high and low are both breached on the same day; use the conservative tie-break (stop first) |
| Notification **during trading hours**, enter minutes after publication | **No** | Needs the price at publication + Δ. Free 1m depth is only 30 days, 5m 60 days. 1h bars (~2.9 yrs) give only a coarse "next full hour" entry |
| Same-day publication-to-close return (the "edge between filing and next open" analogue) | Partly | Daily close minus a 1h-bar price at publication works for about the last 730 trading days; 1m precision only via forward collection or a paid source |
| Liquidity filters (median € turnover) | Yes | Daily close × volume. Yahoo volume ≈ primary venue; for Xetra it includes auctions |

**Free intraday plan:** start a daily cron now that pulls `period="7d", interval="1m"` for
the universe (about 1 request/s; a ~600-name SE+DE universe takes about 10 min/day) into
`data/research_eu_mar/prices/`. Rolling up gives a growing 1m archive for the forward
test. For history, EODHD at €29.99 for one month gives 5m bars back to Oct 2020.

### A4. ISIN → ticker mapping

| Method | Result | Notes |
|---|---|---|
| **OpenFIGI `/v3/mapping`**, no key [E] | `SE0000115446` → `VOLVB` / exch `SS` (plus `VOL1` on German regionals); `DE0007164600` → `SAP` / `GY`. **Delisted ISINs still map**: `DE000LED4000` → `OSR` GR; `SE0015812219` → "SWEDISH MATCH AB". Unknown ISIN → "No identifier found." | Response headers: `ratelimit-limit: 25` per 60 s. Docs: 25 req/min and 10 jobs/request without a key; 250/min and 100 jobs with a free key. "The API is free and open to the public" [D: [docs](https://www.openfigi.com/api/documentation), [terms](https://www.openfigi.com/docs/terms-of-service)]. Convert to Yahoo: `SS` → `.ST` (`VOLVB` → `VOLV-B`: insert a hyphen before the share-class letter; check against the Nasdaq list), `GY` → `.DE`, `NO` → `.OL`, `DC` → `.CO`, `FH` → `.HE`, `FP` → `.PA`, `NA` → `.AS`, `LN` → `.L` |
| **Yahoo search** `query2.finance.yahoo.com/v1/finance/search?q=<ISIN>` [E] | Live names map directly (`VOLV-B.ST`, `SAP.DE`, `LARK.ST`). **Delisted names return nothing or a regional line** (Osram → `OSR.HM`) | Unofficial endpoint; use 1 req/s as a cross-check |
| Nasdaq Nordic instrument list / Xetra "Tradable instruments" CSV | Official current lists with ISIN + symbol | Current constituents only (survivorship) [D: [Xetra downloads](https://cashmarket.deutsche-boerse.com/cash-en/trading/Tradable-Instruments-Xetra/Downloads/dr-downloads)] |

**Survivorship of the mapping:** OpenFIGI keeps historical FIGIs, so mapping is not the
bottleneck. **Price availability is** (Yahoo drops delisted names). Track
"mapped but unpriced" events as a bias metric.

## Task B — Brokers (desk research [D]; IBKR pages returned 403 to automated fetch, so IBKR figures come from search snippets and third-party pages dated Nov 2026; verify in Client Portal)

The SEK conversions assume EUR/SEK ≈ 11 [A].

| Broker | API | EU venues | Cost per €5k / €10k order | Real-time data (non-pro) | Paper / sim | Bracket / OCO | DE resident | Source |
|---|---|---|---|---|---|---|---|---|
| **IBKR Pro (IE)** | TWS API, Client Portal / Web API | IBIS (Xetra), GETTEX, TGATE, SWB, SFB (Stockholm, incl. First North), OSE, CPH, HEX, Euronext, LSE | **Xetra fixed** 0.05 %, min €3 → €3 (6 bps) / €5 (5 bps). **Xetra tiered** 0.05 %, min €1.25 + ~€0.15–0.20 exchange/clearing. **Stockholm fixed** 0.05 %, min SEK 49 → ≈€4.5 (9 bps) / ≈€5 (5 bps). FX: manual conversion 0.002 % (min $2); hold a SEK balance | German (Xetra/Frankfurt) L1 ~**€16.25/mo**; Nordic L1 ~**€2/mo**, L2 €6.50 (unverified snippets) | Yes. Paper can share the live account's data subscriptions; requires a funded live account | Bracket + OCA via API (simulated where the venue lacks native types) | Yes | [eupersonalfinance fees (Nov 2026)](https://www.eupersonalfinance.eu/articles/interactive-brokers-fees-europe), [IBKR EU stocks](https://www.interactivebrokers.ie/en/pricing/commissions-stocks-europe.php), [market data](https://investors.interactivebrokers.com/en/pricing/market-data-pricing.php), [paper data FAQ](https://www.interactivebrokers.com/support/faq/content/market-data-considerations-paper-trading-1136176599) |
| LYNX (IBKR introducing broker, DE) | TWS API | as IBKR | Xetra 0.14 %, min €5.80 → €7 / €14; €5/mo inactivity fee | via IBKR | via IBKR | as IBKR | Yes | [LYNX](https://www.lynxbroker.de/preise-und-konditionen/) |
| CapTrader (IBKR introducing broker) | IB API | as IBKR | ~0.1 %, min €4 (unverified) | via IBKR | yes | as IBKR | Yes | [CapTrader](https://www.captrader.com/konditionen/) |
| Saxo | OpenAPI (REST + streaming) | Xetra, Nordics, Euronext, LSE | Xetra 0.08 %, min €3 → €4 / €8; Nordic rate not found; FX +0.25 %; custody 0.15 % p.a. | not found; SIM has no market data | free SIM account | related orders (unverified for EU) | **unverified** (EU via Saxo Bank A/S) | [Saxo review](https://www.eupersonalfinance.eu/articles/saxo-review), [OpenAPI envs](https://www.developer.saxo/openapi/learn/environments) |
| Trading 212 | public API (beta), demo + live | venue list unverified | commission-free (FX fee) | — | demo | market / limit / stop only; **no bracket/OCO**; limit orders capped at 1 req / 2 s | Yes | [docs](https://docs.trading212.com/api) |
| Alpaca | Broker API (B2B) | Xetra since Jul 2026, **broker partners only**; no Nordics | — | — | — | — | **no retail** | [Alpaca Xetra](https://alpaca.markets/blog/alpaca-launches-german-equities-trading-via-deutsche-borse-xetra-for-broker-partners/) |
| lemon.markets | now B2B "Brokerage-as-a-Service" | (Tradegate partner) | — | — | partner sandbox | — | **no self-serve retail API** | [lemon.markets](https://www.lemon.markets/) |
| Nordnet | External API v2 | Nordics | — | — | — | — | **closed to new subscribers**; Nordic residents | [Nordnet FAQ](https://www.nordnet.se/faq/handel-vardepapper/handelsapplikationer/kan-jag-automatisera-min-handel-via-nordnet-external-api) |
| Scalable / Trade Republic | **no public API** | gettex/EIX/Xetra; LS Exchange | — | — | — | — | — | — |
| DEGIRO / flatex | **no official API**; unofficial `degiro-connector` (risk of account block) | — | — | — | — | — | — | [degiro-connector](https://github.com/b-aeby/degiro-connector) |
| Avanza / Tradier / Tiger / moomoo | no API, or no EU/Nordic coverage | — | — | — | — | — | — | unverified |

**Verdict:** IBKR Pro, fixed pricing, is the clear choice. Keep SEK cash to avoid
per-trade FX. Budget about €18/mo for data (Nordic L1 + German L1) and use the paper
account for the forward test. Saxo is a fallback if a DE resident can open an account.

### B2. German quote-driven venues (gettex, Tradegate, LS, Stuttgart) [D]

| Venue | Hours | Model | Reachable via API | Source |
|---|---|---|---|---|
| gettex | 07:30–23:00 | single market maker | IBKR `GETTEX` | [gettex PR](https://gettex.de/fileadmin/user_upload/www.gettex.de/Downloads/Pressemeldungen/250121_gettex_Handelszeitverlaengerung.pdf) |
| Tradegate | 07:30–22:00 | specialist | IBKR `TGATE` | [Tradegate calendar](https://www.tradegate.de/docs/Tradegate_Handelskalender_2025.pdf) |
| LS Exchange | ~07:30–23:00 (unverified) | Lang & Schwarz market maker | not on IBKR | [DAS INVESTMENT](https://www.dasinvestment.com/trade-republic-lang-schwarz-analyse/) |
| Börse Stuttgart | — | specialist (extra fees) | IBKR `SWB` | [finanzfluss](https://www.finanzfluss.de/geldanlage/boersen-unterschiede/) |

- Many Nordic names, First North included, are quoted in EUR on these venues.
  - Quotes are derived from the home-market book plus FX. Spreads are wider than the home
    market and quote sizes small, especially outside home-market hours [A].
  - After Stockholm's 17:30 close, an evening notification could in principle be traded on
    gettex/Tradegate until 22:00–23:00. But the market maker will widen or re-price
    immediately on news, so expect no edge capture there [A].
- Execution-quality evidence:
  - The Bundesbank DP 33/2024 finds market-maker price improvement "rather weak"
    ([PDF](https://www.bundesbank.de/resource/blob/938418/aaf5f60cd95bc56ebe7f5ac9aa40dec6/mL/2024-08-20-dkp-33-data.pdf)).
  - A Trade Republic-funded WHU study reports 78 % of fills at the Xetra price
    ([PDF](https://assets.traderepublic.com/assets/files/trade-republic-execution-quality-study.pdf)).
  - Neither covers small caps.
- The EU PFOF ban (June 2026) is reshaping neobroker routing.

### B3. Spread anchors [D]

- **Copenhagen quoted spreads, 2018–2024** (Finanstilsynet staff, Finans/Invest 6/2024):
  Large Cap **8–15 bps**, Small Cap **200–250 bps**, First North **250–500 bps** (peaks
  around 750). [PDF](https://cfa.dk/wp-content/uploads/2024/12/FI06_2024_leder.pdf)
- **Stockholm First North:**
  - Nasdaq offers an auction model to stocks with spread **> 7 % for 2 consecutive
    quarters**; 28 Swedish companies qualified in 2023
    ([Realtid](https://www.realtid.se/bors-finans/makro/nasdaq-infor-mojligheten-till-auktionsmodell-for-first-north-bolag/)).
  - Median daily turnover is about **SEK 204k (~€18k)** vs about SEK 2.6M on the main
    market ([SSE thesis 2023](http://arc.hhs.se/download.aspx?MediumId=5603)). A €10k
    order can exceed 50 % of a median First North stock's daily volume.
- **Xetra** ([Designated Sponsor Guide, Nov 2025](https://www.cashmarket.deutsche-boerse.com/resource/blob/4745902/d4fe85cd0be6586cec8809e934e7ace1/data/designated-sponsor-guide_DB_en.pdf)):
  - "Liquid" (no designated sponsor needed) means XLM round trip ≤ **100 bps** at €25k
    and order-book turnover ≥ **€2.5M/day**.
  - Liquidity class 3 means XLM > 500 bps.
  - Maximum sponsor spread is 2–4 %.
  - Per-instrument XLM is published at [xetra.com/xlm_e](https://xetra.com/xlm_e).
- **No official per-segment spread series was found** for Stockholm Large/Mid/Small Cap or
  for DAX/MDAX/SDAX. Calibrate later from IBKR L1 snapshots or Xetra XLM.

## Cost assumption for the backtest (one-way, bps, €5–10k marketable limit order via IBKR)

Half-spread and impact are calibrated to the anchors above [A]. Commission is IBKR
fixed [D].

| Bucket: median daily turnover (EUR) | Typical segment | Half-spread | Commission | Impact | **One-way (use)** |
|---|---|---|---|---|---|
| > 20M | DAX, OMXS30 | 3–5 | 5–6 | 1 | **12** |
| 5–20M | MDAX, Stockholm Large / upper Mid | 8–15 | 5–6 | 2–3 | **25** |
| 1–5M | SDAX, Stockholm Mid / Small | 20–40 | 5–9 | 5–10 | **50** |
| 0.2–1M | Stockholm Small, Xetra Scale, liquid First North | 60–125 | 6–9 | 15–30 | **125** |
| < 0.2M | median First North / Xetra micro | 125–250+ | 9 | 50+ | **300, or exclude** |

Modifiers [A]:

- **× 1.5 on the half-spread for the first 10 minutes after a notification**, because
  quotes widen on news.
- Round-trip commission floor of €6–10.
- French FTT 0.4 % on buys of companies above €1bn market cap; UK stamp duty 0.5 % (AIM
  exempt). Rates not re-verified.
- Default universe gate mirroring CleanInsider's liquid-only lesson: median turnover
  ≥ €1M/day, or the Xetra "liquid" definition (XLM ≤ 100 bps and ≥ €2.5M/day). That
  keeps costs ≤ ~50 bps one way. The US edge proved untradeable in micro caps, and the
  same applies here.

## Reproduction

The probe scripts were ad hoc and kept outside the repo. Outputs are cached under
`CleanInsider/data/research_eu_mar/prices/yf_probe/` and `src_probe/` (git-ignored).
Key calls:

```python
yf.Ticker(t).history(period="max", interval="1d", auto_adjust=False, actions=True)
yf.Ticker(t).history(start=..., end=..., interval="1m")      # 30-day limit
requests.post("https://api.openfigi.com/v3/mapping", json=[{"idType": "ID_ISIN", "idValue": isin}])
```
