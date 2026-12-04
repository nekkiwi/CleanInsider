# Public GitHub repos that scrape, analyse, backtest or model insider-trading data (OpenInsider / SEC Form 4 / EDGAR): research, backtest and ML focus

Method note: I found repos with the GitHub search API (`gh api search/repositories`, queries: openinsider, insider trading backtest, form 4 insider, insider trading machine learning, insider buying, sec form 4, topic:insider-trading, insider event study, opportunistic insider, insider cluster, insider purchases, secform4 and others). I read READMEs through raw.githubusercontent.com. For a few repos I also read code, because the per-repo GitHub API was blocked in this session. Star counts and last-push dates come from the search API on 2026-12-04. Nothing was cloned or run. Live-trading bots and alert services were left out on purpose because another researcher covers them. A few repos that do both are noted here only for their research or backtest part.

---

## Which repos exist and which are most popular or most rigorous?

### Takeaway
Popularity and rigour barely overlap. The most-starred repos are data tools: edgartools (about 2.9k stars, a library), sec-api-python (325), an EDGAR lookup script (165), a scraper of the OpenInsider HTML site (84) and a generic "InsiderTrader" ML package (52). None of them publishes a credible backtest. The rigorous work sits in small, recent repos (mostly 0–1 stars, created in 2025–2026). These use the SEC's DERA bulk Insider Transactions Data Sets, date events by filing date, compare against controls or factor models, and often pre-register their tests. Most of them report weak or null results.

### Cited Findings

**A. Popular data and scraping tools (no backtest)**
- **dgunning/edgartools**: Python library to "read and analyze SEC EDGAR filings", including Form 3/4/5. About 2,906 stars, pushed 2026-12-03. A data library, with no strategy claim. Some research repos use it to fetch Form 4 (e.g. Safrasick, below). — [GitHub search API result / repo](https://github.com/dgunning/edgartools); [Safrasick README](https://raw.githubusercontent.com/Safrasick/insider-trading-event-study/HEAD/README.md)
- **SEC-API-io/sec-api-python** (325 stars, pushed 2026-04-13): SDK for the paid sec-api.io service ("insider trades, 13F…"). It is a paid-API source, not research. — [repo](https://github.com/SEC-API-io/sec-api-python)
- **lhwolff15/InsiderTrading** (165 stars, Python, last push 2023-10-01): scrapes the SEC `own-disp` HTML pages for every ticker in a date range (a full run takes 5–10 hours) and sorts output by buy-to-sell ratio. No backtest. — [README](https://raw.githubusercontent.com/lhwolff15/InsiderTrading/HEAD/README.md)
- **sd3v/openinsiderData** (84 stars, Python, pushed 2026-08-30): a "robust Python scraper for collecting insider trading data from openinsider.com". It is multi-threaded and cached, with CSV/Parquet output and a `config.yaml` that sets the start year and filters. A data tool only. — [README](https://raw.githubusercontent.com/sd3v/openinsiderData/HEAD/README.md)
- **asad70/Insider-Trading** (56 stars, last push 2022-10-05): "extracts insider trading data from the sec website and stores it in excel file". — [repo](https://github.com/asad70/Insider-Trading)
- **tuhinmallick/InsiderTrader** (52 stars, Jupyter, pushed 2026-12-03): sells itself as a "python package for detecting insider trading activity" using "various machine learning techniques". The README is a generic template with a definition of illegal insider trading and no data source, labels or results. It is about detecting illegal trading, not about trading on Form 4 signals. — [README](https://raw.githubusercontent.com/tuhinmallick/InsiderTrader/HEAD/README.md)
- **austin-starks/sec-ownership-disclosures** (5 stars, TypeScript, pushed 2026-12-02): "Build a point-in-time SEC ownership lake from EDGAR — Form 3/4/5 insider filings and 13F". Infrastructure only. — [repo](https://github.com/austin-starks/sec-ownership-disclosures)
- Many small OpenInsider HTML scrapers exist with 0–3 stars and no analysis, e.g. kagxn/openinsider-scraper, mcarlton796/sec-scraper, GunnarSKnudsen/OpeninsiderScraping, sixro/openinsider4j (Java) and mihailnicamn/openinsider-scraper (JS). — [GitHub search "openinsider"](https://github.com/search?q=openinsider&type=repositories)

**B. Older or student research and ML repos (2016–2023), mostly weak**
- **mdrozdov1/web_scraping_insider_trading** (10 stars, Jupyter, last push 2020-02-16): "A Selenium based web scraper of insider trading SEC form 4 filings. A look at the predictive power of sales/purchases". The README is one line and gives no results. — [README](https://raw.githubusercontent.com/mdrozdov1/web_scraping_insider_trading/HEAD/README.md)
- **fitzgerald-kyle/insider-training** (8 stars, Jupyter, last push 2022-12-17): data from **Benzinga** (aggregator) plus yfinance daily bars. Models are **XGBoost** and a Keras one-hidden-layer NN with a custom asymmetric MSE on "valuation-percentage-increase". Claim: the strategy "outperforms the S&P 500 during a **two-week period in October 2022**". No train/test split is described. — [README](https://raw.githubusercontent.com/fitzgerald-kyle/insider-training/HEAD/README.md); [repo page](https://github.com/fitzgerald-kyle/insider-training)
- **brianreicher/insider_trading_ml** (0 stars, last push 2022-08-11): predicts **21-day forward returns** from insider trades of "government and business officials" with classification and regression. Claim: "correctly predicts the sign of return at a ~61% rate with a ~1.5% return on investment". The README gives no split or entry details. — [README](https://raw.githubusercontent.com/brianreicher/insider_trading_ml/HEAD/README.md)
- **p-danilin/insider-trading-ML** (1 star, last push 2023-08-20): data from the **Finnhub API** (paid/freemium) plus yfinance. A **Random Forest Regressor** predicts "relative stock performance". No results are published in the README. — [README](https://raw.githubusercontent.com/p-danilin/insider-trading-ML/HEAD/README.md)
- **TimHanewich/Insider-Buying-Research** (3 stars, C#, last push 2021-06-25): data from the **Aletheia API** for **S&P 500** insider purchases, 2010–2019. That gives 13,639 purchases, cut to 9,611 across 401 companies listed for the whole decade. Returns at 14/30/90/180/360 days *after the purchase date* are compared with the same stock's average 10-year return. Claim: average 14-day return after a buy is 1.2% against 0.5% typical, and 360-day is 19.4% against 15.3%. In 60–66% of companies, post-buy returns beat typical returns. — [README](https://raw.githubusercontent.com/TimHanewich/Insider-Buying-Research/HEAD/README.md)
- **Ibtastic/Insider-Trading-Analysis** (16 stars, Jupyter, last push 2021-06-30): scraped 30,000 rows from insidertrading.org (Aug 2016–Dec 2017) and computed **5-day returns after the "Transaction Date"** for 8 hand-picked companies. It concludes that purchased stocks "tend to rise". Its purchase returns had outliers "in thousands", which it filtered down to 50 for plotting. — [README](https://raw.githubusercontent.com/Ibtastic/Insider-Trading-Analysis/HEAD/README.md)
- **webclinic017/insiderTrading-1** (0 stars, last push 2022-02-02; it looks like a fork of a project documented at mbrace.ltd): scrapes **OpenInsider** screener pages for 3,700 NASDAQ tickers (code builds `openinsider.com/screener?s={ticker}…` URLs), uses yfinance prices and backtests with **Backtrader**. The code takes buy/sell dates from the `filing_date` column and closes after a fixed `short_period` of bars, with `setcommission(commission=0.0)`. Conclusion: **negative**. "it is unlikely that on this level of analysis any profitable trading strategy can be devised from this information alone". Mega caps made 3.6% over 3 years, which the author treats as a loss after fees and inflation. — [README](https://raw.githubusercontent.com/webclinic017/insiderTrading-1/HEAD/README.md); [strategy_tester.py](https://raw.githubusercontent.com/webclinic017/insiderTrading-1/HEAD/strategy_tester.py); [insider_methods.py](https://raw.githubusercontent.com/webclinic017/insiderTrading-1/HEAD/insider_methods.py)
- **David-Carrasco/Open_Insider_Form4_SEC_Filling** (5 stars, R, last push 2016-08-09): "Insider trading data analysis through Form 4 SEC Filing". The README has no detail. — [README](https://raw.githubusercontent.com/David-Carrasco/Open_Insider_Form4_SEC_Filling/HEAD/README.md)

**C. Recent rigorous event studies and backtests (2025–2026), mostly 0 stars**
- **adwitiyashukla/insidersignal** (0 stars, Python, pushed 2026-09-15). Arguably the most complete free-data study found.
  - Data: SEC DERA data sets 2006q1–2026q2, 1.19M open-market filings, yfinance prices and Kenneth French factors.
  - Day 0 is the first trading day on or after the **filing date**. Days 0–1 are treated as the market reaction and days 2–63 as the tradable drift.
  - Results:
    - Buys: +1.15% abnormal return on days 0–1 (t 19.5), then **+2.15% on days 2–63** (t 6.0).
    - Cohen–Malloy–Pomorski split: opportunistic +2.55% against routine +1.38%. The long-short gap is 3.1%/yr, with t = 1.86, so not significant.
    - Calendar-time 4-factor alpha: all buys 6.4%/yr (t 6.1), **CEO or CFO buys 7.6%/yr** (t 5.4), cluster buys 8.3%/yr, but only 3.5%/yr in stocks trading $1M+ a day.
    - The effect decays by era: +3.66% (2006–12), +1.78% (2013–19), **+1.25% (t 1.5) for 2020–26**.
    - 34% of buys are filed a day or more after the trade, and those stocks were already up 0.32% by the filing date.
  - ML part: walk-forward LightGBM ranker, weekly rank IC 0.027 (t 3.6). The simple point rule and logistic regression did not beat random.
  - Survivorship: only companies with a current NYSE/Nasdaq ticker are kept, which is 23% of the 2006 buy filings. — [README](https://raw.githubusercontent.com/adwitiyashukla/insidersignal/HEAD/README.md)
- **aryanpatel142006/insider-trading** (0 stars, pushed 2026-11-30). PostgreSQL pipeline over every Form 4 purchase filed 2010–2025 (253,055 events), with **entry at the close of the first trading day after the filing**.
  - Against the S&P 500 over 60 days: mean +0.21%, median −1.10%, 46% beat it. Calendar-month t = 0.15, **not significant**.
  - +0.19% drift in the first 5 days (t 3.5), "gone by day 20". Stocks "jump 0.7% before the first tradable close".
  - Against Fama-French expected returns: +1.24% over 60 days (t 4.2).
  - ML: year-based split with purging, best test ROC-AUC 0.536, chosen LightGBM 0.529. Its top picks returned 69.1% in 2022–25 against 44.3% for the S&P after 0.1% cost per trade, but the FF alpha is not significant (t 1.5). The author notes survivorship "likely pushes all insider-purchase returns up". — [README](https://raw.githubusercontent.com/aryanpatel142006/insider-trading/HEAD/README.md); [RESULTS.md](https://raw.githubusercontent.com/aryanpatel142006/insider-trading/HEAD/reports/RESULTS.md)
- **rishabpeddi/copy-the-insiders** (0 stars, pushed 2026-11-24). Pre-registered backtest (config hashed and git-tagged) of officer and director open-market purchases: code P, ≥ $10k, not 10b5-1, price ≥ $5, market cap ≥ $300M. Covers 2014–2026, alongside Congress trades. **Entry is the open of the first trading day after the filing date.**
  - Dev period 2014–2021: FF5 + momentum alpha +2.2% [CI +0.5%, +5.6%], falling to +1.2% at 25 bps costs and +0.8% with delisted stocks added at 0% return.
  - Minimum detectable alpha is about 4.9%/yr.
  - The 2022–mid-2026 test run had **not yet been done** when I read it. — [README](https://raw.githubusercontent.com/rishabpeddi/copy-the-insiders/HEAD/README.md)
- **fpfrankma/market-lab** (0 stars, pushed 2026-12-02). A point-in-time EDGAR event store where every row has `knowable_at` = **EDGAR acceptance time** converted from US/Eastern to UTC.
  - DERA bulk data has no acceptance time, so those rows get 23:59:59 ET on the filing date ("always late, never early").
  - Uses a next-open entry rule, a Corwin–Schultz spread cost model, Newey–West inference with a t > 3 bar, and Shumway delisting returns.
  - The insider test T-007 (opportunistic clusters: ≥ 3 non-routine insiders, ≥ $25k each, within 14 days) was pre-registered. It stopped at the price-coverage gate (61.1% against the required 90%), so **no return was computed**. Work stopped 2026-09-11. — [README](https://raw.githubusercontent.com/fpfrankma/market-lab/HEAD/README.md)
- **mal0ware/quorum** (0 stars, pushed 2026-11-24). Cluster study (≥ 3 insiders in one month) with a before/after-July-2012 split. Abnormal return over 63 trading days, **entering at the close of the day after the filing is public**.
  - Against five size-matched controls: +2.5% (t 2.0) before July 2012 and +0.2% (t 0.3) after.
  - As a monthly portfolio: 0.20%/month (t 1.0) before and 0.04% after.
  - After 1% round-trip cost: early +1.8%, late **−0.6%**.
  - It publishes an explicit survivorship bound: the early mean goes to zero if 4% of unpriced clusters lost everything.
  - It also corrected its own earlier headline of "2.8%, t = 2.7". — [README](https://raw.githubusercontent.com/mal0ware/quorum/HEAD/README.md)
- **BaranyBendeguz/tdk2026_public** (0 stars, pushed 2026-11-03; a Corvinus University student research paper, in Hungarian). Tests **opportunistic CFO purchases**, 2006–2026. Events are tied to the public-disclosure day, and routine trades are filtered using only history public at the time. Evaluated against indices and Fama–French with XGBoost over 10 random seeds, retrained yearly.
  - CFO buys are more informative than CEO buys. 5-factor alpha is **6.5%/yr (t 3.75), but only below $2B market cap and it disappears after 2021**.
  - The ML model's initial 31% test return was the best of 10 seeds. Retrained yearly, the model **does not improve** on the signal. — [README](https://raw.githubusercontent.com/BaranyBendeguz/tdk2026_public/HEAD/README.md)
- **tsushanth/insider-form4-strategy** (0 stars, pushed 2026-09-03). Cluster buys on a hand-picked 16-name mid-cap basket, 2016–2026, from DERA data. Signals fire on `filing_date`, with **entry at the close of the first trading day strictly after the filing date** and 20 bps round-trip. Walk-forward: tuned on the first 70%, evaluated once on the final 30%.
  - OOS: 33 trades, +11.55%/trade, t 3.06, Sharpe 1.91, +7.88% against a random-entry benchmark.
  - The author's own verdict is **"do not deploy this"**: 79% of trades are a single stock (MTDR), they fall in 13 distinct months, the top 5 trades give 56% of the return, and there is basket survivorship. — [README](https://raw.githubusercontent.com/tsushanth/insider-form4-strategy/HEAD/README.md)
- **josemita87/SecForm4Strategy** (1 star, pushed 2026-12-03). An ML classifier on **sells**: the chance that a stock falls by more than a threshold, used for shorting. Every row is timed by **`accepted_at`, the moment SEC accepted the filing**. Filings accepted after the close enter at the next open, and filings accepted during the session enter at **that day's close**. Purged walk-forward plus time holdout. Holdout average precision is 0.418 against a 0.338 base rate. At cutoff 0.70 it takes 314 holdout shorts with precision 0.60 and a median short return of +9.9% "before bor[rowing costs]". It runs a live AWS Lambda path that polls SEC every minute. — [README](https://raw.githubusercontent.com/josemita87/SecForm4Strategy/HEAD/README.md)
- **bagoldbe/form4lab** (8 stars, pushed 2026-07-09). A self-hostable platform: EDGAR ingestion, a backtester "that avoids look-ahead bias and models realistic trading costs", and a research loop of train-window screen, validation, Deflated Sharpe Ratio and "exactly one look at a locked test". Example strategies include `big_exec_buy` (CEO or CFO purchase over a size threshold, not 10b5-1) and `opportunistic_first_buy`. They are described as "unvalidated, untuned, and expected to underperform after costs". It **publishes no performance claim**. — [README](https://raw.githubusercontent.com/bagoldbe/form4lab/HEAD/README.md)
- **wescules/insider-trading-analyzer** (9 stars, pushed 2025-06-02): downloads Form 4 and Form 144 into DuckDB and screens high-value and cluster buys. The backtest (`backtest.py --days 30`, returns 7/14/30/60 days after the "filing date") appears mostly as a to-do checklist. **No results.** — [README](https://raw.githubusercontent.com/wescules/insider-trading-analyzer/HEAD/README.md)
- **QuantCodeAutomata/qca-core-microcap-insider-purchase-disclosure-reaction** (0 stars, pushed 2026-11-03). A microcap ($30M–$500M) event study with "ML-based signal selection", calendar-time alpha and a cost grid. Its own RESULTS.md shows:
  - 13,534 events with mean 1–30 day CAR of **+6.07% and 76.9% positive** at 0 bps.
  - Calendar alpha "0.1 bps" a month with t 7.945 and R² 0.0002.
  - AUC 0.676 (2024).
  - Its own replication check **FAILED**: ticker_count was 10 against 1,192 expected. — [RESULTS.md](https://raw.githubusercontent.com/QuantCodeAutomata/qca-core-microcap-insider-purchase-disclosure-reaction/HEAD/results/RESULTS.md); [README](https://raw.githubusercontent.com/QuantCodeAutomata/qca-core-microcap-insider-purchase-disclosure-reaction/HEAD/README.md)
- **Other small 2025–26 studies:**
  - **Dahafla/insider-trading-reaction-model**: 10-day forward returns "from the transaction date", about 16,000 buy events, large against normal buys. Claim: "modest but consistent" effect, "episodic, regime-dependent alpha". — [README](https://raw.githubusercontent.com/Dahafla/insider-trading-reaction-model/HEAD/README.md)
  - **Safrasick/insider-trading-event-study**: KIT student hackathon, S&P 100, edgartools, about 42,700 transactions, market-model CAR for 1–60 trading days after **the trade**. The exploratory rule backtest (01/2024–03/2025, with costs) was mixed. "buying after CEO/CFO purchases ended below" SPY. — [README](https://raw.githubusercontent.com/Safrasick/insider-trading-event-study/HEAD/README.md)
  - **sbrockschmidt/insider-event-study**: a single stock (Novavax), 161 events, t = −10…+10 around each **insider transaction**, data from the EDGAR API and Stooq. — [README](https://raw.githubusercontent.com/sbrockschmidt/insider-event-study/HEAD/README.md)
  - **1806khush/Insider_Trading_Signal**: classifier for the sign of the 63-trading-day return, market-adjusted, with features role/side/dollar value/size against market cap/10b5-1. — [README](https://raw.githubusercontent.com/1806khush/Insider_Trading_Signal/HEAD/README.md)
  - **SahanThemiya/insider-trading-signal-classifier**: XGBoost on EDGAR XML for **11 tickers**. Labels use 30-day forward CAR. Precision is "modestly above the ~13% base rate". — [README](https://raw.githubusercontent.com/SahanThemiya/insider-trading-signal-classifier/HEAD/README.md)
  - **kirtlandcorregan/mads-milestone2-insider-ml**: UMich MADS project using **WRDS** plus SEC Form 4 data sets. No results in the README. — [README](https://raw.githubusercontent.com/kirtlandcorregan/mads-milestone2-insider-ml/HEAD/README.md)
  - **Amit-Kadan/Insider-Trading-Backtest**: QuantConnect LEAN, 450+ point-in-time signals 2022–2026, "Timestamp-aligned entries", commission/slippage/liquidity stress. **Code and criteria are redacted.** — [README](https://raw.githubusercontent.com/Amit-Kadan/Insider-Trading-Backtest/HEAD/README.md)
  - **pnnmail/insider-plans-10b5-1-study**: pre-registered, XBRL Item 408 data. Do 10b5-1 sell-plan terminations predict returns? **H1 rejected** (+0.95%, t 1.13). — [README](https://raw.githubusercontent.com/pnnmail/insider-plans-10b5-1-study/HEAD/README.md)
  - **WilliePim/edge-lab-public**: EDGAR/XBRL research lab with pre-registered verdicts. The public half holds the studies that "did not find an edge". Studies that found an edge are in a private repo. — [README](https://raw.githubusercontent.com/WilliePim/edge-lab-public/HEAD/README.md)
- **mcp656/Masters-Thesis** (1 star): "Empirical Asset Pricing via Machine Learning: The Predictive Content of Insider Trading". There is no README content to inspect. — [GitHub search "insider trading machine learning"](https://github.com/search?q=insider+trading+machine+learning&type=repositories)
- **Removed as irrelevant:** charlesdong1991/StockInsider (92 stars) is a Chinese-market technical-indicator tool, not insider data. — [README](https://raw.githubusercontent.com/charlesdong1991/StockInsider/HEAD/README.md)

### Inferences
- **Most popular:** edgartools, sec-api-python, lhwolff15/InsiderTrading, sd3v/openinsiderData and tuhinmallick/InsiderTrader are the most-starred. All are data or tooling repos with no tested strategy. Among repos that actually backtest, none has more than about 10 stars.
- **Most rigorous on methodology:**
  1. fpfrankma/market-lab: acceptance-time `knowable_at`, pre-registration, delisting returns. But it has no insider result.
  2. adwitiyashukla/insidersignal: 20 years, factor model, CMP split, calendar-time portfolios, walk-forward ML.
  3. rishabpeddi/copy-the-insiders: pre-registered, survivorship bounds, power analysis.
  4. mal0ware/quorum: survivorship bounds, overlap-aware t-statistics, self-corrections.
  5. aryanpatel142006/insider-trading: purged year split, two benchmarks.
  6. BaranyBendeguz/tdk2026_public: CFO focus, FF5, 10 seeds.
- Many of the 2026 repos read like portfolio projects, some probably LLM-assisted (similar "honest limits" and "pre-registration" style, and an auto-generated org name, QuantCodeAutomata). Their rigour shows in what they disclose, but none is peer-reviewed and none has independent replication or use.

### Gaps
- I could not list repo trees or notebooks through the GitHub API (blocked in this session). So for fitzgerald-kyle, brianreicher, mdrozdov1, p-danilin, mcp656 and tuhinmallick I could not check in code how entry dates and prices are set. Their notes rely on the READMEs alone.
- GitHub search ranks by stars, so very new or poorly described repos may be missing. Kaggle notebooks and blog-only studies are out of scope.

---

## What label horizons and entry-price assumptions do they use? Does any use the exact EDGAR acceptance timestamp and intraday prices?

### Takeaway
The common horizons are 5, 10, 20/21, 30, 60/63 and 126 trading days, plus 6–12 months. The rigorous repos enter at the close (or open) of the first trading day after the filing date, which is conservative but daily-resolution. The weaker ones measure from the transaction date. Only two repos use the EDGAR acceptance timestamp at all: josemita87/SecForm4Strategy and fpfrankma/market-lab. Both use it only to pick a daily bar (next open, or the same day's close). **No repo found uses intraday prices from the acceptance time.**

### Cited Findings
- **Transaction-date (trade-date) anchoring, which is a look-ahead risk:**
  - Dahafla computes "10-day forward returns from the transaction date". — [README](https://raw.githubusercontent.com/Dahafla/insider-trading-reaction-model/HEAD/README.md)
  - Safrasick computes CAR for 1–60 days "after the trade". — [README](https://raw.githubusercontent.com/Safrasick/insider-trading-event-study/HEAD/README.md)
  - Ibtastic computes 5-day returns "following the insider transaction". — [README](https://raw.githubusercontent.com/Ibtastic/Insider-Trading-Analysis/HEAD/README.md)
  - TimHanewich measures 14–360 days "after the purchase". — [README](https://raw.githubusercontent.com/TimHanewich/Insider-Buying-Research/HEAD/README.md)
  - sbrockschmidt uses t = −10…+10 "around each insider transaction". — [README](https://raw.githubusercontent.com/sbrockschmidt/insider-event-study/HEAD/README.md)
- **Filing date, next-day close:**
  - Enryuu-02: "Entry = close hari bursa berikutnya" (close of the next trading day after the filing date), 21/63 days and 1/3 years. — [README](https://raw.githubusercontent.com/Enryuu-02/sec-form4-insider-cluster-buys/HEAD/README.md)
  - arashmparsa: "Entry is the next trading day's close", +20/+60 days. — [README](https://raw.githubusercontent.com/arashmparsa/insider-cluster-radar/HEAD/README.md)
  - Aditya2375: "enters at the first close after the filing date, exits 21, 63 or 126 trading days later". — [README](https://raw.githubusercontent.com/Aditya2375/quorum/HEAD/README.md)
  - aryanpatel: "close of the first trading day after the filing", 60-day label. — [README](https://raw.githubusercontent.com/aryanpatel142006/insider-trading/HEAD/README.md)
  - tsushanth: close of the first trading day strictly after the filing date, holds of 10/21/42/63 days. — [README](https://raw.githubusercontent.com/tsushanth/insider-form4-strategy/HEAD/README.md)
  - mal0ware: 63 days from the "close of the day after the filing is public". — [README](https://raw.githubusercontent.com/mal0ware/quorum/HEAD/README.md)
- **Filing date, next-day open:**
  - rishabpeddi: "Entry is the open of the first trading day after the filing date". — [README](https://raw.githubusercontent.com/rishabpeddi/copy-the-insiders/HEAD/README.md)
  - webclinic017: Backtrader market orders created on the `filing_date` bar. Backtrader by default fills these at the next bar's open (my inference from Backtrader defaults, not stated in the README). Commission is 0. — [strategy_tester.py](https://raw.githubusercontent.com/webclinic017/insiderTrading-1/HEAD/strategy_tester.py)
- **Filing date as day 0, same day included:** adwitiyashukla sets day 0 as "the first trading day on or after the filing date". It treats days 0–1 as non-tradable reaction and reports days 2–63 (and 2–126) as tradable. — [README](https://raw.githubusercontent.com/adwitiyashukla/insidersignal/HEAD/README.md)
- **Acceptance timestamp:**
  - josemita87: "Every transaction carries `accepted_at`, the moment SEC accepted its filing. A label enters at the first market price a trader could act on after that moment". "A filing accepted after the close enters at the next open. A filing accepted during the session enters at that day's close." — [README](https://raw.githubusercontent.com/josemita87/SecForm4Strategy/HEAD/README.md)
  - fpfrankma: `knowable_at` = "EDGAR's acceptance time, converted from US/Eastern to UTC", with a next-open entry rule. When acceptance time is missing (DERA bulk), it is set to 23:59:59 ET on the filing date. — [README](https://raw.githubusercontent.com/fpfrankma/market-lab/HEAD/README.md)
- **Why the timing matters, in the repos' own words:**
  - aryanpatel found stocks "jump 0.7% before the first tradable close". — [README](https://raw.githubusercontent.com/aryanpatel142006/insider-trading/HEAD/README.md)
  - adwitiyashukla found +1.15% abnormal return over filing days 0–1 (t 19.5), with only +2.15% left over days 2–63. — [README](https://raw.githubusercontent.com/adwitiyashukla/insidersignal/HEAD/README.md)
  - fpfrankma calls trade-date entry "the classic look-ahead trap… a large, entirely fake edge". — [README](https://raw.githubusercontent.com/fpfrankma/market-lab/HEAD/README.md)
- **ML label horizons:**
  - fitzgerald-kyle: "valuation-percentage-increase", horizon not given. — [README](https://raw.githubusercontent.com/fitzgerald-kyle/insider-training/HEAD/README.md)
  - brianreicher: 21 days. — [README](https://raw.githubusercontent.com/brianreicher/insider_trading_ml/HEAD/README.md)
  - 1806khush: 63 days, market-adjusted, binary. — [README](https://raw.githubusercontent.com/1806khush/Insider_Trading_Signal/HEAD/README.md)
  - SahanThemiya: 30-day CAR. — [README](https://raw.githubusercontent.com/SahanThemiya/insider-trading-signal-classifier/HEAD/README.md)
  - aryanpatel: 60 days against the S&P 500. — [README](https://raw.githubusercontent.com/aryanpatel142006/insider-trading/HEAD/README.md)
  - adwitiyashukla: 4-factor return for days 2–63 minus the same-week mean. — [README](https://raw.githubusercontent.com/adwitiyashukla/insidersignal/HEAD/README.md)

### Inferences
- The public evidence base nearly all works at daily resolution after the filing date. The +0.7% to +1.15% "reaction" that the rigorous repos treat as untradable (filing day to next close) is exactly the window an intraday, acceptance-timed approach targets. No public repo measures it with minute bars. That is a gap in open-source work, not evidence that the window cannot be captured.
- Entering at the "first close after the filing date" is conservative for after-hours filings. For filings accepted early in the session, though, it gives up the intraday move. Neither choice equals "enter at acceptance + seconds".

### Gaps
- No repo publishes the share of Form 4 purchases accepted during market hours against after hours, or intraday returns from acceptance. I found no public source for this on GitHub.

---

## What results do they claim, and do they hold up to the red-flag checklist?

### Takeaway
The repos with the strongest headline claims also fail the checklist hardest:
- tiny or one-off test windows (fitzgerald-kyle: two weeks in October 2022);
- trade-date anchoring (Dahafla, Safrasick, Ibtastic, TimHanewich);
- survivorship or hand-picked universes (TimHanewich: S&P 500 names listed all decade; tsushanth: 16 names chosen in 2026);
- internally inconsistent statistics (QuantCodeAutomata: 77% positive 30-day CAR, a failed replication check).

The careful repos agree on a consistent picture. There is a small, real abnormal return against factor models or similar stocks, concentrated in small caps and decaying after about 2012–2021. Most of it arrives on days 0–1. Little or nothing is left against SPY after costs for a filing-date daily investor.

### Cited Findings
- **fitzgerald-kyle/insider-training:** claims to beat the S&P 500 over "a two-week period in October 2022". Red flags: a tiny test window, aggregator data (Benzinga), and no stated time split or costs. — [README](https://raw.githubusercontent.com/fitzgerald-kyle/insider-training/HEAD/README.md)
- **brianreicher/insider_trading_ml:** claims about 61% sign accuracy and about 1.5% ROI over 21 days. No split, entry timing or costs are disclosed. — [README](https://raw.githubusercontent.com/brianreicher/insider_trading_ml/HEAD/README.md)
- **TimHanewich/Insider-Buying-Research:** claims post-buy returns beat typical returns in 60–66% of S&P 500 companies.
  - It keeps only companies trading for the full 2010–2019 window, which is survivorship.
  - It measures from the purchase date, not the filing date.
  - It has no market or factor adjustment (it compares against the stock's own decade average).
  - Its "best" examples rest on 2 buys (SKWS +36.5% over 30 days, n = 2). — [README](https://raw.githubusercontent.com/TimHanewich/Insider-Buying-Research/HEAD/README.md)
- **Ibtastic:** 8 hand-picked companies, transaction-date anchoring, returns "in thousands" filtered by hand. — [README](https://raw.githubusercontent.com/Ibtastic/Insider-Trading-Analysis/HEAD/README.md)
- **QuantCodeAutomata microcap study:** +6.07% mean 30-day CAR with 76.9% positive at 0 bps over 13,534 events, plus "0.1 bps" monthly alpha with t 7.9 and R² 0.0002. These figures are implausible together. The validation report itself says "Overall: ❌ FAILED" (10 tickers against 1,192 expected). — [RESULTS.md](https://raw.githubusercontent.com/QuantCodeAutomata/qca-core-microcap-insider-purchase-disclosure-reaction/HEAD/results/RESULTS.md)
- **tsushanth:**
  - Out of sample: +11.55% per trade, t 3.06, Sharpe 1.91 on 33 trades.
  - The author flags it: 79% of trades are in MTDR, 13 distinct months, top 5 trades give 56% of the return, the basket was chosen with survivorship. Verdict: "do not deploy this". — [README](https://raw.githubusercontent.com/tsushanth/insider-form4-strategy/HEAD/README.md)
- **josemita87 (sells, short side):**
  - Holdout average precision 0.418 against a 0.338 base rate. Median short return +9.9% at precision 0.60 on 314 holdout shorts, "before bor[rowing]" costs.
  - Red flags: borrow cost and availability not included, a single 20% holdout, and the in-session entry is that day's close (still daily bars). — [README](https://raw.githubusercontent.com/josemita87/SecForm4Strategy/HEAD/README.md)
- **adwitiyashukla:**
  - Calendar-time alpha 6.4%/yr for all buys and 7.6%/yr for CEO/CFO buys.
  - It discloses the caveats itself: survivorship from current-ticker filtering (23% coverage in 2006), effect falling to +1.25% (t 1.5) for 2020–26, and only 3.5%/yr alpha in stocks trading over $1M a day.
  - No transaction costs appear in the event study as quoted. — [README](https://raw.githubusercontent.com/adwitiyashukla/insidersignal/HEAD/README.md)
- **BaranyBendeguz:** CFO-buy 5-factor alpha of 6.5%/yr (t 3.75) "only below $2B and it disappears after 2021". It flags that the ML model's 31% test return was the best of 10 seeds, which is backtest overfitting. — [README](https://raw.githubusercontent.com/BaranyBendeguz/tdk2026_public/HEAD/README.md)
- **rishabpeddi:** dev alpha +2.2% that "disappears under higher costs or a fair allowance for companies missing from free price data". — [README](https://raw.githubusercontent.com/rishabpeddi/copy-the-insiders/HEAD/README.md)
- **Survivorship is the most often disclosed limitation:**
  - Aditya2375: Yahoo lacks prices for 39% of cluster signals, which "probably flatters the result". — [README](https://raw.githubusercontent.com/Aditya2375/quorum/HEAD/README.md)
  - mal0ware: 23% of pre-2012 clusters can be priced, and the early mean reaches zero if 4% of unpriced clusters lost 100%. — [README](https://raw.githubusercontent.com/mal0ware/quorum/HEAD/README.md)
  - Enryuu-02: delisted and OTC names have no prices (73% of signals priced). — [README](https://raw.githubusercontent.com/Enryuu-02/sec-form4-insider-cluster-buys/HEAD/README.md)
  - rishabpeddi: 59% of dev-period purchases matched a priced stock. — [README](https://raw.githubusercontent.com/rishabpeddi/copy-the-insiders/HEAD/README.md)
- **Overlapping-window inference is a recognised pitfall:**
  - mal0ware revised its t from 2.7 to 2.4 for overlap. — [README](https://raw.githubusercontent.com/mal0ware/quorum/HEAD/README.md)
  - Aditya2375 states "Signals overlap in time, so the intervals are too tight". — [README](https://raw.githubusercontent.com/Aditya2375/quorum/HEAD/README.md)
  - aryanpatel uses calendar-month t-tests. — [README](https://raw.githubusercontent.com/aryanpatel142006/insider-trading/HEAD/README.md)
- **Offerings polluting "clusters":**
  - arashmparsa notes many 2024–25 clusters were "directors bought into an offering (e.g. ACTU: 24 insiders, $1.9B)". — [README](https://raw.githubusercontent.com/arashmparsa/insider-cluster-radar/HEAD/README.md)
  - Aditya2375 notes the same for IPOs and offerings. — [README](https://raw.githubusercontent.com/Aditya2375/quorum/HEAD/README.md)
- **Random train/test split warning:** aryanpatel explicitly says "a random train/test split would let the model learn from the future" and uses a purged split by year. — [README](https://raw.githubusercontent.com/aryanpatel142006/insider-trading/HEAD/README.md)

### Inferences
- Checklist summary:

| Repo | Look-ahead (date used) | Survivorship | Costs | Time-split / out of sample | Sample | Verdict |
|---|---|---|---|---|---|---|
| fitzgerald-kyle | unknown | likely | none stated | 2-week test | tiny | not credible |
| brianreicher | unknown | unknown | unknown | unknown | unknown | not verifiable |
| TimHanewich | trade date | yes (full-decade S&P survivors) | none | n/a | 9.6k, but per-company n is small | not credible as alpha |
| Ibtastic | trade date | hand-picked | none | n/a | 8 names | anecdotal |
| Dahafla / Safrasick | trade date | yfinance | Safrasick has costs | none | 16k / S&P 100 | biased upward |
| QuantCodeAutomata | unclear | yes | grid | AUC on 2024 | 13.5k | internally inconsistent |
| tsushanth | filing date, next close | basket | 20 bps | single 70/30 out-of-sample test | 33 trades | author says do not deploy |
| aryanpatel / adwitiya / rishabpeddi / mal0ware / Aditya / Enryuu / arashmparsa | filing date, next open or close | disclosed and bounded | some | yes / pre-registered | large | credible, weak or null against SPY |

- The credible consensus: insider buys carry about 1–2.5% abnormal return over 2–3 months against factor models or matched stocks, concentrated in small and illiquid names and declining over time. Against SPY after costs, a next-day-close entrant gets roughly nothing.
- CEO/CFO-specific evidence:
  - adwitiyashukla: 7.6%/yr calendar alpha, gross, survivor-biased. — [README](https://raw.githubusercontent.com/adwitiyashukla/insidersignal/HEAD/README.md)
  - BaranyBendeguz: CFO alpha only in small caps and gone after 2021. — [README](https://raw.githubusercontent.com/BaranyBendeguz/tdk2026_public/HEAD/README.md)
  - Safrasick: CEO/CFO rule below SPY in 2024–25. — [README](https://raw.githubusercontent.com/Safrasick/insider-trading-event-study/HEAD/README.md)

  This suggests the CEO/CFO filter alone is not a durable daily-bar edge in liquid names. This is my inference across repos with different designs.

### Gaps
- Few repos give net-of-cost Sharpe ratios for liquid universes, so a like-for-like comparison of the top studies is not possible.
- Amit-Kadan's QuantConnect study redacts its criteria and code. Its claims cannot be assessed.

---

## Any repos that report the strategy did NOT work (negative results)?

### Takeaway
Yes, and they are the majority of the careful recent repos. Null or negative results come from:
- Enryuu-02: cluster buys show no executable edge against SPY, 2022–2026;
- arashmparsa: clusters lag SPY, no difference from single buys, 2024–25;
- Aditya2375: no edge for clusters, 2018–2023;
- mal0ware: the effect is gone after July 2012 and negative after 1% cost;
- aryanpatel: no edge against the S&P over 60 days, 2010–2025;
- webclinic017 (OpenInsider plus Backtrader): "unlikely… any profitable trading strategy";
- tsushanth: positive backtest, but the author says do not deploy;
- BaranyBendeguz: ML adds nothing, and CFO alpha is gone after 2021;
- pnnmail: 10b5-1 terminations, H1 rejected;
- WilliePim/edge-lab-public and fpfrankma/market-lab: method-first labs with null or stopped studies.

### Cited Findings
- **Enryuu-02/sec-form4-insider-cluster-buys** (0 stars, pushed 2026-11-29; README in Indonesian). Data: SEC DERA 2022-01 to 2026-11, 8,199 clusters (6,013 priced) and 49,706 single buys. Entry at the close the day after filing, 20 bps round-trip.
  - Cluster against SPY: +0.19% over 21 days and −0.34% over 63 days. Net of costs: −0.01% and −0.54%.
  - Single buys against SPY: −0.80% (t −8.44) and −1.46%.
  - Against the median universe stock, clusters do beat it (+1.51% / +3.59%). But single buys do too, so the author attributes this to a size/liquidity factor.
  - Buy-and-hold over 1 year: excess against SPY −4.1% (t −2.93), and 67% of clusters lose to SPY.
  - Conclusion: **"tidak ada edge yang bisa dieksekusi"** (no executable edge). — [README](https://raw.githubusercontent.com/Enryuu-02/sec-form4-insider-cluster-buys/HEAD/README.md)
- **arashmparsa/insider-cluster-radar** (0 stars, pushed 2026-11-21). Jan 2024–Jun 2025, about 470k trades, clusters of ≥ 3 officers/directors in 10 days.
  - At 60 days: 806 cluster events, 43.5% beat SPY, median excess −2.7%. The single-insider control had median excess −3.1%. Cluster minus single: t = −0.2.
  - At 20 days, clusters lag SPY by 1.65% (t −3.45).
  - "The classic 'cluster buys beat the market' effect did not show up here." — [README](https://raw.githubusercontent.com/arashmparsa/insider-cluster-radar/HEAD/README.md)
- **Aditya2375/quorum** (0 stars, pushed 2026-11-25). 2018–2023, 1,863 priced clusters (≥ 3 insiders in 30 days, ≥ $50k).
  - +0.8 pts against the S&P at 63 days (95% CI −0.7 to +2.3) and −1.8 pts at 126 days.
  - Median −6.0 pts, 40% beat the market. The single-insider control "looks the same".
  - Without 2020, the 63-day mean is −0.7. — [README](https://raw.githubusercontent.com/Aditya2375/quorum/HEAD/README.md)
- **mal0ware/quorum:** after July 2012, clusters beat size-matched controls by only +0.2% (t 0.3). After 1% cost the late mean is −0.6%. The author's view: "Free data cannot settle either question". — [README](https://raw.githubusercontent.com/mal0ware/quorum/HEAD/README.md)
- **aryanpatel142006/insider-trading:** "Do purchases beat the S&P 500 over 60 days? **No.**" The author adds that "by the time an outside investor can act, the move is mostly over". — [README](https://raw.githubusercontent.com/aryanpatel142006/insider-trading/HEAD/README.md)
- **webclinic017/insiderTrading-1 (OpenInsider data):** "if investments are made based on managers trading their company stock, a strong negative results is expected in most cases". — [README](https://raw.githubusercontent.com/webclinic017/insiderTrading-1/HEAD/README.md)
- **BaranyBendeguz/tdk2026_public:** the ML model, retrained yearly, "does not improve" on the signal. The CFO alpha disappears after 2021. — [README](https://raw.githubusercontent.com/BaranyBendeguz/tdk2026_public/HEAD/README.md)
- **pnnmail/insider-plans-10b5-1-study:** pre-registered H1 rejected (+0.95%, t 1.13), H3 not robust. — [README](https://raw.githubusercontent.com/pnnmail/insider-plans-10b5-1-study/HEAD/README.md)
- **WilliePim/edge-lab-public:** "this repository **did not find an edge**, and that is the point". The positive studies are kept private. — [README](https://raw.githubusercontent.com/WilliePim/edge-lab-public/HEAD/README.md)
- **sutheimernico/signal-trader-demo** (German): a paper-only harness. A naive GBDT "schlägt die Momentum-Baseline nicht robust" (does not robustly beat the momentum baseline). The insider-signal arm gives no edge claim. — [README](https://raw.githubusercontent.com/sutheimernico/signal-trader-demo/HEAD/README.md)
- **adwitiyashukla/insidersignal:** mixed. Its simple point rule (opportunistic, cluster, CEO/CFO) and logistic regression "did not beat a random ranking" out of sample (rank IC −0.007 and −0.016). Only LightGBM ranked better than chance. — [README](https://raw.githubusercontent.com/adwitiyashukla/insidersignal/HEAD/README.md)

### Inferences
- Several independent free-data studies over 2018–2026 agree that cluster buys do not beat SPY after costs at daily resolution with filing-date timing. That makes "cluster" a weak primary filter in recent years.
- The positive factor-model alpha that appears in the long samples (2006+) is concentrated before about 2012–2021 and in small caps. This matches a decaying, capacity-limited anomaly.
- A strategy that wants to capture the remaining edge has to act inside the filing-day reaction window, which no public repo tests intraday. This is my inference from the days 0–1 against days 2+ splits in adwitiyashukla and aryanpatel.

### Gaps
- No public repo I found reports a **forward (live or paper) test** of a Form 4 purchase rule with results. rishabpeddi pre-registers a forward period (2026-07 to 2028-06) that has not finished, and its one-time test-period run had not happened yet. — [README](https://raw.githubusercontent.com/rishabpeddi/copy-the-insiders/HEAD/README.md)
- fpfrankma/market-lab's acceptance-timed insider test (T-007) never produced a return, so there is no acceptance-timed public result to compare against. — [README](https://raw.githubusercontent.com/fpfrankma/market-lab/HEAD/README.md)
