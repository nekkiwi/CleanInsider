### R1 row counts by acceptance year (purchases, value >= $10k)

| year | oi_rows | filings | events_with_daily_bars | liquid | primary_raw |
|---|---|---|---|---|---|
| 2009 | 13136 | 13136 |  |  |  |
| 2010 | 10534 | 10530 |  |  |  |
| 2011 | 12664 | 12664 |  |  |  |
| 2012 | 10424 | 10424 |  |  |  |
| 2013 | 8737 | 8737 |  |  |  |
| 2014 | 10191 | 10191 |  |  |  |
| 2015 | 12035 | 12035 |  |  |  |
| 2016 | 10490 | 10490 | 8703 | 2348 | 193 |
| 2017 | 8789 | 8789 | 7411 | 2394 | 142 |
| 2018 | 11188 | 11188 | 9741 | 3115 | 228 |
| 2019 | 10280 | 10280 | 9196 | 2577 | 222 |
| 2020 | 12006 | 12006 | 10967 | 3603 | 318 |
| 2021 | 9368 | 9356 | 8300 | 2721 | 178 |
| 2022 | 11253 | 11253 | 9885 | 3071 | 217 |
| 2023 | 9426 | 9426 | 8221 | 2560 | 223 |
| 2024 | 7140 | 7140 | 6193 | 1863 | 129 |
| 2025 | 7714 | 7714 | 6724 | 2555 | 199 |
| 2026 | 7660 | 7660 | 6337 | 2670 | 251 |

- Total rows 183,035; filings (accession x insider) 183,019; rows missing accession 0; rows missing insider CIK 0.
- Timestamp spot-check: 8/8 random accessions match EDGAR 'Accepted' datetime to the second (2009-2022 sample).
- Session mix (all filings >=2016): ah 58%, late 7%, nontrading 0%, pre 8%, rth 26%
- Session mix (liquid filings >=2016): ah 63%, late 6%, nontrading 0%, pre 7%, rth 24%
- Filings >=2016 whose ticker has Alpaca daily bars: 87% (daily bars only fetched for tickers with an insider price >= $5; others cannot pass the $10 filter in practice).
- Amended filings excluded as triggers: 2,630.
- Liquid events with minute bars on the acceptance window: 100.0% of 29,477.
