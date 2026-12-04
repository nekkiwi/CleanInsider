# Red team: data and assumptions behind the extended-hours study (2026-12-04)

Scope: the out-of-RTH liquid CEO/CFO events of `docs/PREREG_EXT_HOURS.md`, grouped as the
prereg does (AH / PRE pre-market / OVN overnight). **No strategy returns were computed.** I
only read prices inside the fill window, to measure fill mechanics. Script:
`scripts/research/ext_hours/redteam_data_quality.py`. Per-event and per-bar tables are in
`data/research_ext_hours/redteam_*.parquet` (git-ignored).

Universe (`r_liquid_ceocfo`, 2016-01 … 2026-12): AH 3,622, PRE 703, OVN 318. Excluded:
RTH 1,216, [09:20, 09:30) 30, [15:50, close) 52. The 5-trading-day cooldown drops AH 694,
PRE 171 and OVN 61, which leaves 3,717 events. In the window statistics below, "events"
means kept events that have bars: AH 2,928, PRE 532, OVN 256.

## Summary by severity

| # | Finding | Sev | Recommendation |
|---|---|---|---|
| 1 | The 10%-of-bar-volume cap binds hard. Only 21% of AH, 27% of PRE and 7% of OVN events can fill $10k within 60 min, even ignoring the price condition | HIGH (interpretation) | Report as caveat. Also report the distribution of filled fraction and filled $, not just any-fill. G1 can be met by fills of tens of shares |
| 2 | Extended-hours liquidity is strongly non-stationary. AH zero-bar share (60 min) fell from 58–64% (2017–19) to 19–22% (2026), and $10k capacity rose from 8–12% to 42–46% | HIGH (interpretation) | Report fill rate, N_filled and filled $ per IS sub-period and for HO, next to the means. The fill-weighted IS mean is dominated by 2024–26 |
| 3 | The free plan cannot reproduce the reference price. Real-time data is IEX only, and IEX has no prints in most of the extended session. A SIP reference delayed 15 min differs from the prereg reference by > 50 bps in 32% of AH and 37% of PRE events | HIGH (deployability) | Report as caveat. A live variant D needs Algo Trader Plus (SIP real time) or a pre-registered delayed-reference rule |
| 4 | Fill-at-print model vs real execution. Bars are round-lot trade prints, not quotes. 37% (AH) and 23% (PRE) of first trigger bars (k = 50) hold one print | MED | Report as caveat. The most useful follow-up is an NBBO check on a sample (see §5) |
| 5 | Paper trading is not the simulator. Paper fills whenever limit ≥ NBBO ask, with **no size check**. The simulator caps fills at 10% of SIP volume | MED | If D runs on paper, audit every fill ex post against the SIP 10% cap (as `src/live/fill_audit.py` does for A) |
| 6 | PRE reference is degraded by the store. The prior evening's AH bars are missing for 82% of PRE events, and 44% of PRE events fall back to the prior RTH daily close, ignoring D-1 AH prints | MED | Already disclosed in `analyze.py`. Report the count. Fixing it means fetching D-1 16:00–20:00 SIP bars for PRE symbols (this matches the prereg text "search back to last RTH close") |
| 7 | OVN 04:00 bar. 53–55% of OVN triggers fall in the 04:00 bar itself. An order sent at 04:00:00 plus latency cannot trade the first prints, and the reference is about 11.6 h old (median) | MED | Report the share of OVN fills from the 04:00 bar as a caveat. A descriptive start-at-04:01 sensitivity, clearly marked post hoc, would size the effect |
| 8 | Bad / odd prints | LOW | Odd lots and average-price, cash, out-of-sequence and derivatively-priced trades are already excluded from bar high/low. The low sits > 2% below the previous close in 0.6% (AH), 0.7% (PRE) and 1.4% (OVN) of bars. Wick-only triggers are 0.7–2%. No fix needed |
| 9 | Timestamps | LOW (clean) | No flooring. Times match EDGAR to the second. Nothing needed |
| 10 | Survivorship / coverage / guards | LOW | Already handled (guards, delisted symbols served). Report the counts below |

## 1. Timestamp accuracy (LOW, clean)

- Out-of-RTH n = 4,643. Seconds = 00 in 1.4%; a uniform distribution gives 1.7%. Exactly on
  the hour (mm:00:00): 0.0%. On a 5-minute mark with :00 seconds: 0.3%. The seconds are
  close to uniform (chi² 96 on 59 df; bins 57–103 against an expected 77). No year has a
  :00 spike (0.7–2.8%).
- Minute-of-hour does cluster (chi² 640): :00 177, :30 162, :15 156, :05 155, against a
  mean of 77. Examples are 16:15 (94 events) and 16:30 (87). These carry non-zero seconds,
  so they look like filing agents' scheduled batch submissions. They are real, not floored.
- All acceptance times fall in 06:00–21:59 ET, which matches EDGAR's 06:00–22:00 hours.
  None fall outside.
- EDGAR cross-check: the source-parity fixture (`tests/live/fixtures/source_parity`, EDGAR
  index pages fetched 2026-12) has 122 out-of-RTH filings from 2024–26. All 122 match the
  EDGAR "Accepted" time to the second, including 9 accepted after 20:00. So OpenInsider
  "late" (20:00–22:00) times are real. "Nontrading" covers only 4 events, all on Good Friday
  (EDGAR open, NYSE closed); these are correct.
- I did not do a new EDGAR fetch for 2016–23. Loading `SEC_USER_AGENT` from `.env` was
  refused by the permission system. The 2026-12 audit (`docs/REBUILD_PLAN.md`) had already
  verified OpenInsider times to the second.
- Classification note for the simulator: 42 events labelled `ah` in `events.session` belong
  to OVN (accepted 19:50–20:00, or after 16:50 on early-close days).
  `ext_hours/build_events.py` classifies from the calendar, so this is handled. On early-close
  days SIP has no bars after 17:00 (checked on 4 days), which is consistent with the 17:00 AH end.

## 2. SIP extended-hours data quality

**How Alpaca builds the bars** (Alpaca market-data FAQ, "How are bars aggregated?",
checked 2026-12-04):

- Odd-lot trades (`I`) **do not** update the bar's open, high, low or close. They do add to
  volume and trade count. A minute containing only odd lots produces **no bar**.
- Form-T extended-hours trades (`T`) update the minute bar's open, high, low and close.
- Excluded from minute high/low: average-price (`W`, `B`), cash (`C`), price-variation
  (`H`), next-day (`N`), prior-reference (`P`), sold-out-of-sequence (`Z`), derivatively
  priced (`4`), contingent / QCT (`V`, `7`), extended-trading-hours (`U`), and the official
  open/close (`M`, `Q`).
- Still included in high/low: sold last (`L`) and ISO (`F`).

So a fill trigger (low < limit) always comes from a round-lot (or mixed-lot) print that
updates high/low. The Form-T rule matters most in the 16:00–17:00 hour, where 1.18% of AH
bars have a low > 2% below the previous close, against 0.42–0.44% later.

**Bar density in the fill window** (bars with start ≥ ceil(acceptance + 2 min); OVN from
04:00):

| group | 0 bars in 10 min | 0 bars in 60 min | 0 bars to session end | median bars 10 / 60 / end |
|---|---|---|---|---|
| AH | 57.5% | 43.8% | 38.8% | 0 / 1 / 1 |
| PRE | 60.5% | 38.2% | 25.6% | 0 / 1 / 3 |
| OVN | 76.6% | 67.2% | 25.4% | 0 / 0 / 4 |

- Sparse windows are real, not a fetch gap. In a sample of 300 AH events the same symbols
  have a median of 360 RTH bars that day but only 3 AH bars (16:00–20:00). Thinness rises
  with liquidity quartile: the lowest-ADV quartile has 59% of AH events with no bar to
  20:00, the highest quartile 21%.
- Part of the thinness is the odd-lot rule: high-priced names trade mostly in odd lots
  after hours. AVGO had 6 AH bars on 2022-03-10.

**Bars in the window:**

| group | median trades n | n == 1 | n ≤ 3 | median $ vol / bar | p10 $ vol | 10%-cap $ / bar (median) |
|---|---|---|---|---|---|---|
| AH | 4 | 24.8% | 48.4% | $17.7k | $3.2k | $1.8k |
| PRE | 10 | 13.9% | 30.0% | $44.4k | $4.4k | $4.4k |
| OVN | 7 | 15.7% | 34.2% | $28.6k | $3.4k | $2.9k |

**Bad prints (LOW):**

- Bars with low > 2% below the previous bar's close (the reference for the first bar): AH
  0.6%, PRE 0.7%, OVN 1.4%.
- The same at > 5%: AH 0.0%, PRE 0.2%, OVN 0.2%.
- Intrabar wick (low > 2% below min(open, close)): ≤ 0.3%.
- Among first trigger bars at k = 50:
  - "Wick-only" (open, close and VWAP all ≥ limit, only the low crosses): AH 0.7%, PRE
    1.0%, OVN 0%.
  - Low < reference − 2%: AH 1.1%, PRE 4.6%, OVN 8.9%. For OVN this is mostly real
    overnight drift on an 11-hour-old reference.
- Because the fill price is the limit, a bad print can only add a fill. It never improves
  the price. → No fix needed.

**Volume cap (finding 1, HIGH):**

- Capacity is Σ floor(10% × v) × VWAP over the window. This ignores the price condition, so
  it is an upper bound on fillable dollars.

| group | ≥ $10k in 10 min | ≥ $10k in 60 min | ≥ $10k to session end | median capacity 60 min |
|---|---|---|---|---|
| AH | 12.0% | 20.9% | 25.1% | $596 |
| PRE | 13.2% | 26.7% | 37.0% | $1,250 |
| OVN | 4.3% | 7.0% | 40.2% | $0 |

- Among events that trigger at k = 50, N = 60, the mean filled fraction under the cap is
  0.54 (AH), 0.67 (PRE) and 0.43 (OVN). A full fill happens in 36%, 50% and 27%.
- Consequences:
  - The notional fill rate will be far below the any-fill rate.
  - G1 (any-fill ≥ 20%, N_filled ≥ 100) can be satisfied by fills of a few hundred dollars.
  - The fill-weighted mean leans toward events with heavy after-hours trading, i.e.
    probably news-driven ones.
- None of this is optimistic in itself. It changes what the result means. → Report the
  filled-$ distribution and a dollar-weighted N, not only any-fill counts.

**Non-stationarity (finding 2, HIGH):**

| period | AH: 0 bars in 60 min | AH: ≥ $10k in 60 min | AH: trigger k = 50, N = 60 | PRE: 0 bars in 60 min | PRE: ≥ $10k in 60 min |
|---|---|---|---|---|---|
| 2016–19 | 47–64% | 8–17% | 27–38% | 51–63% | 9–15% |
| 2020–23 | 39–55% | 13–29% | 31–47% | 31–38% | 19–29% |
| 2024–25 | 11–40% | 23–48% | 47–71% | 13–45% | 0–53% (small n) |
| 2026 | 19–27% | 35–46% | 53–63% | 19–36% | 27–58% |

- The trend shows in every price bucket (e.g. < $25: 42% → 16% zero bars after 2025-11).
- The three IS sub-periods (G5) and HO therefore test very different fill regimes. Early
  fills are rarer and more selected.
- → Report the per-sub-period fill rate and filled $ next to the G5 means. Treat HO as the
  regime closest to live.

## 3. Reference-price staleness

| group | ref from an ext-hours bar | fallback daily close | age median / p75 / p90 (min) | > 30 min | > 120 min |
|---|---|---|---|---|---|
| AH | 99.8% | 0% | 10.2 / 54 / 116 | 36.5% | 9.4% |
| PRE | 55.6% | **44.4%** | 1.1 / 19 / 270 (ext only) | 12.2% | 7.0% |
| OVN | 98.4% | 1.6% (4 Good-Friday events, correct) | 699 / 719 / 3,539 | 98.4% | 98.4% |

- Only 0.2% of AH references are the 15:59 RTH bar itself. Most liquid names print at
  least once after 16:00, but a third of the references are more than 30 minutes old.
- OVN references are the last AH print of the evening before. They are 11.6 h old at the
  median and up to 2.5 days over weekends.
- PRE (finding 6, MED):
  - Minute files hold only the symbols that had an event that day, so the prior day's file
    contains the PRE symbol for just 18.2% of PRE events.
  - When there is no pre-market print before the decision (44.4%), the reference falls back
    to the D-1 RTH close and ignores D-1 after-hours prints. The PRE limit is then off by
    whatever moved after hours.
  - `analyze.py` already documents this.
- Live comparability (finding 3, HIGH):
  - A free-plan daemon sees real-time IEX only. IEX's own session is 08:00–17:00 ET, so
    there are no IEX prints for AH after 17:00 or pre-market before 08:00. This is from
    IEX's published hours; I could not verify it with `feed=iex` bars because Alpaca keys
    were not accessible in this session.
  - SIP history is available only once it is ≥ 15 min old. A reference built that way
    deviates from the prereg reference by a median of 2 bps (AH) / 19 bps (PRE), but by
    > 50 bps in 32% / 37% of events and > 100 bps in 17% / 25%.
  - SIP "latest trade" also includes odd lots, whereas the bar reference excludes them.

## 4. Survivorship, coverage, guards (LOW)

- Every out-of-RTH event's symbol is present in its acceptance-day minute file. 99.7–100%
  have bars; 1 OVN event has none.
- Daily raw files exist for all kept events. Only 1 of 3,717 kept events has daily bars
  ending before S1 + 5 (a delisting). The prereg's exit-at-last-close rule covers it.
- Upstream (CEO/CFO, original filing, ≥ $10k, insider price ≥ $10, out-of-RTH, n = 8,217):
  1.7% have no Alpaca bars at all. The rate is flat by year (0.7–2.7%). This matches the
  skeptic report's 1.2–3.9%. Small, not time-trending.
- Price guard (prior raw close / insider price outside [0.5, 2]): 45 AH, 14 PRE, 5 OVN
  events (1.4%). This also catches gross ticker-reuse mismatches. `bars.py` queries without
  `asof`, so Alpaca maps the symbol as of today.
- The factor-jump guard needs exit-window data and was not evaluated here.
- No duplicate ticker + second filings.
- Ambiguity for the simulator: do events dropped by a guard still block the 5-day
  cooldown? Under A's "any qualifying filing blocks", they should. State the choice in the
  report.

## 5. Fill-model attacks (conceptual and quick checks)

1. **Prints are not quotes (MED).**
   - "Fill when low < limit" assumes our bid would have been hit before (or instead of) a
     print below it. That holds if the order is marketable on arrival, or if it rests as a
     displayed, protected best bid on the venue where the print happened.
   - In extended hours, much volume prints off-exchange (TRF). Alpaca's routing of resting
     extended-hours orders is not documented as displayed. Order-protection coverage
     outside RTH is limited.
   - So prints below our limit on other venues do not prove a fill. This is optimistic in
     queue/venue terms, and 37% of AH first trigger bars are a single print.
   - Counterweights (conservative):
     - The fill price is the limit, a median of 47 bps (AH), 50 (PRE) and 49 (OVN) above
       the trigger bar's VWAP at k = 50. No price improvement is credited.
     - Odd-lot liquidity is invisible, so real fills could be more frequent.
   - Adverse selection (filling on down-prints, missing run-ups) is real and the bar model
     reproduces it, so it is not a simulator bias.
   - → Report as caveat. Decisive follow-up (needs Alpaca keys; this session's permission
     classifier refused loading `.env`): pull SIP quotes for ~300 sampled events at decision
     +0…60 min and measure (a) spread at decision, (b) the share marketable on arrival
     (ask ≤ limit), and (c) for model-filled events, whether the ask ever reached ≤ limit
     before the trigger bar ended.
2. **Queue position and partial fills:** handled conservatively by the 10% cap and by no
   price improvement.
3. **Paper trading (MED):**
   - Paper fills a limit when it is marketable against the NBBO, ignores NBBO size, and
     gives random partial fills 10% of the time. It does not model queue position, impact
     or price improvement (Alpaca paper-trading docs).
   - An extended-hours paper test of variant D would therefore overstate size, compared
     with a 10%-cap world where only 21% of AH events can absorb $10k in 60 min. → If D is
     run, audit paper fills ex post against SIP volume.
4. **Alpaca order rules** (docs, 2026-12-04):
   - Extended hours: `limit` only, `day` or `gtc`, `extended_hours=true`. Market, stop,
     stop-limit, trailing and bracket/OCO orders are rejected.
   - Sessions: overnight 20:00–04:00 (Sun–Fri, NYSE holidays honoured, full 8 h on half
     days), pre-market 04:00–09:30, AH 16:00–20:00.
   - An overnight `day` order stays live through RTH and AH until 20:00. So the live
     implementation must cancel explicitly at the prereg cancel time, or the order leaks
     into RTH. The prereg forbids that.
   - OCO only at S1's open, as the prereg models.
5. **Overnight session (MED, finding 7):**
   - Alpaca trades 20:00–04:00, but SIP has no overnight prints. OVN prices move on venues
     the simulator cannot see.
   - The 04:00 decision includes the entire 04:00 bar, which holds 53–55% of OVN triggers.
     Those bars also have the most erratic prints (2.3% of 04:00–04:10 bars have a low > 2%
     below the previous close).
   - → Caveat. A post-hoc descriptive sensitivity (fills from 04:01) would size the effect.

## 6. Other optimism checks

- Early-close days: 7 AH, 2 PRE and 5 OVN events. AH end is 17:00, and SIP has no bars
  17:00–20:00 on those days. Handled.
- SPY benchmark at the last SIP minute ≤ fill: SPY is in every minute file with dense
  extended-hours bars (148–225 bars from 16:01 to 20:00). Fine.
- The universe filter uses daily bars strictly before the acceptance date, even for
  evening OVN filings. This is conservative, with no look-ahead.

## Simulator bug-fix list (concrete)

None of the checks found a look-ahead or optimistic bug in the data path. The items
are disclosures plus one optional data fix:

1. Report **filled $ / filled fraction distributions** and per-sub-period fill rates next to
   G1 and G5 (findings 1–2).
2. Report the counts for the PRE daily-close fallback (44%) and OVN 04:00-bar fills (≈ 54%
   of triggers). Optionally fetch D-1 16:00–20:00 SIP bars for PRE symbols so the reference
   follows the prereg's "search back to the last RTH close" literally (finding 6).
3. State whether guard-dropped events block the cooldown.
