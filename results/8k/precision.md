# 8-K classifier precision check (PREREG_8K §3.4)

Classifiers were frozen at commit `5029367` ("8k: freeze classifiers"). There have been
no rule changes since, and no crash fixes were needed. This check is text only: no
price, return or bar data was read.

## Setup

- **Population:** liquid_strict, non-excluded 8-K filings with a cached body, any
  session, 2016-2026. The run used `events_classified.parquet` as of 2026-12-04.
- **Body coverage at run time:** 84 % of liquid_strict RTH candidates had a cached
  body (5,070 / 6,042): Item 5.02 3,364 / 3,912 (86 %), buyback candidates
  1,778 / 2,210 (80 %). Non-RTH coverage was about 2 %, because the fetcher works
  through RTH first. The sample is therefore close to RTH-only: about 25 % of the
  sampled positives are non-RTH. The check ran on what was cached.
- **Sampling** (seed 8, `scripts/research/8k/precision_check.py sample`):
  - precision buckets: 60 departures, 40 abrupt, 40 planned, 60 buyback positives;
  - recall buckets: 40 random Item 5.02 filings, and 40 Item 8.01/7.01 buyback
    candidates that mention "repurchase" but are classified negative;
  - after de-duplication: 271 unique filings.
- **Excerpts:** up to 1,500 characters, centred on the classifier's evidence sentence,
  or the start of the Item 5.02 section or the first "repurchase" passage when there
  was none. Each excerpt carries the registrant, the acceptance date, the item list
  and the opening of each EX-99 exhibit. Labels were hidden and the order shuffled.
- **Review:** three independent reviewer agents labelled disjoint chunks of about 90
  filings each, using only the PREREG §3 text. The labels, accession plus hand labels
  only, are in `results/8k/precision_labels.csv`.

## Gates (Wilson 95 % CI)

| gate | correct | rate | 95 % CI | threshold | verdict |
|---|---|---|---|---|---|
| D: CEO/CFO departure precision | 54/60 | 90.0 % | [79.9, 95.3] | ≥ 85 % | **PASS** |
| D: abrupt label precision | 29/40 | 72.5 % | [57.2, 83.9] | ≥ 75 % | **FAIL** |
| D: planned label precision | 39/40 | 97.5 % | [87.1, 99.6] | ≥ 75 % | **PASS** |
| B: buyback precision ("new/increased authorisation announced in this filing") | 53/60 | 88.3 % | [77.8, 94.2] | ≥ 85 % | **PASS** |
| standalone / with-earnings label, all sampled positives | 190/194 | 97.9 % | [94.8, 99.2] | ≥ 90 % | **PASS** |

Under PREREG §3.4, the **abrupt** departure class is **INCONCLUSIVE (needs a better
classifier)**. Its return results are still reported, as descriptive only. The
**planned**, **buyback** and **with-earnings** gates pass.

**Sensitivity check (not a gate):** reviewers disagreed on recaps.
- The reviewer of chunk 1 labelled four abrupt-bucket filings N because the departure
  had been announced in an earlier 8-K and the filing only adds a separation or
  release agreement: X076, X088, X112, X253.
- The reviewer of chunk 3 labelled the same kind of recap Y, because §3.1 does not
  require the news to be new.
- Dropping those four filings gives abrupt precision 29/36 = 80.6 % [65.0, 90.2].
- The departure gate is affected the same way (X130, X202, X244).
- The pre-registered verdict stays FAIL.

## Other results (descriptive)

- **Departure class agreement** on the 119 sampled true departures was 91.6 %.
  Classifier abrupt vs hand label: 36 abrupt, 5 planned. Classifier planned: 3
  abrupt, 73 planned. Classifier unclear: 1 abrupt, 1 planned.
- **Buyback size** was within ±10 % of the hand value in 45/49 cases where both
  sides have a size (91.8 %). New-vs-increase agreed in 51/53.
- **Departure recall:** only 4 of the 40 random Item 5.02 filings were true CEO/CFO
  departures, and 2 of those 4 were found. That is 50 % [15, 85], which tells us
  little. A cruder figure: about 10 % prevalence among 5,024 cached Item 5.02 filings
  implies about 500 true departures, against about 410 true positives (455 × 0.90).
  That suggests recall around 80 %, with wide uncertainty.
- **Buyback recall:**
  - 38 of the 40 classified negatives were truly negative. The 2 misses give a miss
    rate of 5.0 % [1.4, 16.5].
  - In the 8.01/7.01 "repurchase" frame there are 272 positives and 792 negatives.
    That gives about 240 true positives against about 40 misses (range 11–131),
    so recall is about 86 % (65–96 %).

## Error types

**Departure false positives (6/60)**
- Role belongs to another entity, a subsidiary or the parent:
  - X049: Questar Gas filing; the CEO retiring is the parent's.
  - X063: Par Petroleum LLC CEO.
  - X245: AT&T Communications CEO.
  - The abrupt bucket also has X011 (Aspen Insurance subsidiary CEO). The subsidiary
    name overlaps the registrant's name tokens, which defeats the foreign-entity test.
- Follow-up filing for a departure announced earlier (separation or release
  agreement, or successor hire): X130, X202, X244, and in the abrupt bucket X076,
  X088, X112, X253.
- No departure at all, only compensation text (an employment agreement, deferred
  compensation, a severance policy): X232, X256, X233.

**Abrupt labels that hand review calls planned**
- Effective immediately, or on a date on or before acceptance, while a non-interim
  successor is named and the classifier missed the successor: X002, X080, X259.
- A retirement where an "abrupt" cue fired in surrounding boilerplate: X206.

**Buyback false positives (7/60)**
- A historical authorisation repeated in an investor deck, an earnings release or
  recast 10-K financial statements: X052, X099, X171, X228, X258.
- Only the amount remaining under an existing authorisation: X105.
- A shareholder (AGM) authorisation of a Dutch NV board, not a board authorisation:
  X144.

**Recall misses**
- Departures:
  - X032: general partner's CEO and CFO removed at the close of a merger. The wording
    is not a departure term the rule recognises.
  - X119: succession-plan step-down announced earlier, with the officer staying on as
    Executive Vice Chairman.
- Buybacks:
  - X074: a small share-count program (to keep Iberdrola at 81.5 %), with unusual
    phrasing.
  - X159: "$50M inclusive of amounts remaining" was read as an existing
    authorisation.

**Size errors (4/49)**
- An increase where the classifier took the new total, not the added amount: X040
  ($100M total vs $52.4M added) and X209 ($500M vs $381M added).
- A share count taken from the wrong clause: X101.
- An earnings release with several figures, where the $7B figure was taken instead
  of the $20B program: X106.

## Deviations from PREREG §3 (frozen in code)

- "Leave of absence" is not a departure.
- Hypothetical and benefit-plan sentences are skipped. These are severance, "Good
  Reason", "upon termination", "agrees to", "shall" and definitions.
- Sentences whose dates are all more than 180 days before acceptance are skipped.
- Name-based coreference links a departure sentence to a role stated earlier in the
  filing.
- Roles at another company, a subsidiary or a segment, and former roles, are dropped.
- `dep_prev_announced` is a descriptive flag only.
- Buyback mentions dated more than 45 days before acceptance, or marked as
  "previously", "recently" or "as announced", are excluded unless the text says new
  or replaces.
- Private repurchases from named holders, and extensions without an increase, are
  excluded.
- PIT shares older than 548 days are not used, so size is unknown.
- Only the 8-K and EX-99 documents are read; EX-10 and others are ignored.
- The buyback recall frame uses negatives only, as the orchestrator asked, rather
  than all "repurchase" filings.
- Reviewers were language-model agents, not humans.
