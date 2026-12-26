# Earnings releases and issuer evidence · December 26, 2026

**Only one of four reviewed guidance pairs concerns the same fiscal
period.** All eight documents contain guidance or outlook language.
Each has some ticker and exchange evidence available by its assumed
cutoff. These are dated issuer observations. The link to the exact share
class in the Yahoo price series and first public release times remain
unverified. No text entered a model.

## Previous release and identity

We took all 14 original 8-Ks from 2017 Q4 for the same four issuers as
the [first pilot](../sentiment-coverage-2026-12-25/README.md). Four
reported Item 2.02 and included a unique EX-99.1 HTML exhibit. Each
issuer had one such release in each quarter. We checked the CIK,
accession, filing date and directory against the SEC master and original
index. A prior filing can support a later query only after its assumed
availability. A ticker mention by itself is insufficient.

| Company | Earlier release | Current release | Dated ticker and exchange evidence |
| --- | --- | --- | --- |
| Apple | Nov 2, 2017 | Feb 1, 2018 | [2016 10-K](https://www.sec.gov/Archives/edgar/data/320193/000162828016020309/a201610-k9242016.htm) and [2017 10-K](https://www.sec.gov/Archives/edgar/data/320193/000032019317000070/a10-k20179302017.htm) identify AAPL on Nasdaq |
| American Tower | Oct 31, 2017 | Feb 27, 2018 | [Earlier release](https://www.sec.gov/Archives/edgar/data/1053507/000105350717000054/pressreleaseq32017.htm) and [later release](https://www.sec.gov/Archives/edgar/data/1053507/000105350718000004/pressreleaseq42017.htm) identify NYSE and AMT |
| Amazon | Oct 26, 2017 | Feb 1, 2018 | [2017 10-K](https://www.sec.gov/Archives/edgar/data/1018724/000101872417000011/amzn-20161231x10k.htm) and both releases identify AMZN on Nasdaq |
| Air Products | Oct 26, 2017 | Jan 26, 2018 | Both releases identify NYSE and APD. The [2017 10-K](https://www.sec.gov/Archives/edgar/data/2969/000000296917000039/apd-10xkx30sep2017.htm) also qualified before the second release |

The [initial review](pairs.json) found evidence by seven of eight cutoffs.
Apple's earlier release became eligible November 6, 2017. Its annual report
became eligible November 7. We preserved the missing link and separately
checked the [preceding annual filing](earlier.json). That filing became
eligible October 28, 2016 and explicitly named the ticker and venue.
The [supplement](supplement.json) documents that observation. It assigns
no interval of continuous validity. American Tower's annual report
mentions AMT in subsidiary names. Its releases provide the explicit
exchange wording needed for this check.

## Why we cannot compare raw outlook numbers yet

The [phrase review](guidance.json) inspected one selected forecast topic
per company. The rules describe these eight exhibits only. They have
no independent accuracy estimate. Fiscal periods come from explicit
guidance phrases in the original documents.

| Company | Topic | Earlier forecast | Later forecast | Same period |
| --- | --- | --- | --- | --- |
| Apple | Revenue | FY2018 Q1 | FY2018 Q2 | No |
| American Tower | Annual outlook | FY2017 | FY2018 | No |
| Amazon | Net sales | 2017 Q4 | 2018 Q1 | No |
| Air Products | Adjusted EPS | FY2018 | FY2018 | Yes |

Even in the last case, the [second release](https://www.sec.gov/Archives/edgar/data/2969/000000296918000011/exhibit99131dec2017.htm)
discusses a tax benefit. Verify adjustments, definitions, currency,
units and share basis before treating a change as a comparable revision.
We calculated no earnings surprise, sentiment score or trading return.

## Timing sensitivity

We matched the training calendar by timestamp only. Starting after the
later filing and acceptance dates, wait for the indicated NYSE open,
then the completed daily bar and finally the next open. All dates below
are possible 2018 fills. The delays are assumptions for source review.

| Company | Two sessions | Three sessions | Five sessions |
| --- | --- | --- | --- |
| Apple | Feb 6 | Feb 7 | Feb 9 |
| American Tower | Mar 2 | Mar 5 | Mar 7 |
| Amazon | Feb 6 | Feb 7 | Feb 9 |
| Air Products | Jan 31 | Feb 1 | Feb 5 |

## Reproduction and retention

See [offline commands](../../docs/sentiment.md#paired-source-checks).
The [annual](annual.json), [previous quarter](previous.json) and
[earlier Apple](earlier.json) inventories retain 28 unique source hashes
and retrieval receipts. All 19,181,616 new bytes remain in the immutable
local SEC cache. We reused 16 original documents from the first pilot.
All reports reproduced offline. There were no duplicate downloads,
temporary archives, new Colab sessions or additional units. No performance
metrics, development evaluation, retired-test access or promotion.

Before a wider text study, establish a dated link between each issuer,
share class and the price provider. Measure coverage across the fixed
training panel including unresolved events. Keep language change separate
from numerical guidance revisions and distinguish a missing source from
a confirmed absence of news.

## Price source fields

The [original price inventory](price-fields.json) verifies the immutable
combined Yahoo snapshot and its 122 source parts. For each of the 22
stocks, all 1,239 retained source dates between January 2016 and
December 2, 2020 matched the normalized dates. The requests and
retained source records use ticker symbols. Neither the saved daily
rows nor the normalized bars include a permanent security identifier,
CIK or share-class identifier. This conclusion concerns our saved
files. It makes no claim about every Yahoo product.

Reproduce offline with
`PYTHONPATH=src .venv/bin/python scripts/audit_earnings_prices.py`.
The script checks all source hashes and field names without scoring
returns or fitting a model. Two runs matched. Only the small field
inventory was created. No new downloads, training or credits were used.

Keep issuer text disabled for historical modeling until independent
dated share-class evidence can support the price link. Continue model
diagnostics on the existing panel without adding unverified features.
