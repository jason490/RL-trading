# Sentiment as a model input

**Status on December 27, 2026** — The [news probe](../results/sentiment-coverage-2026-12-25/README.md)
returned no articles. The [paired SEC review](../results/earnings-identity-2026-12-26/README.md)
found ticker and exchange evidence available by the assumed decision
cutoffs for eight releases. Only one of four guidance comparisons
concerned the same period. First publication and continuous share-class
links to the price series remain unverified. No sentiment features are
enabled and no sentiment model has been trained.

## What the signal could address

[Tetlock, Saar-Tsechansky and Macskassy](https://business.columbia.edu/sites/default/files-efs/pubfiles/3096/More_Than_Words_tetlock.pdf)
found a brief stock-price response to negative company news, especially
stories about fundamentals. [Von Beschwitz, Keim and Massa](https://academic.oup.com/raps/article-abstract/10/1/122/5555424)
found that automated news analysis accelerated price and volume reactions.
These studies motivate testing a short-lived feature. They do not establish
that a daily model can capture excess returns at the next open.

The current simulator observes completed data and executes at the next open.
A release after the decision cutoff is excluded from that decision. Even
an earlier story cannot allow a new order at tomorrow's open to earn the
preceding close-to-open gap. To affect that exposure the model must already
hold a position. A compulsory exit can still prevent participation. Study
returns after the first feasible fill, including costs.

## Can the model act before the information loses value?

The [December 26 horizon study](../results/holding-horizon-2026-12-26/README.md)
shows why forecast accuracy alone is insufficient. The ten-session model
improved squared error by 1.62% against its historical benchmark and
requested long on every decision. A useful sentiment feature would need
to change some decisions and improve realized net results across seeds.
Record how often the highest forecast changes, how often that leads to a
different request, and which fills and costs actually change.

The [pilot timing check](../results/sentiment-coverage-2026-12-25/README.md#first-feasible-trade)
puts several days between EDGAR acceptance and execution under our delayed
filing convention. Start with the change in a company's guidance language
relative to its previous release. Test whether that information persists
after the first feasible open. For example, a company may still describe
sales positively while scaling back its growth expectations. Compare
issuer-specific changes with the tone level and track whether prior text
is missing. A cold start cannot be treated as unchanged guidance.

## Candidate data and timing

- [Alpaca news](https://docs.alpaca.markets/us/reference/news-3) exposes
  creation and update times. Keep immutable versions, feed and issuer tags.
  A later correction must never supply earlier text. Do not infer historical
  availability from a present-day snapshot. Deduplicate revisions, repeated
  releases and syndicated stories. Record missing coverage separately from a
  known session with no new story.
- For SEC data, inspect [Form 8-K Item 2.02](https://www.sec.gov/files/form8-k.pdf)
  and original earnings-release exhibits. The quarterly master records
  only identify candidates. Verify issuer and share-class continuity,
  accession, original text, release time and dissemination lag. Exclude
  amendments as replacements for the original event. The fiscal period
  and filing date alone cannot establish an intraday decision cutoff.
- A present-day language model may encode later events. Prefer a frozen,
  historically available financial vocabulary or a text model fitted solely
  on earlier documents. Validate the scoring method independently of returns.
  Keep issuer text and credentials private.

## Proposed comparison after coverage verification

Freeze the text source, allowable versions, coverage requirements, deduplication,
lag and scoring method before any return study. Start with company earnings and
guidance. Compare identical models using prices alone, prices plus event counts
and availability masks, then those same inputs plus signed tone and change
from the issuer's earlier releases. This separates the presence of news from
its meaning. Never convert an indicator directly into a position.

Use the [research protocol](research-loop.md#research-goal), identical symbols,
chronological splits, costs and seeds 11, 23 and 37. Keep ETFs separate as a
control when no direct issuer text exists. Compare net return, stock and ETF
excess, drawdown, turnover and net short P&L with matched holding. Keep
decliners reporting-only. Do not select a threshold from the retired test.
Require independent prospective confirmation before any promotion.

## Reproducing coverage checks

The SEC command reads verified local archives. The Alpaca command uses the
installed SDK, project credentials and shared historical GET pacing. It requests
14 first pages without full content or retries. A first page tests availability
only. Use a new destination for a later observation.

```bash
PYTHONPATH=src .venv/bin/python scripts/audit_sentiment_coverage.py sec --output artifacts/sentiment/sec.json
PYTHONPATH=src .venv/bin/python scripts/audit_sentiment_coverage.py alpaca --output artifacts/sentiment/alpaca.json
```

## Verifying original earnings exhibits

The [first document audit](../results/sentiment-coverage-2026-12-25/README.md#earnings-exhibit-pilot)
uses a fixed pilot of 12 filings across four stocks in 2018 Q1.
Run the following from the repository root with the retained SEC master
archive, original HTML documents and receipts.

```bash
PYTHONPATH=src .venv/bin/python scripts/audit_earnings_sources.py
```

The default is offline. It checks the original coverage digest and master
archive, then verifies every source receipt, document checksum and filing
identity. The initial collection used `--collect` with the existing SEC
identity, serialized requests, the shared HTML cache and no automatic
retries. Collection is disabled once the report exists.

Review only original 8-K forms in the filing directory of the specified
registrant. Identify Item 2.02 and require a unique EX-99.1 HTML link under
the same accession for exhibit review. Other naming conventions and non-HTML
exhibits need separate source review. Parse clock mentions as diagnostics
only. Report those with call, webcast or replay language in the preceding
90 characters. A stock symbol in the text is a clue for human review.

Record raw acceptance and retrieval timestamps separately. The existing
[availability convention](../src/rl_stocks/data/providers/sec/lineage.py)
uses the second NYSE open strictly after both source dates. Label this
as reconstructed availability. Any future model study must first verify
the historical listing and issuer mapping, restrict decisions to times
after availability, and test sensitivity to additional publication delay.
The pilot contains too few observations to estimate a trading effect.


## Paired source checks

From the repository root with the immutable master indexes, SEC HTML
receipts and original price dataset available locally, run the following
offline checks. Repeating them requires byte-identical results.

```bash
export PYTHONPATH=src
.venv/bin/python scripts/audit_earnings_sources.py
.venv/bin/python scripts/audit_earnings_sources.py --previous
.venv/bin/python scripts/audit_earnings_identity.py
.venv/bin/python scripts/audit_earnings_identity.py --earlier
.venv/bin/python scripts/review_earnings_pairs.py
```

The previous quarter includes all 14 original 8-K filings from 2017 Q4
for the same four issuers. The annual check uses one original 2017
10-K per issuer and follows the sequence-one primary HTML link from the
verified filing index. The earlier check uses 2016 only for the prior
event left unresolved in the first comparison. All collection runs are
closed. Local replay requires no credentials or network access.

[Pair checks](../src/rl_stocks/data/providers/sec/earnings_pairs.py)
require distinct original documents with the same symbol and CIK.
Use explicit exchange and ticker wording in the release or an available
common-stock statement in the annual report. Ignore later evidence
at earlier decision times. Conflicting exchanges require review.
The first two-session cutoff and the three- and five-session delays
are checked against actual daily decision and next-open timestamps.

Guidance topics and phrase patterns were reviewed on this small sample.
A match identifies a period for manual review. Require the same fiscal
period, metric definition and accounting basis for numerical revisions.
Keep textual tone change separate. Documented issuer observations do
not prove a continuous [security history](historical-universe.md#required-evidence).

The [price field audit](../results/earnings-identity-2026-12-26/README.md#price-source-fields)
checked the original Yahoo source parts and normalized rows. Both rely on
ticker strings. Use independent dated security identifiers and historical
aliases before merging filing observations with those price histories.

## Alternative price identity check

The [December 27 Alpaca inventory](../results/earnings-identity-2026-12-27/README.md)
checked the original 22 stock symbols against saved SIP responses.
The cached files cannot link SEC issuers to historical share classes.
Keep the independent price mapping and publication checks open before
modeling text. Run `python scripts/audit_alpaca_identity.py` offline.
