# Sentiment as a model input

**Status on December 25, 2026** — [Source checks](../results/sentiment-coverage-2026-12-25/README.md)
found no usable historical news pages in the tested account and incomplete
historical issuer evidence for filings. No sentiment features are enabled.
No sentiment model has been trained or evaluated.

## What the signal could address

[Tetlock, Saar-Tsechansky and Macskassy](https://www.columbia.edu/~pt2238/papers/TSM_More_Than_Words_JF_05_07.pdf)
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
