# Sentiment source check · December 25, 2026

**No sentiment input admitted.** The [Alpaca probe](alpaca.json) returned
zero articles and no next-page tokens for all 14 requests. Five covered
the 26-symbol panel by year from 2016 through December 2, 2020. Nine used
January 2018, March 2020 and November 2020, querying AAPL, SPY and the
unfiltered feed separately. Requests completed without an authentication
error. Empty responses leave coverage unresolved. They cannot establish
a lack of news, the cause of the result or an account entitlement.

The [SEC index audit](sec.json) found 1,588 original Form 8-K entries
for 21 of 22 current stock issuer candidates across 20 cached quarterly
master indexes. Exactly 100 of 110 stock-year combinations had a match.
Counts exclude amendments and stop at December 2, 2020. ETF filings were
outside this corporate-event check.

| Year | Candidate filings |
| --- | ---: |
| 2016 | 335 |
| 2017 | 314 |
| 2018 | 281 |
| 2019 | 324 |
| 2020 through Dec 2 | 334 |

DIS lacked matches in 2016–2018, LIN in 2016–2017 and XOM in all five
years. The [earlier identity audit](../filing-source-review-2026-10-24/README.md#three-document-level-historical-issuer-matches)
found an older XOM issuer identifier on a specific filing. Backdating
today's ticker map would misstate coverage. These are candidate counts
only. No release text, filing items or publication times were verified.

See [sentiment research](../../docs/sentiment.md) for sources, timing and
the proposed comparison. No model was fitted, no trading results changed
and no Colab session was allocated. The two compact receipts retain hashes
and counts. No article bodies, secrets or temporary downloads were saved.

## Earnings exhibit pilot

A follow-up [document audit](earnings.json) reviewed all 12 original
8-K filings in 2018 Q1 for the first four candidate tickers alphabetically.
Four reported Item 2.02 and linked an EX-99.1 HTML exhibit. All four
exhibits contained results and financial language. Only three mentioned
the ticker. The eight other filings illustrate why counting all 8-Ks
would mislabel earnings events.

| SEC exhibit | 8-Ks checked | EDGAR acceptance as displayed | Assumed availability in UTC | Ticker mentioned |
| --- | ---: | --- | --- | --- |
| [AAPL](https://www.sec.gov/Archives/edgar/data/320193/000032019318000005/a8-kexhibit991q12018123020.htm) | 2 | Feb 1, 2018 at 16:30:17 | Feb 5 at 14:30 | No |
| [AMT](https://www.sec.gov/Archives/edgar/data/1053507/000105350718000004/pressreleaseq42017.htm) | 6 | Feb 27, 2018 at 07:05:13 | Mar 1 at 14:30 | Yes |
| [AMZN](https://www.sec.gov/Archives/edgar/data/1018724/000101872418000002/amzn-20171231xex991.htm) | 1 | Feb 1, 2018 at 16:15:34 | Feb 5 at 14:30 | Yes |
| [APD](https://www.sec.gov/Archives/edgar/data/2969/000000296918000011/exhibit99131dec2017.htm) | 3 | Jan 26, 2018 at 08:31:48 | Jan 30 at 14:30 | Yes |

The six clock mentions found in the exhibits all concerned conference
calls, webcasts or replay availability. The [SEC describes a variable
publication delay](https://www.sec.gov/about/webmaster-frequently-asked-questions).
Exact first-publication times remain unknown. The assumed dates use the
second NYSE open strictly after both filing and acceptance dates. That
convention could support a delayed-information study after identity
verification. It cannot establish immediate availability.

The filing indexes matched master CIKs, accessions, form and filing dates.
Ticker mentions alone cannot establish historical share-class continuity.
No scores or features were generated. We retained 16 unique source documents
(3,269,932 bytes) and private acquisition receipts locally. Offline replay
reproduced the compact audit. There were no duplicate downloads to clean up.
No new model fitting, return evaluation or Colab session occurred.

## First feasible trade

On December 26 we matched only timestamps from the four original exhibits
to the [study calendar](../../configs/experiments/holding_horizon.json).
Under the assumed two-session filing delay, the first eligible daily
decision falls at 21:15 UTC and the next open at 14:30 UTC on the dates
below. All dates are in 2018. This is a timing illustration using candidate
issuer links. Actual first publication remains unknown.

| Candidate | Acceptance date | First daily decision | First trade |
| --- | --- | --- | --- |
| AAPL | Feb 1 | Feb 5 | Feb 6 |
| AMT | Feb 27 | Mar 1 | Mar 2 |
| AMZN | Feb 1 | Feb 5 | Feb 6 |
| APD | Jan 26 | Jan 30 | Jan 31 |

To reproduce, load the protocol's `dataset` with `read_dataset` and select
`training_window(dataset, original_panel_only=True)`. For each case with
an exhibit in [the source audit](earnings.json), find the candidate symbol's
first bar with `available_time` at or after the reconstructed exhibit
`available_time`, comparing timezone-aware instants. Read the following
bar's `open_time`. This check used no returns, fitted no model and observed
no sentiment effect. See the [proposed study](../../docs/sentiment.md#can-the-model-act-before-the-information-loses-value).
