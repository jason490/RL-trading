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
