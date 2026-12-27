# Can the saved Alpaca data establish historical share class?

**No.** The [field inventory](alpaca-fields.json) covers the same 22
stocks as the [Yahoo audit](../earnings-identity-2026-12-26/price-fields.json).
It found 26,545 daily bars between January 1, 2016 and December 2, 2020.
Twenty-one stocks had 1,239 dates each. LIN had 526. Matching symbol
strings or counts cannot establish a continuous share-class identity.

The saved SIP response rows contain symbol, timestamp, OHLC prices,
volume, trade count and VWAP. The normalized data adds timing and
provenance fields. Neither representation includes a permanent
security identifier linking the share class to the filing issuer.
These findings apply to this cache only. No claim follows about other
Alpaca products. First publication remains unverified separately.

Run `python scripts/audit_alpaca_identity.py` with the project environment
and the original [Alpaca snapshot](../universe-expansion-2026-10-17/alpaca-audit.json)
present. The script verifies the original receipts and 70 component
hashes. It checks date and symbol alignment between raw and normalized
rows, then inventories field names. Two local runs agreed. The audit
used no new requests or compute units. It examined no returns and
enabled no news or earnings features.
