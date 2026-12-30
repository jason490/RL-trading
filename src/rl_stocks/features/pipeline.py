"""Composable wrapper around the current causal feature assembly."""

from rl_stocks.features.registry.assemble import FEATURE_SCHEMA, NAMES, assemble


class FeaturePipeline:
    """Stage the existing per-symbol assemble() families without schema changes."""

    schema = FEATURE_SCHEMA
    default_names = NAMES

    def __init__(self, weekly=False, zone_timeframes=(), zone_config=None,
                 trend_context="none", session_mode="none"):
        self.weekly = weekly
        self.zone_timeframes = tuple(zone_timeframes)
        self.zone_config = zone_config
        self.trend_context = trend_context
        self.session_mode = session_mode

    def transform(self, bars):
        return assemble(
            bars,
            weekly=self.weekly,
            zone_timeframes=self.zone_timeframes,
            zone_config=self.zone_config,
            trend_context=self.trend_context,
            session_mode=self.session_mode,
        )

    def prefix_invariant(self, bars):
        full, names = self.transform(bars)
        for end in range(1, len(bars) + 1):
            prefix, prefix_names = self.transform(bars[:end])
            if prefix_names != names:
                return False
            expected = [row for row in full if row["bar"] < end]
            if prefix != expected:
                return False
        return True
