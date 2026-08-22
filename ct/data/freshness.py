"""Is the stored market data current enough to be believed?

Extracted from the collector's `--healthcheck` because that check answered the
wrong question for nineteen days. It proved the process could import and reach
the database — which it said so in its own comment, honestly — while the feed
behind it was dead and `qd-collector` reported `healthy` the entire time. A
check that cannot fail for the reason you care about is not a weak check, it is
a misleading one.

It lives in its own module rather than inside `collector.py` because a decision
embedded in an entrypoint is a decision nobody can test, and this one now has
more than one caller.

**One arithmetic, not two.** `bars_behind` is the single implementation of "how
far behind is this?", and `SymbolHealth.age_bars` delegates to it. The codebase
already carries that rule for `data_age_bars`, whose comment explains why: the
risk engine's STALE_DATA gate and the health report must not be able to hold
different opinions about whether it is safe to trade. A healthcheck with its own
subtly different staleness maths would be a third opinion.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

from ct.data.integrity import IntegrityConfig, bars_behind


@dataclass(frozen=True)
class FreshnessReport:
    """What the healthcheck saw. `describe()` is what an operator reads at 3am."""

    checked: int
    stale: tuple[str, ...]
    missing: tuple[str, ...]

    @property
    def ok(self) -> bool:
        # `checked > 0` is load-bearing: an empty mapping means the check never
        # looked at anything, and "I examined nothing and found no problems" is
        # the exact shape of the failure this module exists to end.
        return self.checked > 0 and not self.stale and not self.missing

    def describe(self) -> str:
        if self.checked == 0:
            return "checked nothing — no symbols or timeframes configured"
        parts = []
        if self.missing:
            parts.append(f"no candles for {', '.join(self.missing)}")
        if self.stale:
            parts.append(f"stale: {'; '.join(self.stale)}")
        if not parts:
            return f"fresh: {self.checked} pair(s) current"
        return " | ".join(parts)


def assess_freshness(
    latest: Mapping[tuple[str, str], datetime | None],
    *,
    now: datetime,
    max_stale_bars: int | None = None,
) -> FreshnessReport:
    """Judge every tracked (symbol, timeframe) pair against the stale ceiling.

    Deliberately strict — **one stale pair fails the whole check**, matching
    `MarketDataCollector.tradeable_symbols`, which refuses a symbol unless every
    timeframe is healthy. A strategy reading 4h while the 1h regime feed is dead
    is trading on half a picture, and the conservative reading is the only safe
    one when the question is whether to risk money.

    The 1h feed is what makes this useful in practice: with `max_stale_bars=2`
    it fails about four hours after ingestion stops, rather than the four days a
    1d-only check would take.
    """
    ceiling = (IntegrityConfig().max_stale_bars if max_stale_bars is None
               else max_stale_bars)
    stale: list[str] = []
    missing: list[str] = []
    for (symbol, timeframe), newest in latest.items():
        name = f"{symbol} {timeframe}"
        if newest is None:
            missing.append(name)
            continue
        age = bars_behind(newest, timeframe, now)
        if age > ceiling:
            stale.append(f"{name} ({age} intervals behind)")
    return FreshnessReport(checked=len(latest),
                           stale=tuple(sorted(stale)),
                           missing=tuple(sorted(missing)))


async def check_freshness(
    latest_ts: Callable[[str, str], Awaitable[datetime | None]],
    symbols: Sequence[str],
    timeframes: Sequence[str],
    *,
    now: datetime,
    max_stale_bars: int | None = None,
) -> FreshnessReport:
    """Ask storage for the newest bar of every pair, then judge the lot.

    `latest_ts` is injected — `CandleRepository.latest_ts` in production, a
    plain function in tests — for the same reason `Watcher` and `Fetcher` are:
    the logic worth testing should not need a database to exercise.
    """
    latest: dict[tuple[str, str], datetime | None] = {}
    for symbol in symbols:
        for timeframe in timeframes:
            latest[(symbol, timeframe)] = await latest_ts(symbol, timeframe)
    return assess_freshness(latest, now=now, max_stale_bars=max_stale_bars)


__all__ = ["FreshnessReport", "assess_freshness", "bars_behind", "check_freshness"]
