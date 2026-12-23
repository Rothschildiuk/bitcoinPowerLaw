# Series Guide

Read this file only for series behavior, units, filters, mode support, or adding a new series. The canonical source of truth is `core/series_registry.py`.

## Registry Fields
Each series config owns its session keys, defaults, display label/unit, currency behavior, chart behavior, and optional analysis cutoff.

## Families
- Bitcoin network: Bitcoin, Miner revenue, Bitcoin market cap, Bitcoin volatility, Difficulty, Hashrate.
- Lightning: Lightning nodes, Lightning BTC.
- Liquid: Liquid BTC, Liquid transactions.
- Fiat money: USDT supply.

## Special Behavior
- Bitcoin is the only series with currency switching (`EUR`, `USD`, `CHF`, `UAH`, `OIL`, `US_POWER`, `EU_POWER`, `IRON`, `ALUMINUM`, `COPPER`, `US_HOUSING`, `SILVER`, `SP500`, `GOLD`, `NDAQ`, `NVDA`, `AAPL`, `MSFT`, `AMZN`, `GOOGL`, `KO`), grouped in the sidebar as Fiat, Commodities, Energy & housing, Indices, and Stocks.
- `US_POWER` quotes BTC in US kWh (BTC/USD divided by the US average price per kWh). `EU_POWER` quotes BTC/EUR divided by the euro area HICP electricity index, so it is an index ratio, not kWh.
- `NVDA`, `AAPL`, `MSFT`, `AMZN`, `GOOGL`, and `KO` quote BTC in shares of NVIDIA, Apple, Microsoft, Amazon, Alphabet, and Coca-Cola respectively (BTC/USD divided by the split-adjusted stock close in USD, without dividend adjustment), using the same calendar alignment as the index quotes. Alphabet uses Class A shares (`GOOGL`).
- Days before a quote unit has its first price are left out rather than backfilled (aluminum futures start in May 2014, iron ore in October 2010).
- Difficulty and Hashrate force log scale and start analysis at `2010-01-01`.
- Bitcoin volatility is PowerLaw-only, log scale, and derived from 30-day daily BTC/USD log-return volatility.
- Bitcoin market cap is PowerLaw-only, log scale, and derived from BTC/USD multiplied by circulating BTC supply.
- Lightning BTC and Liquid BTC display BTC units; Lightning nodes and Liquid transactions display raw units.

## Adding a Series
1. Add keys/defaults in `core/constants.py`.
2. Add metadata in `core/series_registry.py`.
3. Add loader/prep in `services/price_service.py`.
4. Wire raw/sidebar data in `app.py`.
5. Add focused tests for registry and loader behavior.

## Maintenance Direction
- Keep series-specific rules in the registry.
- Derive sidebar and chart behavior from the same config.
- Avoid spreading new series routing across hand-written `if/elif` branches.
- Use `make update-defaults` for checked-in PowerLaw defaults, then review the `core/constants.py` diff.
