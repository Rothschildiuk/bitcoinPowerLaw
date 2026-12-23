# Data Sources

Read this file only when changing loaders, cache behavior, snapshot refreshes, or source-specific reliability logic. Runtime loaders live in `services/price_service.py`; checked-in snapshots live in `data/snapshots/`.

## Data Model
- Prepared frames expose `Close`, `AbsDays`, and `LogClose`.
- Runtime prefers checked-in snapshots to avoid page-load network fetches.
- Runtime cache lives under ignored `output/data_cache/` with adjacent `.meta.json` files and schema-version invalidation.
- Avoid broad searches in `data/snapshots/**`; inspect specific files only when snapshot contents matter.

## Sources
- Bitcoin price: GitHub CSV mirror; tail fallback order is `yfinance` `BTC-USD`, CoinGecko range API, then CoinCap history API. Each refresh re-reads the last 365 days from `yfinance`, because the newest row holds a mid-day price until its day closes; the fallbacks only fill missing days.
- Bitcoin volatility: derived from BTC/USD as 30-day rolling std of daily log returns times 100.
- Bitcoin market cap: BTC/USD multiplied by Blockchain.com `total-bitcoins` circulating supply.
- FX/metals/index/stock references: `yfinance` symbols `EURUSD=X`, `UAH=X`, `GC=F`, `SI=F`, `HG=F`, `TIO=F`, `ALI=F`, `CL=F`, `^GSPC`, `^IXIC`, `NVDA`, `AAPL`, `MSFT`, `AMZN`, `GOOGL`, `KO`, fallback `XAUUSD=X`. Each reference snapshot refresh re-reads the last 30 days (or back to the stalest daily column, at most 370 days) and merges cell by cell: fetched values win, stored values fill what the fetch lacks. FX rows appear for a day before stock, index and commodity closes do, so fetching only after the newest row would skip those closes. Stock columns are the exception: they are refetched from 2010 every time, because a split rescales all earlier closes.
- Monthly FRED references: `CSUSHPISA` (US housing), `APU000072610` (US average electricity price, USD per kWh), `CP0451EZ19M086NEST` (euro area HICP electricity index, 2015 = 100, EUR prices). Each reference snapshot refresh refetches their full history, because FRED publishes a month weeks after it ends and revises recent months.
- Miner revenue, Difficulty, Hashrate, Bitcoin circulating supply: Blockchain.com headerless CSV chart endpoints; each is retried up to 4 times because they often answer 502/503.
- Lightning nodes/capacity: `bitcoinvisuals.com/static/data/data_daily.csv`; only the two prepared series are stored, not the raw file.
- Liquid BTC/transactions: Liquid reserves API plus `liquid.net/api/getChartsData`.
- USDT supply: DeFiLlama stablecoin API, billions of circulating pegged USD for Tether, daily.

## Origins and Filters
- USDT supply origin: first DeFiLlama stablecoin API row `2017-11-29`.
- Lightning origin: first checked-in snapshot row `2018-01-19`.
- Liquid BTC origin: first checked-in row `2018-09-01`; Liquid transactions origin: `2018-09-24`.
- Difficulty/Hashrate raw early rows can be noisy; app analysis starts at `2010-01-01`.

## Maintenance
- App runtime uses checked-in snapshots by default (`POWERLAW_DATA_SOURCE=snapshot`) so page loads do not wait on external APIs. For local debugging, set `POWERLAW_DATA_SOURCE=auto` or `POWERLAW_DATA_SOURCE=live`.
- Refresh snapshots: `make update-data-snapshots` or `venv/bin/python scripts/update_data_snapshots.py`.
- Refresh model defaults: `make update-defaults`.
- Refresh both in the correct order: `make update-all-data`.
- GitHub Actions runs `.github/workflows/refresh-data.yml` at `00:17`, `06:17`, `12:17`, and `18:17` Europe/Vienna (GitHub may delay or drop runs) to refresh snapshots and recompute checked-in constants. It can also be started manually with `workflow_dispatch`. Snapshot refresh commits skip app version bumps and squash consecutive `Update daily data snapshots` commits before pushing.
- Each snapshot refreshes on its own. A source that errors, returns no rows, or would move a snapshot backwards (fewer rows, or an earlier last date) keeps the stored file and prints a `::warning::` annotation on the Actions run; the other snapshots still update.
- The sidebar `Last update` value comes from committed `data/snapshots/refresh_metadata.json`, not local file modification times. It is rewritten only when some snapshot content changed, so it marks the last data change and a run without new data commits nothing.
- Preview defaults: `venv/bin/python scripts/update_powerlaw_defaults.py --dry-run`.
- Default refresh rewrites PowerLaw `A/B` defaults in `core/constants.py`.
