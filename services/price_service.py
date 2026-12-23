import contextlib
import io
import json
import os
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from core.constants import (
    CURRENCY_ALUMINUM,
    CURRENCY_CHF,
    CURRENCY_COPPER,
    CURRENCY_DOLLAR,
    CURRENCY_EU_ELECTRICITY,
    CURRENCY_EURO,
    CURRENCY_GOLD,
    CURRENCY_IRON,
    CURRENCY_NDAQ,
    CURRENCY_NVDA,
    CURRENCY_AAPL,
    CURRENCY_MSFT,
    CURRENCY_AMZN,
    CURRENCY_GOOGL,
    CURRENCY_KO,
    CURRENCY_OIL,
    CURRENCY_SILVER,
    CURRENCY_SP500,
    CURRENCY_UAH,
    CURRENCY_US_ELECTRICITY,
    CURRENCY_US_HOUSING,
    GENESIS_DATE,
)

BTC_HISTORY_CSV_URL = "https://raw.githubusercontent.com/Habrador/Bitcoin-price-visualization/main/Bitcoin-price-USD.csv"
MINER_REVENUE_CSV_URL = (
    "https://api.blockchain.info/charts/miners-revenue"
    "?timespan=all&sampled=false&metadata=false&cors=true&format=csv"
)
BITCOIN_SUPPLY_CSV_URL = (
    "https://api.blockchain.info/charts/total-bitcoins"
    "?timespan=all&sampled=false&metadata=false&cors=true&format=csv"
)
DIFFICULTY_CSV_URL = (
    "https://api.blockchain.info/charts/difficulty"
    "?timespan=all&sampled=false&metadata=false&cors=true&format=csv"
)
HASHRATE_CSV_URL = (
    "https://api.blockchain.info/charts/hash-rate"
    "?timespan=all&sampled=false&metadata=false&cors=true&format=csv"
)
BITCOIN_VISUALS_DAILY_CSV_URL = "https://bitcoinvisuals.com/static/data/data_daily.csv"
LIQUID_RESERVES_URL = "https://liquid.network/api/v1/liquid/reserves"
LIQUID_RESERVES_MONTH_URL = "https://liquid.network/api/v1/liquid/reserves/month"
LIQUID_CHARTS_DATA_URL = "https://liquid.net/api/getChartsData"
FRED_CSV_URL_TEMPLATE = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
# Monthly FRED series in the reference frame: column name -> FRED series id.
# Euro area electricity is the HICP electricity sub-index (2015 = 100), priced in EUR.
FRED_REFERENCE_SERIES_IDS = {
    "USHOUSING": "CSUSHPISA",
    "USELECTRICITY": "APU000072610",
    "EUELECTRICITY": "CP0451EZ19M086NEST",
}
DEFILLAMA_USDT_STABLECOIN_URL = "https://stablecoins.llama.fi/stablecoin/1"
COINGECKO_BTC_SPOT_URL = (
    "https://api.coingecko.com/api/v3/simple/price"
    "?ids=bitcoin&vs_currencies=usd,eur,chf,uah,xau,xag&include_last_updated_at=true"
)
LIVE_SPOT_REFRESH_SECONDS = 60
# The newest stored closes were taken mid-day, so each refresh re-reads this many days.
BTC_CLOSE_REFRESH_WINDOW_DAYS = 365
# CoinGecko quotes BTC directly in these units, so the live point needs no stale FX rate.
LIVE_SPOT_QUOTE_CODES = {
    CURRENCY_DOLLAR: "usd",
    CURRENCY_EURO: "eur",
    CURRENCY_CHF: "chf",
    CURRENCY_UAH: "uah",
    CURRENCY_GOLD: "xau",
    CURRENCY_SILVER: "xag",
}
LOCAL_DATA_CACHE_DIR = Path("output/data_cache")
SNAPSHOT_DATA_DIR = Path("data/snapshots")
SNAPSHOT_REFRESH_METADATA_FILENAME = "refresh_metadata.json"
DATA_SOURCE_ENV_VAR = "POWERLAW_DATA_SOURCE"
DATA_SOURCE_MODES = {"auto", "snapshot", "live"}
DATA_LOAD_STATUS_SESSION_KEY = "data_load_status"
LOCAL_CACHE_SCHEMA_VERSION = 8
FAST_REFRESH_SECONDS = 3600
SLOW_REFRESH_SECONDS = 6 * 3600
REFERENCE_REFRESH_SECONDS = 12 * 3600
REFERENCE_REFRESH_WINDOW_DAYS = 30
# Stocks are refetched in full: a split rescales every earlier close, so a partial refresh
# would leave the older rows on the pre-split scale.
STOCK_HISTORY_START_DATE = "2010-01-01"
REFERENCE_REFRESH_MAX_LOOKBACK_DAYS = 370
REFERENCE_SERIES_COLUMNS = (
    "EURUSD",
    "USDCHF",
    "USDUAH",
    "XAUUSD",
    "XAGUSD",
    "COPPERUSD",
    "IRONOREUSD",
    "ALUMINUMUSD",
    "OILUSD",
    "USHOUSING",
    "SP500",
    "NDAQ",
    "USELECTRICITY",
    "EUELECTRICITY",
    "NVDA",
    "AAPL",
    "MSFT",
    "AMZN",
    "GOOGL",
    "KO",
)


@dataclass(frozen=True)
class DataFrameSourceAdapter:
    cache_key: str
    refresh_seconds: int
    fetch_fn: Callable[[], pd.DataFrame]
    validator_fn: Callable[[pd.DataFrame], bool] | None = None

    def load(self):
        return _load_or_refresh_dataframe_cache(
            self.cache_key,
            self.fetch_fn,
            min_check_interval_seconds=self.refresh_seconds,
            validator_fn=self.validator_fn,
        )


def normalize_data_source(source):
    normalized_source = str(source or "").strip().lower()
    if normalized_source not in DATA_SOURCE_MODES:
        raise ValueError(
            f"Unsupported source mode: {source!r}. "
            f"Use one of: {', '.join(sorted(DATA_SOURCE_MODES))}."
        )
    return normalized_source


def get_runtime_data_source(default="snapshot"):
    default = normalize_data_source(default)
    configured_source = os.getenv(DATA_SOURCE_ENV_VAR, default).strip()
    if not configured_source:
        return default
    return normalize_data_source(configured_source)


def _record_data_load_status(
    snapshot_key, *, configured_source, resolved_source, fallback_reason=None
):
    """Expose the source actually used by the current Streamlit session.

    Snapshot fallback is intentional for availability, but must not be invisible to
    someone interpreting a chart. The value is deliberately small and serializable
    so it can live safely in ``st.session_state``.
    """
    status = {
        "snapshot_key": snapshot_key,
        "configured_source": configured_source,
        "resolved_source": resolved_source,
        "snapshot_updated_at": get_snapshot_data_date(snapshot_key),
        "fallback_reason": str(fallback_reason) if fallback_reason else None,
    }
    st.session_state[DATA_LOAD_STATUS_SESSION_KEY] = status
    return status


def get_data_load_status():
    """Return the latest resolved source, or the configured mode before a load."""
    status = st.session_state.get(DATA_LOAD_STATUS_SESSION_KEY)
    if status:
        return dict(status)
    return {
        "configured_source": get_runtime_data_source(),
        "resolved_source": None,
        "snapshot_updated_at": get_snapshot_data_date(),
        "fallback_reason": None,
    }


def _ensure_local_data_cache_dir():
    LOCAL_DATA_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _ensure_snapshot_data_dir():
    SNAPSHOT_DATA_DIR.mkdir(parents=True, exist_ok=True)


def _get_cache_frame_path(cache_key):
    return LOCAL_DATA_CACHE_DIR / f"{cache_key}.csv"


def _get_cache_meta_path(cache_key):
    return LOCAL_DATA_CACHE_DIR / f"{cache_key}.meta.json"


def _get_snapshot_frame_path(snapshot_key):
    return SNAPSHOT_DATA_DIR / f"{snapshot_key}.csv"


def _get_snapshot_refresh_metadata_path():
    return SNAPSHOT_DATA_DIR / SNAPSHOT_REFRESH_METADATA_FILENAME


def _read_cache_meta(cache_key):
    meta_path = _get_cache_meta_path(cache_key)
    if not meta_path.exists():
        return {}

    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_cache_meta(cache_key, *, error_message=None, store_index=None):
    _ensure_local_data_cache_dir()
    meta_path = _get_cache_meta_path(cache_key)
    payload = {
        "version": LOCAL_CACHE_SCHEMA_VERSION,
        "checked_at": pd.Timestamp.now("UTC").tz_localize(None).isoformat(),
    }
    if store_index is not None:
        payload["store_index"] = bool(store_index)
    if error_message:
        payload["last_error"] = str(error_message)
    meta_path.write_text(json.dumps(payload), encoding="utf-8")


def _read_cached_dataframe(cache_key):
    frame_path = _get_cache_frame_path(cache_key)
    if not frame_path.exists():
        return None

    try:
        cached_df = pd.read_csv(frame_path)
    except Exception:
        return None

    cache_meta = _read_cache_meta(cache_key)
    if cache_meta.get("store_index") and "Date" in cached_df.columns:
        cached_df["Date"] = pd.to_datetime(cached_df["Date"], errors="coerce")
        cached_df = cached_df.dropna(subset=["Date"]).set_index("Date").sort_index()
    return cached_df


def _write_cached_dataframe(cache_key, data_df):
    if data_df is None or data_df.empty:
        return

    _ensure_local_data_cache_dir()
    frame_path = _get_cache_frame_path(cache_key)
    data_to_store = data_df.copy()
    store_index = not isinstance(data_to_store.index, pd.RangeIndex)
    if store_index:
        data_to_store.to_csv(frame_path, index_label="Date")
    else:
        data_to_store.to_csv(frame_path, index=False)
    _write_cache_meta(cache_key, store_index=store_index)


def _read_snapshot_dataframe(snapshot_key):
    frame_path = _get_snapshot_frame_path(snapshot_key)
    if not frame_path.exists():
        return None

    try:
        snapshot_df = pd.read_csv(frame_path)
    except Exception:
        return None

    if "Date" in snapshot_df.columns:
        snapshot_df["Date"] = pd.to_datetime(snapshot_df["Date"], errors="coerce")
        snapshot_df = snapshot_df.dropna(subset=["Date"]).set_index("Date").sort_index()
    return snapshot_df


def read_snapshot_dataframe(snapshot_key):
    return _read_snapshot_dataframe(snapshot_key)


def write_snapshot_dataframe(snapshot_key, data_df):
    """Write a snapshot CSV and report whether its contents actually changed."""
    if data_df is None or data_df.empty:
        return False

    _ensure_snapshot_data_dir()
    frame_path = _get_snapshot_frame_path(snapshot_key)
    if isinstance(data_df.index, pd.DatetimeIndex):
        csv_text = data_df.to_csv(index_label="Date")
    else:
        csv_text = data_df.to_csv(index=False)
    if frame_path.exists() and frame_path.read_text(encoding="utf-8") == csv_text:
        return False
    frame_path.write_text(csv_text, encoding="utf-8")
    return True


def _coerce_utc_timestamp(value):
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        return None
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return timestamp


def write_snapshot_refresh_metadata(refreshed_at=None):
    _ensure_snapshot_data_dir()
    refreshed_timestamp = _coerce_utc_timestamp(refreshed_at or pd.Timestamp.now("UTC"))
    if refreshed_timestamp is None:
        return

    metadata = {
        "refreshed_at_utc": refreshed_timestamp.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    _get_snapshot_refresh_metadata_path().write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )


def _read_snapshot_refresh_timestamp():
    metadata_path = _get_snapshot_refresh_metadata_path()
    if not metadata_path.exists():
        return None

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    refreshed_at = metadata.get("refreshed_at_utc")
    if not refreshed_at:
        return None
    return _coerce_utc_timestamp(refreshed_at)


def _format_snapshot_refresh_timestamp(timestamp):
    timestamp = _coerce_utc_timestamp(timestamp)
    if timestamp is None:
        return None
    return timestamp.strftime("%Y-%m-%d %H:%M UTC")


@st.cache_data(ttl=3600, show_spinner=False)
def get_snapshot_data_date(snapshot_key="prepared_price_data"):
    frame_path = _get_snapshot_frame_path(snapshot_key)
    if not frame_path.exists():
        return None

    snapshot_df = _read_snapshot_dataframe(snapshot_key)
    if snapshot_df is None or snapshot_df.empty:
        return None
    if not isinstance(snapshot_df.index, pd.DatetimeIndex):
        return None

    metadata_timestamp = _read_snapshot_refresh_timestamp()
    if metadata_timestamp is not None:
        return _format_snapshot_refresh_timestamp(metadata_timestamp)

    latest_snapshot_timestamp = pd.Timestamp.fromtimestamp(frame_path.stat().st_mtime, tz="UTC")
    if pd.isna(latest_snapshot_timestamp):
        return None
    return _format_snapshot_refresh_timestamp(latest_snapshot_timestamp)


def _is_cache_refresh_due(cache_key, min_check_interval_seconds):
    cache_meta = _read_cache_meta(cache_key)
    if int(cache_meta.get("version", 0)) != LOCAL_CACHE_SCHEMA_VERSION:
        return True
    checked_at = cache_meta.get("checked_at")
    if not checked_at:
        return True

    checked_ts = pd.to_datetime(checked_at, errors="coerce")
    if pd.isna(checked_ts):
        return True

    age_seconds = (
        pd.Timestamp.now("UTC").tz_localize(None) - checked_ts.tz_localize(None)
    ).total_seconds()
    return age_seconds >= float(min_check_interval_seconds)


def _is_cache_valid(cache_key, cached_df, validator_fn=None):
    if cached_df is None or cached_df.empty:
        return False

    cache_meta = _read_cache_meta(cache_key)
    if int(cache_meta.get("version", 0)) != LOCAL_CACHE_SCHEMA_VERSION:
        return False

    if validator_fn is not None:
        try:
            return bool(validator_fn(cached_df))
        except Exception:
            return False

    return True


def _load_or_refresh_dataframe_cache(
    cache_key,
    fetch_fn,
    *,
    min_check_interval_seconds,
    validator_fn=None,
):
    cached_df = _read_cached_dataframe(cache_key)
    has_valid_cache = _is_cache_valid(cache_key, cached_df, validator_fn=validator_fn)
    if has_valid_cache and not _is_cache_refresh_due(cache_key, min_check_interval_seconds):
        return cached_df

    try:
        fresh_df = fetch_fn()
    except Exception as exc:
        if has_valid_cache:
            _write_cache_meta(cache_key, error_message=exc)
            return cached_df
        raise

    if fresh_df is None or fresh_df.empty:
        if has_valid_cache:
            _write_cache_meta(cache_key, error_message="Empty refresh result")
            return cached_df
        return fresh_df

    _write_cached_dataframe(cache_key, fresh_df)
    return fresh_df


def _load_source_adapter(adapter):
    return adapter.load()


def _load_snapshot_or_live(snapshot_key, validator_fn, live_loader, *, source="auto"):
    source = normalize_data_source(source)

    snapshot_df = None
    if source in {"auto", "snapshot"}:
        snapshot_df = _read_snapshot_dataframe(snapshot_key)
        if snapshot_df is not None and validator_fn(snapshot_df):
            if source == "snapshot":
                _record_data_load_status(
                    snapshot_key,
                    configured_source=source,
                    resolved_source="snapshot",
                )
                return snapshot_df
            try:
                live_df = live_loader()
            except Exception as exc:
                _record_data_load_status(
                    snapshot_key,
                    configured_source=source,
                    resolved_source="snapshot",
                    fallback_reason=exc,
                )
                return snapshot_df
            if live_df is not None and validator_fn(live_df):
                _record_data_load_status(
                    snapshot_key,
                    configured_source=source,
                    resolved_source="live",
                )
                return live_df
            _record_data_load_status(
                snapshot_key,
                configured_source=source,
                resolved_source="snapshot",
                fallback_reason="Live source returned missing or invalid data.",
            )
            return snapshot_df
        if source == "snapshot":
            raise ValueError(f"Local snapshot is missing or invalid: {snapshot_key}")

    live_df = live_loader()
    _record_data_load_status(
        snapshot_key,
        configured_source=source,
        resolved_source="live",
    )
    return live_df


def _validate_reference_frame(data_df):
    return (
        isinstance(data_df, pd.DataFrame)
        and len(data_df) >= 100
        and set(REFERENCE_SERIES_COLUMNS).issubset(set(data_df.columns))
    )


def _validate_prepared_price_data(data_df):
    return (
        isinstance(data_df, pd.DataFrame)
        and len(data_df) >= 1000
        and "Close" in data_df.columns
        and data_df.index.min() <= pd.Timestamp("2011-01-01")
    )


def _validate_prepared_chart_data(data_df):
    return (
        isinstance(data_df, pd.DataFrame)
        and len(data_df) >= 100
        and "Close" in data_df.columns
        and "AbsDays" in data_df.columns
        and "LogClose" in data_df.columns
    )


def _validate_bitcoin_visuals_daily_data(data_df):
    return isinstance(data_df, pd.DataFrame) and len(data_df) >= 100 and "day" in data_df.columns


def _validate_prepared_liquid_btc_data(data_df):
    return (
        isinstance(data_df, pd.DataFrame)
        and len(data_df) >= 30
        and "Close" in data_df.columns
        and data_df.index.min() <= pd.Timestamp("2024-12-31")
    )


def _validate_prepared_liquid_transactions_data(data_df):
    return (
        isinstance(data_df, pd.DataFrame)
        and len(data_df) >= 100
        and "Close" in data_df.columns
        and data_df.index.min() <= pd.Timestamp("2019-01-31")
    )


def _validate_prepared_usdt_supply_data(data_df):
    return (
        isinstance(data_df, pd.DataFrame)
        and len(data_df) >= 300
        and "Close" in data_df.columns
        and data_df.index.min() <= pd.Timestamp("2017-12-01")
    )


def _refresh_btc_recent_closes(base_df):
    """Re-read the recent closes and append the days the frame does not have yet.

    A row stored while its day was still running holds a mid-day price, so appending only
    newer days would keep that price for good. Yahoo's daily closes replace stored values;
    the fallback APIs do not publish a daily close, so they only fill in missing days.
    """
    if base_df is None or base_df.empty:
        return base_df

    full_df = base_df.copy()
    full_df.index = pd.to_datetime(full_df.index)
    full_df = full_df.sort_index()

    latest_date = full_df.index.max()
    refresh_start = latest_date - pd.Timedelta(days=BTC_CLOSE_REFRESH_WINDOW_DAYS)
    recent_closes = _safe_download_close_series("BTC-USD", refresh_start.strftime("%Y-%m-%d"))
    if recent_closes.empty:
        tail_start = (latest_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        recent_closes = _safe_download_btc_tail_from_coingecko(tail_start)
        if recent_closes.empty:
            recent_closes = _safe_download_btc_tail_from_coincap(tail_start)
        recent_closes = recent_closes[~recent_closes.index.isin(full_df.index)]
    if recent_closes.empty:
        return full_df

    recent_df = recent_closes.to_frame(name="Close")
    recent_df.index.name = "Date"
    full_df = pd.concat([full_df[["Close"]], recent_df], axis=0)
    full_df = full_df[~full_df.index.duplicated(keep="last")].sort_index()
    return full_df


def _extract_close_series(download_df):
    if download_df is None or download_df.empty:
        return pd.Series(dtype=float)
    close_series = download_df["Close"]
    if isinstance(close_series, pd.DataFrame):
        close_series = close_series.iloc[:, 0]
    close_series = pd.to_numeric(close_series, errors="coerce").dropna()
    if close_series.empty:
        return pd.Series(dtype=float)
    close_series.index = pd.to_datetime(close_series.index).tz_localize(None)
    return close_series.astype(float)


def _normalize_chart_csv(data_df, value_column_name):
    if data_df is None or data_df.empty:
        return pd.DataFrame(columns=["Close", "AbsDays", "LogClose"])

    date_column = None
    for candidate in ("Date", "Timestamp", "date", "timestamp"):
        if candidate in data_df.columns:
            date_column = candidate
            break
    if date_column is None:
        date_column = data_df.columns[0]

    value_column = None
    for candidate in ("Value", "value", "Price", "price", "Close", "close"):
        if candidate in data_df.columns:
            value_column = candidate
            break
    if value_column is None:
        value_column = data_df.columns[-1]

    prepared_df = data_df[[date_column, value_column]].copy()
    prepared_df.columns = ["Date", value_column_name]
    prepared_df["Date"] = pd.to_datetime(prepared_df["Date"], errors="coerce")
    prepared_df[value_column_name] = pd.to_numeric(prepared_df[value_column_name], errors="coerce")
    prepared_df = prepared_df.dropna(subset=["Date", value_column_name])
    prepared_df = prepared_df.sort_values("Date").drop_duplicates(subset=["Date"], keep="last")
    prepared_df = prepared_df.set_index("Date")
    prepared_df = prepared_df[prepared_df[value_column_name] > 0]
    prepared_df["AbsDays"] = (prepared_df.index - GENESIS_DATE).days
    prepared_df["LogClose"] = np.log10(prepared_df[value_column_name])
    return prepared_df


def _read_csv_with_retry(source_url, *, retries=4, initial_backoff_seconds=5.0, **read_csv_kwargs):
    """pd.read_csv that waits out short outages (Blockchain.com often answers 502/503)."""
    for attempt in range(retries):
        try:
            return pd.read_csv(source_url, **read_csv_kwargs)
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(initial_backoff_seconds * 2**attempt)


def _build_normalized_csv_adapter(
    cache_key,
    source_url,
    *,
    refresh_seconds,
    validator_fn,
    value_column_name="Close",
    postprocess_fn=None,
    read_csv_kwargs=None,
):
    def fetch_frame():
        prepared_df = _normalize_chart_csv(
            _read_csv_with_retry(source_url, **(read_csv_kwargs or {})),
            value_column_name,
        )
        if callable(postprocess_fn):
            prepared_df = postprocess_fn(prepared_df)
        return prepared_df

    return DataFrameSourceAdapter(
        cache_key=cache_key,
        refresh_seconds=refresh_seconds,
        fetch_fn=fetch_frame,
        validator_fn=validator_fn,
    )


def _build_blockchain_chart_adapter(cache_key, source_url, postprocess_fn=None):
    return _build_normalized_csv_adapter(
        cache_key,
        source_url,
        refresh_seconds=SLOW_REFRESH_SECONDS,
        validator_fn=_validate_prepared_chart_data,
        postprocess_fn=postprocess_fn,
        read_csv_kwargs={"header": None, "names": ["Timestamp", "Value"]},
    )


def _normalize_prepared_close_frame(date_values, close_values):
    prepared_df = pd.DataFrame({"Date": date_values, "Close": close_values})
    prepared_df["Date"] = pd.to_datetime(prepared_df["Date"], errors="coerce")
    prepared_df["Close"] = pd.to_numeric(prepared_df["Close"], errors="coerce")
    prepared_df = prepared_df.dropna(subset=["Date", "Close"])
    prepared_df = prepared_df[prepared_df["Close"] > 0]
    prepared_df = prepared_df.sort_values("Date").drop_duplicates(subset=["Date"], keep="last")
    prepared_df = prepared_df.set_index("Date")
    prepared_df["AbsDays"] = (prepared_df.index - GENESIS_DATE).days
    prepared_df["LogClose"] = np.log10(prepared_df["Close"])
    return prepared_df


def _collapse_prepared_frame_to_daily_last(prepared_df):
    return _normalize_prepared_close_frame(
        prepared_df.index.normalize(),
        prepared_df["Close"].values,
    )


def _fetch_defillama_stablecoin_supply_billion_units(stablecoin_url):
    payload = _fetch_json_with_retry(stablecoin_url, retries=3, timeout=20)
    if not isinstance(payload, dict):
        raise ValueError("Unable to load DeFiLlama stablecoin supply history.")

    rows = payload.get("tokens")
    if not isinstance(rows, list) or len(rows) == 0:
        raise ValueError("DeFiLlama returned no stablecoin supply rows.")

    history_df = pd.DataFrame(rows)
    if "date" not in history_df.columns or "circulating" not in history_df.columns:
        raise ValueError("DeFiLlama stablecoin payload is missing required columns.")

    circulating_values = history_df["circulating"].apply(
        lambda value: value.get("peggedUSD") if isinstance(value, dict) else None
    )
    date_values = pd.to_datetime(history_df["date"], unit="s", utc=True).dt.tz_localize(None)
    prepared_df = _normalize_prepared_close_frame(
        date_values,
        pd.to_numeric(circulating_values, errors="coerce") / 1_000_000_000.0,
    )
    if prepared_df.empty:
        raise ValueError("DeFiLlama returned no usable stablecoin supply rows.")
    return prepared_df


def _fetch_fred_series(source_url, value_column_name):
    fred_df = pd.read_csv(source_url)
    if "observation_date" not in fred_df.columns or value_column_name not in fred_df.columns:
        raise ValueError(f"FRED payload is missing required columns for {value_column_name}.")

    values = pd.to_numeric(fred_df[value_column_name], errors="coerce")
    prepared_df = pd.DataFrame({"Date": fred_df["observation_date"], "Close": values})
    prepared_df["Date"] = pd.to_datetime(prepared_df["Date"], errors="coerce")
    prepared_df = prepared_df.dropna(subset=["Date", "Close"])
    prepared_df = prepared_df[prepared_df["Close"] > 0]
    prepared_df = prepared_df.sort_values("Date").drop_duplicates(subset=["Date"], keep="last")
    if prepared_df.empty:
        raise ValueError(f"FRED returned no usable rows for {value_column_name}.")
    return prepared_df.set_index("Date")["Close"].astype(float)


def _safe_download_close_series(symbol, start_date):
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            # Actual traded closes: split-adjusted, but not marked down for later dividends.
            downloaded_df = yf.download(
                symbol, start=start_date, progress=False, threads=False, auto_adjust=False
            )
    except Exception:
        return pd.Series(dtype=float)
    return _extract_close_series(downloaded_df)


def _fetch_json_with_retry(
    url,
    *,
    retries=3,
    timeout=15,
    initial_backoff_seconds=0.4,
    backoff_multiplier=2.0,
):
    headers = {"User-Agent": "PowerLaw/1.0"}
    last_exception = None
    for attempt in range(max(1, int(retries))):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            last_exception = exc
            if attempt == retries - 1:
                break
            sleep_seconds = initial_backoff_seconds * (backoff_multiplier**attempt)
            time.sleep(sleep_seconds)
    if last_exception is not None:
        return None
    return None


def _fetch_csv_with_retry(
    url,
    *,
    retries=3,
    timeout=20,
    initial_backoff_seconds=0.4,
    backoff_multiplier=2.0,
    extra_headers=None,
):
    headers = {"User-Agent": "PowerLaw/1.0"}
    if extra_headers:
        headers.update(extra_headers)
    for attempt in range(max(1, int(retries))):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload_text = response.read().decode("utf-8")
            return pd.read_csv(io.StringIO(payload_text))
        except Exception:
            if attempt == retries - 1:
                break
            sleep_seconds = initial_backoff_seconds * (backoff_multiplier**attempt)
            time.sleep(sleep_seconds)
    return pd.DataFrame()


def _safe_download_btc_tail_from_coingecko(start_date):
    start_ts = int(pd.Timestamp(start_date).timestamp())
    end_ts = int(pd.Timestamp.now("UTC").timestamp())
    url = (
        "https://api.coingecko.com/api/v3/coins/bitcoin/market_chart/range"
        f"?vs_currency=usd&from={start_ts}&to={end_ts}"
    )
    payload = _fetch_json_with_retry(url, retries=3, timeout=15)
    if payload is None:
        return pd.Series(dtype=float)

    prices = payload.get("prices", [])
    if not prices:
        return pd.Series(dtype=float)

    tail_df = pd.DataFrame(prices, columns=["ts_ms", "Close"])
    tail_df["Date"] = pd.to_datetime(tail_df["ts_ms"], unit="ms", utc=True).dt.tz_localize(None)
    # CoinGecko can return multiple points per day; keep daily close-like last point.
    tail_df = tail_df.sort_values("Date")
    tail_df["Day"] = tail_df["Date"].dt.normalize()
    daily_tail = tail_df.groupby("Day", as_index=True)["Close"].last()
    daily_tail.index = pd.to_datetime(daily_tail.index)
    daily_tail = pd.to_numeric(daily_tail, errors="coerce").dropna()
    return daily_tail.astype(float)


def _safe_download_btc_tail_from_coincap(start_date):
    start_ms = int(pd.Timestamp(start_date).timestamp() * 1000)
    end_ms = int(pd.Timestamp.now("UTC").timestamp() * 1000)
    url = (
        "https://api.coincap.io/v2/assets/bitcoin/history"
        f"?interval=d1&start={start_ms}&end={end_ms}"
    )
    payload = _fetch_json_with_retry(url, retries=3, timeout=15)
    if payload is None:
        return pd.Series(dtype=float)

    rows = payload.get("data", [])
    if not rows:
        return pd.Series(dtype=float)

    history_df = pd.DataFrame(rows)
    if "time" not in history_df.columns or "priceUsd" not in history_df.columns:
        return pd.Series(dtype=float)

    history_df["Date"] = pd.to_datetime(history_df["time"], unit="ms", utc=True).dt.tz_localize(
        None
    )
    history_df["Close"] = pd.to_numeric(history_df["priceUsd"], errors="coerce")
    history_df = history_df.dropna(subset=["Date", "Close"]).sort_values("Date")
    history_df["Day"] = history_df["Date"].dt.normalize()
    daily_tail = history_df.groupby("Day", as_index=True)["Close"].last()
    daily_tail.index = pd.to_datetime(daily_tail.index)
    return daily_tail.astype(float)


@st.cache_data(ttl=LIVE_SPOT_REFRESH_SECONDS, show_spinner=False)
def load_live_btc_spot_quote():
    """Current BTC spot quotes from CoinGecko, or None when the API is unavailable.

    Snapshots stay the source for every past day; this only feeds today's live point.
    """
    payload = _fetch_json_with_retry(COINGECKO_BTC_SPOT_URL, retries=1, timeout=5)
    quote = payload.get("bitcoin") if isinstance(payload, dict) else None
    if not isinstance(quote, dict):
        return None

    prices = {}
    for currency, quote_code in LIVE_SPOT_QUOTE_CODES.items():
        value = pd.to_numeric(quote.get(quote_code), errors="coerce")
        if pd.notna(value) and value > 0:
            prices[currency] = float(value)
    if CURRENCY_DOLLAR not in prices:
        return None

    updated_at = pd.to_datetime(quote.get("last_updated_at"), unit="s", utc=True, errors="coerce")
    if pd.isna(updated_at):
        updated_at = pd.Timestamp.now(tz="UTC")
    return {"prices": prices, "updated_at": updated_at.tz_localize(None)}


def resolve_live_btc_close(live_quote, selected_currency, close_usd, close_selected):
    """Today's live BTC close in ``selected_currency``.

    Units CoinGecko does not quote reuse the latest snapshot conversion factor.
    """
    if not live_quote:
        return None
    prices = live_quote["prices"]
    if selected_currency in prices:
        return prices[selected_currency]
    last_close_usd = float(close_usd.iloc[-1]) if len(close_usd) else float("nan")
    last_close_selected = float(close_selected.iloc[-1]) if len(close_selected) else float("nan")
    if not (last_close_usd > 0 and last_close_selected > 0):
        return None
    return prices[CURRENCY_DOLLAR] * last_close_selected / last_close_usd


def fetch_reference_series_frame(start_date):
    eur_usd = _safe_download_close_series("EURUSD=X", start_date)
    usd_chf = _safe_download_close_series("CHF=X", start_date)
    if usd_chf.empty:
        usd_chf = _safe_download_close_series("USDCHF=X", start_date)
    usd_uah = _safe_download_close_series("UAH=X", start_date)
    # GC=F is usually more stable than XAUUSD=X on hosted environments.
    xau_usd = _safe_download_close_series("GC=F", start_date)
    if xau_usd.empty:
        xau_usd = _safe_download_close_series("XAUUSD=X", start_date)
    xag_usd = _safe_download_close_series("SI=F", start_date)
    copper_usd = _safe_download_close_series("HG=F", start_date)
    iron_ore_usd = _safe_download_close_series("TIO=F", start_date)
    aluminum_usd = _safe_download_close_series("ALI=F", start_date)
    oil_usd = _safe_download_close_series("CL=F", start_date)
    fred_df = fetch_fred_reference_frame(start_date)
    sp500 = _safe_download_close_series("^GSPC", start_date)
    ndaq = _safe_download_close_series("^IXIC", start_date)
    nvda = _safe_download_close_series("NVDA", STOCK_HISTORY_START_DATE)
    aapl = _safe_download_close_series("AAPL", STOCK_HISTORY_START_DATE)
    msft = _safe_download_close_series("MSFT", STOCK_HISTORY_START_DATE)
    amzn = _safe_download_close_series("AMZN", STOCK_HISTORY_START_DATE)
    googl = _safe_download_close_series("GOOGL", STOCK_HISTORY_START_DATE)
    ko = _safe_download_close_series("KO", STOCK_HISTORY_START_DATE)

    return pd.concat(
        [
            eur_usd.rename("EURUSD"),
            usd_chf.rename("USDCHF"),
            usd_uah.rename("USDUAH"),
            xau_usd.rename("XAUUSD"),
            xag_usd.rename("XAGUSD"),
            copper_usd.rename("COPPERUSD"),
            iron_ore_usd.rename("IRONOREUSD"),
            aluminum_usd.rename("ALUMINUMUSD"),
            oil_usd.rename("OILUSD"),
            fred_df["USHOUSING"],
            sp500.rename("SP500"),
            ndaq.rename("NDAQ"),
            fred_df["USELECTRICITY"],
            fred_df["EUELECTRICITY"],
            nvda.rename("NVDA"),
            aapl.rename("AAPL"),
            msft.rename("MSFT"),
            amzn.rename("AMZN"),
            googl.rename("GOOGL"),
            ko.rename("KO"),
        ],
        axis=1,
    ).sort_index()


def fetch_fred_reference_frame(start_date):
    """Every monthly FRED reference column from ``start_date`` on."""
    columns = []
    for column_name, series_id in FRED_REFERENCE_SERIES_IDS.items():
        values = _fetch_fred_series(FRED_CSV_URL_TEMPLATE.format(series_id=series_id), series_id)
        columns.append(values[values.index >= pd.Timestamp(start_date)].rename(column_name))
    return pd.concat(columns, axis=1).sort_index()


def _refresh_fred_reference_columns(reference_df):
    """Replace the monthly FRED columns with their full published history.

    FRED publishes a month weeks after it ends and revises recent months, so a
    daily tail fetch that starts after the last stored day never picks them up.
    """
    try:
        fred_df = fetch_fred_reference_frame(str(reference_df.index.min().date()))
    except Exception:
        return reference_df
    if fred_df is None or fred_df.empty:
        return reference_df

    refreshed_columns = [column for column in fred_df.columns if fred_df[column].notna().any()]
    merged_df = reference_df.drop(columns=refreshed_columns, errors="ignore").join(
        fred_df[refreshed_columns], how="outer"
    )
    return merged_df[list(REFERENCE_SERIES_COLUMNS)].sort_index()


def build_incremental_reference_series_snapshot(start_date="2010-01-01"):
    snapshot_df = _read_snapshot_dataframe("reference_series")
    daily_columns = [
        column for column in REFERENCE_SERIES_COLUMNS if column not in FRED_REFERENCE_SERIES_IDS
    ]
    if (
        snapshot_df is None
        or len(snapshot_df) < 100
        or not set(daily_columns).issubset(snapshot_df.columns)
    ):
        return fetch_reference_series_frame(start_date)

    # A snapshot written before a FRED column existed gets it from the FRED refresh below.
    snapshot_df = snapshot_df.reindex(columns=list(REFERENCE_SERIES_COLUMNS))
    latest_snapshot_date = snapshot_df.index.max()
    if pd.isna(latest_snapshot_date):
        return fetch_reference_series_frame(start_date)

    tail_start = _resolve_reference_refresh_start(snapshot_df, daily_columns)
    try:
        tail_df = fetch_reference_series_frame(tail_start.strftime("%Y-%m-%d"))
    except Exception:
        return _refresh_fred_reference_columns(snapshot_df)

    if tail_df is None or tail_df.empty:
        return _refresh_fred_reference_columns(snapshot_df)

    merged_df = merge_reference_frames(tail_df, snapshot_df)
    if not _validate_reference_frame(merged_df):
        merged_df = snapshot_df
    return _refresh_fred_reference_columns(merged_df)


def _resolve_reference_refresh_start(snapshot_df, daily_columns):
    """Pick where the daily re-fetch starts.

    FX trades almost around the clock, so the newest row usually holds only FX
    while stock, index and commodity closes for that day arrive later. Starting
    after the newest row would skip those closes forever, so the fetch re-reads a
    recent window and reaches back to the stalest daily column (bounded).
    """
    latest_snapshot_date = pd.Timestamp(snapshot_df.index.max()).normalize()
    last_valid_dates = [
        snapshot_df[column].last_valid_index()
        for column in daily_columns
        if column in snapshot_df.columns
    ]
    last_valid_dates = [pd.Timestamp(date) for date in last_valid_dates if date is not None]
    stalest_date = min(last_valid_dates, default=latest_snapshot_date).normalize()
    window_start = latest_snapshot_date - pd.Timedelta(days=REFERENCE_REFRESH_WINDOW_DAYS)
    earliest_start = latest_snapshot_date - pd.Timedelta(days=REFERENCE_REFRESH_MAX_LOOKBACK_DAYS)
    return max(min(window_start, stalest_date), earliest_start)


def merge_reference_frames(preferred_df, fallback_df):
    """Combine two reference frames cell by cell: preferred values win, gaps fall back."""
    preferred_df = preferred_df[~preferred_df.index.duplicated(keep="last")]
    fallback_df = fallback_df[~fallback_df.index.duplicated(keep="last")]
    merged_df = preferred_df.combine_first(fallback_df)
    return merged_df.reindex(columns=list(REFERENCE_SERIES_COLUMNS)).sort_index()


@st.cache_data(ttl=3600, show_spinner=False)
def load_reference_series(start_date, source="auto"):
    def fetch_reference_frame():
        return fetch_reference_series_frame(start_date)

    reference_df = _load_snapshot_or_live(
        "reference_series",
        _validate_reference_frame,
        lambda: _load_source_adapter(
            DataFrameSourceAdapter(
                cache_key="reference_series",
                refresh_seconds=REFERENCE_REFRESH_SECONDS,
                fetch_fn=fetch_reference_frame,
                validator_fn=_validate_reference_frame,
            )
        ),
        source=source,
    )
    reference_df = reference_df.copy()
    if "Date" in reference_df.columns:
        reference_df["Date"] = pd.to_datetime(reference_df["Date"], errors="coerce")
        reference_df = reference_df.dropna(subset=["Date"]).set_index("Date").sort_index()
    elif not isinstance(reference_df.index, pd.DatetimeIndex):
        reference_df.index = pd.to_datetime(reference_df.index, errors="coerce")
        reference_df = reference_df[~reference_df.index.isna()].sort_index()

    eur_usd = (
        pd.to_numeric(reference_df["EURUSD"], errors="coerce").dropna()
        if "EURUSD" in reference_df.columns
        else pd.Series(dtype=float)
    )
    usd_chf = (
        pd.to_numeric(reference_df["USDCHF"], errors="coerce").dropna()
        if "USDCHF" in reference_df.columns
        else pd.Series(dtype=float)
    )
    xau_usd = (
        pd.to_numeric(reference_df["XAUUSD"], errors="coerce").dropna()
        if "XAUUSD" in reference_df.columns
        else pd.Series(dtype=float)
    )
    xag_usd = (
        pd.to_numeric(reference_df["XAGUSD"], errors="coerce").dropna()
        if "XAGUSD" in reference_df.columns
        else pd.Series(dtype=float)
    )
    copper_usd = (
        pd.to_numeric(reference_df["COPPERUSD"], errors="coerce").dropna()
        if "COPPERUSD" in reference_df.columns
        else pd.Series(dtype=float)
    )
    iron_ore_usd = (
        pd.to_numeric(reference_df["IRONOREUSD"], errors="coerce").dropna()
        if "IRONOREUSD" in reference_df.columns
        else pd.Series(dtype=float)
    )
    aluminum_usd = (
        pd.to_numeric(reference_df["ALUMINUMUSD"], errors="coerce").dropna()
        if "ALUMINUMUSD" in reference_df.columns
        else pd.Series(dtype=float)
    )
    oil_usd = (
        pd.to_numeric(reference_df["OILUSD"], errors="coerce").dropna()
        if "OILUSD" in reference_df.columns
        else pd.Series(dtype=float)
    )
    us_housing = (
        pd.to_numeric(reference_df["USHOUSING"], errors="coerce").dropna()
        if "USHOUSING" in reference_df.columns
        else pd.Series(dtype=float)
    )
    sp500 = (
        pd.to_numeric(reference_df["SP500"], errors="coerce").dropna()
        if "SP500" in reference_df.columns
        else pd.Series(dtype=float)
    )
    ndaq = (
        pd.to_numeric(reference_df["NDAQ"], errors="coerce").dropna()
        if "NDAQ" in reference_df.columns
        else pd.Series(dtype=float)
    )
    usd_uah = (
        pd.to_numeric(reference_df["USDUAH"], errors="coerce").dropna()
        if "USDUAH" in reference_df.columns
        else pd.Series(dtype=float)
    )
    us_electricity = (
        pd.to_numeric(reference_df["USELECTRICITY"], errors="coerce").dropna()
        if "USELECTRICITY" in reference_df.columns
        else pd.Series(dtype=float)
    )
    eu_electricity = (
        pd.to_numeric(reference_df["EUELECTRICITY"], errors="coerce").dropna()
        if "EUELECTRICITY" in reference_df.columns
        else pd.Series(dtype=float)
    )
    nvda = (
        pd.to_numeric(reference_df["NVDA"], errors="coerce").dropna()
        if "NVDA" in reference_df.columns
        else pd.Series(dtype=float)
    )
    nvda.index = pd.to_datetime(nvda.index)
    aapl = (
        pd.to_numeric(reference_df["AAPL"], errors="coerce").dropna()
        if "AAPL" in reference_df.columns
        else pd.Series(dtype=float)
    )
    aapl.index = pd.to_datetime(aapl.index)
    msft = (
        pd.to_numeric(reference_df["MSFT"], errors="coerce").dropna()
        if "MSFT" in reference_df.columns
        else pd.Series(dtype=float)
    )
    msft.index = pd.to_datetime(msft.index)
    amzn = (
        pd.to_numeric(reference_df["AMZN"], errors="coerce").dropna()
        if "AMZN" in reference_df.columns
        else pd.Series(dtype=float)
    )
    amzn.index = pd.to_datetime(amzn.index)
    googl = (
        pd.to_numeric(reference_df["GOOGL"], errors="coerce").dropna()
        if "GOOGL" in reference_df.columns
        else pd.Series(dtype=float)
    )
    googl.index = pd.to_datetime(googl.index)
    ko = (
        pd.to_numeric(reference_df["KO"], errors="coerce").dropna()
        if "KO" in reference_df.columns
        else pd.Series(dtype=float)
    )
    ko.index = pd.to_datetime(ko.index)
    eur_usd.index = pd.to_datetime(eur_usd.index)
    usd_chf.index = pd.to_datetime(usd_chf.index)
    usd_uah.index = pd.to_datetime(usd_uah.index)
    xau_usd.index = pd.to_datetime(xau_usd.index)
    xag_usd.index = pd.to_datetime(xag_usd.index)
    copper_usd.index = pd.to_datetime(copper_usd.index)
    iron_ore_usd.index = pd.to_datetime(iron_ore_usd.index)
    aluminum_usd.index = pd.to_datetime(aluminum_usd.index)
    oil_usd.index = pd.to_datetime(oil_usd.index)
    us_housing.index = pd.to_datetime(us_housing.index)
    sp500.index = pd.to_datetime(sp500.index)
    ndaq.index = pd.to_datetime(ndaq.index)
    us_electricity.index = pd.to_datetime(us_electricity.index)
    eu_electricity.index = pd.to_datetime(eu_electricity.index)
    return (
        eur_usd,
        usd_chf,
        usd_uah,
        xau_usd,
        xag_usd,
        copper_usd,
        iron_ore_usd,
        aluminum_usd,
        oil_usd,
        us_housing,
        sp500,
        ndaq,
        us_electricity,
        eu_electricity,
        nvda,
        aapl,
        msft,
        amzn,
        googl,
        ko,
    )


def build_currency_close_series(raw_df, selected_currency, source="auto"):
    close_usd = raw_df["Close"].astype(float)
    if selected_currency == CURRENCY_DOLLAR:
        return close_usd

    start_date = str(raw_df.index.min().date())
    reference_series = load_reference_series(start_date, source=source)
    eur_usd = reference_series[0] if len(reference_series) > 0 else pd.Series(dtype=float)
    if len(reference_series) >= 12:
        usd_chf = reference_series[1]
        usd_uah = reference_series[2]
        xau_usd = reference_series[3]
        xag_usd = reference_series[4]
        copper_usd = reference_series[5]
        iron_ore_usd = reference_series[6]
        aluminum_usd = reference_series[7]
        oil_usd = reference_series[8]
        us_housing = reference_series[9]
        sp500 = reference_series[10]
        ndaq = reference_series[11]
    else:
        usd_chf = pd.Series(dtype=float)
        usd_uah = reference_series[1] if len(reference_series) > 1 else pd.Series(dtype=float)
        xau_usd = reference_series[2] if len(reference_series) > 2 else pd.Series(dtype=float)
        xag_usd = reference_series[3] if len(reference_series) > 3 else pd.Series(dtype=float)
        copper_usd = reference_series[4] if len(reference_series) > 4 else pd.Series(dtype=float)
        iron_ore_usd = reference_series[5] if len(reference_series) > 5 else pd.Series(dtype=float)
        aluminum_usd = reference_series[6] if len(reference_series) > 6 else pd.Series(dtype=float)
        oil_usd = reference_series[7] if len(reference_series) > 7 else pd.Series(dtype=float)
        us_housing = reference_series[8] if len(reference_series) > 8 else pd.Series(dtype=float)
        sp500 = reference_series[9] if len(reference_series) > 9 else pd.Series(dtype=float)
        ndaq = reference_series[10] if len(reference_series) > 10 else pd.Series(dtype=float)
    us_electricity = reference_series[12] if len(reference_series) > 12 else pd.Series(dtype=float)
    eu_electricity = reference_series[13] if len(reference_series) > 13 else pd.Series(dtype=float)

    nvda = reference_series[14] if len(reference_series) > 14 else pd.Series(dtype=float)
    aapl = reference_series[15] if len(reference_series) > 15 else pd.Series(dtype=float)
    msft = reference_series[16] if len(reference_series) > 16 else pd.Series(dtype=float)
    amzn = reference_series[17] if len(reference_series) > 17 else pd.Series(dtype=float)
    googl = reference_series[18] if len(reference_series) > 18 else pd.Series(dtype=float)
    ko = reference_series[19] if len(reference_series) > 19 else pd.Series(dtype=float)

    def align_reference_to_close(reference_series):
        reference_series = pd.to_numeric(reference_series, errors="coerce").dropna()
        reference_series.index = pd.to_datetime(reference_series.index)
        close_index = pd.to_datetime(close_usd.index)
        aligned_index = reference_series.index.union(close_index).sort_values()
        return (
            reference_series.reindex(aligned_index)
            .interpolate("time")
            .ffill()
            # Days before the first quote stay empty: a made-up constant price there would
            # be fitted as real history.
            .reindex(close_index)
        )

    if selected_currency == CURRENCY_EURO and not eur_usd.empty:
        eur_usd_aligned = align_reference_to_close(eur_usd)
        return close_usd / eur_usd_aligned

    if selected_currency == CURRENCY_CHF and not usd_chf.empty:
        usd_chf_aligned = align_reference_to_close(usd_chf)
        return close_usd * usd_chf_aligned

    if selected_currency == CURRENCY_UAH and not usd_uah.empty:
        usd_uah_aligned = align_reference_to_close(usd_uah)
        return close_usd * usd_uah_aligned

    if selected_currency == CURRENCY_GOLD and not xau_usd.empty:
        xau_usd_aligned = align_reference_to_close(xau_usd)
        return close_usd / xau_usd_aligned

    if selected_currency == CURRENCY_SILVER and not xag_usd.empty:
        xag_usd_aligned = align_reference_to_close(xag_usd)
        return close_usd / xag_usd_aligned

    if selected_currency == CURRENCY_COPPER and not copper_usd.empty:
        copper_usd_aligned = align_reference_to_close(copper_usd)
        return close_usd / copper_usd_aligned

    if selected_currency == CURRENCY_IRON and not iron_ore_usd.empty:
        iron_ore_usd_aligned = align_reference_to_close(iron_ore_usd)
        return close_usd / iron_ore_usd_aligned

    if selected_currency == CURRENCY_ALUMINUM and not aluminum_usd.empty:
        aluminum_usd_aligned = align_reference_to_close(aluminum_usd)
        return close_usd / aluminum_usd_aligned

    if selected_currency == CURRENCY_OIL and not oil_usd.empty:
        oil_usd_aligned = align_reference_to_close(oil_usd)
        return close_usd / oil_usd_aligned

    if selected_currency == CURRENCY_US_ELECTRICITY and not us_electricity.empty:
        return close_usd / align_reference_to_close(us_electricity)

    if (
        selected_currency == CURRENCY_EU_ELECTRICITY
        and not eu_electricity.empty
        and not eur_usd.empty
    ):
        close_eur = close_usd / align_reference_to_close(eur_usd)
        return close_eur / align_reference_to_close(eu_electricity)

    if selected_currency == CURRENCY_US_HOUSING and not us_housing.empty:
        us_housing_aligned = align_reference_to_close(us_housing)
        return close_usd / us_housing_aligned

    if selected_currency == CURRENCY_SP500 and not sp500.empty:
        sp500_aligned = align_reference_to_close(sp500)
        return close_usd / sp500_aligned

    if selected_currency == CURRENCY_NVDA:
        nvda = nvda[nvda > 0]
        if nvda.empty:
            raise ValueError("NVIDIA price history is unavailable in the reference snapshot.")
        return close_usd / align_reference_to_close(nvda)

    if selected_currency == CURRENCY_AAPL:
        aapl = aapl[aapl > 0]
        if aapl.empty:
            raise ValueError("Apple price history is unavailable in the reference snapshot.")
        return close_usd / align_reference_to_close(aapl)

    if selected_currency == CURRENCY_MSFT:
        msft = msft[msft > 0]
        if msft.empty:
            raise ValueError("Microsoft price history is unavailable in the reference snapshot.")
        return close_usd / align_reference_to_close(msft)

    if selected_currency == CURRENCY_AMZN:
        amzn = amzn[amzn > 0]
        if amzn.empty:
            raise ValueError("Amazon price history is unavailable in the reference snapshot.")
        return close_usd / align_reference_to_close(amzn)

    if selected_currency == CURRENCY_GOOGL:
        googl = googl[googl > 0]
        if googl.empty:
            raise ValueError("Alphabet price history is unavailable in the reference snapshot.")
        return close_usd / align_reference_to_close(googl)

    if selected_currency == CURRENCY_KO:
        ko = ko[ko > 0]
        if ko.empty:
            raise ValueError("Coca-Cola price history is unavailable in the reference snapshot.")
        return close_usd / align_reference_to_close(ko)

    if selected_currency == CURRENCY_NDAQ and not ndaq.empty:
        ndaq_aligned = align_reference_to_close(ndaq)
        return close_usd / ndaq_aligned

    return close_usd


@st.cache_data(ttl=3600, show_spinner=False)
def build_prepared_bitcoin_volatility_data(raw_df, rolling_window_days=30):
    close_series = pd.to_numeric(raw_df["Close"], errors="coerce").dropna()
    close_series = close_series[close_series > 0].sort_index()
    log_returns = np.log(close_series / close_series.shift(1))
    volatility = log_returns.rolling(int(rolling_window_days)).std() * 100.0
    return _normalize_prepared_close_frame(volatility.index, volatility.values)


@st.cache_data(ttl=3600, show_spinner=False)
def build_prepared_bitcoin_market_cap_data(price_df, supply_df):
    price_values = pd.to_numeric(price_df["Close"], errors="coerce").dropna()
    price_values = price_values[price_values > 0].sort_index()
    supply_values = pd.to_numeric(supply_df["Close"], errors="coerce").dropna()
    supply_values = supply_values[supply_values > 0].sort_index()
    aligned_index = supply_values.index.union(price_values.index).sort_values()
    aligned_supply = (
        supply_values.reindex(aligned_index).interpolate("time").ffill().reindex(price_values.index)
    )
    market_cap_values = price_values * aligned_supply
    return _normalize_prepared_close_frame(market_cap_values.index, market_cap_values.values)


@st.cache_data(ttl=3600, show_spinner=False)
def load_prepared_price_data(price_history_url=BTC_HISTORY_CSV_URL, source="auto"):
    def fetch_price_data():
        full_df = pd.read_csv(price_history_url)
        full_df["Date"] = pd.to_datetime(full_df["Date"])
        full_df = full_df.set_index("Date")
        full_df = full_df.rename(columns={"Price": "Close"})
        full_df["Close"] = pd.to_numeric(full_df["Close"], errors="coerce")
        full_df = full_df.dropna(subset=["Close"]).sort_index()
        full_df = _refresh_btc_recent_closes(full_df)
        full_df = full_df[full_df["Close"] > 0]
        full_df["AbsDays"] = (full_df.index - GENESIS_DATE).days
        full_df["LogClose"] = np.log10(full_df["Close"])
        return full_df

    if source == "auto":
        snapshot_df = _read_snapshot_dataframe("prepared_price_data")
        if snapshot_df is not None and _validate_prepared_price_data(snapshot_df):
            merged_df = _refresh_btc_recent_closes(snapshot_df[["Close"]].copy())
            merged_df = merged_df[merged_df["Close"] > 0]
            merged_df["AbsDays"] = (merged_df.index - GENESIS_DATE).days
            merged_df["LogClose"] = np.log10(merged_df["Close"])
            return merged_df

    return _load_snapshot_or_live(
        "prepared_price_data",
        _validate_prepared_price_data,
        lambda: _load_source_adapter(
            DataFrameSourceAdapter(
                cache_key="prepared_price_data",
                refresh_seconds=FAST_REFRESH_SECONDS,
                fetch_fn=fetch_price_data,
                validator_fn=_validate_prepared_price_data,
            )
        ),
        source=source,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def load_prepared_miner_revenue_data(revenue_history_url=MINER_REVENUE_CSV_URL, source="auto"):
    return _load_snapshot_or_live(
        "prepared_miner_revenue_data",
        _validate_prepared_chart_data,
        lambda: _load_source_adapter(
            _build_blockchain_chart_adapter("prepared_miner_revenue_data", revenue_history_url)
        ),
        source=source,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def load_prepared_bitcoin_supply_data(supply_history_url=BITCOIN_SUPPLY_CSV_URL, source="auto"):
    return _load_snapshot_or_live(
        "prepared_bitcoin_supply_data",
        _validate_prepared_chart_data,
        lambda: _load_source_adapter(
            _build_blockchain_chart_adapter(
                "prepared_bitcoin_supply_data",
                supply_history_url,
                postprocess_fn=_collapse_prepared_frame_to_daily_last,
            )
        ),
        source=source,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def load_prepared_difficulty_data(difficulty_history_url=DIFFICULTY_CSV_URL, source="auto"):
    return _load_snapshot_or_live(
        "prepared_difficulty_data",
        _validate_prepared_chart_data,
        lambda: _load_source_adapter(
            _build_blockchain_chart_adapter("prepared_difficulty_data", difficulty_history_url)
        ),
        source=source,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def load_prepared_hashrate_data(hashrate_history_url=HASHRATE_CSV_URL, source="auto"):
    return _load_snapshot_or_live(
        "prepared_hashrate_data",
        _validate_prepared_chart_data,
        lambda: _load_source_adapter(
            _build_blockchain_chart_adapter("prepared_hashrate_data", hashrate_history_url)
        ),
        source=source,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def load_prepared_usdt_supply_data(
    stablecoin_url=DEFILLAMA_USDT_STABLECOIN_URL,
    source="auto",
):
    return _load_snapshot_or_live(
        "prepared_usdt_supply_data",
        _validate_prepared_usdt_supply_data,
        lambda: _load_source_adapter(
            DataFrameSourceAdapter(
                cache_key="prepared_usdt_supply_data",
                refresh_seconds=REFERENCE_REFRESH_SECONDS,
                fetch_fn=lambda: _fetch_defillama_stablecoin_supply_billion_units(stablecoin_url),
                validator_fn=_validate_prepared_usdt_supply_data,
            )
        ),
        source=source,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def load_bitcoin_visuals_daily_data(data_url=BITCOIN_VISUALS_DAILY_CSV_URL, source="auto"):
    def fetch_daily_data():
        data_df = _fetch_csv_with_retry(data_url)
        if data_df.empty:
            raise ValueError("Unable to load Bitcoin Visuals daily data.")
        return data_df

    return _load_snapshot_or_live(
        "bitcoin_visuals_daily_data",
        _validate_bitcoin_visuals_daily_data,
        lambda: _load_source_adapter(
            DataFrameSourceAdapter(
                cache_key="bitcoin_visuals_daily_data",
                refresh_seconds=SLOW_REFRESH_SECONDS,
                fetch_fn=fetch_daily_data,
                validator_fn=_validate_bitcoin_visuals_daily_data,
            )
        ),
        source=source,
    )


def _load_prepared_lightning_series(
    value_column_name, data_url=BITCOIN_VISUALS_DAILY_CSV_URL, *, source="auto"
):
    daily_df = load_bitcoin_visuals_daily_data(data_url, source=source)
    if "day" not in daily_df.columns or value_column_name not in daily_df.columns:
        raise ValueError(f"Missing required columns for Lightning series: day, {value_column_name}")

    series_df = daily_df[["day", value_column_name]].copy()
    series_df.columns = ["Date", "Close"]
    return _normalize_chart_csv(series_df, "Close")


@st.cache_data(ttl=3600, show_spinner=False)
def load_prepared_lightning_nodes_data(
    lightning_data_url=BITCOIN_VISUALS_DAILY_CSV_URL, source="auto"
):
    return _load_snapshot_or_live(
        "prepared_lightning_nodes_data",
        _validate_prepared_chart_data,
        lambda: _load_prepared_lightning_series(
            "nodes_with_channels", lightning_data_url, source=source
        ),
        source=source,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def load_prepared_lightning_capacity_data(
    lightning_data_url=BITCOIN_VISUALS_DAILY_CSV_URL, source="auto"
):
    return _load_snapshot_or_live(
        "prepared_lightning_capacity_data",
        _validate_prepared_chart_data,
        lambda: _load_prepared_lightning_series(
            "capacity_total", lightning_data_url, source=source
        ),
        source=source,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def load_prepared_liquid_btc_data(
    liquid_reserves_month_url=LIQUID_RESERVES_MONTH_URL,
    liquid_reserves_url=LIQUID_RESERVES_URL,
    source="auto",
):
    def fetch_liquid_btc_data():
        month_payload = _fetch_json_with_retry(liquid_reserves_month_url)
        if not isinstance(month_payload, list) or len(month_payload) == 0:
            raise ValueError("Unable to load Liquid monthly reserve history.")

        month_df = pd.DataFrame(month_payload)
        if "date" not in month_df.columns or "amount" not in month_df.columns:
            raise ValueError("Liquid monthly reserve payload is missing required columns.")

        month_df = month_df[["date", "amount"]].copy()
        month_df.columns = ["Date", "Sats"]
        month_df["Date"] = pd.to_datetime(month_df["Date"], errors="coerce")
        month_df["Sats"] = pd.to_numeric(month_df["Sats"], errors="coerce")
        month_df = month_df.dropna(subset=["Date", "Sats"])
        month_df["Close"] = month_df["Sats"] / 1e8

        reserves_payload = _fetch_json_with_retry(liquid_reserves_url)
        if isinstance(reserves_payload, dict) and "amount" in reserves_payload:
            current_btc = float(
                pd.to_numeric(reserves_payload.get("amount"), errors="coerce") / 1e8
            )
            if current_btc > 0:
                month_df = pd.concat(
                    [
                        month_df,
                        pd.DataFrame(
                            {
                                "Date": [pd.Timestamp.now("UTC").tz_localize(None).normalize()],
                                "Sats": [current_btc * 1e8],
                                "Close": [current_btc],
                            }
                        ),
                    ],
                    ignore_index=True,
                )

        points_df = month_df[["Date", "Close"]].copy()
        prepared_df = _normalize_chart_csv(points_df, "Close")
        if prepared_df.empty:
            raise ValueError("Liquid BTC reserve series is empty after normalization.")

        last_known_day = prepared_df.index.max().normalize()
        utc_today = pd.Timestamp.now("UTC").tz_localize(None).normalize()
        full_daily_index = pd.date_range(
            prepared_df.index.min().normalize(), max(last_known_day, utc_today), freq="D"
        )

        daily_df = prepared_df[["Close"]].copy()
        daily_df.index = daily_df.index.normalize()
        daily_df = daily_df[~daily_df.index.duplicated(keep="last")]
        daily_df = daily_df.reindex(full_daily_index).ffill().dropna()

        daily_df["AbsDays"] = (daily_df.index - GENESIS_DATE).days
        daily_df["LogClose"] = np.log10(daily_df["Close"])
        return daily_df

    return _load_snapshot_or_live(
        "prepared_liquid_btc_data",
        _validate_prepared_liquid_btc_data,
        lambda: _load_source_adapter(
            DataFrameSourceAdapter(
                cache_key="prepared_liquid_btc_data",
                refresh_seconds=SLOW_REFRESH_SECONDS,
                fetch_fn=fetch_liquid_btc_data,
                validator_fn=_validate_prepared_liquid_btc_data,
            )
        ),
        source=source,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def load_prepared_liquid_transactions_data(
    liquid_charts_data_url=LIQUID_CHARTS_DATA_URL, source="auto"
):
    def fetch_liquid_transactions_data():
        payload = _fetch_json_with_retry(liquid_charts_data_url)
        if not isinstance(payload, dict) or "data" not in payload:
            raise ValueError("Unable to load Liquid charts data.")

        charts_data = payload["data"]
        weekly_transactions = charts_data.get("Weekly Transactions")
        if not isinstance(weekly_transactions, list) or len(weekly_transactions) == 0:
            raise ValueError("Liquid weekly transactions payload is missing data.")

        transactions_df = pd.DataFrame(weekly_transactions)
        if "Start Time" not in transactions_df.columns or "TX Total" not in transactions_df.columns:
            raise ValueError("Liquid weekly transactions payload is missing required columns.")

        transactions_df = transactions_df[["Start Time", "TX Total"]].copy()
        transactions_df.columns = ["Date", "Close"]
        return _normalize_chart_csv(transactions_df, "Close")

    return _load_snapshot_or_live(
        "prepared_liquid_transactions_data",
        _validate_prepared_liquid_transactions_data,
        lambda: _load_source_adapter(
            DataFrameSourceAdapter(
                cache_key="prepared_liquid_transactions_data",
                refresh_seconds=SLOW_REFRESH_SECONDS,
                fetch_fn=fetch_liquid_transactions_data,
                validator_fn=_validate_prepared_liquid_transactions_data,
            )
        ),
        source=source,
    )
