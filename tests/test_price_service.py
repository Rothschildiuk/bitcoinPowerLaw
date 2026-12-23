import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from services import price_service


class _FakeHttpResponse:
    def __init__(self, payload_bytes):
        self._payload_bytes = payload_bytes

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self):
        return self._payload_bytes


class TestPriceService(unittest.TestCase):
    def setUp(self):
        self._temp_dir = TemporaryDirectory()
        self._cache_dir = Path(self._temp_dir.name)
        self._snapshot_dir = self._cache_dir / "snapshots"
        self._cache_patch = patch.object(price_service, "LOCAL_DATA_CACHE_DIR", self._cache_dir)
        self._snapshot_patch = patch.object(price_service, "SNAPSHOT_DATA_DIR", self._snapshot_dir)
        self._cache_patch.start()
        self._snapshot_patch.start()

    def tearDown(self):
        self._cache_patch.stop()
        self._snapshot_patch.stop()
        self._temp_dir.cleanup()

    def _make_valid_prepared_price_snapshot(self, last_date="2020-01-02", last_close=7100.0):
        date_index = pd.date_range(end=pd.Timestamp(last_date), periods=5000, freq="D")
        close_values = pd.Series(range(len(date_index)), index=date_index, dtype=float) + 1.0
        close_values.iloc[-1] = float(last_close)
        snapshot_df = pd.DataFrame({"Close": close_values}, index=date_index)
        snapshot_df["AbsDays"] = (snapshot_df.index - price_service.GENESIS_DATE).days
        snapshot_df["LogClose"] = np.log10(snapshot_df["Close"])
        return snapshot_df

    def _make_valid_reference_snapshot(self, last_date="2024-01-02"):
        date_index = pd.date_range(end=pd.Timestamp(last_date), periods=120, freq="D")
        return pd.DataFrame(
            {
                column: np.arange(len(date_index), dtype=float) + index + 1.0
                for index, column in enumerate(price_service.REFERENCE_SERIES_COLUMNS)
            },
            index=date_index,
        )

    def test_build_prepared_bitcoin_volatility_data_uses_daily_log_returns(self):
        date_index = pd.date_range("2024-01-01", periods=6, freq="D")
        close_values = [100.0, 110.0, 99.0, 118.8, 95.04, 123.552]
        price_df = pd.DataFrame({"Close": close_values}, index=date_index)

        result = price_service.build_prepared_bitcoin_volatility_data(
            price_df,
            rolling_window_days=3,
        )

        expected_returns = np.log(pd.Series(close_values, index=date_index).pct_change() + 1.0)
        expected_volatility = expected_returns.rolling(3).std() * 100.0
        expected_volatility = expected_volatility.dropna()

        self.assertListEqual(
            result.index.strftime("%Y-%m-%d").tolist(),
            expected_volatility.index.strftime("%Y-%m-%d").tolist(),
        )
        np.testing.assert_allclose(result["Close"].values, expected_volatility.values)
        np.testing.assert_allclose(result["LogClose"].values, np.log10(result["Close"].values))

    def test_build_prepared_bitcoin_market_cap_data_multiplies_price_by_aligned_supply(self):
        price_dates = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])
        price_df = pd.DataFrame({"Close": [40_000.0, 42_000.0, 41_000.0]}, index=price_dates)
        supply_df = pd.DataFrame(
            {"Close": [19_000_000.0, 19_000_200.0]},
            index=pd.to_datetime(["2024-01-01", "2024-01-03"]),
        )

        result = price_service.build_prepared_bitcoin_market_cap_data(price_df, supply_df)

        expected_supply = np.array([19_000_000.0, 19_000_100.0, 19_000_200.0])
        expected_market_cap = np.array([40_000.0, 42_000.0, 41_000.0]) * expected_supply
        np.testing.assert_allclose(result["Close"].values, expected_market_cap)
        np.testing.assert_allclose(result["LogClose"].values, np.log10(expected_market_cap))

    def test_load_or_refresh_dataframe_cache_uses_fresh_local_snapshot(self):
        cached_df = pd.DataFrame(
            {"Close": [100.0]},
            index=pd.to_datetime(["2024-01-01"]),
        )

        price_service._write_cached_dataframe("sample", cached_df)

        result = price_service._load_or_refresh_dataframe_cache(
            "sample",
            lambda: self.fail("fetch_fn should not run when cache is fresh"),
            min_check_interval_seconds=3600,
        )

        self.assertListEqual(result["Close"].tolist(), [100.0])

    def test_load_or_refresh_dataframe_cache_returns_stale_snapshot_on_refresh_error(self):
        cached_df = pd.DataFrame(
            {"Close": [200.0]},
            index=pd.to_datetime(["2024-01-01"]),
        )

        price_service._write_cached_dataframe("sample", cached_df)
        stale_meta = self._cache_dir / "sample.meta.json"
        stale_meta.write_text(
            f'{{"version":{price_service.LOCAL_CACHE_SCHEMA_VERSION},"checked_at":"2020-01-01T00:00:00"}}',
            encoding="utf-8",
        )

        result = price_service._load_or_refresh_dataframe_cache(
            "sample",
            lambda: (_ for _ in ()).throw(RuntimeError("network down")),
            min_check_interval_seconds=1,
        )

        self.assertListEqual(result["Close"].tolist(), [200.0])

    def test_load_or_refresh_dataframe_cache_refreshes_outdated_schema_cache(self):
        stale_df = pd.DataFrame(
            {"Close": [1.0, 2.0]},
            index=pd.to_datetime(["2024-01-01", "2024-01-02"]),
        )
        fresh_df = pd.DataFrame(
            {"Close": [10.0, 20.0, 30.0]},
            index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
        )

        price_service._write_cached_dataframe("sample", stale_df)
        stale_meta = self._cache_dir / "sample.meta.json"
        stale_meta.write_text(
            '{"version":1,"checked_at":"2026-01-01T00:00:00"}',
            encoding="utf-8",
        )

        result = price_service._load_or_refresh_dataframe_cache(
            "sample",
            lambda: fresh_df,
            min_check_interval_seconds=3600,
            validator_fn=lambda df: len(df) >= 3,
        )

        self.assertListEqual(result["Close"].tolist(), [10.0, 20.0, 30.0])

    def test_write_and_read_cached_dataframe_preserves_range_index_frames(self):
        raw_df = pd.DataFrame(
            {
                "day": ["2024-01-01", "2024-01-02"],
                "nodes_with_channels": [1000, 1010],
            }
        )

        price_service._write_cached_dataframe("raw_sample", raw_df)
        restored_df = price_service._read_cached_dataframe("raw_sample")

        self.assertListEqual(restored_df.columns.tolist(), raw_df.columns.tolist())
        self.assertIsInstance(restored_df.index, pd.RangeIndex)
        self.assertListEqual(restored_df["day"].tolist(), ["2024-01-01", "2024-01-02"])

    def test_write_and_read_snapshot_dataframe_preserves_date_index(self):
        snapshot_df = pd.DataFrame(
            {"Close": [100.0, 101.0]},
            index=pd.to_datetime(["2024-01-01", "2024-01-02"]),
        )

        price_service.write_snapshot_dataframe("prepared_price_data", snapshot_df)
        restored_df = price_service._read_snapshot_dataframe("prepared_price_data")

        self.assertListEqual(restored_df["Close"].tolist(), [100.0, 101.0])
        self.assertListEqual(
            restored_df.index.strftime("%Y-%m-%d").tolist(),
            ["2024-01-01", "2024-01-02"],
        )

    def test_write_snapshot_dataframe_reports_whether_contents_changed(self):
        snapshot_df = pd.DataFrame(
            {"Close": [100.0, 101.0]},
            index=pd.to_datetime(["2024-01-01", "2024-01-02"]),
        )

        self.assertTrue(price_service.write_snapshot_dataframe("prepared_price_data", snapshot_df))
        self.assertFalse(
            price_service.write_snapshot_dataframe("prepared_price_data", snapshot_df.copy())
        )
        snapshot_df.loc[pd.Timestamp("2024-01-03"), "Close"] = 102.0
        self.assertTrue(price_service.write_snapshot_dataframe("prepared_price_data", snapshot_df))

    def test_get_snapshot_data_date_returns_refresh_metadata_timestamp(self):
        price_service.get_snapshot_data_date.clear()
        snapshot_df = pd.DataFrame(
            {"Close": [100.0, 120.0]},
            index=pd.to_datetime(["2024-01-01", "2024-01-03"]),
        )
        price_service.write_snapshot_dataframe("prepared_price_data", snapshot_df)
        price_service.write_snapshot_refresh_metadata("2024-01-03T14:25:30Z")

        self.assertEqual(price_service.get_snapshot_data_date(), "2024-01-03 14:25 UTC")

    def test_get_snapshot_data_date_falls_back_to_snapshot_file_timestamp(self):
        price_service.get_snapshot_data_date.clear()
        snapshot_df = pd.DataFrame(
            {"Close": [100.0, 120.0]},
            index=pd.to_datetime(["2024-01-01", "2024-01-03"]),
        )
        price_service.write_snapshot_dataframe("prepared_price_data", snapshot_df)
        snapshot_path = price_service._get_snapshot_frame_path("prepared_price_data")
        snapshot_timestamp = pd.Timestamp("2024-01-03 14:25")
        price_service.os.utime(
            snapshot_path,
            (snapshot_timestamp.timestamp(), snapshot_timestamp.timestamp()),
        )
        expected_timestamp = pd.Timestamp.fromtimestamp(
            snapshot_path.stat().st_mtime,
            tz="UTC",
        ).strftime("%Y-%m-%d %H:%M UTC")

        self.assertEqual(price_service.get_snapshot_data_date(), expected_timestamp)

    def test_get_snapshot_data_date_returns_none_without_snapshot(self):
        price_service.get_snapshot_data_date.clear()

        self.assertIsNone(price_service.get_snapshot_data_date())

    def test_get_runtime_data_source_defaults_to_snapshot(self):
        with patch.dict(price_service.os.environ, {}, clear=True):
            self.assertEqual(price_service.get_runtime_data_source(), "snapshot")

    def test_get_runtime_data_source_uses_env_override(self):
        with patch.dict(price_service.os.environ, {"POWERLAW_DATA_SOURCE": "live"}, clear=True):
            self.assertEqual(price_service.get_runtime_data_source(), "live")

    def test_extract_close_series_handles_empty_input(self):
        series = price_service._extract_close_series(pd.DataFrame())
        self.assertTrue(series.empty)

    def test_load_snapshot_or_live_auto_prefers_live_over_snapshot_when_available(self):
        snapshot_df = pd.DataFrame(
            {"Close": [42.0], "AbsDays": [1], "LogClose": [1.623249]},
            index=pd.to_datetime(["2009-01-04"]),
        )
        price_service.write_snapshot_dataframe("prepared_price_data", snapshot_df)
        live_df = pd.DataFrame(
            {"Close": [84.0], "AbsDays": [2], "LogClose": [1.924279]},
            index=pd.to_datetime(["2009-01-05"]),
        )

        result = price_service._load_snapshot_or_live(
            "prepared_price_data",
            lambda data_df: True,
            lambda: live_df,
        )

        self.assertEqual(float(result.iloc[0]["Close"]), 84.0)
        self.assertEqual(price_service.get_data_load_status()["resolved_source"], "live")

    def test_load_snapshot_or_live_auto_falls_back_to_snapshot_on_live_error(self):
        snapshot_df = pd.DataFrame(
            {"Close": [42.0], "AbsDays": [1], "LogClose": [1.623249]},
            index=pd.to_datetime(["2009-01-04"]),
        )
        price_service.write_snapshot_dataframe("prepared_price_data", snapshot_df)

        result = price_service._load_snapshot_or_live(
            "prepared_price_data",
            lambda data_df: True,
            lambda: (_ for _ in ()).throw(RuntimeError("network down")),
        )

        self.assertEqual(float(result.iloc[0]["Close"]), 42.0)
        status = price_service.get_data_load_status()
        self.assertEqual(status["resolved_source"], "snapshot")
        self.assertIn("network down", status["fallback_reason"])

    @patch("services.price_service.fetch_fred_reference_frame", return_value=pd.DataFrame())
    @patch("services.price_service.fetch_reference_series_frame")
    def test_build_incremental_reference_series_snapshot_rereads_recent_window(
        self,
        mock_fetch_reference_series_frame,
        _mock_fetch_fred_reference_frame,
    ):
        snapshot_df = self._make_valid_reference_snapshot()
        price_service.write_snapshot_dataframe("reference_series", snapshot_df)
        tail_df = pd.DataFrame(
            {
                column: [1000.0 + index]
                for index, column in enumerate(price_service.REFERENCE_SERIES_COLUMNS)
            },
            index=pd.to_datetime(["2024-01-03"]),
        )
        mock_fetch_reference_series_frame.return_value = tail_df

        result = price_service.build_incremental_reference_series_snapshot()

        mock_fetch_reference_series_frame.assert_called_once_with("2023-12-03")
        self.assertEqual(result.index.max(), pd.Timestamp("2024-01-03"))
        self.assertEqual(len(result), len(snapshot_df) + 1)
        self.assertEqual(float(result.loc[pd.Timestamp("2024-01-03"), "EURUSD"]), 1000.0)

    @patch("services.price_service.fetch_fred_reference_frame", return_value=pd.DataFrame())
    @patch("services.price_service.fetch_reference_series_frame")
    def test_incremental_reference_refresh_fills_closes_that_arrived_after_fx_row(
        self,
        mock_fetch_reference_series_frame,
        _mock_fetch_fred_reference_frame,
    ):
        # The newest rows were stored while only FX had traded; stock closes came later.
        snapshot_df = self._make_valid_reference_snapshot()
        lagging_days = pd.to_datetime(["2024-01-01", "2024-01-02"])
        snapshot_df.loc[lagging_days, ["SP500", "NVDA"]] = np.nan
        price_service.write_snapshot_dataframe("reference_series", snapshot_df)
        tail_df = pd.DataFrame(
            {"SP500": [4700.0, 4710.0], "NVDA": [48.0, 49.0]},
            index=lagging_days,
        ).reindex(columns=list(price_service.REFERENCE_SERIES_COLUMNS))
        mock_fetch_reference_series_frame.return_value = tail_df

        result = price_service.build_incremental_reference_series_snapshot()

        self.assertEqual(result.loc[lagging_days, "SP500"].tolist(), [4700.0, 4710.0])
        self.assertEqual(result.loc[lagging_days, "NVDA"].tolist(), [48.0, 49.0])
        # Columns the fetch did not return keep their stored values.
        pd.testing.assert_series_equal(result["EURUSD"], snapshot_df["EURUSD"], check_freq=False)
        self.assertEqual(len(result), len(snapshot_df))

    def test_reference_refresh_start_reaches_back_to_stalest_column_with_a_bound(self):
        snapshot_df = self._make_valid_reference_snapshot()
        daily_columns = ["EURUSD", "IRONOREUSD"]
        snapshot_df.loc[snapshot_df.index > pd.Timestamp("2023-10-15"), "IRONOREUSD"] = np.nan

        start = price_service._resolve_reference_refresh_start(snapshot_df, daily_columns)
        self.assertEqual(start, pd.Timestamp("2023-10-15"))

        with patch.object(price_service, "REFERENCE_REFRESH_MAX_LOOKBACK_DAYS", 40):
            start = price_service._resolve_reference_refresh_start(snapshot_df, daily_columns)
        self.assertEqual(start, pd.Timestamp("2023-11-23"))

    @patch("services.price_service.fetch_fred_reference_frame")
    @patch("services.price_service._safe_download_close_series")
    def test_reference_fetch_rereads_stocks_in_full(self, mock_download, mock_fred):
        dates = pd.to_datetime(["2024-01-01"])
        mock_download.return_value = pd.Series([1.0], index=dates)
        mock_fred.return_value = pd.DataFrame(
            {column: [1.0] for column in price_service.FRED_REFERENCE_SERIES_IDS}, index=dates
        )

        price_service.fetch_reference_series_frame("2023-12-03")

        starts = {call.args[0]: call.args[1] for call in mock_download.call_args_list}
        self.assertEqual(starts["EURUSD=X"], "2023-12-03")
        for symbol in ("NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "KO"):
            self.assertEqual(starts[symbol], price_service.STOCK_HISTORY_START_DATE)

    @patch("services.price_service.load_reference_series")
    def test_days_before_the_first_quote_are_not_backfilled(self, mock_load_reference_series):
        columns = price_service.REFERENCE_SERIES_COLUMNS
        quotes = pd.Series([2000.0, 2500.0], index=pd.to_datetime(["2014-05-06", "2014-05-08"]))
        mock_load_reference_series.return_value = tuple(
            quotes if column == "ALUMINUMUSD" else pd.Series(dtype=float) for column in columns
        )
        btc = pd.DataFrame({"Close": 5000.0}, index=pd.date_range("2014-05-04", "2014-05-09"))

        result = price_service.build_currency_close_series(btc, "ALUMINUM")

        self.assertTrue(result.iloc[:2].isna().all())
        self.assertEqual(result.iloc[[2, 4, 5]].tolist(), [2.5, 2.0, 2.0])

    def test_merge_reference_frames_prefers_fresh_values_and_keeps_stored_gaps(self):
        dates = pd.to_datetime(["2024-01-01", "2024-01-02"])
        stored = pd.DataFrame({"EURUSD": [1.10, 1.11], "SP500": [4700.0, 4710.0]}, index=dates)
        fresh = pd.DataFrame({"EURUSD": [1.12, np.nan], "SP500": [np.nan, np.nan]}, index=dates)

        result = price_service.merge_reference_frames(fresh, stored)

        self.assertEqual(result["EURUSD"].tolist(), [1.12, 1.11])
        self.assertEqual(result["SP500"].tolist(), [4700.0, 4710.0])
        self.assertEqual(list(result.columns), list(price_service.REFERENCE_SERIES_COLUMNS))

    @patch("services.price_service.fetch_fred_reference_frame")
    @patch("services.price_service.fetch_reference_series_frame")
    def test_build_incremental_reference_series_snapshot_refetches_full_fred_history(
        self,
        mock_fetch_reference_series_frame,
        mock_fetch_fred_reference_frame,
    ):
        # Written before the electricity columns existed, with a stale housing month.
        snapshot_df = self._make_valid_reference_snapshot().drop(
            columns=["USELECTRICITY", "EUELECTRICITY"]
        )
        price_service.write_snapshot_dataframe("reference_series", snapshot_df)
        mock_fetch_reference_series_frame.return_value = pd.DataFrame()
        late_month = pd.Timestamp("2023-12-01")
        mock_fetch_fred_reference_frame.return_value = pd.DataFrame(
            {"USHOUSING": [333.0], "USELECTRICITY": [0.19], "EUELECTRICITY": [101.0]},
            index=[late_month],
        )

        result = price_service.build_incremental_reference_series_snapshot()

        mock_fetch_fred_reference_frame.assert_called_once_with(str(snapshot_df.index.min().date()))
        self.assertEqual(list(result.columns), list(price_service.REFERENCE_SERIES_COLUMNS))
        self.assertEqual(float(result.loc[late_month, "USHOUSING"]), 333.0)
        self.assertEqual(float(result.loc[late_month, "USELECTRICITY"]), 0.19)
        self.assertEqual(float(result.loc[late_month, "EUELECTRICITY"]), 101.0)
        self.assertEqual(result["USHOUSING"].count(), 1)
        self.assertEqual(float(result.iloc[-1]["EURUSD"]), float(snapshot_df.iloc[-1]["EURUSD"]))

    @patch("services.price_service.fetch_reference_series_frame")
    def test_build_incremental_reference_series_snapshot_full_fetches_without_valid_snapshot(
        self,
        mock_fetch_reference_series_frame,
    ):
        full_df = self._make_valid_reference_snapshot()
        mock_fetch_reference_series_frame.return_value = full_df

        result = price_service.build_incremental_reference_series_snapshot()

        mock_fetch_reference_series_frame.assert_called_once_with("2010-01-01")
        self.assertTrue(result.equals(full_df))

    @patch("services.price_service._load_snapshot_or_live")
    def test_load_reference_series_uses_date_column_as_series_index(
        self, mock_load_snapshot_or_live
    ):
        price_service.load_reference_series.clear()
        dates = pd.to_datetime(["2024-01-01", "2024-01-02"])
        mock_load_snapshot_or_live.return_value = pd.DataFrame(
            {
                "Date": dates,
                **{
                    column: [float(index + 1), float(index + 2)]
                    for index, column in enumerate(price_service.REFERENCE_SERIES_COLUMNS)
                },
            }
        )

        eur_usd, *_ = price_service.load_reference_series("2024-01-01")

        self.assertEqual(eur_usd.index.tolist(), dates.tolist())

    @patch(
        "services.price_service._safe_download_btc_tail_from_coincap",
        return_value=pd.Series(dtype=float),
    )
    @patch(
        "services.price_service._safe_download_btc_tail_from_coingecko",
        return_value=pd.Series(dtype=float),
    )
    @patch(
        "services.price_service._safe_download_close_series",
        return_value=pd.Series(dtype=float),
    )
    @patch("services.price_service.pd.read_csv")
    def test_load_prepared_price_data_live_source_bypasses_valid_snapshot(
        self, mock_read_csv, _mock_safe_download, _mock_cg_tail, _mock_cc_tail
    ):
        price_service.load_prepared_price_data.clear()
        snapshot_df = self._make_valid_prepared_price_snapshot()
        price_service.write_snapshot_dataframe("prepared_price_data", snapshot_df)
        mock_read_csv.return_value = pd.DataFrame(
            {
                "Date": ["2011-01-01", "2011-01-02"],
                "Price": [10.0, 11.0],
            }
        )

        result = price_service.load_prepared_price_data(
            price_history_url="unused.csv",
            source="live",
        )

        self.assertListEqual(
            result.index.strftime("%Y-%m-%d").tolist(),
            ["2011-01-01", "2011-01-02"],
        )
        self.assertListEqual(result["Close"].tolist(), [10.0, 11.0])

    @patch("services.price_service._load_source_adapter")
    @patch("services.price_service._safe_download_btc_tail_from_coincap")
    @patch("services.price_service._safe_download_btc_tail_from_coingecko")
    @patch("services.price_service._safe_download_close_series")
    def test_load_prepared_price_data_auto_appends_live_tail_to_snapshot(
        self,
        mock_safe_download,
        mock_cg_tail,
        mock_cc_tail,
        mock_load_source_adapter,
    ):
        price_service.load_prepared_price_data.clear()
        snapshot_df = self._make_valid_prepared_price_snapshot()
        price_service.write_snapshot_dataframe("prepared_price_data", snapshot_df)
        mock_safe_download.return_value = pd.Series(
            [7200.0],
            index=pd.to_datetime(["2020-01-03"]),
        )
        mock_cg_tail.return_value = pd.Series(dtype=float)
        mock_cc_tail.return_value = pd.Series(dtype=float)
        mock_load_source_adapter.side_effect = AssertionError(
            "full live loader should not run when snapshot is valid"
        )

        result = price_service.load_prepared_price_data(source="auto")

        self.assertEqual(result.index.max(), pd.Timestamp("2020-01-03"))
        self.assertEqual(float(result.loc[pd.Timestamp("2020-01-02"), "Close"]), 7100.0)
        self.assertEqual(float(result.loc[pd.Timestamp("2020-01-03"), "Close"]), 7200.0)
        self.assertEqual(mock_safe_download.call_args[0], ("BTC-USD", "2019-01-02"))

    @patch("services.price_service._load_source_adapter")
    @patch("services.price_service._safe_download_btc_tail_from_coincap")
    @patch("services.price_service._safe_download_btc_tail_from_coingecko")
    @patch("services.price_service._safe_download_close_series")
    def test_load_prepared_price_data_auto_returns_snapshot_when_tail_refresh_fails(
        self,
        mock_safe_download,
        mock_cg_tail,
        mock_cc_tail,
        mock_load_source_adapter,
    ):
        price_service.load_prepared_price_data.clear()
        snapshot_df = self._make_valid_prepared_price_snapshot()
        price_service.write_snapshot_dataframe("prepared_price_data", snapshot_df)
        mock_safe_download.return_value = pd.Series(dtype=float)
        mock_cg_tail.return_value = pd.Series(dtype=float)
        mock_cc_tail.return_value = pd.Series(dtype=float)
        mock_load_source_adapter.side_effect = AssertionError(
            "full live loader should not run when snapshot is valid"
        )

        result = price_service.load_prepared_price_data(source="auto")

        self.assertEqual(result.index.max(), pd.Timestamp("2020-01-02"))
        self.assertEqual(float(result.loc[pd.Timestamp("2020-01-02"), "Close"]), 7100.0)

    @patch("services.price_service._safe_download_btc_tail_from_coingecko")
    @patch("services.price_service._safe_download_close_series")
    def test_refresh_btc_recent_closes_replaces_mid_day_prices(self, mock_yahoo, mock_cg_tail):
        stored = pd.DataFrame(
            {"Close": [7000.0, 7100.0]}, index=pd.to_datetime(["2020-01-01", "2020-01-02"])
        )
        dates = pd.to_datetime(["2020-01-02", "2020-01-03"])

        mock_yahoo.return_value = pd.Series([7150.0, 7200.0], index=dates)
        result = price_service._refresh_btc_recent_closes(stored)
        self.assertListEqual(result["Close"].tolist(), [7000.0, 7150.0, 7200.0])
        mock_cg_tail.assert_not_called()

        # The fallbacks publish no daily close, so a stored price is left alone.
        mock_yahoo.return_value = pd.Series(dtype=float)
        mock_cg_tail.return_value = pd.Series([1.0, 7200.0], index=dates)
        result = price_service._refresh_btc_recent_closes(stored)
        self.assertListEqual(result["Close"].tolist(), [7000.0, 7100.0, 7200.0])

    @patch("services.price_service.time.sleep")
    @patch("services.price_service.pd.read_csv")
    def test_read_csv_with_retry_waits_out_short_outages(self, mock_read_csv, mock_sleep):
        frame = pd.DataFrame({"Value": [1.0]})
        mock_read_csv.side_effect = [OSError("503"), OSError("502"), frame]
        self.assertIs(price_service._read_csv_with_retry("unused.csv"), frame)
        self.assertEqual([call.args[0] for call in mock_sleep.call_args_list], [5.0, 10.0])

        mock_read_csv.side_effect = OSError("503")
        with self.assertRaises(OSError):
            price_service._read_csv_with_retry("unused.csv")

    def test_extract_close_series_uses_first_close_column_for_multiindex_like_shape(self):
        index = pd.to_datetime(["2024-01-01", "2024-01-02"])
        download_df = pd.DataFrame(
            {
                ("Close", "BTC-USD"): [10.0, 20.0],
                ("Open", "BTC-USD"): [9.0, 19.0],
            },
            index=index,
        )
        series = price_service._extract_close_series(download_df)
        self.assertListEqual(series.tolist(), [10.0, 20.0])

    @patch("services.price_service.pd.read_csv")
    def test_build_normalized_csv_adapter_applies_postprocess_and_cache_contract(
        self, mock_read_csv
    ):
        mock_read_csv.return_value = pd.DataFrame(
            {
                "Timestamp": ["2010-01-01", "2010-01-02", "2010-01-03"],
                "Value": [1.0, 2.0, 3.0],
            }
        )

        adapter = price_service._build_normalized_csv_adapter(
            "sample_chart",
            "unused.csv",
            refresh_seconds=3600,
            validator_fn=price_service._validate_prepared_chart_data,
            postprocess_fn=lambda data_df: data_df.iloc[1:],
        )
        result = price_service._load_source_adapter(adapter)

        self.assertEqual(adapter.cache_key, "sample_chart")
        self.assertEqual(adapter.refresh_seconds, 3600)
        self.assertListEqual(result["Close"].tolist(), [2.0, 3.0])

    @patch("services.price_service.pd.read_csv")
    def test_build_blockchain_chart_adapter_reads_headerless_csv(self, mock_read_csv):
        mock_read_csv.return_value = pd.DataFrame(
            {
                "Timestamp": ["2009-01-03", "2009-01-04"],
                "Value": [1.0, 2.0],
            }
        )

        adapter = price_service._build_blockchain_chart_adapter(
            "difficulty_sample",
            "unused.csv",
        )
        result = adapter.fetch_fn()

        _, kwargs = mock_read_csv.call_args
        self.assertIsNone(kwargs["header"])
        self.assertEqual(kwargs["names"], ["Timestamp", "Value"])
        self.assertListEqual(
            result.index.strftime("%Y-%m-%d").tolist(),
            ["2009-01-03", "2009-01-04"],
        )

    @patch("services.price_service._fetch_json_with_retry")
    def test_load_prepared_usdt_supply_data_parses_billion_unit_history(self, mock_fetch_json):
        price_service.load_prepared_usdt_supply_data.clear()
        mock_fetch_json.return_value = {
            "tokens": [
                {"date": 1511913600, "circulating": {"peggedUSD": 109_970}},
                {"date": 1512000000, "circulating": {"peggedUSD": 1_250_000_000}},
                {"date": 1512086400, "circulating": {"peggedUSD": 3_000_000_000}},
            ]
        }

        result = price_service.load_prepared_usdt_supply_data(
            stablecoin_url="https://stablecoins.llama.fi/stablecoin/1",
            source="live",
        )

        self.assertListEqual(
            result.index.strftime("%Y-%m-%d").tolist(),
            ["2017-11-29", "2017-11-30", "2017-12-01"],
        )
        self.assertListEqual(result["Close"].round(6).tolist(), [0.00011, 1.25, 3.0])

    @patch("services.price_service.load_reference_series")
    def test_build_currency_close_series_for_eur(self, mock_load_reference_series):
        idx = pd.to_datetime(["2024-01-01", "2024-01-02"])
        raw_df = pd.DataFrame({"Close": [100.0, 120.0]}, index=idx)
        eur_usd = pd.Series([2.0, 2.0], index=idx)
        usd_uah = pd.Series(dtype=float)
        xau_usd = pd.Series(dtype=float)
        xag_usd = pd.Series(dtype=float)
        copper_usd = pd.Series(dtype=float)
        iron_ore_usd = pd.Series(dtype=float)
        aluminum_usd = pd.Series(dtype=float)
        oil_usd = pd.Series(dtype=float)
        us_housing = pd.Series(dtype=float)
        mock_load_reference_series.return_value = (
            eur_usd,
            usd_uah,
            xau_usd,
            xag_usd,
            copper_usd,
            iron_ore_usd,
            aluminum_usd,
            oil_usd,
            us_housing,
        )

        result = price_service.build_currency_close_series(raw_df, "EUR")
        self.assertListEqual(result.round(6).tolist(), [50.0, 60.0])

    @patch("services.price_service.load_reference_series")
    def test_build_currency_close_series_passes_source_to_reference_loader(
        self, mock_load_reference_series
    ):
        idx = pd.to_datetime(["2024-01-01", "2024-01-02"])
        raw_df = pd.DataFrame({"Close": [100.0, 120.0]}, index=idx)
        mock_load_reference_series.return_value = (
            pd.Series([2.0, 2.0], index=idx),
            pd.Series(dtype=float),
            pd.Series(dtype=float),
            pd.Series(dtype=float),
            pd.Series(dtype=float),
            pd.Series(dtype=float),
            pd.Series(dtype=float),
            pd.Series(dtype=float),
            pd.Series(dtype=float),
            pd.Series(dtype=float),
        )

        price_service.build_currency_close_series(raw_df, "EUR", source="snapshot")

        mock_load_reference_series.assert_called_once_with("2024-01-01", source="snapshot")

    @patch("services.price_service.load_reference_series")
    def test_build_currency_close_series_interpolates_reference_dates_before_reindexing(
        self, mock_load_reference_series
    ):
        idx = pd.to_datetime(["2024-01-02", "2024-01-03"])
        raw_df = pd.DataFrame({"Close": [100.0, 120.0]}, index=idx)
        eur_usd = pd.Series(
            [2.0, 4.0],
            index=pd.to_datetime(["2024-01-01", "2024-01-05"]),
        )
        mock_load_reference_series.return_value = (
            eur_usd,
            pd.Series(dtype=float),
            pd.Series(dtype=float),
            pd.Series(dtype=float),
            pd.Series(dtype=float),
            pd.Series(dtype=float),
            pd.Series(dtype=float),
            pd.Series(dtype=float),
            pd.Series(dtype=float),
            pd.Series(dtype=float),
        )

        result = price_service.build_currency_close_series(raw_df, "EUR")

        self.assertListEqual(result.round(6).tolist(), [40.0, 40.0])

    @patch("services.price_service.load_reference_series")
    def test_build_currency_close_series_for_uah(self, mock_load_reference_series):
        idx = pd.to_datetime(["2024-01-01", "2024-01-02"])
        raw_df = pd.DataFrame({"Close": [100.0, 120.0]}, index=idx)
        eur_usd = pd.Series(dtype=float)
        usd_uah = pd.Series([40.0, 41.0], index=idx)
        xau_usd = pd.Series(dtype=float)
        xag_usd = pd.Series(dtype=float)
        copper_usd = pd.Series(dtype=float)
        iron_ore_usd = pd.Series(dtype=float)
        aluminum_usd = pd.Series(dtype=float)
        oil_usd = pd.Series(dtype=float)
        us_housing = pd.Series(dtype=float)
        mock_load_reference_series.return_value = (
            eur_usd,
            usd_uah,
            xau_usd,
            xag_usd,
            copper_usd,
            iron_ore_usd,
            aluminum_usd,
            oil_usd,
            us_housing,
        )

        result = price_service.build_currency_close_series(raw_df, "UAH")
        self.assertListEqual(result.round(6).tolist(), [4000.0, 4920.0])

    @patch("services.price_service.load_reference_series")
    def test_build_currency_close_series_for_chf(self, mock_load_reference_series):
        idx = pd.to_datetime(["2024-01-01", "2024-01-02"])
        raw_df = pd.DataFrame({"Close": [100.0, 120.0]}, index=idx)
        eur_usd = pd.Series(dtype=float)
        usd_chf = pd.Series([0.85, 0.90], index=idx)
        usd_uah = pd.Series(dtype=float)
        xau_usd = pd.Series(dtype=float)
        xag_usd = pd.Series(dtype=float)
        copper_usd = pd.Series(dtype=float)
        iron_ore_usd = pd.Series(dtype=float)
        aluminum_usd = pd.Series(dtype=float)
        oil_usd = pd.Series(dtype=float)
        us_housing = pd.Series(dtype=float)
        sp500 = pd.Series(dtype=float)
        ndaq = pd.Series(dtype=float)
        mock_load_reference_series.return_value = (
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
        )

        result = price_service.build_currency_close_series(raw_df, "CHF")
        self.assertListEqual(result.round(6).tolist(), [85.0, 108.0])

    @patch("services.price_service.load_reference_series")
    def test_build_currency_close_series_for_silver(self, mock_load_reference_series):
        idx = pd.to_datetime(["2024-01-01", "2024-01-02"])
        raw_df = pd.DataFrame({"Close": [100.0, 120.0]}, index=idx)
        eur_usd = pd.Series(dtype=float)
        usd_uah = pd.Series(dtype=float)
        xau_usd = pd.Series(dtype=float)
        xag_usd = pd.Series([25.0, 30.0], index=idx)
        copper_usd = pd.Series(dtype=float)
        iron_ore_usd = pd.Series(dtype=float)
        aluminum_usd = pd.Series(dtype=float)
        oil_usd = pd.Series(dtype=float)
        us_housing = pd.Series(dtype=float)
        mock_load_reference_series.return_value = (
            eur_usd,
            usd_uah,
            xau_usd,
            xag_usd,
            copper_usd,
            iron_ore_usd,
            aluminum_usd,
            oil_usd,
            us_housing,
        )

        result = price_service.build_currency_close_series(raw_df, "SILVER")
        self.assertListEqual(result.round(6).tolist(), [4.0, 4.0])

    @patch("services.price_service.load_reference_series")
    def test_build_currency_close_series_for_copper(self, mock_load_reference_series):
        idx = pd.to_datetime(["2024-01-01", "2024-01-02"])
        raw_df = pd.DataFrame({"Close": [100.0, 120.0]}, index=idx)
        eur_usd = pd.Series(dtype=float)
        usd_uah = pd.Series(dtype=float)
        xau_usd = pd.Series(dtype=float)
        xag_usd = pd.Series(dtype=float)
        copper_usd = pd.Series([4.0, 5.0], index=idx)
        iron_ore_usd = pd.Series(dtype=float)
        aluminum_usd = pd.Series(dtype=float)
        oil_usd = pd.Series(dtype=float)
        us_housing = pd.Series(dtype=float)
        mock_load_reference_series.return_value = (
            eur_usd,
            usd_uah,
            xau_usd,
            xag_usd,
            copper_usd,
            iron_ore_usd,
            aluminum_usd,
            oil_usd,
            us_housing,
        )

        result = price_service.build_currency_close_series(raw_df, "COPPER")
        self.assertListEqual(result.round(6).tolist(), [25.0, 24.0])

    @patch("services.price_service.load_reference_series")
    def test_build_currency_close_series_for_iron(self, mock_load_reference_series):
        idx = pd.to_datetime(["2024-01-01", "2024-01-02"])
        raw_df = pd.DataFrame({"Close": [100.0, 120.0]}, index=idx)
        eur_usd = pd.Series(dtype=float)
        usd_uah = pd.Series(dtype=float)
        xau_usd = pd.Series(dtype=float)
        xag_usd = pd.Series(dtype=float)
        copper_usd = pd.Series(dtype=float)
        iron_ore_usd = pd.Series([100.0, 80.0], index=idx)
        aluminum_usd = pd.Series(dtype=float)
        oil_usd = pd.Series(dtype=float)
        us_housing = pd.Series(dtype=float)
        mock_load_reference_series.return_value = (
            eur_usd,
            usd_uah,
            xau_usd,
            xag_usd,
            copper_usd,
            iron_ore_usd,
            aluminum_usd,
            oil_usd,
            us_housing,
        )

        result = price_service.build_currency_close_series(raw_df, "IRON")
        self.assertListEqual(result.round(6).tolist(), [1.0, 1.5])

    @patch("services.price_service.load_reference_series")
    def test_build_currency_close_series_for_aluminum(self, mock_load_reference_series):
        idx = pd.to_datetime(["2024-01-01", "2024-01-02"])
        raw_df = pd.DataFrame({"Close": [100.0, 120.0]}, index=idx)
        eur_usd = pd.Series(dtype=float)
        usd_uah = pd.Series(dtype=float)
        xau_usd = pd.Series(dtype=float)
        xag_usd = pd.Series(dtype=float)
        copper_usd = pd.Series(dtype=float)
        iron_ore_usd = pd.Series(dtype=float)
        aluminum_usd = pd.Series([2500.0, 3000.0], index=idx)
        oil_usd = pd.Series(dtype=float)
        us_housing = pd.Series(dtype=float)
        mock_load_reference_series.return_value = (
            eur_usd,
            usd_uah,
            xau_usd,
            xag_usd,
            copper_usd,
            iron_ore_usd,
            aluminum_usd,
            oil_usd,
            us_housing,
        )

        result = price_service.build_currency_close_series(raw_df, "ALUMINUM")
        self.assertListEqual(result.round(6).tolist(), [0.04, 0.04])

    @patch("services.price_service.load_reference_series")
    def test_build_currency_close_series_for_oil(self, mock_load_reference_series):
        idx = pd.to_datetime(["2024-01-01", "2024-01-02"])
        raw_df = pd.DataFrame({"Close": [100.0, 120.0]}, index=idx)
        eur_usd = pd.Series(dtype=float)
        usd_uah = pd.Series(dtype=float)
        xau_usd = pd.Series(dtype=float)
        xag_usd = pd.Series(dtype=float)
        copper_usd = pd.Series(dtype=float)
        iron_ore_usd = pd.Series(dtype=float)
        aluminum_usd = pd.Series(dtype=float)
        oil_usd = pd.Series([50.0, 40.0], index=idx)
        us_housing = pd.Series(dtype=float)
        mock_load_reference_series.return_value = (
            eur_usd,
            usd_uah,
            xau_usd,
            xag_usd,
            copper_usd,
            iron_ore_usd,
            aluminum_usd,
            oil_usd,
            us_housing,
        )

        result = price_service.build_currency_close_series(raw_df, "OIL")
        self.assertListEqual(result.round(6).tolist(), [2.0, 3.0])

    @patch("services.price_service.load_reference_series")
    def test_build_currency_close_series_for_us_housing(self, mock_load_reference_series):
        idx = pd.to_datetime(["2024-01-01", "2024-02-01"])
        raw_df = pd.DataFrame({"Close": [100.0, 120.0]}, index=idx)
        eur_usd = pd.Series(dtype=float)
        usd_uah = pd.Series(dtype=float)
        xau_usd = pd.Series(dtype=float)
        xag_usd = pd.Series(dtype=float)
        copper_usd = pd.Series(dtype=float)
        iron_ore_usd = pd.Series(dtype=float)
        aluminum_usd = pd.Series(dtype=float)
        oil_usd = pd.Series(dtype=float)
        us_housing = pd.Series([250.0, 300.0], index=idx)
        mock_load_reference_series.return_value = (
            eur_usd,
            usd_uah,
            xau_usd,
            xag_usd,
            copper_usd,
            iron_ore_usd,
            aluminum_usd,
            oil_usd,
            us_housing,
        )

        result = price_service.build_currency_close_series(raw_df, "US_HOUSING")
        self.assertListEqual(result.round(6).tolist(), [0.4, 0.4])

    def _reference_tuple_with_electricity(self, eur_usd, us_electricity, eu_electricity):
        empty = pd.Series(dtype=float)
        return (eur_usd,) + (empty,) * 11 + (us_electricity, eu_electricity)

    @patch("services.price_service.load_reference_series")
    def test_build_currency_close_series_for_us_electricity(self, mock_load_reference_series):
        idx = pd.to_datetime(["2024-01-01", "2024-01-15", "2024-02-01"])
        raw_df = pd.DataFrame({"Close": [40000.0, 40000.0, 50000.0]}, index=idx)
        monthly = pd.to_datetime(["2024-01-01", "2024-02-01"])
        us_electricity = pd.Series([0.16, 0.20], index=monthly)
        mock_load_reference_series.return_value = self._reference_tuple_with_electricity(
            pd.Series(dtype=float), us_electricity, pd.Series(dtype=float)
        )

        result = price_service.build_currency_close_series(raw_df, "US_POWER")

        self.assertEqual(float(result.iloc[0]), 250000.0)
        self.assertGreater(float(result.iloc[1]), 40000.0 / 0.20)
        self.assertLess(float(result.iloc[1]), 40000.0 / 0.16)
        self.assertEqual(float(result.iloc[2]), 250000.0)

    @patch("services.price_service.load_reference_series")
    def test_build_currency_close_series_for_eu_electricity_prices_in_euro(
        self, mock_load_reference_series
    ):
        idx = pd.to_datetime(["2024-01-01", "2024-02-01"])
        raw_df = pd.DataFrame({"Close": [50000.0, 60000.0]}, index=idx)
        eur_usd = pd.Series([1.25, 1.2], index=idx)
        eu_electricity = pd.Series([100.0, 120.0], index=idx)
        mock_load_reference_series.return_value = self._reference_tuple_with_electricity(
            eur_usd, pd.Series(dtype=float), eu_electricity
        )

        result = price_service.build_currency_close_series(raw_df, "EU_POWER")

        self.assertListEqual(result.round(6).tolist(), [400.0, 416.666667])

    @patch("services.price_service.load_reference_series")
    def test_build_currency_close_series_for_sp500(self, mock_load_reference_series):
        idx = pd.to_datetime(["2024-01-01", "2024-01-02"])
        raw_df = pd.DataFrame({"Close": [100000.0, 120000.0]}, index=idx)
        eur_usd = pd.Series(dtype=float)
        usd_uah = pd.Series(dtype=float)
        xau_usd = pd.Series(dtype=float)
        xag_usd = pd.Series(dtype=float)
        copper_usd = pd.Series(dtype=float)
        iron_ore_usd = pd.Series(dtype=float)
        aluminum_usd = pd.Series(dtype=float)
        oil_usd = pd.Series(dtype=float)
        us_housing = pd.Series(dtype=float)
        sp500 = pd.Series([5000.0, 6000.0], index=idx)
        mock_load_reference_series.return_value = (
            eur_usd,
            usd_uah,
            xau_usd,
            xag_usd,
            copper_usd,
            iron_ore_usd,
            aluminum_usd,
            oil_usd,
            us_housing,
            sp500,
        )

        result = price_service.build_currency_close_series(raw_df, "SP500")
        self.assertListEqual(result.round(6).tolist(), [20.0, 20.0])

    @patch("services.price_service.load_reference_series")
    def test_nvda_quote_aligns_non_trading_days_and_preserves_other_reference_positions(
        self, mock_load_reference_series
    ):
        dates = pd.to_datetime(["2024-01-05", "2024-01-06", "2024-01-07", "2024-01-08"])
        raw_df = pd.DataFrame({"Close": [60000.0] * 4}, index=dates)
        empty = pd.Series(dtype=float)
        nvda = pd.Series([100.0, 130.0], index=dates[[0, 3]])
        mock_load_reference_series.return_value = (empty,) * 14 + (nvda,)

        result = price_service.build_currency_close_series(raw_df, "NVDA", source="snapshot")

        np.testing.assert_allclose(result, 60000.0 / np.array([100.0, 110.0, 120.0, 130.0]))
        mock_load_reference_series.assert_called_once_with("2024-01-05", source="snapshot")

    @patch("services.price_service.load_reference_series")
    def test_nvda_quote_rejects_missing_history_instead_of_showing_usd(
        self, mock_load_reference_series
    ):
        raw_df = pd.DataFrame({"Close": [60000.0]}, index=pd.to_datetime(["2024-01-05"]))
        mock_load_reference_series.return_value = (pd.Series(dtype=float),) * 14
        with self.assertRaisesRegex(ValueError, "NVIDIA price history is unavailable"):
            price_service.build_currency_close_series(raw_df, "NVDA")

    @patch("services.price_service.load_reference_series")
    def test_added_stock_quotes_use_their_own_reference_history(self, mock_load_reference_series):
        dates = pd.to_datetime(["2024-01-05", "2024-01-06", "2024-01-07", "2024-01-08"])
        raw_df = pd.DataFrame({"Close": [60000.0] * 4}, index=dates)
        empty = pd.Series(dtype=float)
        stocks = ["AAPL", "MSFT", "AMZN", "GOOGL", "KO"]
        histories = [
            pd.Series([100.0, 130.0], index=dates[[0, 3]]) * (index + 1)
            for index in range(len(stocks))
        ]
        mock_load_reference_series.return_value = (empty,) * 15 + tuple(histories)
        for index, symbol in enumerate(stocks):
            with self.subTest(symbol=symbol):
                result = price_service.build_currency_close_series(
                    raw_df, symbol, source="snapshot"
                )
                expected = 60000.0 / (np.array([100.0, 110.0, 120.0, 130.0]) * (index + 1))
                np.testing.assert_allclose(result, expected)

    @patch("services.price_service.load_reference_series")
    def test_build_currency_close_series_for_ndaq(self, mock_load_reference_series):
        idx = pd.to_datetime(["2024-01-01", "2024-01-02"])
        raw_df = pd.DataFrame({"Close": [100000.0, 120000.0]}, index=idx)
        eur_usd = pd.Series(dtype=float)
        usd_uah = pd.Series(dtype=float)
        xau_usd = pd.Series(dtype=float)
        xag_usd = pd.Series(dtype=float)
        copper_usd = pd.Series(dtype=float)
        iron_ore_usd = pd.Series(dtype=float)
        aluminum_usd = pd.Series(dtype=float)
        oil_usd = pd.Series(dtype=float)
        us_housing = pd.Series(dtype=float)
        sp500 = pd.Series(dtype=float)
        ndaq = pd.Series([20000.0, 24000.0], index=idx)
        mock_load_reference_series.return_value = (
            eur_usd,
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
        )

        result = price_service.build_currency_close_series(raw_df, "NDAQ")
        self.assertListEqual(result.round(6).tolist(), [5.0, 5.0])

    @patch("services.price_service.time.sleep")
    @patch("services.price_service.urllib.request.urlopen")
    def test_fetch_json_with_retry_retries_before_success(self, mock_urlopen, mock_sleep):
        success_response = _FakeHttpResponse(b'{"ok": true}')
        mock_urlopen.side_effect = [Exception("boom-1"), Exception("boom-2"), success_response]

        payload = price_service._fetch_json_with_retry(
            "https://example.test/data",
            retries=3,
            initial_backoff_seconds=0.1,
        )

        self.assertEqual(payload, {"ok": True})
        self.assertEqual(mock_urlopen.call_count, 3)
        self.assertEqual(mock_sleep.call_count, 2)

    @patch("services.price_service._safe_download_close_series")
    @patch("services.price_service._safe_download_btc_tail_from_coingecko")
    @patch("services.price_service.pd.read_csv")
    def test_load_prepared_price_data_appends_tail_when_history_is_stale(
        self, mock_read_csv, mock_cg_tail, mock_safe_download
    ):
        price_service.load_prepared_price_data.clear()
        csv_df = pd.DataFrame(
            {
                "Date": ["2020-01-01", "2020-01-02"],
                "Price": [7000.0, 7100.0],
            }
        )
        mock_read_csv.return_value = csv_df

        tail_index = pd.to_datetime(["2020-01-03"])
        mock_safe_download.return_value = pd.Series([7200.0], index=tail_index)
        mock_cg_tail.return_value = pd.Series(dtype=float)

        result = price_service.load_prepared_price_data(
            price_history_url="unused.csv",
        )

        self.assertIn(pd.Timestamp("2020-01-03"), result.index)
        self.assertEqual(float(result.loc[pd.Timestamp("2020-01-03"), "Close"]), 7200.0)
        self.assertIn("AbsDays", result.columns)
        self.assertIn("LogClose", result.columns)

    @patch("services.price_service._safe_download_close_series")
    @patch("services.price_service._safe_download_btc_tail_from_coingecko")
    @patch("services.price_service._safe_download_btc_tail_from_coincap")
    @patch("services.price_service.pd.read_csv")
    def test_load_prepared_price_data_uses_coingecko_fallback_when_yfinance_empty(
        self, mock_read_csv, mock_cc_tail, mock_cg_tail, mock_safe_download
    ):
        price_service.load_prepared_price_data.clear()
        csv_df = pd.DataFrame(
            {
                "Date": ["2020-01-01", "2020-01-02"],
                "Price": [7000.0, 7100.0],
            }
        )
        mock_read_csv.return_value = csv_df
        mock_safe_download.return_value = pd.Series(dtype=float)
        mock_cg_tail.return_value = pd.Series(
            [7300.0],
            index=pd.to_datetime(["2020-01-03"]),
        )
        mock_cc_tail.return_value = pd.Series(dtype=float)

        result = price_service.load_prepared_price_data(
            price_history_url="unused.csv",
        )

        self.assertIn(pd.Timestamp("2020-01-03"), result.index)
        self.assertEqual(float(result.loc[pd.Timestamp("2020-01-03"), "Close"]), 7300.0)

    @patch("services.price_service._safe_download_close_series")
    @patch("services.price_service._safe_download_btc_tail_from_coingecko")
    @patch("services.price_service._safe_download_btc_tail_from_coincap")
    @patch("services.price_service.pd.read_csv")
    def test_load_prepared_price_data_uses_coincap_fallback_when_others_empty(
        self, mock_read_csv, mock_cc_tail, mock_cg_tail, mock_safe_download
    ):
        price_service.load_prepared_price_data.clear()
        csv_df = pd.DataFrame(
            {
                "Date": ["2020-01-01", "2020-01-02"],
                "Price": [7000.0, 7100.0],
            }
        )
        mock_read_csv.return_value = csv_df
        mock_safe_download.return_value = pd.Series(dtype=float)
        mock_cg_tail.return_value = pd.Series(dtype=float)
        mock_cc_tail.return_value = pd.Series(
            [7350.0],
            index=pd.to_datetime(["2020-01-03"]),
        )

        result = price_service.load_prepared_price_data(
            price_history_url="unused.csv",
        )

        self.assertIn(pd.Timestamp("2020-01-03"), result.index)
        self.assertEqual(float(result.loc[pd.Timestamp("2020-01-03"), "Close"]), 7350.0)

    @patch("services.price_service.pd.read_csv")
    def test_load_prepared_miner_revenue_data_parses_timestamp_value(self, mock_read_csv):
        price_service.load_prepared_miner_revenue_data.clear()
        mock_read_csv.return_value = pd.DataFrame(
            {
                "Timestamp": ["2009-01-03", "2020-01-01", "2020-01-02"],
                "Value": [10_000_000.0, 11_000_000.0, 12_500_000.0],
            }
        )

        result = price_service.load_prepared_miner_revenue_data("unused.csv")

        self.assertListEqual(
            result.index.strftime("%Y-%m-%d").tolist(),
            ["2009-01-03", "2020-01-01", "2020-01-02"],
        )
        self.assertListEqual(result["Close"].tolist(), [10_000_000.0, 11_000_000.0, 12_500_000.0])
        self.assertIn("AbsDays", result.columns)
        self.assertIn("LogClose", result.columns)

    @patch("services.price_service.pd.read_csv")
    def test_load_prepared_bitcoin_supply_data_parses_timestamp_value(self, mock_read_csv):
        price_service.load_prepared_bitcoin_supply_data.clear()
        mock_read_csv.return_value = pd.DataFrame(
            {
                "Timestamp": [
                    "2009-01-03 00:00:00",
                    "2020-01-01 00:00:00",
                    "2020-01-01 12:00:00",
                    "2020-01-02 00:00:00",
                ],
                "Value": [50.0, 18_000_000.0, 18_000_050.0, 18_000_100.0],
            }
        )

        result = price_service.load_prepared_bitcoin_supply_data("unused.csv")

        self.assertListEqual(result["Close"].tolist(), [50.0, 18_000_050.0, 18_000_100.0])
        self.assertIn("AbsDays", result.columns)
        self.assertIn("LogClose", result.columns)

    @patch("services.price_service.pd.read_csv")
    def test_load_prepared_difficulty_data_parses_timestamp_value(self, mock_read_csv):
        price_service.load_prepared_difficulty_data.clear()
        mock_read_csv.return_value = pd.DataFrame(
            {
                "Timestamp": ["2009-12-31", "2010-01-01", "2020-01-02"],
                "Value": [9.9e12, 1.0e13, 1.3e13],
            }
        )

        result = price_service.load_prepared_difficulty_data("unused.csv")
        self.assertListEqual(
            result.index.strftime("%Y-%m-%d").tolist(),
            ["2009-12-31", "2010-01-01", "2020-01-02"],
        )
        self.assertListEqual(result["Close"].tolist(), [9.9e12, 1.0e13, 1.3e13])

    @patch("services.price_service.pd.read_csv")
    def test_load_prepared_hashrate_data_parses_timestamp_value(self, mock_read_csv):
        price_service.load_prepared_hashrate_data.clear()
        mock_read_csv.return_value = pd.DataFrame(
            {
                "Timestamp": ["2009-12-31", "2010-01-01", "2020-01-02"],
                "Value": [90_000_000.0, 100_000_000.0, 120_000_000.0],
            }
        )

        result = price_service.load_prepared_hashrate_data("unused.csv")
        self.assertListEqual(
            result.index.strftime("%Y-%m-%d").tolist(),
            ["2009-12-31", "2010-01-01", "2020-01-02"],
        )
        self.assertListEqual(result["Close"].tolist(), [90_000_000.0, 100_000_000.0, 120_000_000.0])

    @patch("services.price_service.load_bitcoin_visuals_daily_data")
    def test_load_prepared_lightning_nodes_data_parses_day_and_nodes(self, mock_load_daily):
        price_service.load_prepared_lightning_nodes_data.clear()
        mock_load_daily.return_value = pd.DataFrame(
            {
                "day": ["2024-01-01", "2024-01-02", "2024-01-03"],
                "nodes_with_channels": [11_000, "", 12_500],
            }
        )

        result = price_service.load_prepared_lightning_nodes_data("unused.csv")
        self.assertListEqual(
            result.index.strftime("%Y-%m-%d").tolist(),
            ["2024-01-01", "2024-01-03"],
        )
        self.assertListEqual(result["Close"].tolist(), [11_000.0, 12_500.0])

    @patch("services.price_service.load_bitcoin_visuals_daily_data")
    def test_load_prepared_lightning_capacity_data_parses_day_and_capacity(self, mock_load_daily):
        price_service.load_prepared_lightning_capacity_data.clear()
        mock_load_daily.return_value = pd.DataFrame(
            {
                "day": ["2024-01-01", "2024-01-02", "2024-01-03"],
                "capacity_total": [4_500.5, 0.0, 4_700.25],
            }
        )

        result = price_service.load_prepared_lightning_capacity_data("unused.csv")
        self.assertListEqual(
            result.index.strftime("%Y-%m-%d").tolist(),
            ["2024-01-01", "2024-01-03"],
        )
        self.assertListEqual(result["Close"].tolist(), [4_500.5, 4_700.25])

    @patch("services.price_service._fetch_json_with_retry")
    def test_load_prepared_liquid_btc_data_parses_official_reserves_api(self, mock_fetch_json):
        price_service.load_prepared_liquid_btc_data.clear()
        mock_fetch_json.side_effect = [
            [
                {"date": "2024-01-01", "amount": "100000000"},
                {"date": "2024-02-01", "amount": "200000000"},
            ],
            {"amount": "250000000", "lastBlockUpdate": 1},
        ]

        result = price_service.load_prepared_liquid_btc_data(
            liquid_reserves_month_url="unused-month",
            liquid_reserves_url="unused-current",
        )

        self.assertFalse(result.empty)
        self.assertAlmostEqual(float(result.iloc[0]["Close"]), 1.0)
        self.assertAlmostEqual(float(result.iloc[-1]["Close"]), 2.5)
        self.assertIn("AbsDays", result.columns)
        self.assertIn("LogClose", result.columns)

    @patch("services.price_service._fetch_json_with_retry")
    def test_load_prepared_liquid_btc_data_raises_for_empty_month_payload(self, mock_fetch_json):
        price_service.load_prepared_liquid_btc_data.clear()
        mock_fetch_json.return_value = []

        with self.assertRaises(ValueError):
            price_service.load_prepared_liquid_btc_data(
                liquid_reserves_month_url="unused-month",
                liquid_reserves_url="unused-current",
            )

    @patch("services.price_service._fetch_json_with_retry")
    def test_load_prepared_liquid_btc_data_raises_for_missing_required_columns(
        self, mock_fetch_json
    ):
        price_service.load_prepared_liquid_btc_data.clear()
        mock_fetch_json.return_value = [{"date": "2024-01-01", "value": "100000000"}]

        with self.assertRaises(ValueError):
            price_service.load_prepared_liquid_btc_data(
                liquid_reserves_month_url="unused-month",
                liquid_reserves_url="unused-current",
            )

    @patch("services.price_service._fetch_json_with_retry")
    def test_load_prepared_liquid_btc_data_prefers_current_amount_for_today_duplicate(
        self, mock_fetch_json
    ):
        price_service.load_prepared_liquid_btc_data.clear()
        today = pd.Timestamp.now("UTC").tz_localize(None).normalize().strftime("%Y-%m-%d")
        mock_fetch_json.side_effect = [
            [
                {"date": "2024-01-01", "amount": "100000000"},
                {"date": today, "amount": "200000000"},
            ],
            {"amount": "333000000", "lastBlockUpdate": 1},
        ]

        result = price_service.load_prepared_liquid_btc_data(
            liquid_reserves_month_url="unused-month",
            liquid_reserves_url="unused-current",
        )
        self.assertAlmostEqual(float(result.iloc[-1]["Close"]), 3.33)

    @patch("services.price_service._fetch_json_with_retry")
    def test_load_prepared_liquid_btc_data_returns_monotonic_daily_index_without_nans(
        self, mock_fetch_json
    ):
        price_service.load_prepared_liquid_btc_data.clear()
        mock_fetch_json.side_effect = [
            [
                {"date": "2024-01-01", "amount": "100000000"},
                {"date": "2024-03-01", "amount": "300000000"},
                {"date": "bad-date", "amount": "not-a-number"},
            ],
            {"amount": "350000000", "lastBlockUpdate": 1},
        ]

        result = price_service.load_prepared_liquid_btc_data(
            liquid_reserves_month_url="unused-month",
            liquid_reserves_url="unused-current",
        )

        self.assertTrue(result.index.is_monotonic_increasing)
        self.assertFalse(result[["Close", "AbsDays", "LogClose"]].isna().any().any())
        self.assertTrue((result["Close"] > 0).all())

    @patch("services.price_service._fetch_json_with_retry")
    def test_load_prepared_liquid_transactions_data_parses_weekly_transactions(
        self, mock_fetch_json
    ):
        price_service.load_prepared_liquid_transactions_data.clear()
        mock_fetch_json.return_value = {
            "data": {
                "Weekly Transactions": [
                    {
                        "Start Time": "2024-01-01 00:00:00",
                        "End Time": "2024-01-07 23:59:59",
                        "TX Total": 1200,
                    },
                    {
                        "Start Time": "2024-01-08 00:00:00",
                        "End Time": "2024-01-14 23:59:59",
                        "TX Total": 1350,
                    },
                ]
            }
        }

        result = price_service.load_prepared_liquid_transactions_data("unused-url")

        self.assertListEqual(
            result.index.strftime("%Y-%m-%d").tolist(),
            ["2024-01-01", "2024-01-08"],
        )
        self.assertListEqual(result["Close"].tolist(), [1200.0, 1350.0])
        self.assertIn("AbsDays", result.columns)
        self.assertIn("LogClose", result.columns)

    @patch("services.price_service._fetch_json_with_retry")
    def test_load_prepared_liquid_transactions_data_raises_for_missing_data(self, mock_fetch_json):
        price_service.load_prepared_liquid_transactions_data.clear()
        mock_fetch_json.return_value = {"data": {"Weekly Transactions": []}}

        with self.assertRaises(ValueError):
            price_service.load_prepared_liquid_transactions_data("unused-url")


if __name__ == "__main__":
    unittest.main()
