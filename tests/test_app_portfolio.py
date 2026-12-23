import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from core.constants import (
    KEY_MODE_SELECTOR,
    KEY_PORTFOLIO_BACKTEST_SIGMA_LEVEL,
    KEY_PORTFOLIO_BACKTEST_YEARS,
    KEY_PORTFOLIO_FORECAST_HORIZON,
    KEY_PORTFOLIO_FORECAST_UNIT,
    KEY_PORTFOLIO_HISTORY_PERIODS,
    KEY_PORTFOLIO_MONTHLY_BUY_AMOUNT,
    KEY_PORTFOLIO_PENSION_PAYOUT_PCT,
    KEY_PORTFOLIO_SIGMA_LEVEL,
    KEY_PORTFOLIO_STRATEGY_VIEW,
    MODE_PORTFOLIO,
    MODE_POWERLAW,
    PORTFOLIO_SIGMA_CURRENT,
    PORTFOLIO_VIEW_ACCUMULATION,
    PORTFOLIO_VIEW_PENSION,
    PORTFOLIO_VIEW_STRATEGY_TESTER,
)

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


class TestAppPortfolio(unittest.TestCase):
    """Runs the whole app on the checked-in snapshots, without the live quote."""

    def setUp(self):
        live_quote = patch("services.price_service.load_live_btc_spot_quote", return_value=None)
        live_quote.start()
        self.addCleanup(live_quote.stop)

    def open_portfolio(self, **session_values):
        app = AppTest.from_file(APP_PATH, default_timeout=60)
        app.session_state[KEY_MODE_SELECTOR] = MODE_PORTFOLIO
        for key, value in session_values.items():
            app.session_state[key] = value
        app.run()
        self.assertFalse(app.exception)
        return app

    def test_settings_survive_switching_views_and_modes(self):
        app = self.open_portfolio()
        app.number_input(key=KEY_PORTFOLIO_MONTHLY_BUY_AMOUNT).set_value(500)
        app.radio(key=KEY_PORTFOLIO_SIGMA_LEVEL).set_value(-1.0)
        app.slider(key=KEY_PORTFOLIO_FORECAST_HORIZON).set_value(24)
        app.slider(key=KEY_PORTFOLIO_HISTORY_PERIODS).set_value(5).run()

        app.radio(key=KEY_PORTFOLIO_STRATEGY_VIEW).set_value(PORTFOLIO_VIEW_PENSION).run()
        app.radio(key=KEY_PORTFOLIO_PENSION_PAYOUT_PCT).set_value(50).run()

        app.radio(key=KEY_PORTFOLIO_STRATEGY_VIEW).set_value(PORTFOLIO_VIEW_STRATEGY_TESTER).run()
        app.slider(key=KEY_PORTFOLIO_BACKTEST_YEARS).set_value(3)
        app.selectbox(key=KEY_PORTFOLIO_BACKTEST_SIGMA_LEVEL).set_value("+1σ")
        next(button for button in app.button if button.label == "Test strategy").click().run()

        app.session_state[KEY_MODE_SELECTOR] = MODE_POWERLAW
        app.run()
        app.session_state[KEY_MODE_SELECTOR] = MODE_PORTFOLIO
        app.run()
        self.assertEqual(app.slider(key=KEY_PORTFOLIO_BACKTEST_YEARS).value, 3)
        self.assertEqual(app.selectbox(key=KEY_PORTFOLIO_BACKTEST_SIGMA_LEVEL).value, "+1σ")

        app.radio(key=KEY_PORTFOLIO_STRATEGY_VIEW).set_value(PORTFOLIO_VIEW_PENSION).run()
        self.assertEqual(app.radio(key=KEY_PORTFOLIO_PENSION_PAYOUT_PCT).value, 50)

        app.radio(key=KEY_PORTFOLIO_STRATEGY_VIEW).set_value(PORTFOLIO_VIEW_ACCUMULATION).run()
        self.assertEqual(app.number_input(key=KEY_PORTFOLIO_MONTHLY_BUY_AMOUNT).value, 500)
        self.assertEqual(app.radio(key=KEY_PORTFOLIO_SIGMA_LEVEL).value, -1.0)
        self.assertEqual(app.slider(key=KEY_PORTFOLIO_FORECAST_HORIZON).value, 24)
        self.assertEqual(app.slider(key=KEY_PORTFOLIO_HISTORY_PERIODS).value, 5)
        self.assertFalse(app.exception)

    def test_every_click_on_the_series_family_counts(self):
        app = self.open_portfolio()
        app.session_state[KEY_MODE_SELECTOR] = MODE_POWERLAW
        app.run()
        for family in ("Lightning Network", "Liquid Network", "Fiat Money", "Bitcoin Network"):
            next(r for r in app.radio if r.label == "Series family").set_value(family).run()
            selected = next(r for r in app.radio if r.label == "Series family").value
            self.assertEqual(selected, family)

    def test_current_sigma_scenario_starts_from_the_market_price(self):
        app = self.open_portfolio(**{KEY_PORTFOLIO_SIGMA_LEVEL: PORTFOLIO_SIGMA_CURRENT})
        price_card = next(m.value for m in app.markdown if "BITCOIN PRICE" in m.value)

        self.assertIn(app.metric[0].value, price_card)
        self.assertTrue(app.dataframe[0].value.columns[1].startswith("Price at "))

    def test_loss_against_holding_leads_with_a_minus(self):
        app = self.open_portfolio(**{KEY_PORTFOLIO_MONTHLY_BUY_AMOUNT: -1000})
        remaining = next(m for m in app.metric if m.label == "Remaining BTC value")

        # st.metric only draws a down arrow when the text itself starts with the minus.
        self.assertTrue(remaining.delta.startswith("-€"), remaining.delta)

    def test_daily_chart_is_not_padded_with_empty_months(self):
        with patch("streamlit.plotly_chart") as plotly_chart:
            self.open_portfolio(
                **{
                    KEY_PORTFOLIO_FORECAST_UNIT: "Day",
                    "last_portfolio_strategy_view": PORTFOLIO_VIEW_ACCUMULATION,
                }
            )
        figure = plotly_chart.call_args.args[0]
        range_start, range_end = figure.layout.xaxis.range
        lead_in = min(figure.data[0].x) - range_start

        self.assertLess(lead_in / (range_end - range_start), 0.05)


if __name__ == "__main__":
    unittest.main()
