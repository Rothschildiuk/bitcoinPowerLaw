import streamlit as st

from core import power_law
from core.constants import (
    CURRENCY_DOLLAR,
    CURRENCY_GROUP_FIAT,
    CURRENCY_GROUPS,
    CURRENCY_OPTIONS,
    get_currency_display_label,
    DEFAULT_FORECAST_HORIZON,
    DEFAULT_PORTFOLIO_HISTORY_PERIODS,
    KEY_BITCOIN_NETWORK_SIMULATION_RESOLUTION,
    KEY_BITCOIN_NETWORK_SIMULATION_SEED,
    KEY_CHART_REVISION,
    KEY_CURRENCY_GROUP_SELECTOR,
    KEY_CURRENCY_SELECTOR,
    KEY_LAST_MODE,
    KEY_MODE_SELECTOR,
    KEY_POWERLAW_SIGMA_DISPLAY_MODE,
    KEY_POWERLAW_OSCILLATOR,
    KEY_POWERLAW_SERIES,
    KEY_PORTFOLIO_BTC_AMOUNT,
    KEY_PORTFOLIO_FORECAST_HORIZON,
    KEY_PORTFOLIO_FORECAST_MONTHS_LEGACY,
    KEY_PORTFOLIO_FORECAST_UNIT,
    KEY_PORTFOLIO_HISTORY_PERIODS,
    KEY_PORTFOLIO_MONTHLY_BUY_AMOUNT,
    KEY_PORTFOLIO_MONTHLY_MOM_CHANGE_PCT,
    KEY_PORTFOLIO_SIGMA_LEVEL,
    KEY_PORTFOLIO_STRATEGY_VIEW,
    KEY_SIGMA_BAND_HISTORY_RANGE_PCT,
    KEY_TIME_SCALE,
    MODE_PORTFOLIO,
    MODE_POWERLAW,
    POWERLAW_SIGMA_MODE_CLASSIC,
    POWERLAW_SIGMA_MODE_HISTORICAL,
    POWERLAW_OSCILLATOR_OFF,
    POWERLAW_OSCILLATOR_ON,
    POWERLAW_SERIES_BITCOIN_NETWORK_SIMULATION,
    POWERLAW_SERIES_BITCOIN_VOLATILITY,
    POWERLAW_SERIES_PRICE,
    PORTFOLIO_HISTORY_PERIODS_MAX,
    PORTFOLIO_HISTORY_PERIODS_MIN,
    PORTFOLIO_SIGMA_CURRENT,
    PORTFOLIO_VIEW_ACCUMULATION,
    PORTFOLIO_VIEW_PENSION,
    PORTFOLIO_VIEW_STRATEGY_TESTER,
    TIME_LOG,
    TIME_LIN,
)
from ui.kpi import (
    SIGMA_BAND_HISTORY_PERCENT_MAX,
    SIGMA_BAND_HISTORY_PERCENT_MIN,
    SIGMA_BAND_HISTORY_PERCENT_RANGE_DEFAULT,
    resolve_sigma_band_history_percent_range,
)
from ui.data_status import get_data_source_summary
from core.series_registry import (
    get_active_model_config,
    get_powerlaw_series_group_for_series,
    get_powerlaw_series_group_map,
    get_powerlaw_series_groups,
    get_powerlaw_series_options,
    series_supports_currency_selector,
)

KEY_PORTFOLIO_BTC_AMOUNT_INPUT = f"{KEY_PORTFOLIO_BTC_AMOUNT}_input"
KEY_LAST_PORTFOLIO_VIEW = "last_portfolio_strategy_view"


def get_currency_group(currency):
    for group, currencies in CURRENCY_GROUPS.items():
        if currency in currencies:
            return group
    return CURRENCY_GROUP_FIAT


def _on_currency_group_change():
    group = st.session_state.get(KEY_CURRENCY_GROUP_SELECTOR)
    if group not in CURRENCY_GROUPS:
        return
    if st.session_state.get(KEY_CURRENCY_SELECTOR) not in CURRENCY_GROUPS[group]:
        st.session_state[KEY_CURRENCY_SELECTOR] = CURRENCY_GROUPS[group][0]


def _render_currency_selector():
    current_group = get_currency_group(st.session_state.get(KEY_CURRENCY_SELECTOR))
    # Keep the group choice in sync with the quote unit chosen in an earlier run.
    if st.session_state.get(KEY_CURRENCY_GROUP_SELECTOR) != current_group:
        st.session_state[KEY_CURRENCY_GROUP_SELECTOR] = current_group
    st.markdown("**Quote unit**")
    group = st.radio(
        "Quote unit group",
        list(CURRENCY_GROUPS),
        horizontal=True,
        key=KEY_CURRENCY_GROUP_SELECTOR,
        on_change=_on_currency_group_change,
        label_visibility="collapsed",
        width="stretch",
    )
    if group not in CURRENCY_GROUPS:
        group = current_group
    return st.radio(
        "Quote unit",
        CURRENCY_GROUPS[group],
        format_func=get_currency_display_label,
        horizontal=True,
        key=KEY_CURRENCY_SELECTOR,
        label_visibility="collapsed",
        width="stretch",
    )


KEY_POWERLAW_SIGMA_DISPLAY_MODE_SELECTOR = f"{KEY_POWERLAW_SIGMA_DISPLAY_MODE}_selector"


def _save_sigma_display_mode():
    st.session_state[KEY_POWERLAW_SIGMA_DISPLAY_MODE] = st.session_state[
        KEY_POWERLAW_SIGMA_DISPLAY_MODE_SELECTOR
    ]


def _render_sigma_display_mode_control():
    sigma_mode_options = [
        POWERLAW_SIGMA_MODE_CLASSIC,
        POWERLAW_SIGMA_MODE_HISTORICAL,
    ]
    selected_sigma_mode = st.session_state.get(
        KEY_POWERLAW_SIGMA_DISPLAY_MODE,
        POWERLAW_SIGMA_MODE_CLASSIC,
    )
    if selected_sigma_mode not in sigma_mode_options:
        selected_sigma_mode = POWERLAW_SIGMA_MODE_CLASSIC
        st.session_state[KEY_POWERLAW_SIGMA_DISPLAY_MODE] = selected_sigma_mode
    selector_mode = st.session_state.get(KEY_POWERLAW_SIGMA_DISPLAY_MODE_SELECTOR)
    if selector_mode not in sigma_mode_options or selector_mode != selected_sigma_mode:
        st.session_state[KEY_POWERLAW_SIGMA_DISPLAY_MODE_SELECTOR] = selected_sigma_mode

    st.markdown("**PowerLaw method**")
    st.segmented_control(
        "PowerLaw method",
        sigma_mode_options,
        selection_mode="single",
        key=KEY_POWERLAW_SIGMA_DISPLAY_MODE_SELECTOR,
        on_change=_save_sigma_display_mode,
        label_visibility="collapsed",
        width="stretch",
    )
    st.markdown("<div class='sidebar-slider-spacer'></div>", unsafe_allow_html=True)


def _render_powerlaw_oscillator_control():
    oscillator_options = [POWERLAW_OSCILLATOR_OFF, POWERLAW_OSCILLATOR_ON]
    selected = st.session_state.get(KEY_POWERLAW_OSCILLATOR, POWERLAW_OSCILLATOR_OFF)
    if selected not in oscillator_options:
        selected = POWERLAW_OSCILLATOR_OFF
        st.session_state[KEY_POWERLAW_OSCILLATOR] = selected

    st.markdown("**Oscillator**")
    return st.radio(
        "Oscillator",
        oscillator_options,
        horizontal=False,
        key=KEY_POWERLAW_OSCILLATOR,
        label_visibility="collapsed",
        width="stretch",
    )


def _render_sigma_band_history_sidebar_control(_date_index):
    selected_history_range = resolve_sigma_band_history_percent_range(
        st.session_state.get(
            KEY_SIGMA_BAND_HISTORY_RANGE_PCT,
            SIGMA_BAND_HISTORY_PERCENT_RANGE_DEFAULT,
        )
    )
    st.session_state[KEY_SIGMA_BAND_HISTORY_RANGE_PCT] = selected_history_range

    st.slider(
        "Sigma band history",
        min_value=SIGMA_BAND_HISTORY_PERCENT_MIN,
        max_value=SIGMA_BAND_HISTORY_PERCENT_MAX,
        step=1,
        format="%d%%",
        key=KEY_SIGMA_BAND_HISTORY_RANGE_PCT,
        help=(
            "Selects the percentage range of available history used by the sigma band "
            "distribution chart. 0% is the first available value; 100% is the latest "
            "available value."
        ),
    )


def _reset_other_cash_flow_input(changed_key, other_key, other_zero):
    if float(st.session_state.get(changed_key, 0) or 0) != 0.0:
        st.session_state[other_key] = other_zero


def _sync_portfolio_forecast_unit_default(selected_portfolio_view):
    last_portfolio_view = st.session_state.get(KEY_LAST_PORTFOLIO_VIEW)
    entering_accumulation = (
        selected_portfolio_view == PORTFOLIO_VIEW_ACCUMULATION
        and last_portfolio_view != PORTFOLIO_VIEW_ACCUMULATION
    )
    if entering_accumulation or KEY_PORTFOLIO_FORECAST_UNIT not in st.session_state:
        st.session_state[KEY_PORTFOLIO_FORECAST_UNIT] = "Month"
    st.session_state[KEY_LAST_PORTFOLIO_VIEW] = selected_portfolio_view


def _render_portfolio_sidebar_controls(forecast_horizon_min, forecast_horizon_max):
    portfolio_view_options = [
        PORTFOLIO_VIEW_ACCUMULATION,
        PORTFOLIO_VIEW_PENSION,
        PORTFOLIO_VIEW_STRATEGY_TESTER,
    ]
    selected_portfolio_view = st.session_state.get(
        KEY_PORTFOLIO_STRATEGY_VIEW, PORTFOLIO_VIEW_ACCUMULATION
    )
    if selected_portfolio_view not in portfolio_view_options:
        selected_portfolio_view = PORTFOLIO_VIEW_ACCUMULATION
    # The keyed widget reads its value from Session State; passing index= as well makes
    # Streamlit warn that the widget has two sources for its value.
    st.session_state[KEY_PORTFOLIO_STRATEGY_VIEW] = selected_portfolio_view

    st.markdown("**Portfolio strategy**")
    selected_portfolio_view = st.radio(
        "Portfolio strategy",
        portfolio_view_options,
        horizontal=False,
        key=KEY_PORTFOLIO_STRATEGY_VIEW,
        label_visibility="collapsed",
    )
    _sync_portfolio_forecast_unit_default(selected_portfolio_view)

    if float(st.session_state.get(KEY_PORTFOLIO_BTC_AMOUNT, 2.0)) == 0.0:
        st.session_state[KEY_PORTFOLIO_BTC_AMOUNT] = 2.0
    if KEY_PORTFOLIO_BTC_AMOUNT_INPUT not in st.session_state:
        st.session_state[KEY_PORTFOLIO_BTC_AMOUNT_INPUT] = float(
            st.session_state.get(KEY_PORTFOLIO_BTC_AMOUNT, 2.0)
        )
    if float(st.session_state.get(KEY_PORTFOLIO_BTC_AMOUNT_INPUT, 2.0)) == 0.0:
        st.session_state[KEY_PORTFOLIO_BTC_AMOUNT_INPUT] = 2.0
    st.markdown("**BTC quantity**")
    btc_amount = st.number_input(
        "BTC quantity",
        min_value=0.0,
        step=0.0001,
        format="%.4f",
        key=KEY_PORTFOLIO_BTC_AMOUNT_INPUT,
        label_visibility="collapsed",
    )
    st.session_state[KEY_PORTFOLIO_BTC_AMOUNT] = float(btc_amount)

    if selected_portfolio_view == PORTFOLIO_VIEW_ACCUMULATION:
        sell_mom_pct = float(st.session_state.get(KEY_PORTFOLIO_MONTHLY_MOM_CHANGE_PCT, 0.0))
        sell_mom_pct = min(max(sell_mom_pct, 0.0), 100.0)
        # A fixed cash flow and a growth-based sell are exclusive; the amount wins a tie.
        if float(st.session_state.get(KEY_PORTFOLIO_MONTHLY_BUY_AMOUNT, 0)) != 0.0:
            sell_mom_pct = 0.0
        st.session_state[KEY_PORTFOLIO_MONTHLY_MOM_CHANGE_PCT] = sell_mom_pct

        st.markdown("**Monthly buy/sell amount**")
        st.number_input(
            "Monthly buy/sell amount",
            step=10,
            format="%d",
            key=KEY_PORTFOLIO_MONTHLY_BUY_AMOUNT,
            on_change=_reset_other_cash_flow_input,
            args=(KEY_PORTFOLIO_MONTHLY_BUY_AMOUNT, KEY_PORTFOLIO_MONTHLY_MOM_CHANGE_PCT, 0.0),
            label_visibility="collapsed",
        )
        st.caption(
            "Adds a second capital-growth line using fixed monthly cash flow. Resets Sell %."
        )

        st.markdown("**Sell % of MoM Change**")
        st.number_input(
            "Sell % of MoM Change",
            min_value=0.0,
            max_value=100.0,
            step=1.0,
            format="%.1f",
            key=KEY_PORTFOLIO_MONTHLY_MOM_CHANGE_PCT,
            on_change=_reset_other_cash_flow_input,
            args=(KEY_PORTFOLIO_MONTHLY_MOM_CHANGE_PCT, KEY_PORTFOLIO_MONTHLY_BUY_AMOUNT, 0),
            label_visibility="collapsed",
        )
        st.caption(
            "Adds a second capital-growth line using monthly model growth sells. "
            "Resets the monthly amount."
        )

    if selected_portfolio_view in [PORTFOLIO_VIEW_ACCUMULATION, PORTFOLIO_VIEW_PENSION]:
        st.markdown(
            "**Price scenario**"
            if selected_portfolio_view == PORTFOLIO_VIEW_ACCUMULATION
            else "**Pension sigma**"
        )
        sigma_options = [
            PORTFOLIO_SIGMA_CURRENT,
            -2.0,
            -1.5,
            -1.0,
            -0.5,
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
        ]

        def format_sigma_option(value):
            if value == PORTFOLIO_SIGMA_CURRENT:
                return "Current sigma"
            if value == 0.0:
                return "0 sigma"
            return f"{value:+g} sigma"

        selected_sigma = st.session_state.get(KEY_PORTFOLIO_SIGMA_LEVEL, 0.0)
        if selected_sigma not in sigma_options:
            selected_sigma = -2.0 if selected_portfolio_view == PORTFOLIO_VIEW_PENSION else 0.0
        st.session_state[KEY_PORTFOLIO_SIGMA_LEVEL] = selected_sigma

        st.radio(
            (
                "Price scenario"
                if selected_portfolio_view == PORTFOLIO_VIEW_ACCUMULATION
                else "Pension sigma"
            ),
            sigma_options,
            format_func=format_sigma_option,
            horizontal=True,
            key=KEY_PORTFOLIO_SIGMA_LEVEL,
            label_visibility="collapsed",
        )
    if selected_portfolio_view == PORTFOLIO_VIEW_ACCUMULATION:
        st.markdown("**Forecast unit**")
        forecast_unit = st.radio(
            "Forecast unit",
            ["Year", "Month", "Day"],
            horizontal=True,
            key=KEY_PORTFOLIO_FORECAST_UNIT,
            label_visibility="collapsed",
        )
        default_horizon = int(
            st.session_state.get(
                KEY_PORTFOLIO_FORECAST_HORIZON,
                st.session_state.get(
                    KEY_PORTFOLIO_FORECAST_MONTHS_LEGACY, DEFAULT_FORECAST_HORIZON
                ),
            )
        )
        st.session_state[KEY_PORTFOLIO_FORECAST_HORIZON] = max(
            forecast_horizon_min, min(forecast_horizon_max, default_horizon)
        )

        horizon_label_map = {"Day": "days", "Month": "months", "Year": "years"}
        horizon_label = horizon_label_map.get(forecast_unit, "months")
        st.markdown(f"**Forecast horizon ({horizon_label})**")

        def on_horizon_minus():
            st.session_state[KEY_PORTFOLIO_FORECAST_HORIZON] = max(
                forecast_horizon_min,
                int(st.session_state[KEY_PORTFOLIO_FORECAST_HORIZON]) - 1,
            )

        def on_horizon_plus():
            st.session_state[KEY_PORTFOLIO_FORECAST_HORIZON] = min(
                forecast_horizon_max,
                int(st.session_state[KEY_PORTFOLIO_FORECAST_HORIZON]) + 1,
            )

        h1, h2, h3 = st.columns([1, 2.5, 1])
        h1.button("➖", key="portfolio_horizon_m", on_click=on_horizon_minus)
        h3.button("➕", key="portfolio_horizon_p", on_click=on_horizon_plus)
        h2.slider(
            f"Forecast horizon ({horizon_label})",
            min_value=forecast_horizon_min,
            max_value=forecast_horizon_max,
            step=1,
            key=KEY_PORTFOLIO_FORECAST_HORIZON,
            label_visibility="collapsed",
        )

        st.session_state[KEY_PORTFOLIO_HISTORY_PERIODS] = min(
            max(
                int(
                    st.session_state.get(
                        KEY_PORTFOLIO_HISTORY_PERIODS, DEFAULT_PORTFOLIO_HISTORY_PERIODS
                    )
                ),
                PORTFOLIO_HISTORY_PERIODS_MIN,
            ),
            PORTFOLIO_HISTORY_PERIODS_MAX,
        )
        st.markdown(f"**History ({horizon_label})**")

        def on_history_minus():
            st.session_state[KEY_PORTFOLIO_HISTORY_PERIODS] = max(
                PORTFOLIO_HISTORY_PERIODS_MIN,
                int(st.session_state[KEY_PORTFOLIO_HISTORY_PERIODS]) - 1,
            )

        def on_history_plus():
            st.session_state[KEY_PORTFOLIO_HISTORY_PERIODS] = min(
                PORTFOLIO_HISTORY_PERIODS_MAX,
                int(st.session_state[KEY_PORTFOLIO_HISTORY_PERIODS]) + 1,
            )

        y1, y2, y3 = st.columns([1, 2.5, 1])
        y1.button("➖", key="portfolio_history_m", on_click=on_history_minus)
        y3.button("➕", key="portfolio_history_p", on_click=on_history_plus)
        y2.slider(
            f"History ({horizon_label})",
            min_value=PORTFOLIO_HISTORY_PERIODS_MIN,
            max_value=PORTFOLIO_HISTORY_PERIODS_MAX,
            step=1,
            key=KEY_PORTFOLIO_HISTORY_PERIODS,
            label_visibility="collapsed",
        )


def _render_powerlaw_series_selector(powerlaw_series):
    st.markdown("**PowerLaw series**")
    group_map = get_powerlaw_series_group_map()
    group_names = [group_name for group_name, _ in get_powerlaw_series_groups()]
    active_group = get_powerlaw_series_group_for_series(powerlaw_series)

    selected_group = st.radio(
        "Series family",
        group_names,
        index=group_names.index(active_group),
        horizontal=True,
        width="stretch",
        label_visibility="collapsed",
    )

    series_options = group_map[selected_group]
    if powerlaw_series not in series_options:
        # Rerun so the radio is drawn with its new index now. A changed index makes it a new
        # widget, and doing that on the next click would swallow the click.
        st.session_state[KEY_POWERLAW_SERIES] = series_options[0]
        st.rerun()

    selected_series = st.radio(
        "Series",
        series_options,
        index=series_options.index(powerlaw_series),
        horizontal=True,
        width="stretch",
        label_visibility="collapsed",
    )

    if selected_series != st.session_state.get(KEY_POWERLAW_SERIES):
        st.session_state[KEY_POWERLAW_SERIES] = selected_series
        st.rerun()

    return selected_series


def _render_bitcoin_network_simulation_controls():
    def create_new_simulation():
        st.session_state[KEY_BITCOIN_NETWORK_SIMULATION_SEED] = (
            int(st.session_state.get(KEY_BITCOIN_NETWORK_SIMULATION_SEED, 1)) + 1
        )
        st.session_state[KEY_CHART_REVISION] += 1

    st.markdown("**Bitcoin network simulation**")
    st.button(
        "Create new simulation",
        width="stretch",
        on_click=create_new_simulation,
    )
    st.markdown("**Resolution (days)**")
    st.slider(
        "Resolution (days)",
        min_value=0.00001,
        max_value=0.01,
        step=0.00001,
        format="%.5f",
        key=KEY_BITCOIN_NETWORK_SIMULATION_RESOLUTION,
        label_visibility="collapsed",
    )
    st.caption(f"Seed: {int(st.session_state.get(KEY_BITCOIN_NETWORK_SIMULATION_SEED, 1))}")


def render_sidebar_panel(
    sidebar_series_data,
    c_text_main,
    app_version,
    forecast_horizon_min,
    forecast_horizon_max,
):
    with st.sidebar:
        st.markdown("<div class='app-title'>Bitcoin PowerLaw</div>", unsafe_allow_html=True)
        st.caption(f"Version {app_version}")
        st.caption(get_data_source_summary())

        mode_options = [MODE_POWERLAW, MODE_PORTFOLIO]
        if st.session_state.get(KEY_MODE_SELECTOR) not in mode_options:
            st.session_state[KEY_MODE_SELECTOR] = st.session_state.get(KEY_LAST_MODE, MODE_POWERLAW)
        mode = st.segmented_control(
            "Mode",
            mode_options,
            selection_mode="single",
            key=KEY_MODE_SELECTOR,
            width="stretch",
        )
        if mode is None:
            fallback_mode = st.session_state.get(KEY_LAST_MODE, MODE_POWERLAW)
            if fallback_mode not in mode_options:
                fallback_mode = MODE_POWERLAW
            st.session_state[KEY_MODE_SELECTOR] = fallback_mode
            st.rerun()
        if mode not in mode_options:
            mode = st.session_state.get(KEY_LAST_MODE, MODE_POWERLAW)
            if mode not in mode_options:
                mode = MODE_POWERLAW
            st.session_state[KEY_MODE_SELECTOR] = mode
            st.rerun()
        if mode != st.session_state[KEY_LAST_MODE]:
            st.session_state[KEY_CHART_REVISION] += 1
            st.session_state[KEY_LAST_MODE] = mode

        selected_currency = st.session_state.get(KEY_CURRENCY_SELECTOR, CURRENCY_DOLLAR)
        if selected_currency not in CURRENCY_OPTIONS:
            selected_currency = CURRENCY_DOLLAR
            st.session_state[KEY_CURRENCY_SELECTOR] = selected_currency

        powerlaw_series_options = get_powerlaw_series_options()
        powerlaw_series = st.session_state.get(KEY_POWERLAW_SERIES, POWERLAW_SERIES_PRICE)
        if powerlaw_series not in powerlaw_series_options:
            powerlaw_series = POWERLAW_SERIES_PRICE
            st.session_state[KEY_POWERLAW_SERIES] = powerlaw_series
        if mode == MODE_POWERLAW:
            powerlaw_series = _render_powerlaw_series_selector(powerlaw_series)
            if powerlaw_series is None:
                powerlaw_series = st.session_state.get(KEY_POWERLAW_SERIES, POWERLAW_SERIES_PRICE)
                st.session_state[KEY_POWERLAW_SERIES] = powerlaw_series
                st.rerun()
        time_scale = st.session_state.get(KEY_TIME_SCALE, TIME_LOG)
        price_scale = st.session_state.get("price_scale_selector", "Log")
        powerlaw_model = get_active_model_config(
            MODE_POWERLAW,
            powerlaw_series,
            selected_currency=selected_currency,
        )
        hide_price_scale = mode == MODE_POWERLAW and powerlaw_model.lock_price_scale_to_log

        if mode == MODE_POWERLAW:
            time_col, price_col, oscillator_col = st.columns(3)
            with time_col:
                st.markdown("**Time**")
                time_scale = st.radio(
                    "Time",
                    [TIME_LOG, TIME_LIN],
                    horizontal=False,
                    key=KEY_TIME_SCALE,
                    label_visibility="collapsed",
                    width="stretch",
                )
            with price_col:
                st.markdown("**Price**")
                if hide_price_scale:
                    price_scale = "Log"
                    st.session_state["price_scale_selector"] = "Log"
                    st.radio(
                        "Price",
                        ["Log"],
                        horizontal=False,
                        key="price_scale_series_fixed",
                        label_visibility="collapsed",
                        disabled=True,
                        width="stretch",
                    )
                else:
                    price_scale = st.radio(
                        "Price",
                        ["Log", "Lin"],
                        horizontal=False,
                        key="price_scale_selector",
                        label_visibility="collapsed",
                        width="stretch",
                    )
            with oscillator_col:
                oscillator_mode = _render_powerlaw_oscillator_control()
            _render_sigma_display_mode_control()
        else:
            oscillator_mode = POWERLAW_OSCILLATOR_OFF
        is_non_price_series = not series_supports_currency_selector(mode, powerlaw_series)

        if is_non_price_series:
            currency = CURRENCY_DOLLAR
            st.markdown("**Quote unit**")
            st.caption("This series does not use quote-unit conversion.")
        else:
            currency = _render_currency_selector()

        current_r2 = 0.0
        active_model = get_active_model_config(
            mode,
            powerlaw_series,
            selected_currency=currency,
        )
        active_series_data = sidebar_series_data[active_model.series_name]
        model_abs_days = active_series_data["absolute_days"]
        model_log_close = active_series_data["log_close"]
        model_close = active_series_data.get("close")
        if active_model.analysis_min_abs_day is not None:
            analysis_mask = model_abs_days >= float(active_model.analysis_min_abs_day)
            model_abs_days = model_abs_days[analysis_mask]
            model_log_close = model_log_close[analysis_mask]
            if model_close is not None:
                model_close = model_close[analysis_mask]
        a_key = active_model.a_key
        b_key = active_model.b_key
        default_a = active_model.default_a
        default_b = active_model.default_b
        model_origin_abs_day = active_model.model_origin_abs_day
        r2_values = None
        r2_label = "PowerLaw R²"
        r2_rolling_window_days = None
        if active_model.series_name == POWERLAW_SERIES_BITCOIN_VOLATILITY:
            r2_values = model_close
            r2_label = "PowerLaw R² (90D MA)"
            r2_rolling_window_days = 90

        current_r2 = power_law.render_sidebar(
            model_abs_days,
            model_log_close,
            c_text_main,
            r2_values=r2_values,
            r2_rolling_window_days=r2_rolling_window_days,
            r2_label=r2_label,
            render_extra_controls=(
                lambda: (
                    _render_portfolio_sidebar_controls(forecast_horizon_min, forecast_horizon_max)
                    if mode == MODE_PORTFOLIO
                    else (
                        _render_bitcoin_network_simulation_controls()
                        if active_model.series_name == POWERLAW_SERIES_BITCOIN_NETWORK_SIMULATION
                        else None
                    )
                )
            ),
            render_after_actions=lambda: _render_sigma_band_history_sidebar_control(
                active_series_data["date_index"]
            ),
            a_key=a_key,
            b_key=b_key,
            default_a=default_a,
            default_b=default_b,
            genesis_offset_days=model_origin_abs_day,
        )
    return (
        mode,
        currency,
        time_scale,
        price_scale,
        current_r2,
        powerlaw_series,
        oscillator_mode,
    )
