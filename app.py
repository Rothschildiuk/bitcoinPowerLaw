import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import power_law
from core.constants import (
    APP_VERSION,
    CURRENCY_DOLLAR,
    CURRENCY_EURO,
    DEFAULT_FORECAST_HORIZON,
    DEFAULT_PORTFOLIO_HISTORY_PERIODS,
    FORECAST_HORIZON_MAX,
    FORECAST_HORIZON_MIN,
    GAUSSIAN_SIGMA_PERCENTILES,
    GENESIS_DATE,
    KEY_A,
    KEY_A_PRICE,
    KEY_B,
    KEY_B_PRICE,
    KEY_BITCOIN_NETWORK_SIMULATION_RESOLUTION,
    KEY_BITCOIN_NETWORK_SIMULATION_SEED,
    KEY_CHART_REVISION,
    KEY_CURRENCY_SELECTOR,
    KEY_GENESIS_OFFSET,
    KEY_LAST_MODE,
    KEY_POWERLAW_SIGMA_DISPLAY_MODE,
    KEY_POWERLAW_OSCILLATOR,
    KEY_POWERLAW_SERIES,
    KEY_PORTFOLIO_BACKTEST_HAS_RUN,
    KEY_PORTFOLIO_BACKTEST_SIGMA_LEVEL,
    KEY_PORTFOLIO_BACKTEST_STRATEGY_PCT,
    KEY_PORTFOLIO_BACKTEST_YEARS,
    KEY_PORTFOLIO_BTC_AMOUNT,
    KEY_PORTFOLIO_FORECAST_HORIZON,
    KEY_PORTFOLIO_FORECAST_UNIT,
    KEY_PORTFOLIO_HISTORY_PERIODS,
    KEY_PORTFOLIO_MONTHLY_BUY_AMOUNT,
    KEY_PORTFOLIO_MONTHLY_MOM_CHANGE_PCT,
    KEY_PORTFOLIO_PENSION_PAYOUT_PCT,
    KEY_PORTFOLIO_SIGMA_LEVEL,
    KEY_PORTFOLIO_STRATEGY_VIEW,
    KEY_SIGMA_BAND_HISTORY_RANGE_PCT,
    MODE_PORTFOLIO,
    MODE_POWERLAW,
    POWERLAW_SIGMA_MODE_CLASSIC,
    POWERLAW_SIGMA_MODE_HISTORICAL,
    POWERLAW_OSCILLATOR_OFF,
    POWERLAW_OSCILLATOR_ON,
    POWERLAW_SERIES_BITCOIN_VOLATILITY,
    POWERLAW_SERIES_PRICE,
    PORTFOLIO_SIGMA_CURRENT,
    PORTFOLIO_SIGMA_PEAK_POWERLAW,
    PORTFOLIO_SIGMA_TROUGH_POWERLAW,
    PORTFOLIO_VIEW_ACCUMULATION,
    PORTFOLIO_VIEW_PENSION,
    PORTFOLIO_VIEW_STRATEGY_TESTER,
    TIME_LOG,
)
from core.series_registry import (
    get_active_model_config,
    get_selected_series_name,
    iter_session_model_defaults,
    series_supports_currency_selector,
)
from core.utils import (
    PortfolioSettings,
    build_portfolio_real_data_backtest,
    build_portfolio_projection,
    build_portfolio_view_model,
    calculate_expanding_powerlaw_parameters,
    resolve_backtest_monthly_prices,
    calculate_historical_sigma_offsets,
    estimate_current_monthly_pension,
    evaluate_powerlaw_values,
    interpolate_sigma_offset_from_level,
    interpolate_sigma_level_from_log_offset,
    powerlaw_parameters_are_unstable,
    resolve_trend_parameters,
    resolve_portfolio_scenario_log_offset,
)
from services.price_service import (
    build_currency_close_series,
    load_live_btc_spot_quote,
    resolve_live_btc_close,
)
from ui.charts import (
    _resolve_model_view_max,
    render_main_model_chart,
    render_powerlaw_oscillator_chart,
)
from ui.kpi import render_model_kpis, resolve_historical_kpi_inputs
from ui.sidebar import render_sidebar_panel
from services.series_store import (
    SeriesFrameStore as SharedSeriesFrameStore,
    SidebarSeriesData as SharedSidebarSeriesData,
)
from ui.theme import apply_theme_css, get_theme
from ui.viewport import is_mobile_client

PORTFOLIO_PERSISTENT_WIDGET_KEYS = (
    KEY_PORTFOLIO_STRATEGY_VIEW,
    KEY_PORTFOLIO_SIGMA_LEVEL,
    KEY_PORTFOLIO_MONTHLY_BUY_AMOUNT,
    KEY_PORTFOLIO_MONTHLY_MOM_CHANGE_PCT,
    KEY_PORTFOLIO_FORECAST_HORIZON,
    KEY_PORTFOLIO_HISTORY_PERIODS,
    KEY_PORTFOLIO_PENSION_PAYOUT_PCT,
    KEY_PORTFOLIO_BACKTEST_STRATEGY_PCT,
    KEY_PORTFOLIO_BACKTEST_SIGMA_LEVEL,
    KEY_PORTFOLIO_BACKTEST_YEARS,
)


def initialize_app_session_state():
    defaults = {
        KEY_LAST_MODE: MODE_POWERLAW,
        KEY_CURRENCY_SELECTOR: CURRENCY_EURO,
        KEY_CHART_REVISION: 0,
        KEY_POWERLAW_SERIES: POWERLAW_SERIES_PRICE,
        KEY_POWERLAW_SIGMA_DISPLAY_MODE: POWERLAW_SIGMA_MODE_CLASSIC,
        KEY_POWERLAW_OSCILLATOR: POWERLAW_OSCILLATOR_OFF,
        KEY_SIGMA_BAND_HISTORY_RANGE_PCT: (0, 100),
        KEY_BITCOIN_NETWORK_SIMULATION_SEED: 1,
        KEY_BITCOIN_NETWORK_SIMULATION_RESOLUTION: 0.00001,
        KEY_PORTFOLIO_SIGMA_LEVEL: 0,
        KEY_PORTFOLIO_BTC_AMOUNT: 2.0,
        KEY_PORTFOLIO_MONTHLY_BUY_AMOUNT: 0,
        KEY_PORTFOLIO_MONTHLY_MOM_CHANGE_PCT: 0.0,
        KEY_PORTFOLIO_PENSION_PAYOUT_PCT: 100.0,
        KEY_PORTFOLIO_FORECAST_UNIT: "Month",
        KEY_PORTFOLIO_FORECAST_HORIZON: DEFAULT_FORECAST_HORIZON,
        KEY_PORTFOLIO_HISTORY_PERIODS: DEFAULT_PORTFOLIO_HISTORY_PERIODS,
        KEY_PORTFOLIO_STRATEGY_VIEW: PORTFOLIO_VIEW_ACCUMULATION,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    # Streamlit drops a widget's value once a run does not render it, so switching views
    # would reset the others. Writing the value back marks it as ours and keeps it.
    for key in PORTFOLIO_PERSISTENT_WIDGET_KEYS:
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]
    if float(st.session_state.get(KEY_PORTFOLIO_BTC_AMOUNT, 2.0)) == 0.0:
        st.session_state[KEY_PORTFOLIO_BTC_AMOUNT] = 2.0

    for key, value in iter_session_model_defaults():
        if key not in st.session_state:
            st.session_state[key] = value
    if KEY_A not in st.session_state:
        st.session_state[KEY_A] = st.session_state[KEY_A_PRICE]
    if KEY_B not in st.session_state:
        st.session_state[KEY_B] = st.session_state[KEY_B_PRICE]


def calculate_percentile_offsets(display_df, genesis_offset_days):
    """
    Compute stable percentile offsets from a baseline best-fit trend for the current offset.
    This keeps percentile bands moving together with manual A/B adjustments.
    """
    fitted_b, fitted_a, _ = power_law.fit_powerlaw_regression(
        display_df["AbsDays"].values,
        display_df["LogClose"].values,
        genesis_offset_days,
    )
    if fitted_a == 0.0 and fitted_b == 0.0:
        baseline_residuals = display_df["Res"].values
    else:
        base_days = np.maximum(display_df["AbsDays"].values - genesis_offset_days, 1.0)
        baseline_log = fitted_a + fitted_b * np.log10(base_days)
        baseline_residuals = display_df["LogClose"].values - baseline_log

    return np.percentile(baseline_residuals, GAUSSIAN_SIGMA_PERCENTILES)


def calculate_residual_sigma_log(display_df):
    residuals = pd.to_numeric(display_df["Res"], errors="coerce").to_numpy(dtype=float)
    residuals = residuals[np.isfinite(residuals)]
    if residuals.size == 0:
        return 0.0
    sigma = float(np.std(residuals))
    return sigma if np.isfinite(sigma) else 0.0


def append_live_price_point(
    display_df,
    live_date,
    live_close,
    genesis_offset_days,
    intercept_a,
    slope_b,
    historical_fits,
):
    """Draw today's live price as the last point without feeding it to any fit.

    Regressions, sigma bands and historical fits are computed from history before this
    runs, so the live row only reuses their parameters. ``historical_fits`` holds the per-row
    (intercepts, slopes, fair_log, sigma_offsets) arrays; they hold their last fit for it.
    """
    days = float((live_date - GENESIS_DATE).days - genesis_offset_days)
    if days <= 0.0 or not live_close > 0.0 or live_date <= display_df.index[-1]:
        return display_df, historical_fits

    log_d = float(np.log10(days))
    _, model_log, _ = evaluate_powerlaw_values([log_d], intercept_a, slope_b)
    fair, _, _ = evaluate_powerlaw_values(model_log, 0.0, 1.0)
    log_close = float(np.log10(live_close))
    live_row = pd.DataFrame(
        {
            "Close": live_close,
            "AbsDays": (live_date - GENESIS_DATE).days,
            "LogClose": log_close,
            "Days": days,
            "LogD": log_d,
            "ModelLog": model_log[0],
            "Res": log_close - model_log[0],
            "Fair": fair[0],
            "CloseDisplay": live_close,
            "FairDisplay": fair[0],
        },
        index=pd.DatetimeIndex([live_date], name=display_df.index.name),
    ).reindex(columns=display_df.columns)
    extended_df = pd.concat([display_df, live_row])

    intercepts, slopes, fair_log, sigma_offsets = historical_fits
    if len(intercepts) == len(display_df):
        _, live_fair_log, _ = evaluate_powerlaw_values([log_d], intercepts[-1], slopes[-1])
        historical_fits = (
            np.append(intercepts, intercepts[-1]),
            np.append(slopes, slopes[-1]),
            np.append(fair_log, live_fair_log),
            np.hstack([sigma_offsets, sigma_offsets[:, -1:]]),
        )
    return extended_df, historical_fits


def calculate_peak_powerlaw_overlay(
    display_df,
    genesis_offset_days,
    model_days,
    percentile_offsets,
    sigma_threshold,
):
    close_values = pd.to_numeric(display_df["CloseDisplay"], errors="coerce").to_numpy(dtype=float)
    log_prices = np.full(close_values.shape, np.nan, dtype=float)
    positive_mask = close_values > 0.0
    log_prices[positive_mask] = np.log10(close_values[positive_mask])
    sigma_threshold = abs(float(sigma_threshold))
    sigma_levels = [-2.0, -1.0, 0.0, 1.0, 2.0]
    sigma_offsets = [*percentile_offsets[:2], 0.0, *percentile_offsets[2:]]
    lower_offset = float(np.interp(-sigma_threshold, sigma_levels, sigma_offsets))
    upper_offset = float(np.interp(sigma_threshold, sigma_levels, sigma_offsets))
    residuals = pd.to_numeric(display_df["Res"], errors="coerce").to_numpy(dtype=float)
    peak_overlay = power_law.fit_peak_powerlaw_envelope(
        display_df["AbsDays"].to_numpy(dtype=float),
        log_prices,
        genesis_offset_days,
        model_days,
        residuals=residuals,
        threshold_offset=upper_offset,
        window_days=365.25,
    )
    trough_overlay = power_law.fit_trough_powerlaw_envelope(
        display_df["AbsDays"].to_numpy(dtype=float),
        log_prices,
        genesis_offset_days,
        model_days,
        residuals=residuals,
        threshold_offset=lower_offset,
        window_days=365.25,
    )
    return {
        "peak": peak_overlay,
        "trough": trough_overlay,
    }


def format_signed_money(value, currency_prefix, currency_suffix, currency_decimals):
    """Money text with the minus ahead of the currency sign.

    st.metric reads the direction of a delta off a leading minus, so "€-5" showed as growth.
    """
    amount = f"{abs(value):,.{int(currency_decimals)}f}"
    is_negative = value < 0.0 and any(digit in amount for digit in "123456789")
    return f"{'-' if is_negative else ''}{currency_prefix}{amount}{currency_suffix}"


def resolve_portfolio_chart_x_range(dates, max_padding_days=90):
    """X range with a lead-in scaled to the span, so short daily charts are not half empty."""
    first_date, last_date = dates.min(), dates.max()
    padding_days = min(max((last_date - first_date).days * 0.03, 1.0), float(max_padding_days))
    return [first_date - pd.Timedelta(days=padding_days), last_date]


def resolve_current_sigma_level(df_display, percentile_offsets):
    current_price = float(df_display["CloseDisplay"].iloc[-1])
    current_model_log = float(df_display["ModelLog"].iloc[-1])
    if current_price <= 0.0 or not np.isfinite(current_price) or not np.isfinite(current_model_log):
        return 0.0
    current_log_offset = float(np.log10(current_price) - current_model_log)
    return interpolate_sigma_level_from_log_offset(current_log_offset, percentile_offsets)


def style_portfolio_table(
    table_df,
    style_format,
    currency_unit,
    portfolio_view,
    historical_periods=0,
):
    column_colors = {
        portfolio_view.price_column: "#f0b90b",
        f"Portfolio if not selling ({currency_unit})": "#f0b90b",
    }
    if portfolio_view.dca_enabled:
        column_colors.update(
            {
                f"Remaining BTC value ({currency_unit})": "#14b8a6",
                portfolio_view.period_cash_flow_label: "#38bdf8",
                f"Net cash flow ({currency_unit})": "#8b5cf6",
            }
        )

    def color_column_values(data):
        styled = pd.DataFrame("", index=data.index, columns=data.columns)
        if historical_periods > 0:
            styled.iloc[:historical_periods, :] = "background-color: rgba(127, 29, 29, 0.38);"
        for column_name, color in column_colors.items():
            if column_name in styled.columns:
                styled[column_name] += f" color: {color}; font-weight: 700;"
        return styled

    table_styles = [
        {
            "selector": f"th.col{table_df.columns.get_loc(column_name)}",
            "props": [
                ("color", color),
                ("border-bottom", f"2px solid {color}"),
                ("box-shadow", f"inset 0 -2px 0 {color}"),
            ],
        }
        for column_name, color in column_colors.items()
        if column_name in table_df.columns
    ]
    return (
        table_df.style.format(style_format)
        .apply(color_column_values, axis=None)
        .set_table_styles(
            table_styles,
            overwrite=False,
        )
    )


def style_backtest_table(table_df, style_format, currency_unit, monthly_withdrawal_label):
    column_colors = {
        f"Actual BTC price ({currency_unit})": "#f0b90b",
        f"Hold-only value ({currency_unit})": "#f0b90b",
        f"Strategy value ({currency_unit})": "#14b8a6",
        monthly_withdrawal_label: "#38bdf8",
        f"Net cash flow ({currency_unit})": "#8b5cf6",
    }

    def color_column_values(data):
        styled = pd.DataFrame("", index=data.index, columns=data.columns)
        for column_name, color in column_colors.items():
            if column_name in styled.columns:
                styled[column_name] = f"color: {color}; font-weight: 700;"
        return styled

    table_styles = [
        {
            "selector": f"th.col{table_df.columns.get_loc(column_name)}",
            "props": [
                ("color", color),
                ("border-bottom", f"2px solid {color}"),
                ("box-shadow", f"inset 0 -2px 0 {color}"),
            ],
        }
        for column_name, color in column_colors.items()
        if column_name in table_df.columns
    ]
    return (
        table_df.style.format(style_format)
        .apply(color_column_values, axis=None)
        .set_table_styles(table_styles, overwrite=False)
    )


@st.cache_data(ttl=3600)
def prepare_model_grid(current_gen_date, a_active, b_active, view_max):
    m_x = np.arange(1.0, float(np.ceil(view_max)) + 1.0)
    m_dates = [current_gen_date + pd.Timedelta(days=float(d)) for d in m_x]
    m_log_d = np.log10(m_x)
    m_fair_usd, _, _ = evaluate_powerlaw_values(m_log_d, a_active, b_active)
    m_dates_str = [d.strftime("%d.%m.%Y") for d in m_dates]
    return m_x, m_dates, m_log_d, m_fair_usd, m_dates_str


@st.cache_data(ttl=3600, show_spinner=False)
def prepare_causal_pension_growth(daily_prices, trade_dates, current_gen_date, sigma_level):
    # The walk-forward refit repeats a percentile over the whole history for every month,
    # and once the strategy tester has run it would otherwise rerun on every interaction.
    # Dates arrive as a plain datetime64 array because Streamlit cannot hash an Index.
    return power_law.build_causal_pension_growth(
        daily_prices,
        pd.DatetimeIndex(trade_dates),
        current_gen_date,
        sigma_level=sigma_level,
    )


@st.cache_data(ttl=3600)
def prepare_portfolio_projection(
    _df_index,
    current_gen_date,
    a_active,
    b_active,
    settings,
):
    return build_portfolio_projection(
        _df_index,
        current_gen_date,
        a_active,
        b_active,
        settings,
    )


def render_portfolio_view(
    df_display,
    current_gen_date,
    a_active,
    b_active,
    percentile_offsets,
    current_r2,
    model_was_clipped,
    currency_prefix,
    currency_suffix,
    currency_decimals,
    currency_unit,
    pl_template,
    pl_text_color,
    pl_bg_color,
    pl_grid_color,
    c_hover_bg,
    c_border,
    c_hover_text,
):
    display_currency_decimals = int(currency_decimals)

    def format_portfolio_money(value):
        return format_signed_money(
            value, currency_prefix, currency_suffix, display_currency_decimals
        )

    portfolio_strategy_view = st.session_state.get(
        KEY_PORTFOLIO_STRATEGY_VIEW, PORTFOLIO_VIEW_ACCUMULATION
    )
    if portfolio_strategy_view not in [
        PORTFOLIO_VIEW_ACCUMULATION,
        PORTFOLIO_VIEW_PENSION,
        PORTFOLIO_VIEW_STRATEGY_TESTER,
    ]:
        portfolio_strategy_view = PORTFOLIO_VIEW_ACCUMULATION
        st.session_state[KEY_PORTFOLIO_STRATEGY_VIEW] = portfolio_strategy_view

    title_by_view = {
        PORTFOLIO_VIEW_ACCUMULATION: "Portfolio Accumulation",
        PORTFOLIO_VIEW_PENSION: "Portfolio Pension",
        PORTFOLIO_VIEW_STRATEGY_TESTER: "Portfolio Strategy Tester",
    }
    st.markdown(f"### {title_by_view[portfolio_strategy_view]}")
    selected_sigma_level = (
        st.session_state.get(KEY_PORTFOLIO_SIGMA_LEVEL, 0.0)
        if portfolio_strategy_view in [PORTFOLIO_VIEW_ACCUMULATION, PORTFOLIO_VIEW_PENSION]
        else 0.0
    )
    use_current_sigma_scenario = selected_sigma_level == PORTFOLIO_SIGMA_CURRENT
    use_peak_powerlaw_scenario = selected_sigma_level == PORTFOLIO_SIGMA_PEAK_POWERLAW
    use_trough_powerlaw_scenario = selected_sigma_level == PORTFOLIO_SIGMA_TROUGH_POWERLAW
    projection_intercept_a = a_active
    projection_slope_b = b_active
    selected_envelope = None
    if use_peak_powerlaw_scenario or use_trough_powerlaw_scenario:
        envelope_overlay = calculate_peak_powerlaw_overlay(
            df_display,
            genesis_offset,
            df_display["Days"].to_numpy(dtype=float),
            percentile_offsets,
            1.0,
        )
        selected_envelope = envelope_overlay.get("peak" if use_peak_powerlaw_scenario else "trough")
        if selected_envelope is not None:
            projection_intercept_a = float(selected_envelope["intercept"])
            projection_slope_b = float(selected_envelope["slope"])
        else:
            st.warning(
                "Selected envelope scenario has too few fit points for the current sigma threshold. Falling back to base PowerLaw."
            )
    scenario_sigma_level = (
        resolve_current_sigma_level(df_display, percentile_offsets)
        if use_current_sigma_scenario
        else (
            0.0
            if use_peak_powerlaw_scenario or use_trough_powerlaw_scenario
            else float(selected_sigma_level)
        )
    )

    settings = PortfolioSettings(
        btc_amount=float(st.session_state.get(KEY_PORTFOLIO_BTC_AMOUNT, 2.0)),
        monthly_buy_amount=(
            float(st.session_state.get(KEY_PORTFOLIO_MONTHLY_BUY_AMOUNT, 0.0))
            if portfolio_strategy_view == PORTFOLIO_VIEW_ACCUMULATION
            else 0.0
        ),
        monthly_mom_change_pct=float(
            st.session_state.get(KEY_PORTFOLIO_MONTHLY_MOM_CHANGE_PCT, 0.0)
            if portfolio_strategy_view == PORTFOLIO_VIEW_ACCUMULATION
            else 0.0
        ),
        forecast_unit=st.session_state.get(KEY_PORTFOLIO_FORECAST_UNIT, "Month"),
        forecast_horizon=int(
            st.session_state.get(KEY_PORTFOLIO_FORECAST_HORIZON, DEFAULT_FORECAST_HORIZON)
        ),
        history_periods=int(
            st.session_state.get(KEY_PORTFOLIO_HISTORY_PERIODS, DEFAULT_PORTFOLIO_HISTORY_PERIODS)
        ),
        sigma_level=scenario_sigma_level,
        residual_sigma_log=calculate_residual_sigma_log(df_display),
        residual_percentile_offsets_log=(
            None
            if use_peak_powerlaw_scenario or use_trough_powerlaw_scenario
            else tuple(float(value) for value in percentile_offsets)
        ),
    )
    projection_result = prepare_portfolio_projection(
        df_display.index,
        current_gen_date,
        projection_intercept_a,
        projection_slope_b,
        settings,
    )
    if use_peak_powerlaw_scenario:
        price_label = "Peak PowerLaw Price"
    elif use_trough_powerlaw_scenario:
        price_label = "Trough PowerLaw Price"
    elif use_current_sigma_scenario:
        price_label = f"Price at {settings.sigma_level:+.2f}σ"
    elif settings.sigma_level != 0:
        price_label = f"Price at {settings.sigma_level:+g}σ"
    else:
        price_label = "Fair Price"
    portfolio_view = build_portfolio_view_model(
        projection_result,
        monthly_buy_amount=settings.monthly_buy_amount,
        currency_unit=currency_unit,
        monthly_mom_change_pct=settings.monthly_mom_change_pct,
        price_label=price_label,
    )

    unstable_portfolio = powerlaw_parameters_are_unstable(
        current_r2,
        was_clipped=model_was_clipped,
    )
    if unstable_portfolio:
        st.info("Portfolio projection needs a stable model fit to calculate fair-value metrics.")
        return

    scenario_multiplier = np.power(10.0, resolve_portfolio_scenario_log_offset(settings))
    current_projection_day = max(
        float((df_display.index[-1] - current_gen_date).days),
        1.0,
    )
    current_scenario_base, _, _ = evaluate_powerlaw_values(
        np.array([np.log10(current_projection_day)]),
        projection_intercept_a,
        projection_slope_b,
    )
    current_scenario_price = float(current_scenario_base[0]) * float(scenario_multiplier)
    if use_peak_powerlaw_scenario:
        current_price_label = "Current Peak PowerLaw Price"
    elif use_trough_powerlaw_scenario:
        current_price_label = "Current Trough PowerLaw Price"
    elif use_current_sigma_scenario:
        current_price_label = f"Current Sigma Price ({settings.sigma_level:+.2f}σ)"
    elif settings.sigma_level == 0:
        current_price_label = "Current Fair Price"
    else:
        current_price_label = f"Current {settings.sigma_level:+g} sigma Price"

    if portfolio_strategy_view == PORTFOLIO_VIEW_ACCUMULATION:
        g1, g2, g3 = st.columns(3)
        g1.metric(current_price_label, format_portfolio_money(current_scenario_price))
        if portfolio_view.dca_enabled:
            g2.metric(
                "Hold-only portfolio",
                format_portfolio_money(portfolio_view.last_value),
                delta=f"{portfolio_view.total_growth_pct:+.1f}%",
            )
            g3.metric(
                "Remaining BTC value",
                format_portfolio_money(portfolio_view.last_dca_value),
                delta=format_portfolio_money(
                    portfolio_view.last_dca_value - portfolio_view.last_value
                ),
            )
            st.caption(
                f"Net cash flow by horizon: {format_portfolio_money(portfolio_view.last_dca_invested_capital)}"
            )
            st.caption(
                "Monthly buy/sell runs on each month's last day, from the current month. MoM sell takes that month's growth."
            )
        else:
            g2.metric(
                "Portfolio (end of horizon)",
                format_portfolio_money(portfolio_view.last_value),
            )
            g3.metric("Total Growth", f"{portfolio_view.total_growth_pct:+.1f}%")

        portfolio_fig = go.Figure()
        portfolio_fig.add_trace(
            go.Scatter(
                x=portfolio_view.portfolio_display_df["Date"],
                y=portfolio_view.portfolio_display_df["PortfolioDisplay"],
                mode="lines+markers",
                name="Portfolio if not selling",
                line=dict(color="#f0b90b", width=2),
                hovertemplate=(
                    "<b>%{x|%d.%m.%Y}</b><br>Portfolio if not selling: "
                    f"{currency_prefix}%{{y:,.{display_currency_decimals}f}}{currency_suffix}<extra></extra>"
                ),
            )
        )
        if use_current_sigma_scenario:
            st.caption(
                f"Portfolio scenario uses today's exact market position: {settings.sigma_level:+.2f} sigma."
            )
        elif use_peak_powerlaw_scenario:
            st.caption("Portfolio scenario uses the fitted Peak PowerLaw envelope.")
        elif use_trough_powerlaw_scenario:
            st.caption("Portfolio scenario uses the fitted Trough PowerLaw envelope.")
        elif settings.sigma_level != 0:
            st.caption(
                f"Portfolio scenario uses {settings.sigma_level:+g} sigma historical log-residual offset."
            )
        if portfolio_view.dca_enabled:
            cumulative_flow_display = portfolio_view.portfolio_display_df[
                "DcaPeriodCashFlowDisplay"
            ].cumsum()
            cumulative_flow_label = (
                "Cumulative buys" if portfolio_view.dca_is_buying else "Cumulative withdrawals"
            )
            if not portfolio_view.dca_is_buying:
                portfolio_fig.add_trace(
                    go.Scatter(
                        x=portfolio_view.portfolio_display_df["Date"],
                        y=(
                            portfolio_view.portfolio_display_df["DcaPortfolioDisplay"]
                            + cumulative_flow_display
                        ),
                        mode="lines+markers",
                        name="Portfolio + cumulative withdrawals",
                        line=dict(color="#8b5cf6", width=2, dash="dash"),
                        hovertemplate=(
                            "<b>%{x|%d.%m.%Y}</b><br>Portfolio + withdrawals: "
                            f"{currency_prefix}%{{y:,.{display_currency_decimals}f}}{currency_suffix}<extra></extra>"
                        ),
                    )
                )
            portfolio_fig.add_trace(
                go.Scatter(
                    x=portfolio_view.portfolio_display_df["Date"],
                    y=portfolio_view.portfolio_display_df["DcaPortfolioDisplay"],
                    mode="lines+markers",
                    name="Remaining BTC value",
                    line=dict(color="#14b8a6", width=2),
                    hovertemplate=(
                        "<b>%{x|%d.%m.%Y}</b><br>Remaining BTC value: "
                        f"{currency_prefix}%{{y:,.{display_currency_decimals}f}}{currency_suffix}<extra></extra>"
                    ),
                )
            )
            portfolio_fig.add_trace(
                go.Scatter(
                    x=portfolio_view.portfolio_display_df["Date"],
                    y=cumulative_flow_display,
                    mode="lines+markers",
                    name=cumulative_flow_label,
                    line=dict(color="#f97316", width=2, dash="dot"),
                    hovertemplate=(
                        f"<b>%{{x|%d.%m.%Y}}</b><br>{cumulative_flow_label}: "
                        f"{currency_prefix}%{{y:,.{display_currency_decimals}f}}{currency_suffix}<extra></extra>"
                    ),
                )
            )
            portfolio_fig.add_trace(
                go.Scatter(
                    x=portfolio_view.portfolio_display_df["Date"],
                    y=portfolio_view.portfolio_display_df["DcaPeriodCashFlowDisplay"],
                    mode="lines+markers",
                    name=portfolio_view.period_cash_flow_label,
                    line=dict(color="#38bdf8", width=2),
                    hovertemplate=(
                        f"<b>%{{x|%d.%m.%Y}}</b><br>{portfolio_view.period_cash_flow_label}: "
                        f"{currency_prefix}%{{y:,.{display_currency_decimals}f}}{currency_suffix}<extra></extra>"
                    ),
                )
            )
        portfolio_fig.update_layout(
            height=320,
            margin=dict(t=10, b=0, l=50, r=20),
            template=pl_template,
            font=dict(color=pl_text_color),
            paper_bgcolor=pl_bg_color,
            plot_bgcolor=pl_bg_color,
            xaxis=dict(
                gridcolor=pl_grid_color,
                tickfont=dict(color=pl_text_color),
                range=resolve_portfolio_chart_x_range(portfolio_view.portfolio_display_df["Date"]),
            ),
            yaxis=dict(gridcolor=pl_grid_color, tickfont=dict(color=pl_text_color)),
            hoverlabel=dict(
                bgcolor=c_hover_bg,
                bordercolor=c_border,
                font=dict(color=c_hover_text, size=13),
            ),
        )
        st.plotly_chart(
            portfolio_fig,
            width="stretch",
            theme=None,
            config={"displayModeBar": False},
            key=f"portfolio_{st.session_state[KEY_CHART_REVISION]}",
        )

        st.markdown(f"#### {portfolio_view.table_title}")
        style_format = {
            portfolio_view.price_column: format_portfolio_money,
            f"Portfolio if not selling ({currency_unit})": format_portfolio_money,
            portfolio_view.period_change_usd_label: format_portfolio_money,
            portfolio_view.period_change_pct_label: "{:+.2f}%",
        }
        if portfolio_view.dca_enabled:
            style_format[f"Remaining BTC value ({currency_unit})"] = format_portfolio_money
            style_format[portfolio_view.period_cash_flow_label] = format_portfolio_money
            style_format[f"Net cash flow ({currency_unit})"] = format_portfolio_money
            style_format["BTC after monthly cash flow"] = "{:,.6f}"
        st.dataframe(
            style_portfolio_table(
                portfolio_view.table_df,
                style_format,
                currency_unit,
                portfolio_view,
                historical_periods=projection_result.history_periods,
            ),
            width="stretch",
            hide_index=True,
            # Wide enough for a full daily date, which the auto width cuts short.
            column_config={"Date": st.column_config.TextColumn(width=100)},
        )

    elif portfolio_strategy_view == PORTFOLIO_VIEW_PENSION:
        pension_floor_sigma = float(settings.sigma_level)
        if use_peak_powerlaw_scenario:
            pension_floor_label = "Peak PowerLaw"
        elif use_trough_powerlaw_scenario:
            pension_floor_label = "Trough PowerLaw"
        elif use_current_sigma_scenario:
            pension_floor_label = f"current {pension_floor_sigma:+.2f}σ"
        else:
            pension_floor_label = f"{pension_floor_sigma:g}σ"
        current_price_display = float(df_display["CloseDisplay"].iloc[-1])
        current_model_log = projection_intercept_a + projection_slope_b * np.log10(
            max(float(df_display["Days"].iloc[-1]), 1.0)
        )
        pension_estimate = estimate_current_monthly_pension(
            current_price=current_price_display,
            current_model_log=current_model_log,
            current_date=df_display.index[-1],
            current_gen_date=current_gen_date,
            intercept_a=projection_intercept_a,
            slope_b=projection_slope_b,
            btc_amount=settings.btc_amount,
            sell_mom_change_pct=settings.monthly_mom_change_pct,
            percentile_offsets=percentile_offsets,
            floor_sigma_level=pension_floor_sigma,
        )
        st.markdown("#### Monthly BTC pension estimate")
        if KEY_PORTFOLIO_PENSION_PAYOUT_PCT not in st.session_state:
            st.session_state[KEY_PORTFOLIO_PENSION_PAYOUT_PCT] = 100
        divisor_col, _ = st.columns([3, 1])
        with divisor_col:
            payout_options = list(range(5, 101, 5))
            current_payout_pct = int(
                min(
                    payout_options,
                    key=lambda option: abs(
                        option
                        - float(
                            st.session_state.get(
                                KEY_PORTFOLIO_PENSION_PAYOUT_PCT,
                                100.0,
                            )
                        )
                    ),
                )
            )
            # Snap the stored value to an offered option; the keyed radio reads it from
            # Session State, so it takes no index= of its own.
            st.session_state[KEY_PORTFOLIO_PENSION_PAYOUT_PCT] = current_payout_pct
            with st.container(key="portfolio_pension_payout_radio"):
                st.radio(
                    "Conservative payout (%)",
                    options=payout_options,
                    horizontal=True,
                    key=KEY_PORTFOLIO_PENSION_PAYOUT_PCT,
                )
        conservative_payout_pct = min(
            max(
                float(st.session_state.get(KEY_PORTFOLIO_PENSION_PAYOUT_PCT, 100.0)),
                1.0,
            ),
            100.0,
        )
        conservative_payout_ratio = conservative_payout_pct / 100.0
        conservative_monthly_withdrawal = (
            pension_estimate.minimum_monthly_withdrawal * conservative_payout_ratio
        )
        conservative_btc_to_sell = pension_estimate.minimum_btc_to_sell * conservative_payout_ratio
        conservative_btc_to_sell_today = (
            pension_estimate.minimum_btc_to_sell_today * conservative_payout_ratio
        )
        today_btc_sell_delta_pct = pension_estimate.minimum_btc_sell_today_delta_pct
        if abs(today_btc_sell_delta_pct) <= 1.0:
            today_btc_sell_delta_label = f"near {pension_floor_label}"
            today_btc_sell_delta_class = "pension-metric-note-neutral"
        elif today_btc_sell_delta_pct > 0.0:
            today_btc_sell_delta_label = f"more expensive than {pension_floor_label}"
            today_btc_sell_delta_class = "pension-metric-note-positive"
        else:
            today_btc_sell_delta_label = f"cheaper than {pension_floor_label}"
            today_btc_sell_delta_class = "pension-metric-note-negative"
        current_portfolio_value = current_price_display * max(float(settings.btc_amount), 0.0)
        st.markdown(
            (
                "<div class='pension-metric-grid'>"
                "<div class='pension-metric-card'>"
                "<div class='pension-metric-label'>Market position today</div>"
                f"<div class='pension-metric-value'>{pension_estimate.current_sigma_level:+.3f}σ</div>"
                "<div class='pension-rating' "
                f"style='border-color:{pension_estimate.withdrawal_rating_color};"
                f"color:{pension_estimate.withdrawal_rating_color};'>"
                f"{pension_estimate.withdrawal_rating}</div>"
                "</div>"
                "<div class='pension-metric-card'>"
                "<div class='pension-metric-label'>Current portfolio</div>"
                f"<div class='pension-metric-value'>{format_portfolio_money(current_portfolio_value)}</div>"
                "<div class='pension-metric-note pension-metric-note-neutral'>"
                f"{max(float(settings.btc_amount), 0.0):,.4f} BTC at today's price"
                "</div>"
                "</div>"
                "<div class='pension-metric-card'>"
                "<div class='pension-metric-label'>Conservative monthly pension</div>"
                f"<div class='pension-metric-value'>{format_portfolio_money(conservative_monthly_withdrawal)}</div>"
                "<div class='pension-metric-delta'>"
                f"↑ sell {conservative_btc_to_sell:.4f} BTC at {pension_floor_label} ({conservative_payout_pct:g}%)"
                "</div>"
                f"<div class='pension-metric-note {today_btc_sell_delta_class}'>"
                f"Today: sell {conservative_btc_to_sell_today:.4f} BTC "
                f"({abs(today_btc_sell_delta_pct):.1f}% {today_btc_sell_delta_label})"
                "</div>"
                "</div>"
                "</div>"
            ),
            unsafe_allow_html=True,
        )
        sigma_table_levels = [
            ("Current σ", None),
            ("-2σ", -2.0),
            ("-1σ", -1.0),
            ("0σ", 0.0),
            ("+1σ", 1.0),
            ("+2σ", 2.0),
        ]
        pension_floor_offset = interpolate_sigma_offset_from_level(
            pension_floor_sigma, percentile_offsets
        )
        sigma_table_rows = []
        for sigma_label, sigma_level in sigma_table_levels:
            if sigma_level is None:
                sigma_price = current_price_display
                sigma_next_price = pension_estimate.next_month_price
                sigma_diff_pct = 0.0
                sigma_label = f"Current σ ({pension_estimate.current_sigma_level:+.2f}σ)"
            else:
                sigma_offset = interpolate_sigma_offset_from_level(sigma_level, percentile_offsets)
                sigma_price = float(np.power(10.0, current_model_log + sigma_offset))
                sigma_next_price = float(
                    pension_estimate.next_month_floor_price
                    * np.power(10.0, sigma_offset - pension_floor_offset)
                )
                sigma_diff_pct = (
                    ((current_price_display / sigma_price) - 1.0) * 100.0
                    if sigma_price > 0.0
                    else 0.0
                )
            sigma_monthly_pension = (
                max(0.0, sigma_next_price - sigma_price)
                * max(float(settings.btc_amount), 0.0)
                * conservative_payout_ratio
            )
            if abs(sigma_diff_pct) <= 1.0:
                sigma_diff_class = "pension-sigma-diff-neutral"
            elif sigma_diff_pct > 0.0:
                sigma_diff_class = "pension-sigma-diff-positive"
            else:
                sigma_diff_class = "pension-sigma-diff-negative"
            sigma_table_rows.append(
                "<tr>"
                f"<td>{sigma_label}</td>"
                f"<td>{format_portfolio_money(sigma_price)}</td>"
                f"<td><span class='pension-sigma-diff {sigma_diff_class}'>{format_portfolio_money(sigma_monthly_pension)}</span></td>"
                f"<td><span class='pension-sigma-diff {sigma_diff_class}'>{sigma_diff_pct:+.1f}%</span></td>"
                "</tr>"
            )
        st.markdown(
            (
                "<div class='pension-sigma-table-wrap'>"
                "<table class='pension-sigma-table'>"
                "<thead><tr><th>Level</th><th>Today price</th><th>Monthly pension</th><th>Current price diff</th></tr></thead>"
                f"<tbody>{''.join(sigma_table_rows)}</tbody>"
                "</table>"
                "</div>"
            ),
            unsafe_allow_html=True,
        )
        st.caption(
            f"Conservative pension uses {conservative_payout_pct:g}% of one month of model growth on {pension_floor_label}."
        )
        st.caption(pension_estimate.withdrawal_rating_note)

    if portfolio_strategy_view != PORTFOLIO_VIEW_STRATEGY_TESTER:
        return

    st.markdown("#### Strategy tester")
    if KEY_PORTFOLIO_BACKTEST_STRATEGY_PCT not in st.session_state:
        st.session_state[KEY_PORTFOLIO_BACKTEST_STRATEGY_PCT] = 100.0
    # Sigma levels offered like the Pension view's; None follows the current sigma.
    sigma_level_options = {
        "-2σ": -2.0,
        "-1σ": -1.0,
        "Current σ": None,
        "+1σ": 1.0,
        "+2σ": 2.0,
    }
    if st.session_state.get(KEY_PORTFOLIO_BACKTEST_SIGMA_LEVEL) not in sigma_level_options:
        st.session_state[KEY_PORTFOLIO_BACKTEST_SIGMA_LEVEL] = "-2σ"
    if KEY_PORTFOLIO_BACKTEST_YEARS not in st.session_state:
        st.session_state[KEY_PORTFOLIO_BACKTEST_YEARS] = 6
    if KEY_PORTFOLIO_BACKTEST_HAS_RUN not in st.session_state:
        st.session_state[KEY_PORTFOLIO_BACKTEST_HAS_RUN] = False

    strategy_labels = {
        10.0: "Sell 10% growth",
        25.0: "Sell 25% growth",
        50.0: "Sell 50% growth",
        75.0: "Sell 75% growth",
        100.0: "Sell 100% growth",
        150.0: "Sell 150% growth",
    }
    strategy_colors = {
        10.0: "#818cf8",
        25.0: "#60a5fa",
        50.0: "#38bdf8",
        75.0: "#22d3ee",
        100.0: "#14b8a6",
        150.0: "#f97316",
    }

    with st.form("portfolio_strategy_tester"):
        s1, s2, s3, s4 = st.columns([1.35, 1.45, 0.9, 0.65])
        with s1:
            st.selectbox(
                "Strategy",
                list(strategy_labels.keys()),
                format_func=lambda value: strategy_labels[float(value)],
                key=KEY_PORTFOLIO_BACKTEST_STRATEGY_PCT,
            )
        with s2:
            st.selectbox(
                "Sigma level",
                list(sigma_level_options.keys()),
                key=KEY_PORTFOLIO_BACKTEST_SIGMA_LEVEL,
            )
        with s3:
            st.slider(
                "Years to test",
                min_value=1,
                max_value=10,
                step=1,
                key=KEY_PORTFOLIO_BACKTEST_YEARS,
            )
        with s4:
            st.markdown("**Quote unit**")
            st.markdown(f"`{currency_unit}`")
        submitted = st.form_submit_button("Test strategy", type="primary", width="stretch")
        if submitted:
            st.session_state[KEY_PORTFOLIO_BACKTEST_HAS_RUN] = True

    if st.session_state.get(KEY_PORTFOLIO_BACKTEST_HAS_RUN, False):
        selected_sell_pct = float(st.session_state[KEY_PORTFOLIO_BACKTEST_STRATEGY_PCT])
        backtest_years = int(st.session_state[KEY_PORTFOLIO_BACKTEST_YEARS])
        sigma_level_label = st.session_state[KEY_PORTFOLIO_BACKTEST_SIGMA_LEVEL]
        backtest_monthly_prices = resolve_backtest_monthly_prices(df_display, backtest_years)
        pension_growth = None
        if backtest_monthly_prices is not None:
            # Replay the Pension view on each month's last day with only the data known then.
            pension_growth = prepare_causal_pension_growth(
                df_display["CloseDisplay"],
                backtest_monthly_prices.index.to_numpy(dtype="datetime64[ns]"),
                current_gen_date,
                sigma_level_options[sigma_level_label],
            )
        result = build_portfolio_real_data_backtest(
            df_display,
            settings,
            currency_unit,
            years=backtest_years,
            pension_growth=pension_growth,
            sell_mom_change_pct=selected_sell_pct,
            strategy_name=f"{sigma_level_label}: sell {selected_sell_pct:.0f}% growth",
            floor_model_label=sigma_level_label,
        )
    else:
        st.caption("Choose a strategy and period, then click Test strategy.")

    if st.session_state.get(KEY_PORTFOLIO_BACKTEST_HAS_RUN, False) and result is not None:
        st.markdown(f"##### Last {backtest_years} years: {result.strategy_name}")
        total_withdrawal = float(result.backtest_df["MonthlyWithdrawal"].sum())
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Starting BTC",
            f"{max(float(settings.btc_amount), 0.0):,.4f} BTC",
            delta=format_portfolio_money(result.start_value),
            delta_color="off",
            delta_arrow="off",
        )
        m2.metric(
            "Hold-only today",
            format_portfolio_money(result.hold_last_value),
            delta=f"{result.total_return_pct:+.1f}%",
        )
        m3.metric(
            "Strategy today",
            format_portfolio_money(result.strategy_last_value),
            delta=f"{result.strategy_btc:.4f} BTC left",
            delta_color="off",
            delta_arrow="off",
        )
        m4.metric("Total withdrawn", format_portfolio_money(total_withdrawal))

        backtest_fig = go.Figure()
        backtest_fig.add_trace(
            go.Scatter(
                x=result.backtest_df["Date"],
                y=result.backtest_df["HoldValue"],
                mode="lines+markers",
                name="Hold-only value",
                line=dict(color="#f0b90b", width=2),
                hovertemplate=(
                    "<b>%{x|%Y-%m}</b><br>Hold-only: "
                    f"{currency_prefix}%{{y:,.{display_currency_decimals}f}}{currency_suffix}<extra></extra>"
                ),
            )
        )
        selected_color = strategy_colors[selected_sell_pct]
        backtest_fig.add_trace(
            go.Scatter(
                x=result.backtest_df["Date"],
                y=result.backtest_df["StrategyValue"],
                mode="lines+markers",
                name=result.strategy_name,
                line=dict(color=selected_color, width=2),
                hovertemplate=(
                    f"<b>%{{x|%Y-%m}}</b><br>{result.strategy_name}: "
                    f"{currency_prefix}%{{y:,.{display_currency_decimals}f}}{currency_suffix}<extra></extra>"
                ),
            )
        )
        backtest_fig.add_trace(
            go.Scatter(
                x=result.backtest_df["Date"],
                y=result.backtest_df["MonthlyWithdrawal"],
                mode="lines",
                name=f"Monthly withdrawal {result.sell_mom_change_pct:.0f}%",
                line=dict(color="#38bdf8", width=1.8, dash="dot"),
                hovertemplate=(
                    f"<b>%{{x|%Y-%m}}</b><br>Withdrawal {result.sell_mom_change_pct:.0f}%: "
                    f"{currency_prefix}%{{y:,.{display_currency_decimals}f}}{currency_suffix}<extra></extra>"
                ),
            )
        )
        backtest_fig.add_trace(
            go.Scatter(
                x=result.backtest_df["Date"],
                y=-result.backtest_df["NetCashFlow"],
                mode="lines",
                name="Cumulative withdrawals",
                line=dict(color="#8b5cf6", width=1.8, dash="dash"),
                hovertemplate=(
                    "<b>%{x|%Y-%m}</b><br>Cumulative withdrawals: "
                    f"{currency_prefix}%{{y:,.{display_currency_decimals}f}}{currency_suffix}<extra></extra>"
                ),
            )
        )
        total_strategy_value = (
            result.backtest_df["StrategyValue"] - result.backtest_df["NetCashFlow"]
        )
        backtest_fig.add_trace(
            go.Scatter(
                x=result.backtest_df["Date"],
                y=total_strategy_value,
                mode="lines+markers",
                name="Strategy value + cumulative withdrawals",
                line=dict(color="#22c55e", width=2.2),
                visible="legendonly",
                hovertemplate=(
                    "<b>%{x|%Y-%m}</b><br>Total strategy value: "
                    f"{currency_prefix}%{{y:,.{display_currency_decimals}f}}{currency_suffix}<extra></extra>"
                ),
            )
        )
        backtest_fig.update_layout(
            height=320,
            margin=dict(t=10, b=0, l=50, r=20),
            template=pl_template,
            font=dict(color=pl_text_color),
            paper_bgcolor=pl_bg_color,
            plot_bgcolor=pl_bg_color,
            xaxis=dict(gridcolor=pl_grid_color, tickfont=dict(color=pl_text_color)),
            yaxis=dict(gridcolor=pl_grid_color, tickfont=dict(color=pl_text_color)),
            hoverlabel=dict(
                bgcolor=c_hover_bg,
                bordercolor=c_border,
                font=dict(color=c_hover_text, size=13),
            ),
        )
        st.plotly_chart(
            backtest_fig,
            width="stretch",
            theme=None,
            config={"displayModeBar": False},
            key=f"portfolio_backtest_{st.session_state[KEY_CHART_REVISION]}",
        )

        backtest_format = {
            f"Actual BTC price ({currency_unit})": format_portfolio_money,
            f"Hold-only value ({currency_unit})": format_portfolio_money,
            f"Strategy value ({currency_unit})": format_portfolio_money,
            f"Monthly buy ({currency_unit})": format_portfolio_money,
            result.monthly_withdrawal_label: format_portfolio_money,
            f"Net cash flow ({currency_unit})": format_portfolio_money,
            "BTC after strategy": "{:,.6f}",
        }
        st.dataframe(
            style_backtest_table(
                result.table_df,
                backtest_format,
                currency_unit,
                result.monthly_withdrawal_label,
            ),
            width="stretch",
            hide_index=True,
        )
        if result.months_without_floor > 0:
            st.caption(
                f"{result.months_without_floor} month(s) had too little prior history to fit a floor and withdrew nothing."
            )
        st.caption(
            f"Backtest starts with the sidebar BTC quantity. Withdrawals are calculated from one month of model growth on the selected {result.monthly_withdrawal_label.replace(f' ({currency_unit})', '')}, then sold at the real BTC price on that month's last trading day. A month still in progress is valued at the latest price but sells nothing. The floor is refitted for every month on data available up to that same day and nothing later, so no month is sized by prices it could not have seen."
        )


# --- Page Configuration ---
st.set_page_config(
    layout="wide",
    page_icon="🚀",
    page_title="BTC Power Law Pro",
    # On a phone the control panel covers the whole screen, so the chart would be hidden
    # behind it on every page load. Streamlit's own "auto" no longer collapses on narrow
    # viewports, so the User-Agent decides.
    initial_sidebar_state="collapsed" if is_mobile_client() else "expanded",
)

# --- THEME + STATE ---
initialize_app_session_state()

theme = get_theme()
apply_theme_css(theme)

c_text_main = theme["c_text_main"]
pl_template = theme["pl_template"]
pl_bg_color = theme["pl_bg_color"]
pl_grid_color = theme["pl_grid_color"]
pl_btc_color = theme["pl_btc_color"]
pl_legend_color = theme["pl_legend_color"]
pl_text_color = theme["pl_text_color"]
c_hover_bg = theme["c_hover_bg"]
c_hover_text = theme["c_hover_text"]
c_border = theme["c_border"]

series_store = SharedSeriesFrameStore()
sidebar_series_data = SharedSidebarSeriesData(series_store)

# --- SIDEBAR ASSEMBLY ---
(
    mode,
    currency,
    time_scale,
    price_scale,
    current_r2,
    powerlaw_series,
    oscillator_mode,
) = render_sidebar_panel(
    sidebar_series_data,
    c_text_main,
    APP_VERSION,
    FORECAST_HORIZON_MIN,
    FORECAST_HORIZON_MAX,
)

active_model = get_active_model_config(mode, powerlaw_series, currency)
st.session_state[KEY_A] = float(st.session_state.get(active_model.a_key, active_model.default_a))
st.session_state[KEY_B] = float(st.session_state.get(active_model.b_key, active_model.default_b))

selected_series_name = get_selected_series_name(mode, powerlaw_series)
active_series_supports_currency = series_supports_currency_selector(mode, powerlaw_series)

if mode == MODE_POWERLAW and (not active_series_supports_currency) and currency != CURRENCY_DOLLAR:
    st.session_state[KEY_CURRENCY_SELECTOR] = CURRENCY_DOLLAR
    st.rerun()
if active_series_supports_currency and currency != st.session_state.get(
    KEY_CURRENCY_SELECTOR, CURRENCY_DOLLAR
):
    st.rerun()
# --- MAIN CALCULATIONS ---
active_model = get_active_model_config(mode, powerlaw_series, currency)
session_genesis_offset = int(st.session_state.get(KEY_GENESIS_OFFSET, 0))
genesis_offset = (
    int(active_model.model_origin_abs_day)
    if active_model.model_origin_abs_day is not None
    else session_genesis_offset
)
current_gen_date = GENESIS_DATE + pd.Timedelta(days=genesis_offset)
live_price_point = None
if active_model.supports_currency_selector:
    raw_df_usd = series_store.get(POWERLAW_SERIES_PRICE)
    raw_df = raw_df_usd.copy()
    raw_df["Close"] = build_currency_close_series(
        raw_df_usd,
        currency,
        source=series_store.data_source,
    )
    raw_df = raw_df[raw_df["Close"] > 0].copy()
    raw_df["LogClose"] = np.log10(raw_df["Close"])
    live_quote = load_live_btc_spot_quote()
    live_close = resolve_live_btc_close(
        live_quote,
        currency,
        raw_df_usd["Close"].reindex(raw_df.index),
        raw_df["Close"],
    )
    if live_close is not None:
        live_price_point = (live_quote["updated_at"].normalize(), live_close)
        # Today's partial snapshot row gives way to the live point drawn after the fits.
        raw_df = raw_df[raw_df.index < live_price_point[0]]
else:
    raw_df = series_store.get(selected_series_name).copy()

active_abs_days = raw_df["AbsDays"].values
active_a_key = active_model.a_key
active_b_key = active_model.b_key
active_default_a = active_model.default_a
active_default_b = active_model.default_b
target_series_name = active_model.target_series_name
target_series_unit = active_model.target_series_unit

if not active_model.supports_currency_selector:
    currency = CURRENCY_DOLLAR

valid_idx = active_abs_days > genesis_offset
if active_model.analysis_min_abs_day is not None:
    valid_idx = valid_idx & (active_abs_days >= int(active_model.analysis_min_abs_day))
df_display = raw_df.iloc[valid_idx].copy()
if df_display.empty:
    st.error("No data available for the selected parameters.")
    st.stop()

df_display["Days"] = df_display["AbsDays"] - genesis_offset
df_display["LogD"] = np.log10(df_display["Days"])
trend_result = resolve_trend_parameters(
    df_display["LogD"].values,
    df_display["LogClose"].values,
    intercept_a=float(st.session_state.get(active_a_key, active_default_a)),
    slope_b=float(st.session_state.get(active_b_key, active_default_b)),
)
a_active = trend_result.intercept_a
b_active = trend_result.slope_b
df_display["ModelLog"] = trend_result.trend_log_prices
df_display["Res"] = trend_result.residual_series
df_display["Fair"], _, fair_was_clipped = evaluate_powerlaw_values(
    df_display["ModelLog"].values,
    0.0,
    1.0,
)
historical_powerlaw_slopes = np.array([], dtype=float)
historical_powerlaw_intercepts = np.array([], dtype=float)
historical_powerlaw_fair = np.array([], dtype=float)
historical_powerlaw_sigma_offsets = np.empty((4, 0), dtype=float)
show_historical_powerlaw = (
    mode == MODE_POWERLAW
    and st.session_state.get(KEY_POWERLAW_SIGMA_DISPLAY_MODE) == POWERLAW_SIGMA_MODE_HISTORICAL
)
if show_historical_powerlaw:
    (
        historical_powerlaw_intercepts,
        historical_powerlaw_slopes,
        historical_powerlaw_fair,
    ) = calculate_expanding_powerlaw_parameters(
        df_display["LogD"].values,
        df_display["LogClose"].values,
    )
    historical_powerlaw_sigma_offsets = calculate_historical_sigma_offsets(
        df_display["LogD"].values,
        df_display["LogClose"].values,
        historical_powerlaw_intercepts,
        historical_powerlaw_slopes,
    )

currency_prefix = active_model.currency_prefix
currency_suffix = active_model.currency_suffix
currency_decimals = int(active_model.currency_decimals)
currency_unit = active_model.currency_unit
df_display["CloseDisplay"] = df_display["Close"]
df_display["FairDisplay"] = df_display["Fair"]

if mode in [MODE_POWERLAW, MODE_PORTFOLIO] and powerlaw_parameters_are_unstable(
    current_r2, was_clipped=fair_was_clipped
):
    st.warning("Current PowerLaw parameters are unstable for the selected series.")

p2_5, p16_5, p83_5, p97_5 = calculate_percentile_offsets(df_display, genesis_offset)
residual_sigma_log = calculate_residual_sigma_log(df_display)

# --- VIZ SETUP ---
view_max = _resolve_model_view_max(df_display, current_gen_date)

# Use daily grid so unified hover has matching x-values across all traces.
m_x, m_dates, m_log_d, m_fair_usd, m_dates_str = prepare_model_grid(
    current_gen_date, a_active, b_active, view_max
)
m_fair_display = m_fair_usd

is_log_time = time_scale == TIME_LOG
plot_x_model = m_x if is_log_time else m_dates
plot_x_main = df_display["Days"] if is_log_time else df_display.index
peak_powerlaw_overlay = None
if mode == MODE_POWERLAW:
    peak_powerlaw_overlay = calculate_peak_powerlaw_overlay(
        df_display,
        genesis_offset,
        m_x,
        (p2_5, p16_5, p83_5, p97_5),
        1.0,
    )

if live_price_point is not None:
    df_display, (
        historical_powerlaw_intercepts,
        historical_powerlaw_slopes,
        historical_powerlaw_fair,
        historical_powerlaw_sigma_offsets,
    ) = append_live_price_point(
        df_display,
        *live_price_point,
        genesis_offset,
        a_active,
        b_active,
        (
            historical_powerlaw_intercepts,
            historical_powerlaw_slopes,
            historical_powerlaw_fair,
            historical_powerlaw_sigma_offsets,
        ),
    )
    plot_x_main = df_display["Days"] if is_log_time else df_display.index

if mode == MODE_POWERLAW:
    chart_renderer = (
        render_powerlaw_oscillator_chart
        if oscillator_mode == POWERLAW_OSCILLATOR_ON
        else render_main_model_chart
    )
    chart_renderer(
        mode=mode,
        time_scale=time_scale,
        price_scale=price_scale,
        df_display=df_display,
        current_gen_date=current_gen_date,
        view_max=view_max,
        plot_x_model=plot_x_model,
        plot_x_main=plot_x_main,
        m_log_d=m_log_d,
        m_dates=m_dates,
        m_dates_str=m_dates_str,
        m_fair_display=m_fair_display,
        historical_powerlaw_intercepts=historical_powerlaw_intercepts,
        historical_powerlaw_slopes=historical_powerlaw_slopes,
        historical_powerlaw_fair=historical_powerlaw_fair,
        historical_powerlaw_sigma_offsets=historical_powerlaw_sigma_offsets,
        residual_sigma_log=residual_sigma_log,
        p2_5=p2_5,
        p16_5=p16_5,
        p83_5=p83_5,
        p97_5=p97_5,
        peak_powerlaw_overlay=peak_powerlaw_overlay,
        powerlaw_sigma_display_mode=st.session_state.get(
            KEY_POWERLAW_SIGMA_DISPLAY_MODE,
            POWERLAW_SIGMA_MODE_CLASSIC,
        ),
        pl_template=pl_template,
        pl_bg_color=pl_bg_color,
        pl_grid_color=pl_grid_color,
        pl_btc_color=pl_btc_color,
        pl_legend_color=pl_legend_color,
        pl_text_color=pl_text_color,
        c_hover_bg=c_hover_bg,
        c_hover_text=c_hover_text,
        c_border=c_border,
        currency_prefix=currency_prefix,
        currency_suffix=currency_suffix,
        currency_decimals=currency_decimals,
        target_series_name=target_series_name,
        target_series_unit=target_series_unit,
        show_halving_lines=active_model.show_halving_lines,
        moving_average_windows=(
            (10, 30, 90)
            if mode == MODE_POWERLAW and powerlaw_series == POWERLAW_SERIES_BITCOIN_VOLATILITY
            else None
        ),
        chart_key=(
            f"chart_{mode}_{powerlaw_series}_{currency}_{time_scale}_{price_scale}_"
            f"{oscillator_mode}_{st.session_state[KEY_CHART_REVISION]}"
        ),
    )
else:
    render_portfolio_view(
        df_display,
        current_gen_date,
        a_active,
        b_active,
        (p2_5, p16_5, p83_5, p97_5),
        current_r2,
        fair_was_clipped,
        currency_prefix,
        currency_suffix,
        currency_decimals,
        currency_unit,
        pl_template,
        pl_text_color,
        pl_bg_color,
        pl_grid_color,
        c_hover_bg,
        c_border,
        c_hover_text,
    )

# --- KPI ---
kpi_df, kpi_a, kpi_b, kpi_r2 = df_display, a_active, b_active, current_r2
kpi_sigma_offsets = (p2_5, p16_5, p83_5, p97_5)
historical_kpi_inputs = (
    resolve_historical_kpi_inputs(
        df_display,
        historical_powerlaw_intercepts,
        historical_powerlaw_slopes,
        historical_powerlaw_fair,
        historical_powerlaw_sigma_offsets,
    )
    if show_historical_powerlaw
    else None
)
if historical_kpi_inputs is not None:
    kpi_df, kpi_a, kpi_b, kpi_sigma_offsets = historical_kpi_inputs
    # raw_df ends before the live point, which no fit has seen. Volatility is scored on its
    # 90-day mean, as in the sidebar.
    if powerlaw_series == POWERLAW_SERIES_BITCOIN_VOLATILITY:
        kpi_r2 = power_law.calculate_r2_for_manual_params_on_rolling_mean(
            raw_df["AbsDays"].values[valid_idx],
            raw_df["Close"].values[valid_idx],
            genesis_offset,
            kpi_a,
            kpi_b,
            window_days=90,
        )
    else:
        kpi_r2 = power_law.calculate_r2_for_manual_params(
            raw_df["AbsDays"].values[valid_idx],
            raw_df["LogClose"].values[valid_idx],
            genesis_offset,
            kpi_a,
            kpi_b,
        )
render_model_kpis(
    kpi_df,
    kpi_a,
    kpi_b,
    kpi_r2,
    *kpi_sigma_offsets,
    currency_prefix,
    currency_suffix,
    currency_decimals,
    target_series_name,
    target_series_unit,
    historical_powerlaw_fair=historical_powerlaw_fair,
    historical_powerlaw_sigma_offsets=historical_powerlaw_sigma_offsets,
    use_historical_powerlaw=show_historical_powerlaw,
    monthly_growth_note=("per 1 BTC" if active_model.supports_currency_selector else "per month"),
    r2_label="R² (90D MA)" if powerlaw_series == POWERLAW_SERIES_BITCOIN_VOLATILITY else "R²",
)
