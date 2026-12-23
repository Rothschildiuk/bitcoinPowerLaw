from html import escape

import numpy as np
import pandas as pd
import streamlit as st

from core.constants import GAUSSIAN_SIGMA_PERCENTILES, KEY_SIGMA_BAND_HISTORY_RANGE_PCT
from core.utils import (
    AVERAGE_MONTH_DAYS,
    evaluate_powerlaw_values,
    interpolate_sigma_level_from_log_offset,
)

SIGMA_STEP = 0.25
SIGMA_HALF_STEP = SIGMA_STEP / 2.0
SIGMA_LEVELS = tuple(float(value) for value in np.arange(-2.25, 2.25 + SIGMA_STEP, SIGMA_STEP))
SIGMA_BAND_HISTORY_ALL = 0
# The σ levels are read off the empirical residual distribution, not from its standard
# deviation, so -2σ sits where 2.3% of days fell below the trend.
SIGMA_PERCENTILE_NOTE = (
    "σ levels are residual percentiles ("
    + " / ".join(f"{value:.1f}%" for value in GAUSSIAN_SIGMA_PERCENTILES)
    + "), not standard deviations."
)
SIGMA_BAND_HISTORY_PERCENT_MIN = 0
SIGMA_BAND_HISTORY_PERCENT_MAX = 100
SIGMA_BAND_HISTORY_PERCENT_RANGE_DEFAULT = (
    SIGMA_BAND_HISTORY_PERCENT_MIN,
    SIGMA_BAND_HISTORY_PERCENT_MAX,
)


def _kpi_card(col, label, value, delta=None, d_color=None, tooltip=None):
    delta_html = (
        f"<div class='metric-delta' style='color:{d_color}'>{delta}</div>"
        if delta
        else "<div class='metric-delta' style='visibility:hidden;'>-</div>"
    )
    title_attr = f" title='{escape(tooltip, quote=True)}'" if tooltip else ""
    col.markdown(
        f"<div class='metric-card'{title_attr}><div class='metric-label'>{label}</div><div class='metric-value'>{value}</div>{delta_html}</div>",
        unsafe_allow_html=True,
    )


def format_fair_value_label(data_date):
    # The card compares the latest price with the model on that same day, which can be a
    # day or two before today while the projection tables start from today.
    data_date = pd.to_datetime(data_date, errors="coerce")
    if pd.isna(data_date):
        return "FAIR VALUE"
    return f"FAIR VALUE · {data_date:%d %b}".upper()


def _format_money(value, currency_prefix, currency_suffix, currency_decimals):
    amount = f"{abs(value):,.{currency_decimals}f}"
    is_negative = value < 0.0 and any(digit in amount for digit in "123456789")
    return f"{'-' if is_negative else ''}{currency_prefix}{amount}{currency_suffix}"


def _resolve_growth_decimals(value, currency_decimals, max_decimals=4):
    """Add decimals until a small monthly change stops rounding to zero."""
    decimals = int(currency_decimals)
    while decimals < max_decimals and value and round(abs(value), decimals) == 0.0:
        decimals += 1
    return decimals


def _calculate_return_to_model_pct(current_value, model_value):
    current_value = float(current_value)
    model_value = float(model_value)
    if current_value <= 0.0 or not np.isfinite(current_value) or not np.isfinite(model_value):
        return None
    return ((model_value / current_value) - 1.0) * 100.0


def resolve_sigma_band_history_max_years(date_values):
    date_index = pd.to_datetime(date_values, errors="coerce")
    valid_dates = date_index[~pd.isna(date_index)]
    if len(valid_dates) == 0:
        return 15

    history_days = max((valid_dates.max() - valid_dates.min()).days, 0)
    return max(1, int(np.ceil(history_days / 365.25)))


def resolve_sigma_band_history_selection(history_years, max_history_years):
    selected_years = int(history_years or SIGMA_BAND_HISTORY_ALL)
    max_history_years = max(1, int(max_history_years))
    if selected_years < SIGMA_BAND_HISTORY_ALL or selected_years > max_history_years:
        return max_history_years
    return selected_years


def format_sigma_band_history_option(years):
    years = int(years)
    if years == SIGMA_BAND_HISTORY_ALL:
        return "All history"
    if years == 1:
        return "Last 1 year"
    return f"Last {years} years"


def resolve_sigma_band_history_percent_range(history_percent_range):
    try:
        start_pct, end_pct = history_percent_range
    except (TypeError, ValueError):
        return SIGMA_BAND_HISTORY_PERCENT_RANGE_DEFAULT

    def coerce_percent(value, fallback):
        try:
            percent = float(value)
        except (TypeError, ValueError):
            return fallback
        if not np.isfinite(percent):
            return fallback
        return int(
            min(
                max(round(percent), SIGMA_BAND_HISTORY_PERCENT_MIN),
                SIGMA_BAND_HISTORY_PERCENT_MAX,
            )
        )

    start_pct = coerce_percent(start_pct, SIGMA_BAND_HISTORY_PERCENT_MIN)
    end_pct = coerce_percent(end_pct, SIGMA_BAND_HISTORY_PERCENT_MAX)
    if start_pct > end_pct:
        start_pct, end_pct = end_pct, start_pct
    return (start_pct, end_pct)


def format_sigma_band_history_percent_range(history_percent_range):
    start_pct, end_pct = resolve_sigma_band_history_percent_range(history_percent_range)
    return f"{start_pct}-{end_pct}% history"


def _resolve_sigma_band_history_max_years(df_display):
    if df_display.empty:
        return 1

    return resolve_sigma_band_history_max_years(df_display.index)


def filter_sigma_band_history(df_display, history_years):
    history_years = int(history_years or SIGMA_BAND_HISTORY_ALL)
    if history_years <= 0 or df_display.empty:
        return df_display

    date_index = pd.to_datetime(df_display.index, errors="coerce")
    valid_mask = ~pd.isna(date_index)
    if not np.any(valid_mask):
        return df_display

    latest_date = date_index[valid_mask].max()
    start_date = latest_date - pd.DateOffset(years=history_years)
    return df_display.loc[np.asarray(date_index >= start_date)]


def filter_sigma_band_history_percent_range(df_display, history_percent_range):
    if df_display.empty:
        return df_display

    start_pct, end_pct = resolve_sigma_band_history_percent_range(history_percent_range)
    if start_pct == SIGMA_BAND_HISTORY_PERCENT_MIN and end_pct == SIGMA_BAND_HISTORY_PERCENT_MAX:
        return df_display

    date_index = pd.to_datetime(df_display.index, errors="coerce")
    valid_mask = ~pd.isna(date_index)
    if not np.any(valid_mask):
        return df_display

    valid_dates = date_index[valid_mask]
    earliest_date = valid_dates.min()
    latest_date = valid_dates.max()
    history_span = latest_date - earliest_date
    if history_span <= pd.Timedelta(0):
        return df_display.loc[np.asarray(valid_mask)]

    start_date = earliest_date + history_span * (start_pct / 100.0)
    end_date = earliest_date + history_span * (end_pct / 100.0)
    selected_mask = np.asarray(valid_mask & (date_index >= start_date) & (date_index <= end_date))
    if np.any(selected_mask):
        return df_display.loc[selected_mask]

    midpoint_date = earliest_date + history_span * ((start_pct + end_pct) / 200.0)
    valid_positions = np.flatnonzero(np.asarray(valid_mask))
    nearest_valid_position = valid_positions[int(np.argmin(np.abs(valid_dates - midpoint_date)))]
    fallback_mask = np.zeros(len(df_display), dtype=bool)
    fallback_mask[nearest_valid_position] = True
    return df_display.loc[fallback_mask]


def _empty_band_shares():
    band_shares = []
    for center_level in SIGMA_LEVELS:
        lower_level, upper_level = _resolve_sigma_band_edges(center_level)
        band_shares.append(
            {
                "center_level": center_level,
                "lower_level": lower_level,
                "upper_level": upper_level,
                "label": _format_sigma_band_label(lower_level, upper_level),
                "compact_label": _format_compact_sigma_level(center_level),
                "share": 0.0,
            }
        )
    return band_shares


def _resolve_sigma_band_edges(center_level):
    lower_level = float(center_level) - SIGMA_HALF_STEP
    upper_level = float(center_level) + SIGMA_HALF_STEP
    if np.isclose(center_level, SIGMA_LEVELS[0]):
        lower_level = None
    if np.isclose(center_level, SIGMA_LEVELS[-1]):
        upper_level = None
    return lower_level, upper_level


def _format_sigma_band_label(lower_level, upper_level):
    if lower_level is None:
        return f"< {_format_sigma_level(upper_level)}"
    if upper_level is None:
        return f"> {_format_sigma_level(lower_level)}"
    return f"{_format_sigma_level(lower_level)} to {_format_sigma_level(upper_level)}"


def _interpolate_sigma_offsets(levels, p2_5, p16_5, p83_5, p97_5):
    scenario_levels = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=float)
    scenario_offsets = np.array([p2_5, p16_5, 0.0, p83_5, p97_5], dtype=float)
    if not np.all(np.isfinite(scenario_offsets)):
        return None

    def interpolate_level(level):
        level = float(level)
        if level <= scenario_levels[0]:
            x0, x1 = scenario_levels[0], scenario_levels[1]
            y0, y1 = scenario_offsets[0], scenario_offsets[1]
        elif level >= scenario_levels[-1]:
            x0, x1 = scenario_levels[-2], scenario_levels[-1]
            y0, y1 = scenario_offsets[-2], scenario_offsets[-1]
        else:
            return float(np.interp(level, scenario_levels, scenario_offsets))

        if np.isclose(x0, x1):
            return float(y0)
        return float(y0 + ((level - x0) / (x1 - x0)) * (y1 - y0))

    return {float(level): interpolate_level(level) for level in levels}


def _resolve_sigma_offsets(p2_5, p16_5, p83_5, p97_5):
    edge_levels = []
    for center_level in SIGMA_LEVELS:
        lower_level, upper_level = _resolve_sigma_band_edges(center_level)
        if lower_level is not None:
            edge_levels.append(lower_level)
        if upper_level is not None:
            edge_levels.append(upper_level)
    return _interpolate_sigma_offsets(
        edge_levels,
        p2_5,
        p16_5,
        p83_5,
        p97_5,
    )


def _format_sigma_level(value):
    if float(value) == 0.0:
        return "Power Law"
    return f"{value:+g}σ"


def _format_compact_sigma_level(value):
    if float(value) == 0.0:
        return "0"
    return f"{value:+g}"


def calculate_powerlaw_band_shares(df_display, p2_5, p16_5, p83_5, p97_5):
    residuals = np.asarray(df_display["Res"], dtype=float)
    valid_mask = np.isfinite(residuals)
    valid_residuals = residuals[valid_mask]
    if valid_residuals.size == 0:
        return _empty_band_shares()

    p2_5, p16_5, p83_5, p97_5 = (float(p2_5), float(p16_5), float(p83_5), float(p97_5))
    sigma_offsets = _resolve_sigma_offsets(p2_5, p16_5, p83_5, p97_5)
    if sigma_offsets is None:
        return _empty_band_shares()

    total = float(valid_residuals.size)
    band_shares = []

    for center_level in SIGMA_LEVELS:
        lower_level, upper_level = _resolve_sigma_band_edges(center_level)
        if lower_level is None:
            upper_offset = sigma_offsets[upper_level]
            count = np.count_nonzero(valid_residuals < upper_offset)
        elif upper_level is None:
            lower_offset = sigma_offsets[lower_level]
            count = np.count_nonzero(valid_residuals >= lower_offset)
        else:
            lower_offset = sigma_offsets[lower_level]
            upper_offset = sigma_offsets[upper_level]
            count = np.count_nonzero(
                (valid_residuals >= lower_offset) & (valid_residuals < upper_offset)
            )
        band_shares.append(
            {
                "center_level": center_level,
                "lower_level": lower_level,
                "upper_level": upper_level,
                "label": _format_sigma_band_label(lower_level, upper_level),
                "compact_label": _format_compact_sigma_level(center_level),
                "share": float(count / total * 100.0),
            }
        )
    return band_shares


def _resolve_historical_sigma_offset(level, historical_offsets):
    p2_5, p16_5, p83_5, p97_5 = historical_offsets
    level = float(level)
    if level <= -1.0:
        return p2_5 + (level + 2.0) * (p16_5 - p2_5)
    if level <= 0.0:
        return p16_5 + (level + 1.0) * (0.0 - p16_5)
    if level <= 1.0:
        return level * p83_5
    return p83_5 + (level - 1.0) * (p97_5 - p83_5)


def calculate_historical_powerlaw_band_shares(
    df_display,
    historical_model_log,
    historical_sigma_offsets,
    selected_mask=None,
):
    model_log = np.asarray(historical_model_log, dtype=float)
    sigma_offsets = np.asarray(historical_sigma_offsets, dtype=float)
    log_prices = np.asarray(df_display["LogClose"], dtype=float)
    if model_log.shape != log_prices.shape or sigma_offsets.shape != (4, len(log_prices)):
        return _empty_band_shares(), None

    residuals = log_prices - model_log
    valid_mask = np.isfinite(residuals) & np.all(np.isfinite(sigma_offsets), axis=0)
    if selected_mask is not None:
        valid_mask &= np.asarray(selected_mask, dtype=bool)
    if not np.any(valid_mask):
        return _empty_band_shares(), None

    total = float(np.count_nonzero(valid_mask))
    band_shares = []
    for center_level in SIGMA_LEVELS:
        lower_level, upper_level = _resolve_sigma_band_edges(center_level)
        lower_offset = (
            _resolve_historical_sigma_offset(lower_level, sigma_offsets)
            if lower_level is not None
            else None
        )
        upper_offset = (
            _resolve_historical_sigma_offset(upper_level, sigma_offsets)
            if upper_level is not None
            else None
        )
        if lower_offset is None:
            count = np.count_nonzero(valid_mask & (residuals < upper_offset))
        elif upper_offset is None:
            count = np.count_nonzero(valid_mask & (residuals >= lower_offset))
        else:
            count = np.count_nonzero(
                valid_mask & (residuals >= lower_offset) & (residuals < upper_offset)
            )
        band_shares.append(
            {
                "center_level": center_level,
                "lower_level": lower_level,
                "upper_level": upper_level,
                "label": _format_sigma_band_label(lower_level, upper_level),
                "compact_label": _format_compact_sigma_level(center_level),
                "share": float(count / total * 100.0),
            }
        )

    current_index = np.flatnonzero(
        np.isfinite(residuals) & np.all(np.isfinite(sigma_offsets), axis=0)
    )
    if current_index.size == 0:
        return band_shares, None
    last_index = current_index[-1]
    current_sigma = interpolate_sigma_level_from_log_offset(
        residuals[last_index], sigma_offsets[:, last_index]
    )
    return band_shares, current_sigma


def calculate_current_powerlaw_sigma_level(df_display, p2_5, p16_5, p83_5, p97_5):
    residuals = np.asarray(df_display["Res"], dtype=float)
    valid_residuals = residuals[np.isfinite(residuals)]
    if valid_residuals.size == 0:
        return None

    percentile_offsets = (float(p2_5), float(p16_5), float(p83_5), float(p97_5))
    if not np.all(np.isfinite(percentile_offsets)):
        return None

    return interpolate_sigma_level_from_log_offset(valid_residuals[-1], percentile_offsets)


def calculate_negative_two_sigma_monthly_growth(
    df_display,
    a_active,
    b_active,
    p2_5,
    today=None,
):
    # The model is fitted on days since its own origin, which only matches AbsDays for
    # series whose origin is the Bitcoin genesis block.
    day_column = "Days" if "Days" in df_display else "AbsDays"
    if df_display.empty or day_column not in df_display:
        return 0.0

    date_index = pd.to_datetime(df_display.index, errors="coerce")
    valid_dates = date_index[~pd.isna(date_index)]
    valid_abs_days = np.asarray(df_display[day_column], dtype=float)
    valid_abs_days = valid_abs_days[np.isfinite(valid_abs_days)]
    if len(valid_dates) == 0 or valid_abs_days.size == 0:
        return 0.0

    if today is None:
        today_date = pd.Timestamp.now("UTC").tz_localize(None).normalize()
    else:
        today_date = pd.Timestamp(today)
        if today_date.tzinfo is not None:
            today_date = today_date.tz_localize(None)
        today_date = today_date.normalize()

    first_date = pd.Timestamp(valid_dates.min()).normalize()
    first_abs_day = float(valid_abs_days[0])
    # The average month ahead of today, the same span the pension estimate uses.
    start_days = first_abs_day + float((today_date - first_date).days)
    end_days = start_days + AVERAGE_MONTH_DAYS
    if not np.isfinite(start_days) or not np.isfinite(end_days) or start_days <= 0.0:
        return 0.0

    current_band_value, _, _ = evaluate_powerlaw_values(
        np.array([np.log10(start_days)]),
        float(a_active) + float(p2_5),
        float(b_active),
    )
    next_month_band_value, _, _ = evaluate_powerlaw_values(
        np.array([np.log10(end_days)]),
        float(a_active) + float(p2_5),
        float(b_active),
    )
    current_band_value = float(current_band_value[0])
    next_month_band_value = float(next_month_band_value[0])
    if not np.isfinite(current_band_value) or current_band_value <= 0.0:
        return 0.0

    monthly_growth = next_month_band_value - current_band_value
    if not np.isfinite(monthly_growth):
        return 0.0
    # Negative for a declining line, such as volatility.
    return float(monthly_growth)


def _resolve_display_conversion_rate(df_display):
    if "Fair" not in df_display or "FairDisplay" not in df_display:
        return 1.0

    fair = float(df_display["Fair"].iloc[-1])
    fair_display = float(df_display["FairDisplay"].iloc[-1])
    if not np.isfinite(fair) or fair <= 0.0 or not np.isfinite(fair_display) or fair_display <= 0.0:
        return 1.0
    return fair_display / fair


def _sigma_band_contains_level(band, sigma_level):
    if sigma_level is None or not np.isfinite(float(sigma_level)):
        return False

    sigma_level = float(sigma_level)
    lower_level = band["lower_level"]
    upper_level = band["upper_level"]
    if lower_level is None:
        return sigma_level < float(upper_level)
    if upper_level is None:
        return sigma_level >= float(lower_level)
    return float(lower_level) <= sigma_level < float(upper_level)


def _render_sigma_band_chart(
    band_shares,
    current_sigma_level=None,
    history_label="History share",
):
    max_share = max((float(band["share"]) for band in band_shares), default=0.0)
    scale_max = max(max_share, 1.0)

    def render_bar(band):
        item_class = "sigma-bar-item"
        aria_label = ""
        tooltip_label = escape(str(band["label"]), quote=True)
        if _sigma_band_contains_level(band, current_sigma_level):
            item_class = "sigma-bar-item sigma-bar-item-current"
            aria_label = " aria-label='Current sigma band'"
        return (
            f"<div class='{item_class}' title='{tooltip_label}'{aria_label}>"
            f"<div class='sigma-bar-value'>{band['share']:.1f}%</div>"
            "<div class='sigma-bar-track'>"
            f"<div class='sigma-bar-fill' style='height:{(float(band['share']) / scale_max) * 100.0:.1f}%;'></div>"
            "</div>"
            f"<div class='sigma-bar-label'>{band.get('compact_label', band['label'])}</div>"
            "</div>"
        )

    bars = "".join(render_bar(band) for band in band_shares)
    st.markdown(
        (
            "<div class='sigma-chart-card'>"
            f"<div class='sigma-chart-header' title='{escape(SIGMA_PERCENTILE_NOTE, quote=True)}'>"
            "<span>Sigma band</span>"
            f"<span>{history_label}</span>"
            "</div>"
            f"<div class='sigma-bars'>{bars}</div>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def resolve_historical_kpi_inputs(
    df_display,
    historical_intercepts,
    historical_slopes,
    historical_fair_log,
    historical_sigma_offsets,
):
    """Latest historical fit in the shape the KPI cards take, or None when there is none.

    Returns (frame, intercept, slope, sigma offsets) so the cards describe the same model
    the Historical chart draws instead of the classic one.
    """
    row_count = len(df_display)
    intercepts = np.asarray(historical_intercepts, dtype=float)
    slopes = np.asarray(historical_slopes, dtype=float)
    fair_log = np.asarray(historical_fair_log, dtype=float)
    offsets = np.asarray(historical_sigma_offsets, dtype=float)
    if (
        row_count == 0
        or any(values.shape != (row_count,) for values in (intercepts, slopes, fair_log))
        or offsets.shape != (4, row_count)
        or not np.all(np.isfinite([intercepts[-1], slopes[-1], fair_log[-1], *offsets[:, -1]]))
    ):
        return None

    fair, _, _ = evaluate_powerlaw_values(fair_log, 0.0, 1.0)
    kpi_df = df_display.assign(
        Fair=fair,
        FairDisplay=fair,
        Res=np.asarray(df_display["LogClose"], dtype=float) - fair_log,
    )
    latest_offsets = tuple(float(value) for value in offsets[:, -1])
    return kpi_df, float(intercepts[-1]), float(slopes[-1]), latest_offsets


def render_model_kpis(
    df_display,
    a_active,
    b_active,
    current_r2,
    p2_5,
    p16_5,
    p83_5,
    p97_5,
    currency_prefix,
    currency_suffix,
    currency_decimals,
    target_series_name,
    target_series_unit,
    historical_powerlaw_fair=None,
    historical_powerlaw_sigma_offsets=None,
    use_historical_powerlaw=False,
    monthly_growth_note="per 1 BTC",
    r2_label="R²",
    **_removed_options,
):
    l_p, l_f = df_display["Close"].iloc[-1], df_display["Fair"].iloc[-1]
    l_p_display, l_f_display = (
        df_display["CloseDisplay"].iloc[-1],
        df_display["FairDisplay"].iloc[-1],
    )
    model_deviation_pct = (
        ((l_p - l_f) / l_f) * 100.0 if l_f > 0.0 and np.isfinite(l_p) and np.isfinite(l_f) else None
    )
    return_to_model_pct = _calculate_return_to_model_pct(l_p, l_f)
    if model_deviation_pct is None or return_to_model_pct is None:
        model_comparison_display = "N/A"
    else:
        deviation_label = "discount" if model_deviation_pct < 0.0 else "premium"
        return_label = "upside" if return_to_model_pct >= 0.0 else "downside"
        return_color = "#0ecb81" if return_to_model_pct >= 0.0 else "#ea3d2f"
        return_value = (
            f"{return_to_model_pct:+.1f}%"
            if return_to_model_pct >= 0.0
            else f"{abs(return_to_model_pct):.1f}%"
        )
        model_comparison_display = (
            "<span class='metric-model-comparison'>"
            f"<span style='color:#ea3d2f'>{abs(model_deviation_pct):.1f}% "
            f"{deviation_label}</span>"
            "<span class='metric-model-separator'>·</span>"
            f"<span style='color:{return_color}'>{return_value} {return_label}</span>"
            "</span>"
        )
    monthly_growth = calculate_negative_two_sigma_monthly_growth(
        df_display,
        a_active,
        b_active,
        p2_5,
    )
    monthly_growth_display = monthly_growth * _resolve_display_conversion_rate(df_display)
    current_sigma_level = calculate_current_powerlaw_sigma_level(
        df_display, p2_5, p16_5, p83_5, p97_5
    )
    current_sigma_display = (
        f"{current_sigma_level:+.2f}σ" if current_sigma_level is not None else "N/A"
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    _kpi_card(
        k1,
        "POWERLAW MODEL",
        # R² sits in the delta row: stacked under A and B it overflowed the fixed-height
        # card onto the title whenever a narrow card also wrapped A and B apart.
        (
            "<span class='metric-model-params'>"
            f"<span style='color:#f0b90b;'>A = {a_active:.3f}</span>"
            f"<span style='color:#38bdf8;'>B = {b_active:.3f}</span>"
            "</span>"
        ),
        f"{r2_label} = {current_r2 * 100:.4f}%",
        "#0ecb81",
    )
    _kpi_card(
        k2,
        f"{target_series_name.upper()}",
        _format_money(l_p_display, currency_prefix, currency_suffix, currency_decimals),
        target_series_unit,
        "#9ba3af",
    )
    _kpi_card(
        k3,
        format_fair_value_label(df_display.index[-1]),
        _format_money(l_f_display, currency_prefix, currency_suffix, currency_decimals),
        model_comparison_display,
        "#9ba3af",
    )
    _kpi_card(
        k4,
        "-2σ MONTHLY GROWTH",
        _format_money(
            monthly_growth_display,
            currency_prefix,
            currency_suffix,
            _resolve_growth_decimals(monthly_growth_display, currency_decimals),
        ),
        monthly_growth_note,
        "#f0b90b",
        tooltip=SIGMA_PERCENTILE_NOTE,
    )
    _kpi_card(
        k5,
        "CURRENT SIGMA",
        current_sigma_display,
        "residual percentile",
        "#9ba3af",
        tooltip=SIGMA_PERCENTILE_NOTE,
    )

    selected_history_range = resolve_sigma_band_history_percent_range(
        st.session_state.get(
            KEY_SIGMA_BAND_HISTORY_RANGE_PCT,
            SIGMA_BAND_HISTORY_PERCENT_RANGE_DEFAULT,
        )
    )
    band_df = filter_sigma_band_history_percent_range(df_display, selected_history_range)
    if use_historical_powerlaw:
        selected_mask = df_display.index.isin(band_df.index)
        band_shares, historical_current_sigma = calculate_historical_powerlaw_band_shares(
            df_display,
            historical_powerlaw_fair,
            historical_powerlaw_sigma_offsets,
            selected_mask,
        )
        if historical_current_sigma is not None:
            current_sigma_level = historical_current_sigma
    else:
        band_shares = calculate_powerlaw_band_shares(band_df, p2_5, p16_5, p83_5, p97_5)
    history_label = format_sigma_band_history_percent_range(selected_history_range)
    _render_sigma_band_chart(band_shares, current_sigma_level, history_label)
