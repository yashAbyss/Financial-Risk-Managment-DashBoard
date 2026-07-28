import datetime as dt

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from finance import (
    add_moving_averages,
    backtest_strategy,
    calculate_returns,
    calculate_risk_metrics,
    current_position_streak,
    get_stock_data,
    strategy_metrics,
)


# ====================================================
# PAGE CONFIGURATION
# ====================================================

st.set_page_config(
    page_title="Risk Management DashBoard",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ====================================================
# DESIGN TOKENS
# ====================================================

INK = "#E8ECF3"
INK_MUTED = "#8D98AC"
BG = "#0B1220"
SURFACE = "#121B2E"
SURFACE_ALT = "#17233A"
BORDER = "#223049"
GOLD = "#D4A24E"
GOLD_SOFT = "rgba(212, 162, 78, 0.14)"
POSITIVE = "#35D28A"
NEGATIVE = "#F0616B"
STEEL = "#5CA9E8"

FONT_DISPLAY = "'Space Grotesk', sans-serif"
FONT_BODY = "'Inter', sans-serif"
FONT_MONO = "'IBM Plex Mono', monospace"


# ====================================================
# GLOBAL STYLES
# ====================================================

st.markdown(
    f"""
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500;600&display=swap" rel="stylesheet">

    <style>
    html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{
        background-color: {BG} !important;
        color: {INK};
        font-family: {FONT_BODY};
    }}
    [data-testid="stHeader"] {{ background-color: transparent !important; }}

    h1, h2, h3, h4 {{
        font-family: {FONT_DISPLAY} !important;
        letter-spacing: -0.01em;
        color: {INK} !important;
    }}

    /* Sidebar */
    [data-testid="stSidebar"] {{
        background-color: {SURFACE} !important;
        border-right: 1px solid {BORDER};
    }}
    [data-testid="stSidebar"] * {{ color: {INK} !important; }}
    [data-testid="stSidebar"] label {{
        font-family: {FONT_DISPLAY} !important;
        font-size: 0.78rem;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        color: {INK_MUTED} !important;
    }}
    [data-testid="stSidebar"] .stButton button {{
        background-color: {GOLD} !important;
        color: #16110A !important;
        border: none;
        font-weight: 600;
        border-radius: 6px;
        width: 100%;
        padding: 0.6rem 0;
        letter-spacing: 0.02em;
    }}
    [data-testid="stSidebar"] .stButton button:hover {{
        background-color: #E0B368 !important;
    }}
    [data-testid="stSidebar"] hr {{ border-color: {BORDER}; }}

    /* Sidebar eyebrow labels */
    .sb-eyebrow {{
        font-family: {FONT_DISPLAY};
        font-size: 0.72rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: {GOLD};
        margin: 1.1rem 0 0.3rem 0;
        border-top: 1px solid {BORDER};
        padding-top: 1.1rem;
    }}
    .sb-eyebrow.first {{ border-top: none; padding-top: 0; margin-top: 0; }}

    /* Header block */
    .desk-header {{
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        border-bottom: 1px solid {BORDER};
        padding-bottom: 1.1rem;
        margin-bottom: 1.6rem;
    }}
    .desk-title {{
        font-family: {FONT_DISPLAY};
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        color: {INK};
    }}
    .desk-title span {{ color: {GOLD}; }}
    .desk-subtitle {{
        color: {INK_MUTED};
        font-size: 0.95rem;
        margin-top: 0.2rem;
    }}
    .desk-badge {{
        font-family: {FONT_MONO};
        font-size: 0.78rem;
        color: {INK_MUTED};
        border: 1px solid {BORDER};
        border-radius: 999px;
        padding: 0.3rem 0.9rem;
    }}

    /* KPI cards */
    .kpi-card {{
        background-color: {SURFACE};
        border: 1px solid {BORDER};
        border-left: 3px solid var(--accent, {GOLD});
        border-radius: 8px;
        padding: 0.95rem 1.1rem;
        height: 100%;
    }}
    .kpi-label {{
        font-family: {FONT_DISPLAY};
        font-size: 0.72rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: {INK_MUTED};
        margin-bottom: 0.35rem;
    }}
    .kpi-value {{
        font-family: {FONT_MONO};
        font-size: 1.55rem;
        font-weight: 600;
        color: {INK};
    }}
    .kpi-sub {{
        font-family: {FONT_MONO};
        font-size: 0.8rem;
        color: {INK_MUTED};
        margin-top: 0.15rem;
    }}

    /* Position ribbon */
    .ribbon {{
        display: flex;
        align-items: center;
        gap: 0.6rem;
        background-color: {SURFACE_ALT};
        border: 1px solid {BORDER};
        border-radius: 8px;
        padding: 0.7rem 1.1rem;
        margin: 1.1rem 0 1.4rem 0;
        font-family: {FONT_MONO};
        font-size: 0.88rem;
        color: {INK};
    }}
    .ribbon-dot {{
        width: 9px; height: 9px; border-radius: 50%;
        background-color: var(--dot, {POSITIVE});
        box-shadow: 0 0 8px var(--dot, {POSITIVE});
        flex-shrink: 0;
    }}
    .ribbon b {{ color: var(--dot, {POSITIVE}); }}

    /* Tabs */
    button[data-baseweb="tab"] {{
        font-family: {FONT_DISPLAY} !important;
        font-size: 0.85rem !important;
        letter-spacing: 0.02em;
        color: {INK_MUTED} !important;
    }}
    button[data-baseweb="tab"][aria-selected="true"] {{
        color: {GOLD} !important;
    }}
    [data-baseweb="tab-highlight"] {{ background-color: {GOLD} !important; }}
    [data-baseweb="tab-border"] {{ background-color: {BORDER} !important; }}

    /* Dataframe / expander */
    [data-testid="stExpander"] {{
        background-color: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 8px;
    }}

    /* Alerts */
    [data-testid="stAlert"] {{
        background-color: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 8px;
    }}

    /* Empty state card */
    .empty-card {{
        background-color: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 10px;
        padding: 2.2rem 2.4rem;
        margin-top: 0.6rem;
    }}
    .empty-steps {{
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 1rem;
        margin-top: 1.4rem;
    }}
    .empty-step {{
        border: 1px solid {BORDER};
        border-radius: 8px;
        padding: 1rem;
        background-color: {SURFACE_ALT};
    }}
    .empty-step .n {{
        font-family: {FONT_MONO};
        color: {GOLD};
        font-size: 0.8rem;
    }}
    .empty-step .t {{
        font-family: {FONT_DISPLAY};
        font-size: 0.95rem;
        margin-top: 0.25rem;
        color: {INK};
    }}
    .empty-step .d {{
        font-size: 0.82rem;
        color: {INK_MUTED};
        margin-top: 0.3rem;
        line-height: 1.4;
    }}

    .footer-note {{
        color: {INK_MUTED};
        font-size: 0.8rem;
        font-family: {FONT_MONO};
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ====================================================
# HELPERS
# ====================================================

def style_fig(fig: go.Figure, height: int = 420) -> go.Figure:
    """Apply the desk's dark, data-forward theme to a plotly figure."""

    fig.update_layout(
        height=height,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family=FONT_BODY, color=INK, size=12.5),
        legend=dict(
            orientation="h",
            yanchor="bottom", y=1.02,
            xanchor="left", x=0,
            bgcolor="rgba(0,0,0,0)",
        ),
        margin=dict(l=10, r=10, t=40, b=10),
    )
    fig.update_xaxes(
        gridcolor=BORDER, zerolinecolor=BORDER,
        showline=True, linecolor=BORDER,
    )
    fig.update_yaxes(
        gridcolor=BORDER, zerolinecolor=BORDER,
        showline=True, linecolor=BORDER,
    )
    return fig


def kpi_card(column, label, value, sub=None, tone="gold"):
    accent = {
        "gold": GOLD, "positive": POSITIVE,
        "negative": NEGATIVE, "steel": STEEL,
    }.get(tone, GOLD)

    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""

    column.markdown(
        f"""
        <div class="kpi-card" style="--accent:{accent}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def tone_for(x: float) -> str:
    return "positive" if x >= 0 else "negative"


# ====================================================
# HEADER
# ====================================================

st.markdown(
    f"""
    <div class="desk-header">
        <div>
            <p class="desk-title">◆ RISK <span>MANAGMENT</span> DESK</p>
            <p class="desk-subtitle">
                Historical performance, volatility, and a moving-average
                crossover backtest — in one screen.
            </p>
        </div>
        <div class="desk-badge">MODEL &middot; MA CROSSOVER</div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ====================================================
# SIDEBAR
# ====================================================

st.sidebar.markdown('<div class="sb-eyebrow first">Market</div>', unsafe_allow_html=True)

ticker = st.sidebar.text_input("Ticker Symbol", value="AAPL").strip().upper()

today = dt.date.today()
default_start = today - dt.timedelta(days=5 * 365)

start_date = st.sidebar.date_input("Start Date", value=default_start)
end_date = st.sidebar.date_input("End Date", value=today)

st.sidebar.markdown('<div class="sb-eyebrow">Strategy</div>', unsafe_allow_html=True)

short_window = st.sidebar.slider("Short Moving Average", min_value=5, max_value=50, value=20)
long_window = st.sidebar.slider("Long Moving Average", min_value=20, max_value=200, value=50)

st.sidebar.markdown('<div class="sb-eyebrow">Risk</div>', unsafe_allow_html=True)

risk_free_rate = st.sidebar.number_input(
    "Annual Risk-Free Rate (%)",
    min_value=0.0, max_value=20.0, value=0.0, step=0.1,
) / 100

st.sidebar.markdown("<br>", unsafe_allow_html=True)
analyze = st.sidebar.button("Analyze Market", type="primary")


# ====================================================
# ANALYSIS
# ====================================================

if analyze:

    if not ticker:
        st.error("Enter a ticker symbol.")

    elif start_date >= end_date:
        st.error("Start date must be before end date.")

    elif short_window >= long_window:
        st.error("Short moving average must be smaller than long moving average.")

    else:

        try:

            with st.spinner("Downloading and analyzing market data..."):

                data = get_stock_data(ticker, start_date, end_date)
                data = calculate_returns(data)
                metrics = calculate_risk_metrics(data, risk_free_rate)
                data = add_moving_averages(data, short_window, long_window)
                data = backtest_strategy(data)
                strategy = strategy_metrics(data)
                position = current_position_streak(data)

            st.success(f"Analysis completed for {ticker} — {len(data):,} trading sessions loaded.")

            latest_price = float(data["Close"].iloc[-1])

            # ------------------------------------------
            # KPI ROW
            # ------------------------------------------

            c1, c2, c3, c4, c5, c6 = st.columns(6)

            kpi_card(c1, "Latest Price", f"{latest_price:,.2f}", tone="steel")
            kpi_card(
                c2, "Total Return", f"{metrics['Total Return']:.2%}",
                tone=tone_for(metrics["Total Return"]),
            )
            kpi_card(
                c3, "Annual Return", f"{metrics['Annual Return']:.2%}",
                tone=tone_for(metrics["Annual Return"]),
            )
            kpi_card(c4, "Annual Volatility", f"{metrics['Annual Volatility']:.2%}", tone="gold")
            kpi_card(
                c5, "Sharpe Ratio",
                f"{metrics['Sharpe Ratio']:.2f}" if np.isfinite(metrics["Sharpe Ratio"]) else "N/A",
                tone="steel",
            )
            kpi_card(
                c6, "Max Drawdown", f"{metrics['Maximum Drawdown']:.2%}",
                tone="negative",
            )

            # ------------------------------------------
            # POSITION RIBBON (signature element)
            # ------------------------------------------

            dot_color = POSITIVE if position["state"] == "Long" else INK_MUTED
            st.markdown(
                f"""
                <div class="ribbon" style="--dot:{dot_color}">
                    <span class="ribbon-dot"></span>
                    Strategy currently <b>{position['state'].upper()}</b>
                    on {ticker} &middot; held for {position['days']} session{'s' if position['days'] != 1 else ''}
                </div>
                """,
                unsafe_allow_html=True,
            )

            # ------------------------------------------
            # TABS
            # ------------------------------------------

            tab_overview, tab_price, tab_returns, tab_backtest, tab_data = st.tabs(
                ["Overview", "Price & Signals", "Returns", "Backtest", "Raw Data"]
            )

            # --- OVERVIEW -------------------------------------------------
            with tab_overview:

                st.markdown("##### Buy & Hold vs. Strategy — Growth of $1")

                overview_chart = go.Figure()
                overview_chart.add_trace(go.Scatter(
                    x=data.index, y=data["Buy & Hold Growth"],
                    mode="lines", name="Buy & Hold",
                    line=dict(color=INK_MUTED, width=1.6),
                ))
                overview_chart.add_trace(go.Scatter(
                    x=data.index, y=data["Strategy Growth"],
                    mode="lines", name="MA Strategy",
                    line=dict(color=GOLD, width=2.2),
                ))
                overview_chart.update_layout(xaxis_title="Date", yaxis_title="Growth of $1")
                st.plotly_chart(style_fig(overview_chart, 440), use_container_width=True)

                o1, o2, o3 = st.columns(3)
                o1.markdown(
                    f'<span class="footer-note">STRATEGY RETURN &nbsp;'
                    f'<b style="color:{INK}">{strategy["Strategy Total Return"]:.2%}</b></span>',
                    unsafe_allow_html=True,
                )
                o2.markdown(
                    f'<span class="footer-note">BUY & HOLD RETURN &nbsp;'
                    f'<b style="color:{INK}">{metrics["Total Return"]:.2%}</b></span>',
                    unsafe_allow_html=True,
                )
                edge = strategy["Strategy Total Return"] - metrics["Total Return"]
                o3.markdown(
                    f'<span class="footer-note">EDGE VS. BUY & HOLD &nbsp;'
                    f'<b style="color:{POSITIVE if edge >= 0 else NEGATIVE}">{edge:+.2%}</b></span>',
                    unsafe_allow_html=True,
                )

            # --- PRICE & SIGNALS -------------------------------------------
            with tab_price:

                st.markdown("##### Price & Moving Averages")

                price_chart = go.Figure()

                price_chart.add_trace(go.Scatter(
                    x=data.index, y=data["Close"], mode="lines",
                    name="Close Price", line=dict(color=INK, width=1.4),
                ))
                price_chart.add_trace(go.Scatter(
                    x=data.index, y=data["Short MA"], mode="lines",
                    name=f"{short_window}-Day MA", line=dict(color=STEEL, width=1.6),
                ))
                price_chart.add_trace(go.Scatter(
                    x=data.index, y=data["Long MA"], mode="lines",
                    name=f"{long_window}-Day MA", line=dict(color=GOLD, width=1.6),
                ))

                buy_signals = data[data["Position Change"] == 1]
                sell_signals = data[data["Position Change"] == -1]

                price_chart.add_trace(go.Scatter(
                    x=buy_signals.index, y=buy_signals["Close"], mode="markers",
                    name="Buy Signal",
                    marker=dict(symbol="triangle-up", size=11, color=POSITIVE,
                                line=dict(width=1, color=SURFACE)),
                ))
                price_chart.add_trace(go.Scatter(
                    x=sell_signals.index, y=sell_signals["Close"], mode="markers",
                    name="Sell Signal",
                    marker=dict(symbol="triangle-down", size=11, color=NEGATIVE,
                                line=dict(width=1, color=SURFACE)),
                ))

                price_chart.update_layout(xaxis_title="Date", yaxis_title="Price", hovermode="x unified")
                st.plotly_chart(style_fig(price_chart, 480), use_container_width=True)

                st.caption(
                    f"{len(buy_signals)} buy signal(s) and {len(sell_signals)} sell signal(s) "
                    f"were generated over the selected period."
                )

            # --- RETURNS -----------------------------------------------------
            with tab_returns:

                st.markdown("##### Daily Returns")

                returns_chart = go.Figure()
                colors = [POSITIVE if v >= 0 else NEGATIVE for v in data["Daily Return"].fillna(0)]
                returns_chart.add_trace(go.Bar(
                    x=data.index, y=data["Daily Return"] * 100,
                    name="Daily Return", marker_color=colors,
                ))
                returns_chart.update_layout(xaxis_title="Date", yaxis_title="Return (%)")
                st.plotly_chart(style_fig(returns_chart, 420), use_container_width=True)

                r1, r2, r3 = st.columns(3)
                kpi_card(r1, "Best Day", f"{data['Daily Return'].max():.2%}", tone="positive")
                kpi_card(r2, "Worst Day", f"{data['Daily Return'].min():.2%}", tone="negative")
                kpi_card(r3, "Avg. Daily Return", f"{data['Daily Return'].mean():.3%}", tone="steel")

            # --- BACKTEST ------------------------------------------------
            with tab_backtest:

                st.markdown("##### Strategy vs. Buy & Hold")

                performance_chart = go.Figure()
                performance_chart.add_trace(go.Scatter(
                    x=data.index, y=data["Buy & Hold Growth"], mode="lines",
                    name="Buy & Hold", line=dict(color=INK_MUTED, width=1.6),
                ))
                performance_chart.add_trace(go.Scatter(
                    x=data.index, y=data["Strategy Growth"], mode="lines",
                    name="MA Strategy", line=dict(color=GOLD, width=2.2),
                ))
                performance_chart.update_layout(
                    xaxis_title="Date", yaxis_title="Growth of $1", hovermode="x unified",
                )
                st.plotly_chart(style_fig(performance_chart, 420), use_container_width=True)

                st.markdown("##### Backtesting Results")

                b1, b2, b3, b4 = st.columns(4)
                kpi_card(b1, "Strategy Return", f"{strategy['Strategy Total Return']:.2%}",
                         tone=tone_for(strategy["Strategy Total Return"]))
                kpi_card(b2, "Annual Return", f"{strategy['Strategy Annual Return']:.2%}",
                         tone=tone_for(strategy["Strategy Annual Return"]))
                kpi_card(b3, "Volatility", f"{strategy['Strategy Volatility']:.2%}", tone="gold")
                kpi_card(
                    b4, "Sharpe",
                    f"{strategy['Strategy Sharpe Ratio']:.2f}"
                    if np.isfinite(strategy["Strategy Sharpe Ratio"]) else "N/A",
                    tone="steel",
                )

                st.markdown("<br>", unsafe_allow_html=True)
                kpi_card(
                    st, "Strategy Maximum Drawdown",
                    f"{strategy['Strategy Maximum Drawdown']:.2%}", tone="negative",
                )

            # --- RAW DATA --------------------------------------------------
            with tab_data:

                st.markdown("##### Historical Market Data")

                columns = [
                    "Close", "Daily Return", "Short MA", "Long MA",
                    "Signal", "Strategy Return",
                ]

                st.dataframe(data[columns].tail(200), use_container_width=True, height=420)

                csv = data.to_csv().encode("utf-8")
                st.download_button(
                    label="Download Full Analysis (CSV)",
                    data=csv,
                    file_name=f"{ticker}_market_analysis.csv",
                    mime="text/csv",
                )

        except Exception as error:
            st.error(f"Analysis failed: {error}")

else:

    st.markdown(
        f"""
        <div class="empty-card">
            <p style="font-family:{FONT_DISPLAY}; font-size:1.15rem; margin:0;">
                Set your parameters on the left, then run the model.
            </p>
            <p style="color:{INK_MUTED}; font-size:0.9rem; margin-top:0.4rem;">
                The desk pulls historical prices, measures risk, and backtests a
                moving-average crossover — all in a single pass.
            </p>
            <div class="empty-steps">
                <div class="empty-step">
                    <div class="n">01</div>
                    <div class="t">Pick a market</div>
                    <div class="d">Enter a ticker and the date range you want to study.</div>
                </div>
                <div class="empty-step">
                    <div class="n">02</div>
                    <div class="t">Set the crossover</div>
                    <div class="d">Choose the short and long moving-average windows.</div>
                </div>
                <div class="empty-step">
                    <div class="n">03</div>
                    <div class="t">Run the model</div>
                    <div class="d">Click Analyze Market to download data and compute risk.</div>
                </div>
                <div class="empty-step">
                    <div class="n">04</div>
                    <div class="t">Read the desk</div>
                    <div class="d">Review return, volatility, signals, and the backtest.</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ====================================================
# FINANCIAL TERMS
# ====================================================
st.markdown(
    """
    <p
    <p style="color:#8D98AC; font-size:14px;">
        <b style="color:#8D98AC;">Latest Price:-</b>
        The most recent closing price available for the selected stock or market asset.
    </p>

    <p style="color:#8D98AC; font-size:14px;">
        <b style="color:#8D98AC;">Total Return:-</b>
        The overall percentage gain or loss of the asset from the start date to the end date.
    </p>

    <p style="color:#8D98AC; font-size:14px;">
        <b style="color:#8D98AC;">Annual Return:-</b>
        The estimated average return of the asset expressed on a yearly basis.
    </p>

    <p style="color:#8D98AC; font-size:14px;">
        <b style="color:#8D98AC;">Annual Volatility:-</b>
        Measures how much the asset's returns fluctuate annually, where higher volatility indicates larger price movements.
    </p>

    <p style="color:#8D98AC; font-size:14px;">
        <b style="color:#8D98AC;">Sharpe Ratio:-</b>
        Measures the return earned above the risk-free rate relative to the amount of volatility taken.
    </p>

    <p style="color:#8D98AC; font-size:14px;">
        <b style="color:#8D98AC;">Max Drawdown:-</b>
        The largest percentage decline in the asset's value from a previous peak to a subsequent low during the selected period.
    </p>
    </p>
    """,
    unsafe_allow_html=True
)


# ====================================================
# FOOTER
# ====================================================

st.markdown("<br>", unsafe_allow_html=True)
st.divider()

st.markdown(
    '<span class="footer-note">EDUCATIONAL PROJECT ONLY &middot; '
    "Historical performance does not guarantee future results and this "
    "dashboard does not provide investment advice.</span>",
    unsafe_allow_html=True,
)