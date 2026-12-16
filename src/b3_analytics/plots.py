"""Charts. Uses matplotlib's object API so no GUI backend is needed."""

from __future__ import annotations

import pandas as pd
from matplotlib.figure import Figure


def plot_projection(
    close: pd.Series,
    bands: pd.DataFrame,
    cdi_line: pd.Series,
    title: str,
    history_days: int = 252,
    prob_beat_cdi: float | None = None,
) -> Figure:
    """History, projection band, median path and the CDI benchmark in one chart."""
    history = close.iloc[-history_days:]
    anchor_date, anchor_price = history.index[-1], float(history.iloc[-1])

    def anchored(series: pd.Series) -> tuple[list, list]:
        # start every projected line at the last real close so the chart is continuous
        return [anchor_date, *series.index], [anchor_price, *series.to_numpy()]

    fig = Figure(figsize=(11, 6), dpi=130)
    ax = fig.subplots()
    ax.plot(history.index, history.to_numpy(), color="#1f3b73", label="Close (adjusted)")

    x, upper = anchored(bands["upper"])
    _, lower = anchored(bands["lower"])
    _, median = anchored(bands["median"])
    ax.fill_between(x, lower, upper, color="#3b82f6", alpha=0.22, label="Projection band")
    ax.plot(x, median, color="#3b82f6", label="Median projection")

    x_cdi, cdi_values = anchored(cdi_line)
    ax.plot(x_cdi, cdi_values, color="black", linestyle="--", label="CDI (last close compounded)")

    ax.axvline(anchor_date, color="gray", linewidth=0.8, linestyle=":")
    subtitle = ""
    if prob_beat_cdi is not None:
        subtitle = f"\nSimulated probability of ending above CDI: {prob_beat_cdi:.0%}"
    ax.set_title(title + subtitle)
    ax.set_ylabel("Price (R$)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def plot_backtest(windows: pd.DataFrame, nominal_coverage: float, title: str) -> Figure:
    """Per-window calibration (coverage) and point error versus the naive baseline."""
    x = pd.to_datetime(windows["forecast_start"])
    fig = Figure(figsize=(11, 7), dpi=130)
    top, bottom = fig.subplots(2, 1, sharex=True)

    top.plot(x, windows["coverage"], marker="o", color="#1f3b73", label="Band coverage")
    top.axhline(
        nominal_coverage, color="black", linestyle="--", label=f"Nominal {nominal_coverage:.0%}"
    )
    top.set_ylim(0, 1.05)
    top.set_ylabel("Coverage")
    top.set_title(title)
    top.legend(loc="lower left")
    top.grid(alpha=0.25)

    bottom.plot(x, windows["mape"], marker="o", color="#3b82f6", label="Model MAPE")
    if "naive_mape" in windows:
        bottom.plot(x, windows["naive_mape"], marker="o", color="gray", linestyle="--",
                    label="Naive MAPE (price stays flat)")
    bottom.set_ylabel("MAPE")
    bottom.set_xlabel("Forecast start")
    bottom.legend(loc="upper left")
    bottom.grid(alpha=0.25)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig
